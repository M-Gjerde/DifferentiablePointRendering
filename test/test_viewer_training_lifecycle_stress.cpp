#include "tools/realtime_viewer/TrainingSession.h"
#include <cassert>
#include <iostream>
#include <thread>

namespace {
    template<class Check> void await(Check check) {
        const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while(!check()&&std::chrono::steady_clock::now()<end)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(check());
    }
    std::size_t descriptors() {
        return static_cast<std::size_t>(std::distance(std::filesystem::directory_iterator("/proc/self/fd"),std::filesystem::directory_iterator{}));
    }
    bool children() {
        std::ifstream file("/proc/self/task/"+std::to_string(::getpid())+"/children");
        std::string text;std::getline(file,text);return !text.empty();
    }
    void reapOrphans() {
        await([] {
            int status;
            while(::waitpid(-1,&status,WNOHANG)>0) {}
            return !children();
        });
    }
    bool published(const std::filesystem::path& session) {
        return std::filesystem::is_regular_file(session/"ready");
    }
}
int main(int argc,char** argv) {
    const int cycles=argc>1?std::atoi(argv[1]):100;
    assert(cycles>0);
    // Deliberately crashed fake viewers must not leave test zombies behind a
    // container's PID1. Production process ownership and signals are unchanged.
    assert(::prctl(PR_SET_CHILD_SUBREAPER,1)==0);
    const auto root=viewer::reserveDirectory(std::filesystem::temp_directory_path(),"pale_lifecycle_stress_");
    const auto script=root/"worker.py";
    std::ofstream(script)<<R"PY(import os,subprocess,sys,time
from pathlib import Path
session=Path(sys.argv[sys.argv.index('--viewer-session')+1])
if sys.argv[1]=='tree':
    child=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)'])
(session/'ready').write_text(str(os.getpid()))
if sys.argv[1]=='finish':
    sys.exit(7)
time.sleep(60)
)PY";
    const auto initialDescriptors=descriptors();
    std::chrono::nanoseconds longestShutdown{};
    std::uint64_t launches=0,forcedViewerDeaths=0;
    for(int cycle=0;cycle<cycles;++cycle) {
        {
            viewer::TrainingSession process;
            for(int repeat=0;repeat<3;++repeat) {
                const bool finish=repeat==0;
                process.launch(root/"outputs",root,{"python3",script.string(),finish?"finish":"tree"});
                ++launches;
                await([&]{return published(process.directory);});
                if(!finish) {
                    const auto start=std::chrono::steady_clock::now();process.shutdown();
                    longestShutdown=std::max(longestShutdown,std::chrono::steady_clock::now()-start);
                }
                await([&]{process.poll();return !process.active();});
                assert(process.exitCode==(finish?7:128+SIGKILL));
                reapOrphans();
            }
            bool rejected=false;
            try {process.launch(root/"outputs",root,{"/does/not/exist"});}
            catch(const std::runtime_error&) {rejected=true;}
            assert(rejected&&!process.active());
            // An exec failure must not poison subsequent launch/shutdown state.
            process.launch(root/"outputs",root,{"python3",script.string(),"tree"});++launches;
            await([&]{return published(process.directory);});
        } // Destructor termination is exercised independently of explicit stop.
        reapOrphans();
        const auto ready=root/("viewer-ready-"+std::to_string(cycle));
        const pid_t viewer=::fork();assert(viewer>=0);
        if(viewer==0) {
            viewer::TrainingSession process;
            process.launch(root/"crash",root,{"python3",script.string(),"tree"});
            // Alternate crashes before and after the optimizer publishes readiness.
            if(cycle%2)await([&]{return published(process.directory);});
            std::ofstream(ready)<<process.directory.string();
            for(;;)::pause();
        }
        ++launches;++forcedViewerDeaths;
        await([&]{return std::filesystem::exists(ready)&&std::filesystem::file_size(ready)>0;});
        assert(::kill(viewer,SIGKILL)==0);
        int status;assert(::waitpid(viewer,&status,0)==viewer&&WIFSIGNALED(status));
        reapOrphans();
        assert(descriptors()==initialDescriptors);
        if((cycle+1)%25==0)std::cout<<"lifecycle cycles="<<cycle+1<<" launches="<<launches<<" parent_crashes="<<forcedViewerDeaths<<" fds="<<descriptors()<<std::endl;
    }
    assert(longestShutdown<std::chrono::milliseconds(50));
    std::filesystem::remove_all(root);
    std::cout<<"Passed "<<cycles<<" cycles, "<<launches<<" launches, "<<forcedViewerDeaths
        <<" forced viewer deaths; no owned children or FD growth; max shutdown "
        <<std::chrono::duration<double,std::micro>(longestShutdown).count()<<" us\n";
}
