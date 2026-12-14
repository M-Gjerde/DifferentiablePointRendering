#include "tools/realtime_viewer/TrainingSession.h"
#include <cassert>
#include <thread>
#include <iostream>

namespace {
    template<class Check> void await(Check check) {
        const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(4);
        while(!check()&&std::chrono::steady_clock::now()<end)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        assert(check());
    }
    bool alive(pid_t pid) {
        std::ifstream proc("/proc/"+std::to_string(pid)+"/stat");
        std::string line;std::getline(proc,line);
        if(line.empty())return false;
        const auto end=line.rfind(')');
        return end!=std::string::npos&&end+2<line.size()&&line[end+2]!='Z'&&line[end+2]!='X';
    }
    pid_t readPid(const std::filesystem::path& path) {
        pid_t value=-1;std::ifstream(path)>>value;assert(value>0);return value;
    }
    std::array<pid_t,2> workerPids(const std::filesystem::path& session) {
        await([&]{return std::filesystem::exists(session/"worker.pid")&&std::filesystem::exists(session/"descendant.pid");});
        return {readPid(session/"worker.pid"),readPid(session/"descendant.pid")};
    }
    void gone(const std::array<pid_t,2>& pids) {
        await([&]{return !alive(pids[0])&&!alive(pids[1]);});
    }
}

int main() {
    // Adopt intentionally orphaned fake workers so a container's PID1 does not
    // accumulate test zombies after the forced viewer-crash check.
    assert(::prctl(PR_SET_CHILD_SUBREAPER,1)==0);
    const auto root = viewer::reserveDirectory(std::filesystem::temp_directory_path(), "pale_process_test_");
    const auto script = root / "worker with spaces.py";
    std::ofstream(script) << R"PY(import json, os, sys, time
from pathlib import Path
out = Path(sys.argv[sys.argv.index('-o')+1])
session = Path(sys.argv[sys.argv.index('--viewer-session')+1])
(session/'arguments.json').write_text(json.dumps(sys.argv))
(session/'pid').write_text(str(os.getpid()))
time.sleep(.15)
(out/'finished').write_text('ok')
)PY";
    {
        viewer::TrainingSession process;
        process.launch(root / "runs with spaces", root, {"python3", script.string(), "literal;$(touch SHOULD_NOT_EXIST)"});
        assert(process.active());
        bool refused = false;
        try { process.launch(root, root, {"python3"}); } catch (const std::runtime_error&) { refused = true; }
        assert(refused);
        await([&]{process.poll();return !process.active();});
        assert(process.exitCode==0);
        assert(std::filesystem::exists(process.runDirectory/"finished"));
    }
    assert(!std::filesystem::exists(root / "SHOULD_NOT_EXIST"));

    const auto tree=root/"worker tree.py";
    std::ofstream(tree)<<R"PY(import os, signal, subprocess, sys, time
from pathlib import Path
session = Path(sys.argv[sys.argv.index('--viewer-session')+1])
child=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(120)'])
(session/'worker.pid').write_text(str(os.getpid()))
(session/'descendant.pid').write_text(str(child.pid))
if 'finish' in sys.argv:
    time.sleep(.05)
    sys.exit(7)
signal.signal(signal.SIGTERM,signal.SIG_IGN)
time.sleep(120)
)PY";
    std::array<pid_t,2> closed;
    {
        viewer::TrainingSession process;
        process.launch(root/"scope close",root,{"python3",tree.string()});
        closed=workerPids(process.directory);
    }
    gone(closed); // Destruction stops the optimizer and a SIGTERM-resistant worker.

    {
        viewer::TrainingSession process;
        process.launch(root/"explicit shutdown",root,{"python3",tree.string()});
        const auto pids=workerPids(process.directory);
        const auto start=std::chrono::steady_clock::now();
        process.shutdown();
        assert(std::chrono::steady_clock::now()-start<std::chrono::milliseconds(50));
        process.shutdown(); // Shutdown is idempotent and does not wait for GPU work.
        await([&]{process.poll();return !process.active();});
        assert(process.exitCode==128+SIGKILL);
        gone(pids);
    }

    // SIGKILL bypasses all viewer cleanup/destructors. Kernel parent-death
    // delivery still makes the already-established supervisor kill its group.
    const pid_t viewer=::fork();
    assert(viewer>=0);
    if(viewer==0) {
        viewer::TrainingSession process;
        process.launch(root/"crash",root,{"python3",tree.string()});
        std::ofstream(root/"crash-session")<<process.directory.string();
        for(;;)::pause();
    }
    await([&]{return std::filesystem::exists(root/"crash-session");});
    std::string crashedSession;std::getline(std::ifstream(root/"crash-session"),crashedSession);
    const auto crashed=workerPids(crashedSession);
    assert(::kill(viewer,SIGKILL)==0);
    int status;assert(::waitpid(viewer,&status,0)==viewer&&WIFSIGNALED(status));
    gone(crashed);

    // Supervisor cleanup must preserve the actual optimizer's exit status.
    {
        viewer::TrainingSession process;
        process.launch(root/"nonzero",root,{"python3",tree.string(),"finish"});
        const auto pids=workerPids(process.directory);
        await([&]{process.poll();return !process.active();});
        assert(process.exitCode==7);
        gone(pids); // A successful or failed trainer cannot leave worker processes.
    }
    viewer::TrainingSession failure;
    bool reported = false;
    try { failure.launch(root / "failure", root, {"/no/such/python"}); }
    catch (const std::runtime_error& error) { reported = std::string(error.what()).find("launch failed") != std::string::npos; }
    assert(reported);
    assert(!failure.active());
    assert(viewer::expandedPath("relative output", root) == root / "relative output");
    assert(viewer::expandedPath("~/data", root).filename() == "data");
    await([] {
        int status;
        pid_t child;
        while((child=::waitpid(-1,&status,WNOHANG))>0) {}
        return child<0&&errno==ECHILD;
    });
    std::filesystem::remove_all(root);
    std::cout << "Training launch, exit-status, shutdown and viewer-crash process-tree checks passed\n";
}
