#include "tools/realtime_viewer/TrainingLog.h"
#include "tools/realtime_viewer/OptimizationSnapshots.h"
#include "tools/realtime_viewer/TrainingMetrics.h"
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <unistd.h>

int main(int argc,char** argv) {
    const uint64_t seed=argc>1?std::strtoull(argv[1],nullptr,10):1;
    const int rounds=argc>2?std::atoi(argv[2]):2000;
    std::mt19937_64 random(seed);
    const std::vector<std::string> tokens={"abc","\r","\n","\t","\b","\x1b[2K","\x1b[1K","\x1b[K","\x1b[99999G","\x1b[99999A","\x1b[99999B","\x1b[99999C","\x1b[99999D","\x1b[31m","\x1b[0m","\x1b]0;title\x07","\x1b]hidden\x1b\\","UTF-8: ███","\x1b[123456789012345678901234567890m","\x01\x7f"};
    const auto root=std::filesystem::temp_directory_path()/("pale_stream_fuzz_"+std::to_string(::getpid())+"_"+std::to_string(seed));
    std::filesystem::create_directories(root);
    const auto csv=root/"metrics.csv",path=root/"log.txt";
    uint64_t chunks=0,rows=0,navigations=0;
    for(int round=0;round<rounds;++round) {
        std::string stream;
        for(unsigned i=0,n=20+random()%100;i<n;++i)stream+=tokens[random()%tokens.size()];
        // Splitting an escape or UTF-8 sequence must not affect a transcript
        // when the retained history is large enough to avoid trimming.
        viewer::TrainingLog entire(4*1024*1024),split(4*1024*1024);
        entire.append(stream);
        for(std::size_t offset=0;offset<stream.size();) {
            const auto n=std::min<std::size_t>(1+random()%19,stream.size()-offset);
            split.append(stream.substr(offset,n));offset+=n;++chunks;
        }
        assert(entire.text()==split.text());
        const std::size_t limit=1+random()%1024;
        viewer::TrainingLog bounded(limit);
        for(std::size_t offset=0;offset<stream.size();) {
            const auto n=std::min<std::size_t>(1+random()%31,stream.size()-offset);
            bounded.append(stream.substr(offset,n));offset+=n;
            if(bounded.text().size()>limit) {
                std::cerr<<"Bound exceeded seed="<<seed<<" round="<<round<<" limit="<<limit<<" actual="<<bounded.text().size()<<'\n';return 2;
            }
        }
        std::ofstream(path,std::ios::binary|std::ios::trunc)<<stream;
        viewer::TrainingLog fromFile(4*1024*1024);fromFile.update(path);
        assert(fromFile.text()==entire.text());
        std::ofstream(path,std::ios::binary|std::ios::trunc)<<"short\n";
        fromFile.update(path);assert(fromFile.text()=="short\n");
        // Incremental CSV: incomplete writes, quoted commas, invalid rows and
        // full rewrites must keep every numeric column aligned with iterations.
        viewer::TrainingMetrics metrics;
        std::string document="iteration,normal,depth,camera\n";
        const int expected=1+random()%40;
        for(int i=1;i<=expected;++i)document+=std::to_string(i)+",0.001,1e-9,\"cam,\"\"x\"\"\"\n";
        document+="not-a-number,1,2,cam\n1,2\n";
        std::ofstream(csv,std::ios::binary|std::ios::trunc);
        for(std::size_t offset=0;offset<document.size();) {
            const auto n=std::min<std::size_t>(1+random()%101,document.size()-offset);
            std::ofstream(csv,std::ios::binary|std::ios::app)<<document.substr(offset,n);
            metrics.update(csv);offset+=n;
            for(const auto& [key,column]:metrics.columns)assert(column.size()==metrics.iterations.size());
        }
        assert(metrics.iterations.size()==static_cast<std::size_t>(expected));
        assert(metrics.latestText["camera"]=="cam,\"x\"");
        rows+=expected;
        const auto stamp=std::filesystem::last_write_time(csv);
        std::ofstream(csv,std::ios::trunc)<<"iteration,normal,depth,camera\n123,0,0,after\n";
        std::filesystem::last_write_time(csv,stamp+std::chrono::seconds(1));
        metrics.update(csv,true);assert(metrics.iterations.size()==1&&metrics.latest("iteration")==123);
        std::vector<viewer::PointCloudSnapshot> saved;
        uint64_t step=0;
        for(unsigned i=0,n=1+random()%80;i<n;++i) {step+=1+random()%700;saved.push_back({{},step});}
        const auto current=random()%(step+1000);
        for(int direction:{-2,-1,1,2,3}) {
            const auto index=viewer::checkpointNavigationIndex(saved,current,direction);assert(index<saved.size());
            if(direction<0&&current>saved.front().iteration)assert(saved[index].iteration<current);
            if(direction>0&&direction!=3&&current<saved.back().iteration)assert(saved[index].iteration>current);
            ++navigations;
        }
    }
    std::filesystem::remove_all(root);
    std::cout<<"stream_fuzz seed="<<seed<<" rounds="<<rounds<<" split_chunks="<<chunks<<" metric_rows="<<rows<<" navigation_checks="<<navigations<<" passed\n";
}
