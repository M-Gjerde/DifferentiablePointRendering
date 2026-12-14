#include "tools/realtime_viewer/OptimizationSnapshots.h"
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <unistd.h>

int main(int argc,char** argv) {
    const int count=argc>1?std::stoi(argv[1]):10000;
    const auto root=std::filesystem::temp_directory_path()/("pale_checkpoint_benchmark_"+std::to_string(::getpid()));
    std::filesystem::create_directory(root);
    for(int i=1;i<=count;++i) {
        char name[80];std::snprintf(name,sizeof(name),"iter_%08d_points.ply",i*100);
        std::ofstream(root/name)<<"fixture";
    }
    std::vector<double> times;
    for(int run=0;run<16;++run) {
        const auto start=std::chrono::steady_clock::now();
        const auto snapshots=viewer::listOptimizationPointCloudSnapshots(root);
        assert(snapshots.size()==static_cast<std::size_t>(count));
        if(run)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    }
    std::sort(times.begin(),times.end());
    std::cout<<"checkpoints="<<count<<" median_scan_ms="<<times[times.size()/2]<<" max_scan_ms="<<times.back()<<'\n';
    std::filesystem::remove_all(root);
}
