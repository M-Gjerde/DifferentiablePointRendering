// CPU-only plot construction benchmark. No display, GPU or training run.
#include "tools/realtime_viewer/TrainingMetrics.h"
#include <chrono>
#include <iostream>

int main(int argc,char** argv) {
    const int count=argc>1?std::stoi(argv[1]):1000000;
    ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;
    io.DisplaySize=ImVec2(1440,900);io.DeltaTime=1.f/60;
    unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    viewer::TrainingMetrics data;
    data.iterations.reserve(count);
    auto& normal=data.columns["normal"];auto& depth=data.columns["depth"];
    normal.reserve(count);depth.reserve(count);
    for(int i=1;i<=count;++i) {
        data.iterations.push_back(i);
        normal.push_back(.1f/(1.f+i*.001f));depth.push_back(.00001f/(1.f+i*.001f));
    }
    for(bool rolling:{false,true}) {
        std::vector<double> times;
        for(int frame=0;frame<16;++frame) {
            ImGui::NewFrame();ImGui::SetNextWindowSize(ImVec2(600,300),ImGuiCond_Always);ImGui::Begin("Plot benchmark");
            const auto start=std::chrono::steady_clock::now();
            data.plot("Weighted regularizers",{{"normal","Normal (left)"},{"depth","Depth (right)"}},rolling,1000,false,120,true);
            const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(frame>0)times.push_back(elapsed);
            ImGui::End();ImGui::Render();
        }
        std::sort(times.begin(),times.end());
        std::cout<<"rows="<<count<<" rolling="<<rolling<<" median_ms="<<times[times.size()/2]<<" max_ms="<<times.back()<<'\n';
    }
    ImGui::DestroyContext();
}
