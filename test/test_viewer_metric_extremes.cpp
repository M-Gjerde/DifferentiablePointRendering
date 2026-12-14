#include "tools/realtime_viewer/TrainingMetrics.h"
#include <cassert>
#include <cfloat>
#include <fstream>
#include <iostream>
#include <unistd.h>

int main(int argc,char** argv) {
    const std::string mode=argc>1?argv[1]:"signed";
    ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;
    io.DisplaySize=ImVec2(1000,600);io.DeltaTime=1.f/60;
    unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    viewer::TrainingMetrics metrics;
    if(mode=="duplicate") {
        const auto path=std::filesystem::temp_directory_path()/("pale_duplicate_metrics_"+std::to_string(::getpid())+".csv");
        std::ofstream(path)<<"iteration,normal,normal\n1,0.1,0.2\n2,0.2,0.3\n";
        metrics.update(path);std::filesystem::remove(path);
        std::cerr<<"iterations="<<metrics.iterations.size()<<" normal="<<metrics.columns["normal"].size()<<'\n';
    } else if(mode=="huge-iteration") {
        metrics.iterations={3e38f,3e38f};metrics.columns["normal"]={.1,.2};
    } else {
        metrics.iterations={1,2,3};
        metrics.columns["normal"]=mode=="constant"?std::vector<float>{FLT_MAX,FLT_MAX,FLT_MAX}:std::vector<float>{-3e38f,0,3e38f};
    }
    bool finite=true;
    for(int frame=0;frame<3;++frame) {
        ImGui::NewFrame();ImGui::SetNextWindowSize(ImVec2(600,300),ImGuiCond_Always);ImGui::Begin("Metric robustness");
        auto* draw=ImGui::GetWindowDrawList();const int first=draw->VtxBuffer.Size;
        metrics.plot("Adversarial metrics",{{"normal","Normal"}},false,100,false,120,false);
        for(int i=first;i<draw->VtxBuffer.Size;++i) {
            const auto& vertex=draw->VtxBuffer[i];
            if(!std::isfinite(vertex.pos.x)||!std::isfinite(vertex.pos.y))finite=false;
        }
        ImGui::End();ImGui::Render();
    }
    ImGui::DestroyContext();
    std::cout<<"metric_extremes mode="<<mode<<" finite_vertices="<<finite<<'\n';
    return finite?0:2;
}
