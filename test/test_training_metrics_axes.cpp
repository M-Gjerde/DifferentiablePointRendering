#include "tools/realtime_viewer/TrainingMetrics.h"
#include <cassert>
#include <iostream>

namespace {
    std::array<float,2> traceSpans(const viewer::TrainingMetrics& metrics,const viewer::TrainingMetrics::Series& series,
                                   bool dual,bool log,bool rolling) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(20,20),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(600,300),ImGuiCond_Always);
        ImGui::Begin("Regularizer axes");
        auto* draw=ImGui::GetWindowDrawList();
        const int first=draw->VtxBuffer.Size;
        metrics.plot("Weighted regularizers",series,rolling,25,log,120,dual);
        const auto min=ImGui::GetItemRectMin(),max=ImGui::GetItemRectMax();
        const float margin=dual?48.f:5.f;
        const bool mls = std::string_view(series.front().first) == "loss_mls_weighted";
        const ImU32 colors[]={ImGui::GetColorU32(mls ? ImVec4(.96f,.40f,.40f,1.f) : viewer::ui::blue),
                             ImGui::GetColorU32(mls ? viewer::ui::green : viewer::ui::accent)};
        std::array<float,2> low{FLT_MAX,FLT_MAX},high{-FLT_MAX,-FLT_MAX};
        for(int i=first;i<draw->VtxBuffer.Size;++i) {
            const auto& vertex=draw->VtxBuffer[i];
            // Exclude axis lines, tick text and legends; measure the actual
            // colored traces inside the plot, away from either endpoint.
            if(vertex.pos.x<=min.x+margin+10||vertex.pos.x>=max.x-margin-10||
               vertex.pos.y<min.y+5||vertex.pos.y>max.y-17)continue;
            for(int axis=0;axis<2;++axis)if(vertex.col==colors[axis]) {
                low[axis]=std::min(low[axis],vertex.pos.y);high[axis]=std::max(high[axis],vertex.pos.y);
            }
        }
        ImGui::End();ImGui::Render();
        return {high[0]-low[0],high[1]-low[1]};
    }
}

int main() {
    ImGui::CreateContext();
    auto& io=ImGui::GetIO();io.IniFilename=nullptr;
    io.DisplaySize=ImVec2(1000,600);io.DeltaTime=1.f/60;
    unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    viewer::TrainingMetrics metrics;
    for(int i=1;i<=50;++i) {
        metrics.iterations.push_back(i);
        metrics.columns["loss_normal_consistency_weighted_mean"].push_back(100.f+i*8.f);
        metrics.columns["loss_depth_distortion_weighted_mean"].push_back(1e-5f+i*8e-7f);
        metrics.columns["loss_alpha_weighted_mean"].push_back(1000.f+i*80.f);
        metrics.columns["loss_mls_weighted"].push_back(1e-6f+i*8e-8f);
        metrics.columns["loss_intra_slab_depth_weighted_mean"].push_back(3.f);
    }
    traceSpans(metrics,metrics.depthNormalSeries,true,false,false); // Warm ImGui window bookkeeping.
    for (const auto* pair : {&metrics.depthNormalSeries, &metrics.alphaRegularizers()}) {
        assert(pair->size() == 2);
        const auto shared=traceSpans(metrics,*pair,false,false,false);
        assert(shared[0]<4); // A shared scale makes depth and MLS unreadable.
        for(bool log:{false,true})for(bool rolling:{false,true}) {
            const auto independent=traceSpans(metrics,*pair,true,log,rolling);
            assert(independent[0]>60&&independent[1]>60);
            assert(std::abs(independent[0]-independent[1])<2);
        }
    }
    assert(std::abs(metrics.latestRegularizerTotal() - 5503.000055) < 1e-8);
    metrics.columns.erase("loss_mls_weighted");
    assert(metrics.alphaRegularizers().size() == 1);
    assert(ImGui::GetColorU32(metrics.seriesColor(metrics.alphaRegularizers(),0)) == ImGui::GetColorU32(viewer::ui::green));
    assert(std::abs(metrics.latestRegularizerTotal() - 5503.00005) < 1e-8);
    ImGui::DestroyContext();
    std::cout<<"Independent depth/normal and MLS/alpha axes preserve trace range in log and rolling views\n";
}
