#include "tools/realtime_viewer/TrainingMetrics.h"
#include <imgui_internal.h>
#include <cassert>
#include <iostream>

namespace {
    struct Frame {ImRect plot;std::string text;bool tooltip=false;std::vector<ImDrawVert> vertices;};
    Frame draw(const viewer::TrainingMetrics& metrics,
               const std::vector<std::pair<const char*,const char*>>& series,
               bool log=false,bool dual=false,bool cumulative=false,bool rolling=false) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(30,30),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(700,400),ImGuiCond_Always);
        ImGui::Begin("Plot inspection");
        auto* draw=ImGui::GetWindowDrawList();const int first=draw->VtxBuffer.Size;
        ImGui::LogToBuffer();
        metrics.plot("Recorded values",series,rolling,200,log,120,dual,cumulative,cumulative);
        Frame frame;
        frame.plot=ImRect(ImGui::GetItemRectMin(),ImGui::GetItemRectMax());
        frame.text=ImGui::GetCurrentContext()->LogBuffer.c_str();ImGui::LogFinish();
        frame.vertices.assign(draw->VtxBuffer.begin()+first,draw->VtxBuffer.end());
        ImGui::End();ImGui::Render();
        for(auto* window:ImGui::GetCurrentContext()->Windows)
            frame.tooltip=frame.tooltip||(window->Active&&(window->Flags&ImGuiWindowFlags_Tooltip));
        return frame;
    }
    void contains(const Frame& frame,const char* text) {assert(frame.text.find(text)!=std::string::npos);}
}

int main() {
    ImGui::CreateContext();auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;io.DisplaySize=ImVec2(1000,700);io.DeltaTime=1.f/60;
    unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    viewer::TrainingMetrics gt;gt.iterations={100,200,400};
    gt.columns["cd"]={.5f,.25f,.125f};gt.columns["accuracy"]={.25f,.125f,.0625f};
    gt.columns["completion"]={.75f,.375f,.1875f};
    const std::vector<std::pair<const char*,const char*>> distances{{"cd","Chamfer"},{"accuracy","Accuracy"},{"completion","Completion"}};
    draw(gt,distances);const auto plain=draw(gt,distances);
    io.AddMousePosEvent(plain.plot.Min.x+5+(plain.plot.GetWidth()-10)/3,plain.plot.GetCenter().y);
    for(bool logarithmic:{false,true}) {
        const auto hovered=draw(gt,distances,logarithmic);
        assert(hovered.tooltip);
        contains(hovered,"Iteration 200");contains(hovered,"Chamfer: 0.25");
        contains(hovered,"Accuracy: 0.125");contains(hovered,"Completion: 0.375");
    }
    // Separate axes still report values in each source metric's units.
    viewer::TrainingMetrics dual;dual.iterations=gt.iterations;
    dual.columns["normal"]={10,20,40};dual.columns["depth"]={1.f/1024,1.f/2048,1.f/4096};
    const std::vector<std::pair<const char*,const char*>> regularizers{{"normal","Normal"},{"depth","Depth"}};
    io.AddMousePosEvent(-100,-100);const auto axes=draw(dual,regularizers,true,true);
    io.AddMousePosEvent(axes.plot.Min.x+48+(axes.plot.GetWidth()-96)/3,axes.plot.GetCenter().y);
    const auto hoveredAxes=draw(dual,regularizers,true,true);
    assert(hoveredAxes.tooltip);contains(hoveredAxes,"Iteration 200");
    contains(hoveredAxes,"Normal: 20");contains(hoveredAxes,"Depth: 0.00048828125");

    viewer::TrainingMetrics pruning;pruning.iterations=gt.iterations;
    pruning.columns["area"]={2,3,5};pruning.columns["opacity"]={20000000,1,1};pruning.columns["transport"]={0,7,0};
    const std::vector<std::pair<const char*,const char*>> counts{{"area","Area"},{"opacity","Opacity"},{"transport","Transport"}};
    assert(pruning.sample("area",2,true)==10&&pruning.sample("opacity",1,true)==20000001);
    io.AddMousePosEvent(-100,-100);const auto totals=draw(pruning,counts,false,false,true,true);
    // Rolling starts at iteration 200; the sum includes the events at 100.
    io.AddMousePosEvent(totals.plot.Min.x+5,totals.plot.GetCenter().y);
    const auto hoveredTotals=draw(pruning,counts,false,false,true,true);
    assert(hoveredTotals.tooltip);contains(hoveredTotals,"Iteration 200");
    contains(hoveredTotals,"Area: 5");contains(hoveredTotals,"Opacity: 20000001");
    contains(hoveredTotals,"Transport: 7");contains(hoveredTotals,"Accumulated from the start");
    assert(hoveredTotals.text.find("2e+")==std::string::npos);
    // Inspect the actual trace: 10,1,1 must become 10,11,12, with the middle
    // point halfway up the plot rather than a per-iteration spike at the floor.
    pruning.columns["area"]={10,1,1};io.AddMousePosEvent(-100,-100);
    const auto trace=draw(pruning,{{"area","Area"}},false,false,true);
    const float x=trace.plot.Min.x+5+(trace.plot.GetWidth()-10)/3;
    const float y=(trace.plot.Min.y+7+trace.plot.Max.y-19)*.5f;
    const auto color=ImGui::GetColorU32(viewer::ui::blue);
    float low=FLT_MAX,high=-FLT_MAX;
    for(const auto& vertex:trace.vertices)if(vertex.col==color&&std::abs(vertex.pos.x-x)<2&&vertex.pos.y>trace.plot.Min.y) {
        low=std::min(low,vertex.pos.y);high=std::max(high,vertex.pos.y);
    }
    assert(low!=FLT_MAX&&std::abs((low+high)*.5f-y)<3);
    // Missing metrics and nonfinite iteration rows never manufacture samples.
    assert(std::isnan(pruning.sample("missing",0)));
    pruning.iterations={NAN,100,400};
    assert(pruning.nearestIteration(180,0,400)==1);
    assert(!pruning.nearestIteration(200,150,300));
    ImGui::DestroyContext();
    std::cout<<"Plot tooltips: recorded X/Y, log/dual axes, cumulative pruning and rolling totals passed\n";
}
