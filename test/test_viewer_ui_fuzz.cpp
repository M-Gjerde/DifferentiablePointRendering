// Seeded headless production-helper stress; no display, training job or GPU.
#include "tools/realtime_viewer/ViewportLayout.h"
#include "tools/realtime_viewer/ViewportControls.h"
#include "tools/realtime_viewer/ViewportOverlayCache.h"
#include "tools/realtime_viewer/InspectorInputHandoff.h"
#include "tools/realtime_viewer/TrainingMetrics.h"
#include "tools/realtime_viewer/ResponsiveWork.h"
#include <cassert>
#include <iostream>
#include <random>
#include <thread>
#include <sys/resource.h>

int main(int argc,char** argv) {
    const uint64_t seed=argc>1?std::stoull(argv[1]):1;
    const int rounds=argc>2?std::stoi(argv[2]):1500;
    const double seconds=argc>3?std::stod(argv[3]):0;
    const auto started=std::chrono::steady_clock::now();
    double lastReport=0;
    std::mt19937_64 random(seed);
    auto unit=[&] {return std::generate_canonical<float,24>(random);};
    ImGui::CreateContext();auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;io.DisplaySize=ImVec2(2200,1600);io.DeltaTime=1.f/120;
    io.BackendFlags|=ImGuiBackendFlags_RendererHasVtxOffset;
    unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    viewer::ui::applyStyle();
    viewer::CameraImageView camera;
    viewer::ViewportOverlayCache overlay;
    viewer::InspectorInputHandoff handoff;
    viewer::PreviewWork worker;
    std::shared_ptr<std::promise<void>> gate;
    int jobs=0,exceptions=0,clicks=0,queued=0;
    ImVec2 buttonMin(40,45),buttonMax(180,75);
    viewer::TrainingMetrics metrics;
    for(int i=0;i<401;++i) {
        metrics.iterations.push_back(i*10);
        metrics.columns["normal"].push_back(100.f*std::exp(-i*.01f));
        metrics.columns["depth"].push_back(1e-6f*std::exp(-i*.02f));
    }
    std::string context="appearance";
    int frames=0;
    for(int frame=0;frame<rounds;++frame) {
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        if(seconds>0&&elapsed>=seconds)break;
        ++frames;
        if(seconds>0&&elapsed-lastReport>=30) {
            rusage usage{};getrusage(RUSAGE_SELF,&usage);
            std::cout<<"UI_SOAK seconds="<<elapsed<<" frames="<<frames<<" jobs="<<jobs<<" exceptions="<<exceptions<<" max_rss_kib="<<usage.ru_maxrss<<std::endl;
            lastReport=elapsed;
        }
        if(!worker.busy()&&random()%25==0) {
            gate=std::make_shared<std::promise<void>>();auto ready=gate->get_future().share();
            const bool fail=random()%4==0;++jobs;
            worker.start([ready,fail] {ready.wait();if(fail)throw std::runtime_error("Injected preview failure");});
        }
        if(gate&&random()%4==0) {gate->set_value();gate.reset();}
        if(worker.ready()) {try {worker.finish();}catch(const std::runtime_error&) {++exceptions;}}
        const bool cached=worker.busy();
        if(cached&&random()%20==0) {
            const ImVec2 mouse((buttonMin.x+buttonMax.x)*.5f,(buttonMin.y+buttonMax.y)*.5f);
            handoff.queue(2,context,mouse,random()%5==0?1:0,true);++queued;
        }
        if(!cached)handoff.deliver(2,context,false);
        if(random()%100==0)context=context=="appearance"?"diagnostic":"appearance";
        ImGui::NewFrame();
        const ImVec2 window(240+unit()*1400,180+unit()*1100);
        ImGui::SetNextWindowPos(ImVec2(15,20),ImGuiCond_Always);
        ImGui::SetNextWindowSize(window,ImGuiCond_Always);
        ImGui::Begin("Stress viewport",nullptr,ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::SetNextItemWidth(18.f * ImGui::GetFontSize());
        viewer::drawViewSelector("##mode",viewer::ViewImageMode::Rendered);
        ImGui::SameLine();ImGui::Button("Gizmos & overlays");ImGui::Separator();
        const auto canvas=viewer::viewportCanvas();
        if(random()%6==0)camera.zoomAt(ImVec2(canvas.min.x+unit()*canvas.size.x,canvas.min.y+unit()*canvas.size.y),canvas.min,canvas.size,(unit()-.5f)*10);
        if(random()%8==0)camera.drag(ImVec2((unit()-.5f)*100,(unit()-.5f)*100));
        if(random()%100==0)camera.reset();
        const auto image=viewer::viewportImagePlacement(canvas,random()%2,camera,random()%4097,random()%4097);
        assert(std::isfinite(image.min.x)&&std::isfinite(image.min.y)&&std::isfinite(image.size.x)&&std::isfinite(image.size.y));
        assert(image.size.x>=1&&image.size.y>=1);
        auto* draw=ImGui::GetWindowDrawList();
        draw->PushClipRect(canvas.min,ImVec2(canvas.min.x+canvas.size.x,canvas.min.y+canvas.size.y),true);
        if(!cached||overlay.empty()) {
            const int start=draw->IdxBuffer.Size;
            for(int item=0;item<12;++item) {
                const ImVec2 a(canvas.min.x+unit()*canvas.size.x,canvas.min.y+unit()*canvas.size.y);
                draw->AddCircle(a,3+unit()*20,IM_COL32(255,160,50,255),12,1.5f);
                if(item%3==0)draw->AddText(a,IM_COL32(220,230,240,255),"Cached gizmo / inspector geometry");
            }
            overlay.capture(*draw,start,canvas.min,canvas.size);
        } else overlay.draw(*draw,canvas.min,canvas.size);
        draw->PopClipRect();viewer::finishViewportCanvas(canvas);
        bool autoRender=true;
        viewer::drawPreviewControls(autoRender);ImGui::SameLine();
        ImGui::TextUnformatted("Drag orbit · RMB pan · Wheel zoom");ImGui::End();
        ImGui::SetNextWindowPos(ImVec2(1730,20),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(430,800),ImGuiCond_Always);
        ImGui::Begin("Stress inspector");
        if(cached)ImGui::Dummy(ImVec2(140,30));
        else if(ImGui::Button("Apply appearance",ImVec2(140,30)))++clicks;
        buttonMin=ImGui::GetItemRectMin();buttonMax=ImGui::GetItemRectMax();
        metrics.plot("Weighted regularizers",{{"normal","Normal (left)"},{"depth","Depth (right)"}},random()%2,1+random()%4000,random()%2,120,true);
        ImGui::End();ImGui::Render();
        const auto* data=ImGui::GetDrawData();
        for(int list=0;list<data->CmdListsCount;++list) {
            const auto& vertices=data->CmdLists[list]->VtxBuffer;
            for(const auto& vertex:vertices)assert(std::isfinite(vertex.pos.x)&&std::isfinite(vertex.pos.y));
        }
        assert(clicks<=queued);
        if(frame%100==0)std::this_thread::yield();
    }
    if(gate)gate->set_value();
    if(worker.busy())try {worker.finish();}catch(const std::runtime_error&) {++exceptions;}
    ImGui::DestroyContext();
    std::cout<<"UI fuzz seed="<<seed<<" frames="<<frames<<" jobs="<<jobs<<" injected_failures="<<exceptions<<" queued_clicks="<<queued<<" activations="<<clicks<<'\n';
}
