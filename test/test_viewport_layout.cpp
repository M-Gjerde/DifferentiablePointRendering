#include "tools/realtime_viewer/ViewportLayout.h"
#include "tools/realtime_viewer/ViewportControls.h"
#include "tools/realtime_viewer/ViewportOverlayCache.h"
#include "tools/realtime_viewer/InspectorInputHandoff.h"

#include <cassert>
#include <cmath>
#include <iostream>

namespace {
    void same(ImVec2 a, ImVec2 b) {
        assert(std::abs(a.x-b.x)<.01f && std::abs(a.y-b.y)<.01f);
    }

    struct Frame {
        viewer::ViewportCanvas canvas;
        viewer::CameraImageView::Placement image;
        ImVec2 footer;
    };

    Frame drawFrame(bool busy, bool calibrated, ImVec2 windowSize,
                    unsigned textureWidth, unsigned textureHeight,
                    const viewer::CameraImageView& camera) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(30,30),ImGuiCond_Always);
        ImGui::SetNextWindowSize(windowSize,ImGuiCond_Always);
        ImGui::Begin("Viewport",nullptr,ImGuiWindowFlags_NoCollapse|
            ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
        // Rendering state must not replace the toolbar with a shorter row.
        ImGui::SetNextItemWidth(18.f * ImGui::GetFontSize());
        viewer::drawViewSelector("##ViewportMode", viewer::ViewImageMode::Rendered);
        ImGui::SameLine();ImGui::Button("Gizmos & overlays",ImVec2(164,0));
        ImGui::Separator();
        const auto canvas=viewer::viewportCanvas();
        const auto image=viewer::viewportImagePlacement(canvas,calibrated,camera,textureWidth,textureHeight);
        ImGui::SetCursorScreenPos(image.min);
        ImGui::Dummy(image.size);
        if(busy)ImGui::GetWindowDrawList()->AddText(ImVec2(canvas.min.x+8,canvas.min.y+8),
            IM_COL32(255,190,100,255),"Rendering / compiling preview kernels");
        viewer::finishViewportCanvas(canvas);
        const auto footer=ImGui::GetCursorScreenPos();
        bool autoRender = true;
        viewer::drawPreviewControls(autoRender);
        assert(ImGui::GetItemRectMax().y <= ImGui::GetWindowPos().y + windowSize.y - ImGui::GetStyle().WindowPadding.y);
        ImGui::SameLine();
        ImGui::TextUnformatted(busy?"Navigation changes queued":"Drag orbit · RMB pan · Wheel zoom");
        ImGui::End();ImGui::Render();
        return {canvas,image,footer};
    }

    void sameGeometry(const Frame& a,const Frame& b) {
        same(a.canvas.min,b.canvas.min);same(a.canvas.size,b.canvas.size);
        same(a.image.min,b.image.min);same(a.image.size,b.image.size);
        same(a.footer,b.footer);
    }

    void checkViewControls() {
        auto& io = ImGui::GetIO();
        bool automatic = true;
        int refreshes = 0;
        auto mode = viewer::ViewImageMode::Rendered;
        ImVec2 selector, toggle, refresh;
        const auto frame = [&] {
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({0, 0});
            ImGui::SetNextWindowSize({540, 640});
            ImGui::Begin("View controls", nullptr, ImGuiWindowFlags_NoTitleBar);
            selector = ImGui::GetCursorScreenPos();
            ImGui::SetNextItemWidth(18.f * ImGui::GetFontSize());
            if (const auto next = viewer::drawViewSelector("##ViewportMode", mode)) mode = *next;
            viewer::finishViewportCanvas(viewer::viewportCanvas());
            toggle = ImGui::GetCursorScreenPos();
            if (viewer::drawPreviewControls(automatic)) ++refreshes;
            refresh = ImGui::GetItemRectMin();
            ImGui::End();
            ImGui::Render();
        };
        const auto click = [&](ImVec2 point) {
            io.AddMousePosEvent(point.x + 6.f, point.y + 6.f);
            frame();
            io.AddMouseButtonEvent(0, true); frame();
            io.AddMouseButtonEvent(0, false); frame();
        };
        frame();
        click(toggle);
        assert(!automatic && !refreshes);
        click(refresh);
        assert(!automatic && refreshes == 1);
        click(toggle);
        assert(automatic && refreshes == 1);
        float rowY = ImGui::GetStyle().WindowPadding.y;
        for (const auto& option : viewer::kViewImageModes) {
            click(selector);
            frame();
            auto& popups = ImGui::GetCurrentContext()->OpenPopupStack;
            assert(!popups.empty() && popups.back().Window);
            const auto top = popups.back().Window->Pos;
            if (option.section)
                rowY += ImGui::GetTextLineHeightWithSpacing() + 2.f * ImGui::GetStyle().SeparatorTextPadding.y;
            // Click the name, outside the number column.
            click({top.x + 50.f, top.y + rowY});
            assert(popups.empty() && mode == option.mode);
            rowY += ImGui::GetTextLineHeightWithSpacing();
        }
    }
}

int main() {
    ImGui::CreateContext();
    auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;io.DisplaySize=ImVec2(1920,1080);io.DeltaTime=1.f/60;
    unsigned char* pixels=nullptr;int width=0,height=0;
    io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    checkViewControls();
    viewer::CameraImageView camera;
    const ImVec2 window(1100,760);
    // Warm the window's ImGui bookkeeping, then alternate work/idle frames
    // while the previous texture has a different aspect from the viewport.
    drawFrame(false,false,window,512,512,camera);
    const auto orbit=drawFrame(false,false,window,512,512,camera);
    for(int i=0;i<24;++i) {
        const auto frame=drawFrame(i%2==0,false,window,i%3==0?512:1920,i%3==0?1024:1080,camera);
        sameGeometry(orbit,frame);
        same(frame.image.min,frame.canvas.min);same(frame.image.size,frame.canvas.size);
    }
    const auto calibrated=drawFrame(false,true,window,400,600,camera);
    assert(std::abs(calibrated.image.size.x/calibrated.image.size.y-2.f/3)<.001f);
    assert(calibrated.image.size.x<calibrated.canvas.size.x);
    for(int i=0;i<12;++i)sameGeometry(calibrated,drawFrame(i%2==0,true,window,400,600,camera));
    camera.zoomAt(ImVec2(calibrated.canvas.min.x+200,calibrated.canvas.min.y+180),
        calibrated.canvas.min,calibrated.canvas.size,4);
    camera.drag(ImVec2(35,-22));
    const auto zoomed=drawFrame(false,true,window,400,600,camera);
    assert(zoomed.image.size.y>calibrated.image.size.y);
    for(int i=0;i<12;++i)sameGeometry(zoomed,drawFrame(i%2==0,true,window,400,600,camera));
    // Stability must not freeze the canvas when the user actually resizes it.
    const auto resized=drawFrame(true,false,ImVec2(1280,860),512,1024,camera);
    assert(std::abs(resized.canvas.size.x-orbit.canvas.size.x-180)<.01f);
    assert(std::abs(resized.canvas.size.y-orbit.canvas.size.y-100)<.01f);
    same(resized.image.min,resized.canvas.min);same(resized.image.size,resized.canvas.size);
    // A locked gizmo replays the last published geometry without accepting
    // input or turning the colored axes into disabled gray handles.
    viewer::ViewportOverlayCache handles;
    ImGui::NewFrame();ImGui::SetNextWindowSize(ImVec2(800,600));ImGui::Begin("Overlay replay");
    auto* draw=ImGui::GetWindowDrawList();const int first=draw->IdxBuffer.Size;
    const ImVec2 oldOrigin(40,50),oldSize(200,100);
    const auto drawFlags=draw->Flags;draw->Flags&=~ImDrawListFlags_AntiAliasedFill;
    draw->AddTriangleFilled(ImVec2(60,60),ImVec2(100,60),ImVec2(60,90),IM_COL32(255,30,60,255));
    draw->Flags=drawFlags;
    handles.capture(*draw,first,oldOrigin,oldSize);assert(!handles.empty());
    const int verticesBefore=draw->VtxBuffer.Size,indicesBefore=draw->IdxBuffer.Size;
    const ImVec2 newOrigin(100,200),newSize(400,200);
    handles.draw(*draw,newOrigin,newSize);
    assert(draw->VtxBuffer.Size==verticesBefore+3&&draw->IdxBuffer.Size==indicesBefore+3);
    same(draw->VtxBuffer[verticesBefore].pos,ImVec2(140,220));
    same(draw->VtxBuffer[verticesBefore+1].pos,ImVec2(220,220));
    assert(draw->VtxBuffer[verticesBefore].col==IM_COL32(255,30,60,255));
    assert(handles.contains(ImVec2(160,230),newOrigin,newSize));
    assert(!handles.contains(ImVec2(50,50),newOrigin,newSize));
    ImGui::End();ImGui::Render();
    // A press received while only cached geometry is shown must activate the
    // actual widget once at handoff, including a quick physical click/release.
    viewer::InspectorInputHandoff handoff;
    ImVec2 buttonMin,buttonMax;int clicks=0;float observedWheel=0;
    auto buttonFrame=[&](bool cached) {
        ImGui::NewFrame();observedWheel=io.MouseWheel;ImGui::SetNextWindowPos(ImVec2(40,40),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(400,250),ImGuiCond_Always);ImGui::Begin("Inspector handoff");
        if(cached)ImGui::Dummy(ImVec2(140,30));
        else if(ImGui::Button("Apply appearance",ImVec2(140,30)))++clicks;
        buttonMin=ImGui::GetItemRectMin();buttonMax=ImGui::GetItemRectMax();
        ImGui::End();ImGui::Render();
    };
    buttonFrame(false);buttonFrame(false);
    const ImVec2 point((buttonMin.x+buttonMax.x)*.5f,(buttonMin.y+buttonMax.y)*.5f);
    io.ConfigInputTrickleEventQueue=false;io.AddMousePosEvent(point.x,point.y);io.AddMouseButtonEvent(0,true);
    buttonFrame(true);io.AddMouseButtonEvent(0,false);buttonFrame(true);
    handoff.queue(2,"view/primal",point,0,true);
    for(int frame=0;frame<3;++frame) {handoff.deliver(2,"view/primal",false);buttonFrame(false);}
    assert(clicks==1&&!handoff.pending());
    handoff.queue(2,"view/primal",point,0,true);
    handoff.deliver(1,"selection/new-scene",false);buttonFrame(false);
    assert(clicks==1&&!handoff.pending());
    // Context can change on the press itself (tabs, tree headers, checkbox).
    // Dropping its pending release must not leave ImGui's mouse held forever.
    handoff.queue(2,"view/old",point,0,true);
    handoff.deliver(2,"view/old",false);buttonFrame(false);assert(io.MouseDown[0]);
    handoff.deliver(2,"view/new",false);buttonFrame(true);
    assert(!io.MouseDown[0]&&!handoff.pending());
    // A real held drag belongs to the user, even when its target tab changes.
    io.AddMouseButtonEvent(0,true);buttonFrame(true);
    handoff.queue(2,"view/held",point,0,true);
    handoff.deliver(2,"view/held",true);buttonFrame(false);assert(io.MouseDown[0]);
    handoff.deliver(1,"selection",true);buttonFrame(true);
    assert(io.MouseDown[0]&&!handoff.pending());
    io.AddMouseButtonEvent(0,false);buttonFrame(true);assert(!io.MouseDown[0]);
    // Physical release can also happen after the normal synthetic release
    // phase. Final cleanup must still release the injected press.
    handoff.queue(2,"view/late-release",point,0,true);
    handoff.deliver(2,"view/late-release",true);buttonFrame(false);
    handoff.deliver(2,"view/late-release",true);buttonFrame(false);assert(io.MouseDown[0]);
    handoff.deliver(2,"view/late-release",false);buttonFrame(true);
    assert(!io.MouseDown[0]&&!handoff.pending());
    const auto beforeScroll=clicks;
    const ImVec2 otherPoint(point.x+170,point.y+90);
    handoff.queue(2,"view/gesture",point,0,true);
    handoff.queue(2,"view/gesture",otherPoint,2,false);
    handoff.deliver(2,"view/gesture",false);buttonFrame(false);
    assert(!io.MouseDown[0]&&observedWheel==2&&clicks==beforeScroll);
    for(int i=0;i<2;++i) {handoff.deliver(2,"view/gesture",false);buttonFrame(false);}
    assert(!handoff.pending());
    handoff.queue(2,"view/gesture",otherPoint,2,false);
    handoff.queue(2,"view/gesture",point,0,true);
    handoff.deliver(2,"view/gesture",false);buttonFrame(false);
    assert(io.MouseDown[0]&&observedWheel==0);
    for(int i=0;i<2;++i) {handoff.deliver(2,"view/gesture",false);buttonFrame(false);}
    assert(clicks==beforeScroll+1&&!handoff.pending());
    ImGui::DestroyContext();
    std::cout<<"Viewport geometry stays stable through preview work, aspect changes and camera-image zoom\n";
}
