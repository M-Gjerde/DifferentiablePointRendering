#include "tools/realtime_viewer/ViewportShortcuts.h"
#include "tools/realtime_viewer/ViewportControls.h"
#include "tools/realtime_viewer/ResponsiveWork.h"
#include <cassert>
#include <future>
#include <iostream>
#include <string>

namespace {
    constexpr auto modes = viewer::kViewImageModes.size();
    static_assert(modes == 21);
    static_assert(viewer::kViewImageModes[15].mode == viewer::ViewImageMode::NormalLoss);
    static_assert(viewer::kViewImageModes[19].mode == viewer::ViewImageMode::FrontDepth);
    static_assert(viewer::kViewImageModes.back().mode == viewer::ViewImageMode::QuadraticMls);
    static_assert(viewer::kViewImageModes[0].mode == viewer::ViewImageMode::Rendered);
    static_assert(viewer::kViewImageModes[1].mode == viewer::ViewImageMode::MedianDepth);
    static_assert(viewer::kViewImageModes[2].mode == viewer::ViewImageMode::MedianDepthNormal);
    static_assert(viewer::kViewImageModes[3].mode == viewer::ViewImageMode::AdjointDerivative);
    static_assert(viewer::kViewImageModes[7].mode == viewer::ViewImageMode::SurfaceOverlap);
    static_assert(viewer::kViewImageModes[8].mode == viewer::ViewImageMode::TransportScore);
    static_assert(viewer::kViewImageModes[9].mode == viewer::ViewImageMode::PositionPrimitiveScore);
    static_assert(!viewer::isDepthOrNormalView(viewer::ViewImageMode::Rendered));
    static_assert(!viewer::isDepthOrNormalView(viewer::ViewImageMode::AdjointDerivative));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::MedianDepth));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::MeanDepth));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::FrontDepth));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::VisibleNormal));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::MedianDepthNormal));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::MeanDepthNormal));
    static_assert(viewer::isDepthOrNormalView(viewer::ViewImageMode::NormalLoss));
    void tap(ImGuiKey key) {
        auto& io=ImGui::GetIO();
        io.AddKeyEvent(key,true);io.AddKeyEvent(key,false);
    }

    void check(bool trickle) {
        ImGui::CreateContext();
        auto& io=ImGui::GetIO();
        io.IniFilename=nullptr;io.DisplaySize=ImVec2(1280,720);io.DeltaTime=1.f/60;
        io.ConfigInputTrickleEventQueue=trickle;
        unsigned char* pixels;int width,height;
        io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
        viewer::ViewportModeShortcuts shortcuts;
        std::size_t renderingMode=0;
        std::optional<std::size_t> queued;
        std::string edits, reloads;
        const auto history = [&](bool redo) { edits += redo ? 'R' : 'U'; };
        const auto shortcut = [&](ImGuiKey key, bool shifted) {
            if (key == ImGuiKey_R) reloads += shifted ? 'R' : 'r';
        };
        const auto frame=[&](bool busy,bool typing=false) {
            ImGui::NewFrame();
            if(typing)io.WantTextInput=true;
            const auto request=shortcuts.readFrame(queued.value_or(renderingMode),modes,history,shortcut);
            if(request) {
                if(busy)queued=request;else renderingMode=*request;
            }
            ImGui::Render();
            return request;
        };
        const auto drain=[&](bool busy,bool typing=false) {
            int frames=0;
            do {frame(busy,typing);assert(++frames<64);}
            while(!ImGui::GetCurrentContext()->InputEventsQueue.empty());
        };
        frame(false);
        for (std::size_t i = 0; i < modes; ++i)
            assert(viewer::viewImageModeIndex(viewer::kViewImageModes[i].mode) == i);

        float exposureEV = 0.f;
        const auto scroll = [&](float wheel, bool enabled = true) {
            io.AddMouseWheelEvent(0, wheel);
            ImGui::NewFrame();
            const bool consumed = viewer::consumeExposureWheel(io, enabled, exposureEV);
            ImGui::Render();
            return consumed;
        };
        assert(!scroll(1) && exposureEV == 0.f);
        io.AddKeyEvent(ImGuiMod_Shift, true); drain(false);
        assert(scroll(1) && exposureEV == .25f);
        assert(scroll(-2) && exposureEV == -.25f);
        assert(scroll(.5f) && exposureEV == -.125f);
        assert(!scroll(1, false) && exposureEV == -.125f);
        assert(scroll(1000) && exposureEV == viewer::maxExposureEV);
        assert(scroll(1) && exposureEV == viewer::maxExposureEV);
        assert(scroll(-1000) && exposureEV == -viewer::maxExposureEV);
        io.AddKeyEvent(ImGuiMod_Ctrl, true); drain(false);
        assert(!scroll(1) && exposureEV == -viewer::maxExposureEV);
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        io.AddKeyEvent(ImGuiMod_Shift, false); drain(false);
        assert(!scroll(1) && exposureEV == -viewer::maxExposureEV);

        tap(ImGuiKey_4);drain(false);
        assert(viewer::kViewImageModes[renderingMode].mode == viewer::ViewImageMode::AdjointDerivative);
        tap(ImGuiKey_Minus);drain(false);
        assert(viewer::kViewImageModes[renderingMode].mode == viewer::ViewImageMode::MedianDepthNormal);
        tap(ImGuiKey_KeypadAdd);tap(ImGuiKey_KeypadAdd);drain(false);
        assert(viewer::kViewImageModes[renderingMode].mode == viewer::ViewImageMode::VisibleNormal);
        // Multiple press/release pairs in one OS poll retain event order.
        // A scan in numerical-key order would select 1 instead of 2 here.
        tap(ImGuiKey_1);tap(ImGuiKey_2);drain(false);
        assert(renderingMode==1);
        tap(ImGuiKey_1);tap(ImGuiKey_2);tap(ImGuiKey_1);drain(false);
        assert(renderingMode==0);

        // Hold a render on the worker while orbit and shortcut events continue.
        // Renderer state stays immutable; the UI coalesces the final choice.
        viewer::PreviewWork worker;
        std::promise<void> release;
        const auto gate=release.get_future().share();
        renderingMode=1;
        worker.start([&] {gate.wait();assert(renderingMode==1);});
        io.AddMousePosEvent(400,300);io.AddMouseButtonEvent(0,true);
        tap(ImGuiKey_1);io.AddMousePosEvent(420,310);tap(ImGuiKey_2);
        io.AddMousePosEvent(450,335);tap(ImGuiKey_1);
        drain(true);
        assert(worker.busy()&&renderingMode==1&&queued==0);
        io.AddMouseButtonEvent(0,false);drain(true);
        release.set_value();worker.finish();
        renderingMode=*queued;queued.reset();
        assert(renderingMode==0);

        // Cycling during work uses the pending selection, including wraparound.
        tap(ImGuiKey_0);drain(true);assert(queued==9);
        tap(ImGuiKey_KeypadAdd);tap(ImGuiKey_KeypadAdd);drain(true);assert(queued==11);
        tap(ImGuiKey_Minus);drain(true);assert(queued==10);
        tap(ImGuiKey_1);tap(ImGuiKey_Minus);drain(true);assert(queued==modes-1);
        assert(viewer::kViewImageModes[*queued].mode == viewer::ViewImageMode::QuadraticMls);
        io.AddKeyEvent(ImGuiMod_Shift,true);tap(ImGuiKey_Equal);
        io.AddKeyEvent(ImGuiMod_Shift,false);drain(true);assert(queued==0);
        renderingMode=*queued;queued.reset();

        // Holding a cycle key doesn't replay it each UI frame.
        io.AddKeyEvent(ImGuiKey_KeypadAdd,true);drain(false);assert(renderingMode==1);
        for(int i=0;i<40;++i)assert(!frame(false));
        io.AddKeyEvent(ImGuiKey_KeypadAdd,false);drain(false);

        // Modifiers are interpreted at the press, even if released in the same
        // batch. Typing in a numeric field must not switch the viewport.
        for(const auto modifier:{ImGuiMod_Ctrl,ImGuiMod_Alt,ImGuiMod_Super}) {
            io.AddKeyEvent(modifier,true);tap(ImGuiKey_5);
            io.AddKeyEvent(modifier,false);drain(false);assert(renderingMode==1);
        }
        tap(ImGuiKey_5);drain(false,true);assert(renderingMode==1);
        tap(ImGuiKey_5);drain(false);assert(renderingMode==4);
        // Pending input was consumed, not deferred until text editing ends.
        assert(!frame(false));

        // A complete Shift+R tap may arrive in one poll while rendering or walking.
        tap(ImGuiKey_R);
        io.AddKeyEvent(ImGuiMod_Shift,true);tap(ImGuiKey_R);io.AddKeyEvent(ImGuiMod_Shift,false);
        io.AddKeyEvent(ImGuiMod_Ctrl,true);tap(ImGuiKey_R);io.AddKeyEvent(ImGuiMod_Ctrl,false);
        drain(true);
        tap(ImGuiKey_R);drain(false,true);
        assert(!frame(false) && reloads=="rR" && !queued);
        reloads.clear();

        // Every history command matters, including multiple taps during a render.
        io.AddKeyEvent(ImGuiMod_Ctrl,true);
        tap(ImGuiKey_Z);
        io.AddKeyEvent(ImGuiMod_Shift,true);tap(ImGuiKey_Z);tap(ImGuiKey_Y);
        io.AddKeyEvent(ImGuiMod_Shift,false);tap(ImGuiKey_Y);tap(ImGuiKey_Z);
        io.AddKeyEvent(ImGuiMod_Ctrl,false);drain(true);
        assert(edits=="URRU" && !queued && renderingMode==4);
        edits.clear();
        io.AddKeyEvent(ImGuiMod_Ctrl,true);io.AddKeyEvent(ImGuiKey_Z,true);
        drain(false);
        for(int i=0;i<40;++i)frame(false);
        io.AddKeyEvent(ImGuiKey_Z,false);drain(false);
        assert(edits=="U");
        edits.clear();
        for(const auto modifier:{ImGuiMod_Alt,ImGuiMod_Super}) {
            io.AddKeyEvent(modifier,true);tap(ImGuiKey_Z);tap(ImGuiKey_Y);
            io.AddKeyEvent(modifier,false);
        }
        io.AddKeyEvent(ImGuiMod_Ctrl,false);tap(ImGuiKey_Z);tap(ImGuiKey_Y);drain(false);
        const auto undo = [&] {
            io.AddKeyEvent(ImGuiMod_Ctrl,true);tap(ImGuiKey_Z);io.AddKeyEvent(ImGuiMod_Ctrl,false);
        };
        undo();drain(false,true);
        assert(!frame(false) && edits.empty());

        // Leave active controls and popup menus in charge of their own edits.
        for (bool popup : {false,true}) {
            undo();
            do {
                ImGui::NewFrame();
                if (popup) ImGui::OpenPopup("Edit menu");
                else ImGui::SetActiveID(ImGui::GetID("Transform"),ImGui::GetCurrentWindow());
                assert(!shortcuts.readFrame(renderingMode,modes,history));
                if (popup) {
                    if (ImGui::BeginPopup("Edit menu")) {ImGui::CloseCurrentPopup();ImGui::EndPopup();}
                } else ImGui::ClearActiveID();
                ImGui::Render();
            } while(!ImGui::GetCurrentContext()->InputEventsQueue.empty());
            assert(!frame(false) && edits.empty());
        }
        undo();drain(false);assert(edits=="U");
        edits.clear();
        // Browser dialogs own keyboard input; number presses while choosing a
        // run must not change the debug mode behind the modal.
        ImGui::NewFrame();ImGui::OpenPopup("Choose reconstruction");
        if(ImGui::BeginPopupModal("Choose reconstruction"))ImGui::EndPopup();
        ImGui::Render();tap(ImGuiKey_2);tap(ImGuiKey_R);undo();
        do {
            ImGui::NewFrame();
            if(ImGui::BeginPopupModal("Choose reconstruction")) {
                assert(!shortcuts.readFrame(renderingMode,modes,history,shortcut));ImGui::EndPopup();
            } else assert(false);
            ImGui::Render();
        }while(!ImGui::GetCurrentContext()->InputEventsQueue.empty());
        ImGui::NewFrame();
        if(ImGui::BeginPopupModal("Choose reconstruction")) {ImGui::CloseCurrentPopup();ImGui::EndPopup();}
        ImGui::Render();assert(!frame(false));
        assert(renderingMode==4 && edits.empty() && reloads.empty());
        ImGui::DestroyContext();
    }
}

int main() {
    check(false);check(true);
    std::cout<<"Viewport shortcuts: ordered taps, busy orbit, cycling, undo/redo and input capture passed\n";
}
