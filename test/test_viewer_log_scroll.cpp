#include "tools/realtime_viewer/TrainingControls.h"
#include <cassert>
#include <iostream>

int main() {
    viewer::TrainingControls controls(std::filesystem::path("/tmp/pale_log_scroll_no_preferences"));
    ImGui::CreateContext();
    auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;io.DisplaySize=ImVec2(1000,800);io.DeltaTime=1.f/60;
    unsigned char* pixels;int width,height;
    io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    // Use actual keyboard focus/selection/clipboard behavior, including updates
    // arriving while text is selected. The underlying log stays read-only.
    io.ConfigInputTrickleEventQueue=false;
    std::string clipboard;
    ImGui::GetPlatformIO().Platform_ClipboardUserData=&clipboard;
    ImGui::GetPlatformIO().Platform_SetClipboardTextFn=[](ImGuiContext*,const char* text) {
        *static_cast<std::string*>(ImGui::GetPlatformIO().Platform_ClipboardUserData)=text;
    };
    ImGui::GetPlatformIO().Platform_GetClipboardTextFn=[](ImGuiContext*) -> const char* {
        return static_cast<std::string*>(ImGui::GetPlatformIO().Platform_ClipboardUserData)->c_str();
    };
    controls.log="Traceback:\nModuleNotFoundError: No module named 'numpy'\n";
    const auto selectedText=controls.log;
    ImVec2 logMin,logMax;
    ImGuiWindow* logChild=nullptr;
    auto logFrame=[&](bool focus=false) {
        ImGui::NewFrame(); ImGui::SetNextWindowSize(ImVec2(600,300),ImGuiCond_Always);
        ImGui::Begin("Selectable log test");
        if(focus)ImGui::SetKeyboardFocusHere();
        const auto logId=ImGui::GetID("##TrainingLog");
        controls.drawLogText();logMin=ImGui::GetItemRectMin();logMax=ImGui::GetItemRectMax();
        logChild=nullptr;
        for(auto* child:ImGui::GetCurrentWindow()->DC.ChildWindows)if(child->ChildId==logId)logChild=child;
        assert(logChild);
        ImGui::End(); ImGui::Render();
    };
    logFrame(); logFrame();
    io.AddMousePosEvent(logMin.x+20,logMin.y+15);io.AddMouseButtonEvent(0,true);logFrame();
    io.AddMouseButtonEvent(0,false);logFrame();
    io.AddKeyEvent(ImGuiMod_Ctrl,true); io.AddKeyEvent(ImGuiKey_A,true); logFrame();
    io.AddKeyEvent(ImGuiKey_A,false); logFrame();
    controls.log+="Another update while selecting\n";
    io.AddKeyEvent(ImGuiKey_C,true); logFrame();
    if(clipboard!=selectedText)std::cerr<<"Clipboard: ["<<clipboard<<"] expected ["<<selectedText<<"]\n";
    assert(clipboard==selectedText);
    io.AddKeyEvent(ImGuiKey_C,false); io.AddKeyEvent(ImGuiMod_Ctrl,false);
    io.AddInputCharactersUTF8("Should not edit training output"); logFrame();
    assert(controls.selectableLog==selectedText);
    ImGui::ClearActiveID(); logFrame();
    assert(controls.selectableLog==controls.log);
    // Follow appended output at the bottom, but retain the reader's position
    // after an actual wheel-up gesture. Returning to the bottom resumes follow.
    controls.log.clear();
    for(int i=0;i<120;++i)controls.log+="Training update "+std::to_string(i)+"\n";
    logFrame();logFrame();logFrame();
    assert(logChild->ScrollMax.y>0&&logChild->Scroll.y>=logChild->ScrollMax.y-1.f);
    controls.log+="New tail while following\n";
    logFrame();logFrame();logFrame();
    assert(logChild->Scroll.y>=logChild->ScrollMax.y-1.f);
    io.AddMousePosEvent(logMin.x+80,logMin.y+80);logFrame();logFrame();
    io.AddMouseWheelEvent(0,2);logFrame();logFrame();
    assert(logChild->Scroll.y<logChild->ScrollMax.y-1.f);
    const float readingScroll=logChild->Scroll.y;
    for(int i=0;i<20;++i)controls.log+="Output arriving while reading earlier lines\n";
    logFrame();logFrame();logFrame();
    assert(std::abs(logChild->Scroll.y-readingScroll)<1.f);
    ImGui::SetScrollY(logChild,logChild->ScrollMax.y);logFrame();logFrame();
    controls.log+="Output after returning to tail\n";
    logFrame();logFrame();logFrame();
    assert(logChild->Scroll.y>=logChild->ScrollMax.y-1.f);
    // Tail following must not move the caret or replace selected text needed
    // for copying while the optimizer continues writing behind it.
    io.AddMousePosEvent(logMin.x+30,logMin.y+60);io.AddMouseButtonEvent(0,true);logFrame();
    io.AddMouseButtonEvent(0,false);logFrame();
    io.AddKeyEvent(ImGuiMod_Ctrl,true);io.AddKeyEvent(ImGuiKey_A,true);logFrame();
    io.AddKeyEvent(ImGuiKey_A,false);logFrame();
    const auto selectedHistory=controls.selectableLog;
    const float selectionScroll=logChild->Scroll.y;
    controls.log+="Output arriving during selection\n";
    io.AddKeyEvent(ImGuiKey_C,true);logFrame();
    assert(clipboard==selectedHistory&&controls.selectableLog==selectedHistory);
    assert(std::abs(logChild->Scroll.y-selectionScroll)<1.f);
    io.AddKeyEvent(ImGuiKey_C,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);logFrame();
    ImGui::ClearActiveID();logFrame();logFrame();
    assert(controls.selectableLog==controls.log);

    ImGui::DestroyContext();
    std::cout<<"Read-only log follows the tail, detaches on scroll-up, resumes at bottom and preserves selection\n";
}
