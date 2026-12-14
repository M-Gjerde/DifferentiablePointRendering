#include "tools/realtime_viewer/GltfControls.h"
#include <imgui_internal.h>
#include <cassert>

// Exercise real ImGui mouse events without requiring a window manager.
int main() {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {800, 600};
    unsigned char* pixels;
    int width, height;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    viewer::GltfToolbar ui{.available = true};
    std::optional<bool> requested;
    std::optional<Pale::pbr::Display> channel;
    auto frame = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({750, 500});
        ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
        viewer::drawGltfControls(ui, requested, channel);
        ImGui::End();
        ImGui::Render();
    };
    auto click = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        io.AddMouseButtonEvent(0, false);
        frame();
    };
    auto choose = [&](float x, int row) {
        click(x, 16);
        frame();
        auto& popups = ImGui::GetCurrentContext()->OpenPopupStack;
        assert(!popups.empty() && popups.back().Window);
        const auto top = popups.back().Window->Pos;
        click(top.x + 30, top.y + ImGui::GetStyle().WindowPadding.y + 6 +
              row * ImGui::GetTextLineHeightWithSpacing());
        assert(popups.empty());
    };
    frame();
    choose(30, 1);
    assert(requested == true);
    requested.reset();
    ui.mesh = ui.paired = true;
    choose(200, 2);
    assert(channel == Pale::pbr::Display::Roughness && !requested.has_value());
    choose(30, 0);
    assert(requested == false);
    requested.reset();
    ui.paired = false;
    click(30, 16);
    assert(ImGui::GetCurrentContext()->OpenPopupStack.empty() && !requested);
    ImGui::DestroyContext();
}
