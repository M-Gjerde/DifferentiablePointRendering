#include "tools/realtime_viewer/GltfControls.h"
#include "tools/realtime_viewer/GltfInspector.h"
#include "tools/realtime_viewer/MeshSelection.h"
#include <imgui_internal.h>
#include <cassert>

static void checkMeshSelection() {
    viewer::MeshSelectionMap map{9, 7, std::vector<uint32_t>(63, UINT32_MAX),
        {"Reconstruction mesh A", "Reconstruction mesh B", ""}};
    for (int y = 1; y <= 5; ++y)
        for (int x = 1; x <= 5; ++x) map.instances[9*y + x] = 0;
    map.instances[9*3 + 6] = 1;
    map.instances[8] = 2; // An area light has its own marker and selection path.
    assert(map.find("Reconstruction mesh B") == 1 && map.find("") == UINT32_MAX);
    assert(map.pick(.4f, .5f) == 0 && map.pick(.72f, .5f) == 1);
    assert(map.pick(.95f, .05f) == UINT32_MAX && map.pick(1.f, .3f) == UINT32_MAX);
    const auto ring = map.outline(0);
    const auto pixel = [&](int x, int y) { return ring.data() + 4*(9*y + x); };
    assert(pixel(3,3)[3] == 0 && pixel(8,3)[3] == 0);
    for (const int x : {0, 1, 5, 6})
        assert(pixel(x,3)[0] == 255 && pixel(x,3)[1] > 200 && pixel(x,3)[2] < 50 && pixel(x,3)[3] == 255);
    assert(pixel(7,3)[3] > 0 && pixel(7,3)[3] < 255);
    assert(map.outline(2).empty());
    map.instances[8] = Pale::viewportSurfelBit | 1u;
    map.emitterIndices = {7, 42};
    assert(map.pickLight(.95f, .05f) == 42 && map.pick(.95f, .05f) == UINT32_MAX);
    assert(map.pickLight(.4f, .5f) == -1 && map.pickLight(1.f, .3f) == -1);
    map.instances.clear();
    assert(map.pick(.4f, .5f) == UINT32_MAX && map.outline(0).empty());
}

static void checkInspector() {
    using viewer::ui::Inspector;
    auto page = Inspector::Material;
    struct Pose {
        glm::vec3 translation{}, rotationEuler{}, scale{1.f};
        void setRotationEuler(glm::vec3 degrees) { rotationEuler = degrees; }
    } pose;
    auto& io = ImGui::GetIO();
    const auto frame = [&](bool hasMaterial) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({400, 480});
        ImGui::Begin("Inspector", nullptr, ImGuiWindowFlags_NoTitleBar);
        ImGui::BeginChild("Rail", {32, 0});
        viewer::ui::inspectorRail(page, hasMaterial);
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("Body");
        const auto start = ImGui::GetCursorScreenPos();
        if (page == Inspector::Selection) viewer::drawMeshTransform(pose);
        ImGui::EndChild();
        ImGui::End();
        ImGui::Render();
        return start;
    };
    frame(true);
    assert(page == Inspector::Material);
    const auto start = frame(false);
    assert(page == Inspector::Selection);
    const float row = ImGui::GetTextLineHeightWithSpacing() + ImGui::GetFrameHeightWithSpacing();
    const auto drag = [&](int field, float delta) {
        const float x = start.x + 45, y = start.y + (field + .7f) * row;
        io.AddMousePosEvent(x, y);
        frame(true);
        io.AddMouseButtonEvent(0, true);
        frame(true);
        io.AddMousePosEvent(x + delta, y);
        frame(true);
        io.AddMouseButtonEvent(0, false);
        frame(true);
    };
    drag(0, 30);
    drag(1, 25);
    drag(2, -200);
    assert(pose.translation.x > 0 && pose.translation.y == 0);
    assert(pose.rotationEuler.x > 0 && pose.rotationEuler.z == 0);
    assert(pose.scale.x == .001f && pose.scale.y == 1.f);
}

// Exercise real ImGui mouse events without requiring a window manager.
int main() {
    checkMeshSelection();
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
    auto action = viewer::MeshAction::None;
    viewer::ViewportClick contextClick, selectionClick;
    uint64_t revision = 1;
    int picks = 0;
    auto frame = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({750, 500});
        ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
        viewer::drawGltfControls(ui, requested, channel);
        viewer::drawViewportLabel(*ImGui::GetWindowDrawList(), {0, 40}, ui.mesh, "User perspective");
        const bool canPoint = ui.mesh && ImGui::IsWindowHovered() && io.MousePos.y > 50;
        if (selectionClick.released(ImGuiMouseButton_Left, canPoint, revision)) ++picks;
        if (contextClick.released(ImGuiMouseButton_Right, canPoint, revision))
            ImGui::OpenPopup("Mesh context");
        if (ImGui::BeginPopup("Mesh context")) {
            action = viewer::drawMeshMenu("Mesh 1", ui.channel, channel);
            ImGui::EndPopup();
        }
        ImGui::End();
        ImGui::Render();
    };
    auto click = [&](float x, float y, int button = ImGuiMouseButton_Left) {
        io.AddMousePosEvent(x, y);
        frame();
        io.AddMouseButtonEvent(button, true);
        frame();
        io.AddMouseButtonEvent(button, false);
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
    choose(200, 1);
    assert(channel == Pale::pbr::Display::Solid);
    choose(200, 2);
    assert(channel == Pale::pbr::Display::Clay && !requested.has_value());
    choose(200, 4);
    assert(channel == Pale::pbr::Display::Roughness && !requested.has_value());
    choose(30, 0);
    assert(requested == false);
    requested.reset();
    ui.paired = false;
    choose(30, 0);
    assert(requested == false); // Standalone mesh, no companion PLY.
    requested.reset();
    for (const int button : {ImGuiMouseButton_Left, ImGuiMouseButton_Right}) {
        io.AddMousePosEvent(380, 150);
        frame();
        io.AddMouseButtonEvent(button, true);
        frame();
        io.AddMousePosEvent(420, 160);
        frame();
        io.AddMouseButtonEvent(button, false);
        frame();
        assert(!picks && ImGui::GetCurrentContext()->OpenPopupStack.empty());
        io.AddMouseButtonEvent(button, true);
        frame();
        ++revision;
        io.AddMouseButtonEvent(button, false);
        frame();
        assert(!picks && ImGui::GetCurrentContext()->OpenPopupStack.empty());
    }
    click(380, 150);
    assert(picks == 1);
    const auto context = [&](int row) {
        click(400, 150, ImGuiMouseButton_Right);
        frame();
        auto& popups = ImGui::GetCurrentContext()->OpenPopupStack;
        assert(!popups.empty() && popups.back().Window);
        const auto top = popups.back().Window->Pos;
        click(top.x + 30, top.y + ImGui::GetStyle().WindowPadding.y + 6 +
            row * ImGui::GetTextLineHeightWithSpacing());
        assert(popups.empty());
    };
    context(1);
    assert(action == viewer::MeshAction::Frame);
    context(2);
    assert(action == viewer::MeshAction::Inspect);
    context(3);
    assert(action == viewer::MeshAction::Deselect);
    context(4);
    assert(channel == Pale::pbr::Display::Solid && picks == 1);
    context(5);
    assert(channel == Pale::pbr::Display::Clay && picks == 1);
    ui.mesh = ui.available = false;
    choose(30, 1);
    assert(requested == true); // No exported mesh, open the default cube.
    checkInspector();
    ImGui::DestroyContext();
}
