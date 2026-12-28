#include "tools/realtime_viewer/GltfControls.h"
#include "tools/realtime_viewer/GltfInspector.h"
#include "tools/realtime_viewer/LinearCompositing.h"
#include "tools/realtime_viewer/MeshSelection.h"
#include "tools/realtime_viewer/SceneTree.h"
#include "tools/realtime_viewer/ViewportControls.h"
#include <imgui_internal.h>
#include <cassert>

static void checkViewportExposure() {
    using enum Pale::pbr::Display;
    constexpr auto primal = viewer::ViewImageMode::Rendered;
    const std::vector<float> sample{.25f, .25f, .25f, 1.f};
    for (auto shading : {Rendered, Solid, Clay, BaseColor, Roughness, Metallic, Normal, GeometricNormal,
                         Emission, UV, Occlusion, Wireframe}) {
        viewer::DisplayTransform display;
        display.exposureEnabled = viewer::usesViewportExposure(primal, shading);
        display.setExposureEV(2.f);
        assert(display.exposure == (shading == Rendered ? 4.f : 1.f));
        auto cached = display;
        // The EXR wheel may change the shared EV while this frame is still displayed.
        assert(cached.setExposureEV(-1.f) == (shading == Rendered));
        std::vector<uint8_t> pixels(4);
        viewer::compositeLinearOverBackground(sample, pixels, cached);
        assert(pixels[0] == (shading == Rendered ? 99 : 137));
        assert(viewer::straightAlphaScreenshot(sample, cached) == pixels);
    }
    for (const auto& view : viewer::kViewImageModes)
        assert(viewer::usesViewportExposure(view.mode, Rendered) == (view.mode == primal));
}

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
    map.firstSurfel = 1;
    map.surfelCount = 2;
    assert(map.pickSurfel(.95f, .05f) == 0 && map.pickSurfel(.4f, .5f) == -1);
    map.instances[8] = Pale::viewportSurfelBit | 3u;
    assert(map.pickSurfel(.95f, .05f) == -1);
    map.instances[8] = Pale::viewportSurfelBit | 1u;
    map.emitterIndices = {7, 42};
    assert(map.pickLight(.95f, .05f) == 42 && map.pick(.95f, .05f) == UINT32_MAX);
    assert(map.pickLight(.4f, .5f) == -1 && map.pickLight(1.f, .3f) == -1);
    map.instances.clear();
    assert(map.pick(.4f, .5f) == UINT32_MAX && map.outline(0).empty());
}

static void checkSceneTreeVisibility() {
    using Kind = viewer::SceneItemKind;
    viewer::SceneTree tree;
    bool open = true;
    std::vector<viewer::SceneTreeGroup> groups{{"Geometry", Kind::AllGeometry, {
        {Kind::Geometry, 0, "Surfels", {}, viewer::ui::Icon::Cube, false, 3, -1, false},
        {Kind::Mesh, 7, std::string(100, 'M'), {}, viewer::ui::Icon::Cube, false, 0, -1, true}
    }, 2, true}};
    std::optional<viewer::SceneTreeItem> picked;
    const auto frame = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({280, 320});
        if (auto item = tree.draw("Scene", groups, open, 42)) picked = *item;
        ImGui::Render();
    };
    auto& io = ImGui::GetIO();
    const auto click = [&](float x, float y, int button = ImGuiMouseButton_Left) {
        io.AddMousePosEvent(x, y); frame();
        io.AddMouseButtonEvent(button, true); frame();
        io.AddMouseButtonEvent(button, false); frame();
    };
    frame();
    frame();
    const auto* window = ImGui::FindWindowByName(viewer::ui::sceneTreeTitle);
    const float eye = window->WorkRect.Max.x - ImGui::GetFrameHeight() * .5f;
    const float row = ImGui::GetTextLineHeightWithSpacing();
    const float group = window->DC.CursorStartPos.y + ImGui::GetFrameHeightWithSpacing() + row + ImGui::GetTextLineHeight() * .5f;
    const auto check = [&](float y, Kind kind, int index, bool show) {
        click(eye, y);
        assert(!picked && tree.visibility && tree.visibility->kind == kind && tree.visibility->index == index);
        assert(tree.visibility->revision == 42 && tree.visibility->visible == show);
        tree.visibility.reset();
    };
    // Eye clicks must leave the parent open and the surfel list collapsed.
    check(group, Kind::AllGeometry, -1, false);
    check(group + row, Kind::Geometry, 0, true);
    check(group + 2 * row, Kind::Mesh, 7, false);
    click(120, group + 2 * row);
    assert(picked && picked->kind == Kind::Mesh && !tree.visibility);
    click(120, group + 2 * row, ImGuiMouseButton_Right);
    assert(!ImGui::GetCurrentContext()->OpenPopupStack.empty() && !tree.visibility);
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
    checkViewportExposure();
    checkMeshSelection();
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {800, 600};
    unsigned char* pixels;
    int width, height;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    viewer::GltfToolbar ui;
    auto mode = viewer::ViewImageMode::Rendered;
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
        ImGui::SetNextItemWidth(160);
        viewer::drawShadingSelector("##shading", ui, channel);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(160);
        if (auto next = viewer::drawViewSelector("##mode", mode,
                channel.value_or(ui.channel) != Pale::pbr::Display::Rendered)) {
            channel.reset();
            mode = *next;
        }
        viewer::drawViewportLabel(*ImGui::GetWindowDrawList(), {0, 40}, "User perspective");
        const bool canPoint = ImGui::IsWindowHovered() && io.MousePos.y > 50;
        if (selectionClick.released(ImGuiMouseButton_Left, canPoint, revision)) ++picks;
        if (contextClick.released(ImGuiMouseButton_Right, canPoint, revision))
            ImGui::OpenPopup("Mesh context");
        if (ImGui::BeginPopup("Mesh context")) {
            if (ui.triangles) {
                action = viewer::drawMeshMenu("Mesh 1");
                ImGui::Separator();
            }
            viewer::drawShadingMenu(ui.channel, channel);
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
    frame();
    const float heading = ImGui::GetTextLineHeightWithSpacing() + 2 * ImGui::GetStyle().SeparatorTextPadding.y;
    auto choose = [&](float x, int row, float offset = 0.f) {
        click(x, 16);
        frame();
        auto& popups = ImGui::GetCurrentContext()->OpenPopupStack;
        assert(!popups.empty() && popups.back().Window);
        const auto* popup = popups.back().Window;
        if (!ui.triangles && x == 30)
            assert(popup->ContentSize.y < 10 * ImGui::GetTextLineHeightWithSpacing() + heading);
        const auto top = popup->Pos;
        click(top.x + 30, top.y + ImGui::GetStyle().WindowPadding.y + 6 + offset +
              row * ImGui::GetTextLineHeightWithSpacing());
        assert(popups.empty());
    };
    // The global shading choices and surface diagnostics work with or without a mesh.
    using enum Pale::pbr::Display;
    for (const auto triangles : {0u, 32u}) {
        ui.triangles = triangles;
        int row = 0;
        for (auto option : {Rendered, Solid, Clay, BaseColor, Roughness, Metallic, Normal, GeometricNormal, Emission}) {
            assert(!Pale::pbr::requiresMesh(option));
            choose(30, row, row < 3 ? 0.f : heading);
            assert(channel == option);
            ++row;
        }
        if (triangles) {
            for (auto option : {UV, Occlusion, Wireframe}) {
                assert(Pale::pbr::requiresMesh(option));
                choose(30, row++, 2 * heading);
                assert(channel == option);
            }
        }
        choose(200, 1);
        assert(mode == viewer::ViewImageMode::MedianDepth && !channel);
        choose(200, 0);
        assert(mode == viewer::ViewImageMode::Rendered);
    }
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
    assert(action == viewer::MeshAction::Center);
    context(3);
    assert(action == viewer::MeshAction::Inspect);
    context(4);
    assert(action == viewer::MeshAction::Deselect);
    context(5);
    assert(channel == Pale::pbr::Display::Solid && picks == 1);
    context(6);
    assert(channel == Pale::pbr::Display::Clay && picks == 1);
    context(7);
    assert(channel == Pale::pbr::Display::Rendered && picks == 1);
    ui.triangles = 0;
    context(0);
    assert(channel == Pale::pbr::Display::Solid);
    context(1);
    assert(channel == Pale::pbr::Display::Clay);
    checkInspector();
    checkSceneTreeVisibility();
    ImGui::DestroyContext();
}
