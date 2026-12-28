#pragma once

#include "Asset/PbrTypes.h"
#include "ViewportControls.h"
#include <imgui.h>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace viewer {
    constexpr bool usesViewportExposure(ViewImageMode mode, Pale::pbr::Display shading) {
        return mode == ViewImageMode::Rendered && shading == Pale::pbr::Display::Rendered;
    }

    // Capture before preview work starts. The worker may replace both assets.
    struct GltfToolbar {
        Pale::pbr::Display channel{};
        std::size_t triangles{};
        bool trainingMesh{};
        bool canLoadPaired{};
    };

    inline void drawViewportLabel(ImDrawList& draw, ImVec2 canvas, const char* camera) {
        const ImVec2 p{canvas.x + 8, canvas.y + 8};
        const auto size = ImGui::CalcTextSize(camera);
        draw.AddRectFilled(p, {p.x + size.x + 16, p.y + size.y + 8}, IM_COL32(17, 21, 28, 223), 4);
        draw.AddText({p.x + 8, p.y + 4}, IM_COL32(230, 234, 241, 255), camera);
    }

    inline void drawShadingSelector(const char* id, const GltfToolbar& ui,
                                    std::optional<Pale::pbr::Display>& requestedMap) {
        using enum Pale::pbr::Display;
        static constexpr struct { Pale::pbr::Display mode; const char* name; const char* section = nullptr; } channels[] = {
            {Rendered, "Rendered"}, {Solid, "Solid"}, {Clay, "Clay"},
            {BaseColor, "Base color", "Surface diagnostics"}, {Roughness, "Roughness"}, {Metallic, "Metallic"},
            {Normal, "Shading normals"}, {GeometricNormal, "Geometric normals"}, {Emission, "Emission"},
            {UV, "UV coordinates", "Mesh diagnostics"}, {Occlusion, "Occlusion"}, {Wireframe, "Wireframe"}};
        const auto selected = requestedMap.value_or(ui.channel);
        const char* current = channels[0].name;
        for (const auto& entry : channels) if (entry.mode == selected) current = entry.name;
        if (ImGui::BeginCombo(id, current, ImGuiComboFlags_HeightLarge)) {
            for (const auto& entry : channels) {
                if (!ui.triangles && Pale::pbr::requiresMesh(entry.mode)) continue;
                if (entry.section) ImGui::SeparatorText(entry.section);
                if (ImGui::Selectable(entry.name, selected == entry.mode)) requestedMap = entry.mode;
                if (entry.mode == Solid && ImGui::IsItemHovered())
                    ImGui::SetTooltip("Shade meshes and surfels with neutral studio lighting that follows the camera");
                if (entry.mode == Clay && ImGui::IsItemHovered())
                    ImGui::SetTooltip("Preview meshes and surfels in matte clay with soft lighting and shaded creases");
            }
            ImGui::EndCombo();
        } else if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Shading and surface diagnostics apply to all meshes and surfels");
        }
    }

    enum class MeshAction { None, Frame, Center, Inspect, Deselect };

    inline bool drawGeometryToOrigin() {
        const bool selected = ImGui::MenuItem("Geometry to Origin");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Move the center of volume and the pivot to world (0, 0, 0).\nOpen meshes use the surface centroid.");
        return selected;
    }

    // Press and release can straddle a render job. Only accept a click on the
    // same scene, and keep orbit and pan gestures out of selection and menus.
    struct ViewportClick {
        std::optional<uint64_t> pressed;

        bool released(ImGuiMouseButton button, bool canPoint, uint64_t revision) {
            if (ImGui::IsMouseClicked(button)) pressed = canPoint ? std::optional{revision} : std::nullopt;
            if (!ImGui::IsMouseReleased(button)) return false;
            const auto& io = ImGui::GetIO();
            const bool click = canPoint && pressed == revision &&
                               io.MouseDragMaxDistanceSqr[button] < io.MouseDragThreshold * io.MouseDragThreshold;
            pressed.reset();
            return click;
        }
    };

    inline MeshAction drawMeshMenu(const char* name, bool hasMaterial = true) {
        MeshAction action = MeshAction::None;
        if (name) {
            ImGui::TextDisabled("%s", name);
            if (ImGui::MenuItem("Frame selected mesh")) action = MeshAction::Frame;
            if (drawGeometryToOrigin()) action = MeshAction::Center;
            if (hasMaterial && ImGui::MenuItem("Inspect material")) action = MeshAction::Inspect;
        }
        if (ImGui::MenuItem("Deselect mesh")) action = MeshAction::Deselect;
        return action;
    }

    inline void drawShadingMenu(Pale::pbr::Display channel, std::optional<Pale::pbr::Display>& requestedMap) {
        using enum Pale::pbr::Display;
        if (ImGui::MenuItem("Solid shading", nullptr, requestedMap.value_or(channel) == Solid)) requestedMap = Solid;
        if (ImGui::MenuItem("Clay shading", nullptr, requestedMap.value_or(channel) == Clay)) requestedMap = Clay;
        if (ImGui::MenuItem("Rendered shading", nullptr, requestedMap.value_or(channel) == Rendered)) requestedMap = Rendered;
    }
}
