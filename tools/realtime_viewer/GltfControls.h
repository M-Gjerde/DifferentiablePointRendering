#pragma once

#include "Asset/PbrTypes.h"
#include <imgui.h>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace viewer {
    // Capture before preview work starts. The worker may replace both assets.
    struct GltfToolbar {
        bool available{}, mesh{}, paired{};
        Pale::pbr::Display channel{};
        std::size_t triangles{};
        std::string lightSource, filename;
        bool trainingMesh{};
    };

    inline ImU32 modeColor(bool mesh) {
        return mesh ? IM_COL32(255, 187, 105, 255) : IM_COL32(97, 226, 218, 255);
    }

    inline void drawViewportLabel(ImDrawList& draw, ImVec2 canvas, bool mesh, const char* camera) {
        const char* mode = mesh ? "MESH" : "SURFELS";
        const ImU32 color = modeColor(mesh);
        const ImVec2 p{canvas.x + 8, canvas.y + 8};
        const float h = ImGui::GetTextLineHeight() + 8;
        const float split = p.x + 30 + ImGui::CalcTextSize(mode).x;
        draw.AddRectFilled(p, {split + 16 + ImGui::CalcTextSize(camera).x, p.y + h}, IM_COL32(17, 21, 28, 223), 4);
        const float x = p.x + 12, y = p.y + h * .5f;
        if (mesh) {
            draw.AddTriangle({x, y-6}, {x-6, y+5}, {x+6, y+5}, color, 1.6f);
        } else {
            draw.AddCircleFilled({x, y-4}, 2.8f, color);
            draw.AddCircleFilled({x-4, y+3}, 2.8f, color);
            draw.AddCircleFilled({x+4, y+3}, 2.8f, color);
        }
        draw.AddText({p.x + 23, p.y + 4}, color, mode);
        draw.AddLine({split, p.y + 5}, {split, p.y + h - 5}, IM_COL32(255, 255, 255, 75));
        draw.AddText({split + 8, p.y + 4}, IM_COL32(230, 234, 241, 255), camera);
    }

    inline void drawGltfControls(const GltfToolbar& ui, std::optional<bool>& requestedMesh,
                                 std::optional<Pale::pbr::Display>& requestedMap) {
        const char* mode = ui.mesh ? "MESH VIEW" : "SURFEL PRIMITIVES";
        const float width = std::max(153.f, ImGui::CalcTextSize("SURFEL PRIMITIVES").x +
                                      ImGui::GetFrameHeight() + 2 * ImGui::GetStyle().FramePadding.x);
        const ImU32 bg = ui.mesh ? IM_COL32(87, 54, 28, 255) : IM_COL32(21, 67, 72, 255);
        const ImU32 hover = ui.mesh ? IM_COL32(116, 72, 36, 255) : IM_COL32(26, 86, 93, 255);
        ImGui::PushStyleColor(ImGuiCol_Text, modeColor(ui.mesh));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, bg);
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, hover);
        ImGui::PushStyleColor(ImGuiCol_Button, bg);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, hover);
        ImGui::SetNextItemWidth(width);
        const bool open = ImGui::BeginCombo("##Representation", mode);
        ImGui::PopStyleColor(6);
        if (open) {
            if (ImGui::Selectable("Surfel primitives", !ui.mesh) && ui.mesh) requestedMesh = false;
            if (ImGui::Selectable("Mesh view", ui.mesh) && !ui.mesh) requestedMesh = true;
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) {
            if (!ui.mesh && !ui.available) ImGui::SetTooltip("Open Mesh View with a default cube");
            else if (ui.mesh && !ui.paired) ImGui::SetTooltip("Switch to an empty surfel workspace");
            else ImGui::SetTooltip("Switch between surfel primitives and mesh geometry");
        }
        ImGui::SameLine();
        if (ui.mesh) {
            using enum Pale::pbr::Display;
            static constexpr struct { Pale::pbr::Display mode; const char* name; } channels[] = {
                {Rendered, "Rendered"}, {Solid, "Solid"}, {Clay, "Clay"},
                {BaseColor, "Base color"}, {Roughness, "Roughness"},
                {Metallic, "Metallic"}, {Normal, "Shading normals"}, {GeometricNormal, "Geometric normals"},
                {UV, "UV coordinates"}, {Emission, "Emission"}, {Occlusion, "Occlusion"}, {Wireframe, "Wireframe"}};
            const auto selected = requestedMap.value_or(ui.channel);
            const char* current = channels[0].name;
            for (const auto& entry : channels) if (entry.mode == selected) current = entry.name;
            ImGui::SetNextItemWidth(160);
            if (ImGui::BeginCombo("##MeshChannel", current, ImGuiComboFlags_HeightLarge)) {
                for (auto entry : channels) {
                    if (ImGui::Selectable(entry.name, selected == entry.mode)) requestedMap = entry.mode;
                    if (entry.mode == Solid && ImGui::IsItemHovered())
                        ImGui::SetTooltip("Neutral studio lighting that follows the camera");
                    if (entry.mode == Clay && ImGui::IsItemHovered())
                        ImGui::SetTooltip("Matte clay with soft lighting and shaded creases for inspecting geometry");
                }
                ImGui::EndCombo();
            }
        }
    }

    enum class MeshAction { None, Frame, Inspect, Deselect };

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

    inline MeshAction drawMeshMenu(const char* name, Pale::pbr::Display channel,
                                   std::optional<Pale::pbr::Display>& requestedMap, bool hasMaterial = true) {
        MeshAction action = MeshAction::None;
        if (name) {
            ImGui::TextDisabled("%s", name);
            if (ImGui::MenuItem("Frame selected mesh")) action = MeshAction::Frame;
            if (hasMaterial && ImGui::MenuItem("Inspect material")) action = MeshAction::Inspect;
        }
        if (ImGui::MenuItem("Deselect mesh")) action = MeshAction::Deselect;
        ImGui::Separator();
        using enum Pale::pbr::Display;
        if (ImGui::MenuItem("Solid shading", nullptr, requestedMap.value_or(channel) == Solid)) requestedMap = Solid;
        if (ImGui::MenuItem("Clay shading", nullptr, requestedMap.value_or(channel) == Clay)) requestedMap = Clay;
        if (ImGui::MenuItem("Rendered shading", nullptr, requestedMap.value_or(channel) == Rendered)) requestedMap = Rendered;
        return action;
    }
}
