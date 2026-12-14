#pragma once

#include "Asset/PbrTypes.h"
#include <imgui.h>
#include <optional>
#include <string>

namespace viewer {
    // Capture before preview work starts. The worker may replace both assets.
    struct GltfToolbar {
        bool available{}, mesh{}, paired{};
        Pale::pbr::Display channel{};
        std::size_t triangles{};
        std::string lightSource, filename;
    };

    inline void drawGltfControls(const GltfToolbar& ui, std::optional<bool>& requestedMesh,
                                 std::optional<Pale::pbr::Display>& requestedMap) {
        if (ui.available || ui.mesh) {
            const bool canSwitch = !ui.mesh || ui.paired;
            ImGui::BeginDisabled(!canSwitch);
            ImGui::SetNextItemWidth(153);
            if (ImGui::BeginCombo("##Representation", ui.mesh ? "Extracted mesh" : "Beta surfels")) {
                if (ImGui::Selectable("Beta surfels", !ui.mesh) && ui.mesh) requestedMesh = false;
                if (ImGui::Selectable("Extracted mesh", ui.mesh) && !ui.mesh) requestedMesh = true;
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%s", canSwitch ? "Switch geometry and keep the current camera and lighting" : "Standalone glTF scene");
            ImGui::SameLine();
        }
        if (ui.mesh) {
            static constexpr const char* channels[] = {"Rendered", "Base color", "Roughness", "Metallic",
                "Shading normals", "Geometric normals", "UV coordinates", "Emission", "Occlusion", "Wireframe"};
            ImGui::SetNextItemWidth(160);
            int channel = static_cast<int>(requestedMap.value_or(ui.channel));
            if (ImGui::Combo("##MeshChannel", &channel, channels, IM_ARRAYSIZE(channels)))
                requestedMap = static_cast<Pale::pbr::Display>(channel);
        }
    }
}
