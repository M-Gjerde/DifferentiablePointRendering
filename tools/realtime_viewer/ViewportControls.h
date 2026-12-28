#pragma once

#include "WorkspaceUi.h"
#include <array>
#include <optional>
#include <string>

namespace viewer {
    enum class ViewImageMode {
        Rendered, MedianDepth, MedianDepthNormal, AdjointDerivative,
        VisibleNormal, MeanDepth, MeanDepthNormal, SurfaceOverlap,
        TransportScore, PositionPrimitiveScore,
        TargetLoss, DepthDistortion, IntraSlabDepth, IntraSlabRayDepth, TerminalTransmittance,
        SurfelDensity, PrimitiveAge, DensificationOrigin, FrontDepth, QuadraticMls, NormalLoss,
    };

    [[nodiscard]] constexpr bool isDepthOrNormalView(ViewImageMode mode) {
        return mode == ViewImageMode::MedianDepth || mode == ViewImageMode::MeanDepth ||
               mode == ViewImageMode::FrontDepth || mode == ViewImageMode::VisibleNormal ||
               mode == ViewImageMode::MedianDepthNormal || mode == ViewImageMode::MeanDepthNormal ||
               mode == ViewImageMode::DepthDistortion || mode == ViewImageMode::IntraSlabDepth ||
               mode == ViewImageMode::IntraSlabRayDepth || mode == ViewImageMode::NormalLoss;
    }

    struct ViewImageOption {
        ViewImageMode mode;
        const char* name;
        const char* compact = nullptr;
        const char* section = nullptr;
    };

    // Both selectors, number keys and +/- use this order.
    inline constexpr auto kViewImageModes = std::to_array<ViewImageOption>({
        {ViewImageMode::Rendered, "Primal Render"},
        {ViewImageMode::MedianDepth, "Median depth"},
        {ViewImageMode::MedianDepthNormal, "Median depth normal"},
        {ViewImageMode::AdjointDerivative, "Adjoint transport (signed)"},

        {ViewImageMode::VisibleNormal, "Surface normals", nullptr, "Geometry"},
        {ViewImageMode::MeanDepth, "Mean depth"},
        {ViewImageMode::MeanDepthNormal, "Mean depth normal"},
        {ViewImageMode::SurfaceOverlap, "Surface overlap (world space)", "Surface overlap"},

        {ViewImageMode::TransportScore, "Transport contribution score", nullptr, "Surfel scores"},
        {ViewImageMode::PositionPrimitiveScore, "Position primitive score (saved)", "Position primitive score"},

        {ViewImageMode::TargetLoss, "Target RGB loss (projected into 3D)", "Target RGB loss", "Losses"},
        {ViewImageMode::DepthDistortion, "Depth distortion"},
        {ViewImageMode::IntraSlabDepth, "Intra-slab depth (plane distance)", "Intra-slab plane distance"},
        {ViewImageMode::IntraSlabRayDepth, "Intra-slab depth (mean ray depth)", "Intra-slab ray depth"},
        {ViewImageMode::TerminalTransmittance, "Terminal transmittance loss"},
        {ViewImageMode::NormalLoss, "Normal consistency loss", "Normal loss"},

        {ViewImageMode::SurfelDensity, "Surfel density (projected centers)", "Surfel density", "Surfel properties"},
        {ViewImageMode::PrimitiveAge, "Primitive age"},
        {ViewImageMode::DensificationOrigin, "Densification split origin"},
        {ViewImageMode::FrontDepth, "Front depth (35% / 65%)", nullptr, "Depth comparison"},
        {ViewImageMode::QuadraticMls, "Quadratic MLS loss", nullptr, "Local surface fit"},
    });

    [[nodiscard]] constexpr std::size_t viewImageModeIndex(ViewImageMode mode) {
        for (std::size_t i = 0; i < kViewImageModes.size(); ++i)
            if (kViewImageModes[i].mode == mode) return i;
        return 0;
    }

    inline std::optional<ViewImageMode> drawViewSelector(const char* id, ViewImageMode mode, bool shadingOverride = false) {
        const auto index = viewImageModeIndex(mode);
        const auto& current = kViewImageModes[index];
        const auto preview = shadingOverride ? "Diagnostics" :
            std::to_string(index + 1) + "  " + (current.compact ? current.compact : current.name);
        std::optional<ViewImageMode> choice;
        if (ImGui::BeginCombo(id, preview.c_str(), ImGuiComboFlags_HeightLargest)) {
            const float nameX = ImGui::GetCursorPosX() + ImGui::CalcTextSize("00").x + ImGui::GetStyle().ItemSpacing.x;
            for (std::size_t i = 0; i < kViewImageModes.size(); ++i) {
                const auto& option = kViewImageModes[i];
                if (option.section) {
                    ImGui::PushStyleColor(ImGuiCol_Text, ui::muted);
                    ImGui::SeparatorText(option.section);
                    ImGui::PopStyleColor();
                }
                const bool selected = !shadingOverride && i == index;
                ImGui::PushStyleColor(ImGuiCol_Text, selected ? ui::accent : ui::muted);
                if (ImGui::Selectable(std::to_string(i + 1).c_str(), selected)) choice = option.mode;
                ImGui::PopStyleColor();
                if (selected) ImGui::SetItemDefaultFocus();
                ImGui::SameLine(nameX);
                ImGui::TextUnformatted(option.name);
            }
            ImGui::EndCombo();
        } else if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("%s\n1–9 and 0 select the first ten views. Use + or - to cycle.",
                              shadingOverride ? "Select a numbered view to leave the shading preview." : current.name);
        }
        return choice;
    }

    inline bool drawPreviewControls(bool& autoRender) {
        ImGui::Checkbox("Auto preview", &autoRender);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            ImGui::SetTooltip("Refresh the preview when the camera or settings change");
        ImGui::SameLine(0.f, ImGui::GetStyle().ItemInnerSpacing.x);
        const float side = ImGui::GetFrameHeight();
        return ui::iconButton("Refresh preview", ui::Icon::Refresh, false, ImVec2(side, side));
    }
}
