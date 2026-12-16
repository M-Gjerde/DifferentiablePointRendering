#pragma once

#include "Asset/PbrScene.h"
#include "WorkspaceUi.h"
#include <iterator>
#include <limits>

namespace viewer {
    inline bool drawMeshTransform(auto& transform) {
        const auto axes = [](const char* label, auto& values, float step, float minimum) {
            ImGui::PushID(label);
            ImGui::TextDisabled("%s", label);
            constexpr const char* formats[] = {"X  %.3f", "Y  %.3f", "Z  %.3f"};
            const float width = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 2.f) / 3.f;
            bool changed = false;
            for (int axis = 0; axis < 3; ++axis) {
                if (axis) ImGui::SameLine();
                ImGui::PushID(axis);
                ImGui::SetNextItemWidth(width);
                changed |= ImGui::DragFloat("##value", &values[axis], step, minimum,
                    std::numeric_limits<float>::max(), formats[axis], ImGuiSliderFlags_AlwaysClamp);
                ImGui::PopID();
            }
            ImGui::PopID();
            return changed;
        };
        bool changed = axes("Location", transform.translation, .01f, std::numeric_limits<float>::lowest());
        auto rotation = transform.rotationEuler;
        if (axes("Rotation (degrees)", rotation, .25f, std::numeric_limits<float>::lowest())) {
            transform.setRotationEuler(rotation);
            changed = true;
        }
        changed |= axes("Scale", transform.scale, .01f, .001f);
        ImGui::TextDisabled("Drag or Ctrl-click to type");
        return changed;
    }

    // Keep edits on the shared, CPU-side material so every instance sees them
    // and resetting never requires reloading the scene or decoding its images.
    inline bool drawGltfMaterial(Pale::pbr::MaterialAsset& asset, const Pale::pbr::Material& original) {
        using Pale::pbr::Alpha;
        auto& m = asset.data;
        ImGui::PushID(&asset);
        ImGui::TextWrapped("%s", asset.name.empty() ? "Default glTF material" : asset.name.c_str());
        bool changed = false;
        const auto slider = [&](const char* label, float& value) {
            changed |= ui::property(label, [&] {
                return ImGui::SliderFloat("##value", &value, 0.f, 1.f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            });
        };
        const auto number = [&](const char* label, float& value, float minimum = 0.f) {
            changed |= ui::property(label, [&] {
                return ImGui::DragFloat("##value", &value, .01f * std::max(1.f, std::abs(value)),
                    minimum, std::numeric_limits<float>::max(), "%.5g", ImGuiSliderFlags_AlwaysClamp);
            });
        };

        struct Map { const char* label; const Pale::pbr::Slot& slot; };
        const Map maps[] = {
            {"Base color", m.baseColorTex}, {"Roughness G · Metal B", m.metallicRoughnessTex},
            {"Normal", m.normalTex}, {"Occlusion R", m.occlusionTex}, {"Emission", m.emissiveTex},
            {"Specular A", m.specularTex}, {"Specular color", m.specularColorTex},
            {"Clearcoat R", m.clearcoatTex}, {"Coat roughness G", m.clearcoatRoughnessTex},
            {"Coat normal", m.clearcoatNormalTex}, {"Transmission R", m.transmissionTex},
            {"Thickness G", m.thicknessTex}, {"Sheen color", m.sheenColorTex},
            {"Sheen roughness A", m.sheenRoughnessTex}, {"Anisotropy", m.anisotropyTex}
        };
        const auto hasMap = [&](const Pale::pbr::Slot& slot) {
            return asset.textures && slot.texture < asset.textures->size() && (*asset.textures)[slot.texture].image;
        };
        const bool textured = std::any_of(std::begin(maps), std::end(maps), [&](const Map& map) {
            return hasMap(map.slot);
        });
        if (textured)
            changed |= ImGui::Checkbox("Enable textures", &m.texturesEnabled);
        changed |= ui::color3("Base color", m.baseColor);
        ImGui::BeginDisabled(m.unlit);
        slider("Metallic", m.metallic);
        slider("Roughness", m.roughness);
        if (hasMap(m.normalTex))
            number("Normal scale", m.normalScale, -std::numeric_limits<float>::max());
        if (hasMap(m.occlusionTex)) slider("Occlusion", m.occlusionStrength);
        slider("Specular", m.specular);
        changed |= ui::color3("Specular tint", m.specularColor);
        number("IOR", m.ior, 1.f);
        changed |= ui::color3("Emission", m.emissive);
        number("Strength", m.emissiveStrength);
        ImGui::EndDisabled();
        changed |= ui::property("Alpha mode", [&] {
            int mode = static_cast<int>(m.alphaMode);
            if (!ImGui::Combo("##mode", &mode, "Opaque\0Mask\0Blend\0")) return false;
            m.alphaMode = static_cast<Alpha>(mode);
            return true;
        });
        if (m.alphaMode != Alpha::Opaque) slider("Alpha", m.baseColor[3]);
        if (m.alphaMode == Alpha::Mask) slider("Cutoff", m.alphaCutoff);
        changed |= ImGui::Checkbox("Double-sided", &m.doubleSided);
        if (ImGui::GetContentRegionAvail().x > 215.f) ImGui::SameLine();
        changed |= ImGui::Checkbox("Unlit", &m.unlit);
        if (ImGui::Button("Reset material overrides", ImVec2(-1, 0))) {
            m = original;
            changed = true;
        }

        if (textured && ui::section("Texture maps", ImGuiTreeNodeFlags_DefaultOpen)) {
            for (const auto& [label, slot] : maps) {
                if (!hasMap(slot)) continue;
                const auto& image = *(*asset.textures)[slot.texture].image;
                ImGui::TextWrapped("%s", label);
                ImGui::PushStyleColor(ImGuiCol_Text, ui::muted);
                ImGui::TextWrapped("%s · %u × %u · UV%u", image.name.empty() ? "Embedded image" : image.name.c_str(),
                                   image.width, image.height, slot.texCoord);
                ImGui::PopStyleColor();
            }
        }
        if (!m.unlit && ui::section("Material extensions")) {
            slider("Clearcoat", m.clearcoat);
            slider("Coat roughness", m.clearcoatRoughness);
            if (hasMap(m.clearcoatNormalTex))
                number("Coat normal scale", m.clearcoatNormalScale, -std::numeric_limits<float>::max());
            slider("Transmission", m.transmission);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Use Path tracing or Hybrid to see transmitted light.");
            number("Thickness", m.thickness);
            if (m.thickness > 0.f) {
                constexpr float unlimited = std::numeric_limits<float>::max();
                bool absorption = m.attenuationDistance < unlimited;
                if (ImGui::Checkbox("Volume absorption", &absorption)) {
                    m.attenuationDistance = absorption ? m.thickness : unlimited;
                    changed = true;
                }
                if (absorption) {
                    number("Attenuation distance", m.attenuationDistance, 1.e-6f);
                    changed |= ui::color3("Attenuation color", m.attenuationColor);
                }
            }
            changed |= ui::color3("Sheen", m.sheenColor);
            slider("Sheen roughness", m.sheenRoughness);
            slider("Anisotropy", m.anisotropy);
            changed |= ui::property("Rotation", [&] {
                return ImGui::SliderAngle("##rotation", &m.anisotropyRotation);
            });
        }
        ImGui::PopID();
        return changed;
    }
}
