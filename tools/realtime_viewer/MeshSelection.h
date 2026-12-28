#pragma once

#include "Renderer/ViewportPick.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace viewer {
    // The map belongs to the displayed center rays, even during progressive
    // sampling or while another camera pose is being rendered.
    struct MeshSelectionMap {
        uint32_t width{}, height{};
        std::vector<uint32_t> instances;
        std::vector<std::string> names;
        std::vector<int> emitterIndices;
        // In combined view IDs are global and unfiltered. Only the first
        // editable cloud has a corresponding set of editor indices.
        uint32_t firstSurfel{}, surfelCount{};

        [[nodiscard]] uint32_t pixel(float u, float v) const {
            if (!(u >= 0.f && u < 1.f && v >= 0.f && v < 1.f) ||
                instances.size() != std::size_t(width) * height || instances.empty()) return UINT32_MAX;
            const auto x = std::min(uint32_t(u * width), width - 1);
            const auto y = std::min(uint32_t(v * height), height - 1);
            return instances[std::size_t(y) * width + x];
        }

        [[nodiscard]] int pickLight(float u, float v) const {
            const auto id = pixel(u, v);
            const auto index = id & ~Pale::viewportSurfelBit;
            return id != UINT32_MAX && (id & Pale::viewportSurfelBit) && index < emitterIndices.size()
                ? emitterIndices[index] : -1;
        }

        [[nodiscard]] int pickSurfel(float u, float v) const {
            const auto id = pixel(u, v);
            if (id == UINT32_MAX || !(id & Pale::viewportSurfelBit)) return -1;
            const auto index = (id & ~Pale::viewportSurfelBit) - firstSurfel;
            return index < surfelCount ? static_cast<int>(index) : -1;
        }

        [[nodiscard]] uint32_t pick(float u, float v) const {
            const auto id = pixel(u, v);
            return id < names.size() && !names[id].empty() ? id : UINT32_MAX;
        }

        [[nodiscard]] uint32_t find(const std::string& name) const {
            if (name.empty()) return UINT32_MAX;
            const auto it = std::find(names.begin(), names.end(), name);
            return it == names.end() ? UINT32_MAX : uint32_t(it - names.begin());
        }

        // Two pixels straddle the visible silhouette. A dark outer edge keeps
        // the yellow legible against bright materials and the viewport grid.
        [[nodiscard]] std::vector<uint8_t> outline(uint32_t selected) const {
            if (selected >= names.size() || names[selected].empty() || instances.size() != std::size_t(width) * height) return {};
            std::vector<uint8_t> rgba(instances.size() * 4u, 0);
            const auto edge = [&](std::size_t i, bool yellow) {
                auto* color = rgba.data() + 4 * i;
                if (!yellow && color[3]) return;
                color[0] = yellow ? 255 : 32;
                color[1] = yellow ? 214 : 24;
                color[2] = yellow ? 32 : 4;
                color[3] = yellow ? 255 : 175;
            };
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = 0, i = y * width; x < width; ++x, ++i) {
                    if (instances[i] != selected) continue;
                    const auto boundary = [&](std::size_t neighbor, bool hasOuter) {
                        if (instances[neighbor] == selected) return;
                        edge(i, true);
                        edge(neighbor, true);
                        if (hasOuter) edge(2 * neighbor - i, false);
                    };
                    if (x) boundary(i - 1, x > 1);
                    if (x + 1 < width) boundary(i + 1, x + 2 < width);
                    if (y) boundary(i - width, y > 1);
                    if (y + 1 < height) boundary(i + width, y + 2 < height);
                }
            }
            return rgba;
        }
    };
}
