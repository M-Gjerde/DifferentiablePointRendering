#pragma once

#include "ViewportPicking.h"
#include "Renderer/SurfaceOverlap.h"
#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace viewer {
    inline void drawSurfelOutline(ImDrawList& draw, const Pale::CameraGPU& camera,
            ImVec2 origin, ImVec2 size, const Pale::SurfaceFootprint& footprint) {
        constexpr int segments = 96;
        constexpr ImU32 yellow = IM_COL32(255, 220, 40, 255);
        constexpr ImU32 border = IM_COL32(36, 27, 8, 205);
        std::array<ImVec2, segments + 1> points;
        int count = 0;
        glm::vec2 low(std::numeric_limits<float>::max()), high(-low);
        const auto stroke = [&](ImDrawFlags flags) {
            if (count < 2) return;
            draw.AddPolyline(points.data(), count, border, flags, 4.f);
            draw.AddPolyline(points.data(), count, yellow, flags, 2.f);
        };

        draw.PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
        for (int i = 0; i <= segments; ++i) {
            const float angle = 2.f * std::numbers::pi_v<float> * (i % segments) / segments;
            const auto world = footprint.center + std::cos(angle) * footprint.u + std::sin(angle) * footprint.v;
            const auto screen = projectViewportPoint(camera, world, {origin.x, origin.y}, {size.x, size.y}, false);
            if (screen) {
                points[count++] = {screen->x, screen->y};
                low = glm::min(low, *screen);
                high = glm::max(high, *screen);
            } else {
                // Break the contour where it passes behind the camera.
                stroke(ImDrawFlags_None);
                count = 0;
            }
        }
        if (count == segments + 1) {
            if (std::max(high.x - low.x, high.y - low.y) < 6.f) {
                const ImVec2 center{(low.x + high.x) * .5f, (low.y + high.y) * .5f};
                draw.AddCircle(center, 3.f, border, 16, 4.f);
                draw.AddCircle(center, 3.f, yellow, 16, 2.f);
            } else {
                --count; // The closed polyline supplies its own last edge.
                stroke(ImDrawFlags_Closed);
            }
        } else {
            stroke(ImDrawFlags_None);
        }
        draw.PopClipRect();
    }
}
