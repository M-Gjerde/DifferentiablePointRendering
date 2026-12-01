#pragma once

#include "ViewportPicking.h"
#include "WorkspaceUi.h"

namespace viewer {
    struct CameraGizmo {
        std::string name;
        std::array<glm::vec3, 6> vertices;  // Lens, four image corners, top indicator.
    };

    inline CameraGizmo makeCameraGizmo(const Pale::CameraGPU& camera, float length) {
        auto world = [&](float x, float y, float z) {
            const auto v = camera.invView * Pale::float4{x,y,z,1.f};
            return glm::vec3(v.x(),v.y(),v.z());
        };
        const float width = std::max(1u,camera.width), height = std::max(1u,camera.height);
        const float focal = .5f*height/std::tan(.5f*glm::radians(camera.fovy));
        const bool calibrated = camera.hasPinholeIntrinsics && camera.fx > 0 && camera.fy > 0;
        const float fx = calibrated ? camera.fx : focal, fy = calibrated ? camera.fy : focal;
        const float cx = calibrated ? camera.cx : .5f*width, cy = calibrated ? camera.cy : .5f*height;
        auto corner = [&](float px, float py) {
            if (camera.orthographic)
                return world((2*px/width-1-camera.proj.row[0][3])/camera.proj.row[0][0],
                             (1-2*py/height-camera.proj.row[1][3])/camera.proj.row[1][1], -length);
            return world(length*(px-cx)/fx, length*(cy-py)/fy, -length);
        };
        return {camera.name,{world(0,0,0),corner(0,0),corner(width,0),corner(width,height),
                             corner(0,height),corner(.5f*width,-.28f*height)}};
    }

    inline std::optional<int> drawCameraGizmos(const std::vector<CameraGizmo>& cameras, int viewingCamera,
            int activeCamera, const Pale::CameraGPU& view, ImVec2 origin, ImVec2 size, bool hoverable) {
        auto* draw = ImGui::GetWindowDrawList();
        draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
        const auto cursor = ImGui::GetMousePos();
        const glm::vec2 mouse{cursor.x,cursor.y};
        std::optional<int> hovered;
        float nearest = 7.f*7.f;
        for (int i=0; i<static_cast<int>(cameras.size()); ++i) {
            if (i == viewingCamera) continue;
            const auto& camera = cameras[i];
            // A free view can start at the stored camera's optical center.
            if (glm::distance(Pale::sycl2glm(view.pos),camera.vertices[0]) < 1.e-4f) continue;
            std::array<std::optional<glm::vec2>,6> screen;
            for (std::size_t j=0; j<screen.size(); ++j)
                screen[j] = projectViewportPoint(view,camera.vertices[j],{origin.x,origin.y},{size.x,size.y},false);
            const auto color = ImGui::GetColorU32(i == activeCamera ? ui::accent : ui::blue);
            constexpr int edges[][2] = {{0,1},{0,2},{0,3},{0,4},{1,2},{2,3},{3,4},{4,1},{1,5},{5,2}};
            for (const auto& edge : edges) {
                if (!screen[edge[0]] || !screen[edge[1]]) continue;
                const auto a = *screen[edge[0]], b = *screen[edge[1]];
                draw->AddLine({a.x,a.y},{b.x,b.y},color,1.6f);
                if (hoverable) {
                    const auto v = b-a;
                    const auto closest = a+v*std::clamp(glm::dot(mouse-a,v)/std::max(glm::dot(v,v),1.e-6f),0.f,1.f);
                    const float distance = glm::dot(mouse-closest,mouse-closest);
                    if (distance < nearest) { nearest=distance; hovered=i; }
                }
            }
        }
        draw->PopClipRect();
        if (hovered) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("%s\nClick to select camera", cameras[*hovered].name.c_str());
        }
        return hovered;
    }
}
