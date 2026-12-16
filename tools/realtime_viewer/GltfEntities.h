#pragma once

#include "Asset/PbrScene.h"
#include <glm/ext/matrix_clip_space.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace viewer {
    // The inspector selects meshes by tag. glTF permits unnamed nodes and
    // duplicate names, including several primitives belonging to one node.
    inline std::string gltfEntityName(std::unordered_map<std::string, size_t>& used, const std::string& base,
                                      size_t limit = std::string::npos) {
        std::string name = base.substr(0, limit);
        auto [it, fresh] = used.try_emplace(name, 1);
        if (fresh) return name;
        do {
            const auto suffix = "." + std::to_string(++it->second);
            name = base.substr(0, limit - suffix.size()) + suffix;
        } while (used.contains(name));
        used.emplace(name, 1);
        return name;
    }

    inline void addGltfGeometry(const std::shared_ptr<Pale::Scene>& scene, const Pale::pbr::Scene& model,
                                auto include) {
        std::unordered_map<const Pale::pbr::Primitive*, Pale::AssetHandle> ids;
        std::unordered_map<std::string, size_t> names;
        for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each()) {
            names.emplace(tag.tag, 1);
            if (mesh.primitive) ids.emplace(mesh.primitive.get(), mesh.meshID);
        }
        for (const auto& instance : model.instances) {
            if (!include(instance)) continue;
            auto entity = scene->createEntity(gltfEntityName(names, instance.name.empty() ? "Mesh" : instance.name));
            auto& mesh = entity.addComponent<Pale::MeshComponent>();
            // Share the BLAS, but give each instance its own editable transform.
            // Keep the imported linear part intact (including shear and reflections)
            // and rotate/scale around the node's origin, not the world origin.
            mesh.meshID = ids.try_emplace(instance.primitive.get(), mesh.meshID).first->second;
            mesh.primitive = instance.primitive;
            mesh.primitiveTransform = instance.transform;
            entity.getComponent<Pale::TransformComponent>().translation = glm::vec3(instance.transform[3]);
            mesh.primitiveTransform[3] = {0.f, 0.f, 0.f, 1.f};
        }
    }

    inline void addGltfCameras(const std::shared_ptr<Pale::Scene>& scene, const Pale::pbr::Scene& model) {
        constexpr auto maxName = sizeof(Pale::CameraGPU::name) - 1;
        std::unordered_map<std::string, size_t> names;
        for (auto [id, camera, tag] : scene->getAllEntitiesWith<Pale::CameraComponent, Pale::TagComponent>().each())
            names.emplace(tag.tag.substr(0, maxName), 1);

        for (const auto& src : model.cameras) {
            const auto name = gltfEntityName(names, src.name.empty() ? "Camera" : src.name, maxName);
            // A glTF camera has a field of view, but no standard pixel dimensions.
            // Preserve PALE's exact film and calibration when the export includes it.
            const bool film = src.width && src.height;
            const float aspect = src.orthographic ? src.xmag / src.ymag :
                src.aspect > 0.f ? src.aspect : film ? float(src.width) / src.height : 1.f;
            if (!(aspect > 0.f) || !std::isfinite(aspect))
                throw std::runtime_error("Invalid aspect ratio for glTF camera " + name);
            const float width = film ? float(src.width) : std::round(500.f * std::max(aspect, 1.f));
            const float height = film ? float(src.height) : std::round(500.f * std::max(1.f / aspect, 1.f));
            if (double(width) * height > std::numeric_limits<uint32_t>::max())
                throw std::runtime_error("glTF camera film exceeds the renderer pixel index range for " + name);

            // Camera nodes inherit their position and orientation, never scale.
            const glm::vec3 z = glm::normalize(glm::vec3(src.transform[2]));
            const auto x = glm::normalize(glm::cross(glm::vec3(src.transform[1]), z));
            if (!std::isfinite(x.x) || !std::isfinite(x.y) || !std::isfinite(x.z))
                throw std::runtime_error("Degenerate transform for glTF camera " + name);
            const glm::mat4 pose(glm::vec4(x, 0), glm::vec4(glm::cross(z, x), 0), glm::vec4(z, 0), src.transform[3]);
            auto entity = scene->createEntity(name);
            entity.getComponent<Pale::TransformComponent>().setTransform(pose);
            auto& camera = entity.addComponent<Pale::CameraComponent>();
            camera.camera.width = width;
            camera.camera.height = height;
            camera.primaryNearClip = src.znear;
            camera.useForAdjointPass = false;
            if (src.orthographic) {
                camera.projectionType = Pale::CameraComponent::Type::Orthographic;
                camera.camera.setProjectionMatrix(glm::orthoRH_ZO(-src.xmag, src.xmag, -src.ymag, src.ymag,
                                                                  src.znear, src.zfar));
                continue;
            }

            const bool calibrated = film && src.fx > 0.f && src.fy > 0.f;
            const float fy = calibrated ? src.fy : .5f * height / std::tan(.5f * src.yfov);
            const float fx = calibrated ? src.fx : fy * width / (height * aspect);
            const float cx = calibrated ? src.cx : .5f * width;
            const float cy = calibrated ? src.cy : .5f * height;
            camera.fovy = glm::degrees(2.f * std::atan(.5f * height / fy));
            camera.pinholeIntrinsics.isValid = true;
            camera.pinholeIntrinsics.fx = fx;
            camera.pinholeIntrinsics.fy = fy;
            camera.pinholeIntrinsics.cx = cx;
            camera.pinholeIntrinsics.cy = cy;
            camera.camera.setPinholeIntrinsics(fx, fy, cx, cy);
            camera.camera.setProjectionMatrix(glm::frustumRH_ZO(
                -cx * src.znear / fx, (width - cx) * src.znear / fx,
                (cy - height) * src.znear / fy, cy * src.znear / fy, src.znear, src.zfar));
        }
    }

    inline std::pair<glm::vec3, glm::vec3> gltfBounds(const Pale::pbr::Scene& model) {
        glm::vec3 lower(std::numeric_limits<float>::max()), upper(-lower);
        // Exclude the lighting rig from orbit framing. A luminous model may
        // itself be the only object in the file, so keep a fallback for it.
        for (bool includeEmitters : {false, true}) {
            for (const auto& instance : model.instances) {
                if (!includeEmitters) {
                    if (instance.betaEmitter) continue;
                    if (const auto& material = instance.primitive->material) {
                        const auto& m = material->data;
                        if (m.emissiveStrength > 0.f && (m.emissive[0] > 0.f || m.emissive[1] > 0.f || m.emissive[2] > 0.f))
                            continue;
                    }
                }
                for (const auto& position : instance.primitive->positions) {
                    const glm::vec3 p(instance.transform * glm::vec4(position, 1.f));
                    lower = glm::min(lower, p);
                    upper = glm::max(upper, p);
                }
            }
            if (lower.x <= upper.x) return {lower, upper};
        }
        return {glm::vec3(-.5f), glm::vec3(.5f)};
    }
}
