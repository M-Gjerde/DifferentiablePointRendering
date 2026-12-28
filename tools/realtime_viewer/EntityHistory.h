#pragma once

#include "GltfView.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace viewer {
    inline std::function<void()> rememberEnvironment(GltfView& gltf, const std::shared_ptr<Pale::Scene>& scene) {
        return [&gltf, scene, map = gltf.environment, strength = gltf.environmentStrength]() mutable {
            std::swap(map, gltf.environment);
            std::swap(strength, gltf.environmentStrength);
            gltf.setEnvironment(scene, gltf.environment, gltf.environmentStrength);
        };
    }

    // History belongs to one scene. Entity handles and component references can
    // expire within that scene when an object is removed and later restored.
    inline std::function<void()> rememberPose(GltfView& gltf, Pale::Entity entity) {
        GltfView::MeshPose pose{entity.getComponent<Pale::TransformComponent>(),
                                entity.getComponent<Pale::MeshComponent>().primitiveTransform};
        return [&gltf, scene = entity.getScene(), name = entity.getName(), pose]() mutable {
            for (auto [id, mesh, transform, tag] : scene->getAllEntitiesWith<
                     Pale::MeshComponent, Pale::TransformComponent, Pale::TagComponent>().each()) {
                if (name != tag.tag) continue;
                std::swap(transform, pose.transform);
                std::swap(mesh.primitiveTransform, pose.primitiveTransform);
                return;
            }
            // Isolating surfels moves glTF receiver poses out of the scene.
            if (auto it = gltf.meshTransforms.find(name); it != gltf.meshTransforms.end())
                std::swap(it->second, pose);
        };
    }

    inline std::function<void()> rememberAreaLight(Pale::Entity entity, std::shared_ptr<Pale::Material> material) {
        return [scene = entity.getScene(), uuid = entity.getUUID(),
                pose = entity.getComponent<Pale::TransformComponent>(),
                light = entity.getComponent<Pale::AreaLightComponent>(),
                color = material ? material->baseColor : glm::vec3(0),
                power = material ? material->power : 0.f, material]() mutable {
            for (auto [id, key, transform, emitter] : scene->getAllEntitiesWith<
                     Pale::IDComponent, Pale::TransformComponent, Pale::AreaLightComponent>().each()) {
                if (key.ID != uuid) continue;
                std::swap(pose, transform);
                std::swap(light, emitter);
                if (material) {
                    std::swap(color, material->baseColor);
                    std::swap(power, material->power);
                }
                return;
            }
        };
    }

    namespace entity_history {
        struct Object {
            Pale::IDComponent key;
            std::string name;
            Pale::TransformComponent transform;

            explicit Object(Pale::Entity entity)
                : key(entity.getComponent<Pale::IDComponent>()), name(entity.getName()),
                  transform(entity.getComponent<Pale::TransformComponent>()) {}

            Pale::Entity restore(Pale::Scene& scene) const {
                auto entity = scene.createEntityWithUUID(key.ID, name);
                entity.getComponent<Pale::TransformComponent>() = transform;
                return entity;
            }
        };
    }

    inline std::function<void()> rememberCameras(Pale::Scene& scene) {
        struct Camera {
            entity_history::Object object;
            Pale::CameraComponent camera;
        };
        const auto capture = [&scene] {
            std::vector<Camera> result;
            for (auto id : scene.getAllEntitiesWith<Pale::TagComponent, Pale::CameraComponent, Pale::TransformComponent>()) {
                Pale::Entity entity(id, &scene);
                result.push_back({entity_history::Object(entity), entity.getComponent<Pale::CameraComponent>()});
            }
            return result;
        };
        return [&scene, capture, saved = capture()]() mutable {
            auto current = capture();
            for (auto [id, camera] : scene.getAllEntitiesWith<Pale::CameraComponent>().each())
                scene.destroyEntity({id, &scene});
            // EnTT iterates in reverse insertion order. Match SceneBuild's camera
            // slots even when removing a single camera shuffled the other slots.
            for (auto it = saved.rbegin(); it != saved.rend(); ++it)
                it->object.restore(scene).addComponent<Pale::CameraComponent>(it->camera);
            saved = std::move(current);
        };
    }

    // Called just before deleting the listed meshes. Keep shared geometry and
    // material handles so that other instances continue to share their edits.
    inline std::function<void()> rememberRemovedMeshes(GltfView& gltf, const std::vector<Pale::Entity>& removed) {
        if (removed.empty()) return [] {};
        struct Mesh {
            entity_history::Object object;
            Pale::MeshComponent mesh;
            std::optional<Pale::MaterialComponent> material;
            std::optional<Pale::AreaLightComponent> light;
            bool receiver;
        };
        std::vector<Mesh> saved;
        saved.reserve(removed.size());
        for (auto entity : removed) {
            const auto& mesh = entity.getComponent<Pale::MeshComponent>();
            const bool receiver = mesh.primitive && !gltf.emitters.contains(mesh.primitive.get());
            auto& item = saved.emplace_back(entity_history::Object(entity), mesh, std::nullopt, std::nullopt, receiver);
            if (entity.hasComponent<Pale::MaterialComponent>()) item.material = entity.getComponent<Pale::MaterialComponent>();
            if (entity.hasComponent<Pale::AreaLightComponent>()) item.light = entity.getComponent<Pale::AreaLightComponent>();
            if (receiver) gltf.removedReceivers.insert(item.object.name);
        }
        auto first = removed.front();
        return [&gltf, scene = first.getScene(), saved = std::move(saved), restore = true]() mutable {
            if (restore) {
                // A view change may have assigned a fresh ID to a shared glTF primitive.
                std::unordered_map<const Pale::pbr::Primitive*, Pale::AssetHandle> ids;
                for (auto [id, mesh] : scene->getAllEntitiesWith<Pale::MeshComponent>().each())
                    if (mesh.primitive) ids.emplace(mesh.primitive.get(), mesh.meshID);
                for (const auto& item : saved) {
                    if (item.receiver) {
                        gltf.removedReceivers.erase(item.object.name);
                        if (gltf.geometry == GeometryView::Surfels) {
                            gltf.meshTransforms[item.object.name] = {item.object.transform, item.mesh.primitiveTransform};
                            continue;
                        }
                    }
                    auto entity = item.object.restore(*scene);
                    auto& mesh = entity.addComponent<Pale::MeshComponent>(item.mesh);
                    if (mesh.primitive) mesh.meshID = ids.try_emplace(mesh.primitive.get(), mesh.meshID).first->second;
                    else if (!item.light && gltf.geometry == GeometryView::Surfels) mesh.visible = false;
                    if (item.material) entity.addComponent<Pale::MaterialComponent>(*item.material);
                    if (item.light) entity.addComponent<Pale::AreaLightComponent>(*item.light);
                }
            } else {
                std::unordered_set<std::string> receivers;
                std::unordered_set<std::uint64_t> ids;
                for (const auto& item : saved) {
                    if (item.receiver) {
                        gltf.removedReceivers.insert(item.object.name);
                        receivers.insert(item.object.name);
                    } else ids.insert(static_cast<std::uint64_t>(item.object.key.ID));
                }
                for (auto [id, mesh, tag, key] : scene->getAllEntitiesWith<
                         Pale::MeshComponent, Pale::TagComponent, Pale::IDComponent>().each())
                    if (ids.contains(static_cast<std::uint64_t>(key.ID)) ||
                        (mesh.primitive && receivers.contains(tag.tag))) scene->destroyEntity({id, scene});
            }
            restore = !restore;
        };
    }
}
