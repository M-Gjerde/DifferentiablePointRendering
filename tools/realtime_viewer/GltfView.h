#pragma once

#include "Asset/GltfSceneLoader.h"
#include "Asset/PbrEnvironment.h"
#include "GltfEntities.h"
#include "MeshPaths.h"
#include <unordered_set>

namespace viewer {
    template<class Component>
    void eraseGltfEntities(const std::shared_ptr<Pale::Scene>& scene, auto predicate) {
        std::vector<Pale::Entity> removed;
        for (auto [id, component] : scene->getAllEntitiesWith<Component>().each()) {
            Pale::Entity entity(id, scene.get());
            if (predicate(entity, component)) removed.push_back(entity);
        }
        for (auto entity : removed) scene->destroyEntity(entity);
    }

    struct GltfView {
        std::filesystem::path path;
        Pale::pbr::Scene model;
        std::unordered_map<const Pale::pbr::MaterialAsset*, Pale::pbr::Material> originals;
        std::unordered_set<const Pale::pbr::Primitive*> emitters;
        bool mesh = false, paired = false;
        glm::vec3 center{};
        float radius = 1.f;
        size_t triangles{};
        std::string lightSource;
        std::shared_ptr<Pale::pbr::Environment> environment;
        float environmentStrength = 1.f;

        static GltfView read(const std::filesystem::path& file) {
            GltfView result;
            result.path = file;
            result.model = Pale::pbr::loadScene(file);
            for (const auto& message : result.model.warnings) Pale::Log::PA_WARN("glTF: {}", message);
            const auto [low, high] = gltfBounds(result.model);
            result.center = .5f * (low + high);
            result.radius = std::max(.001f, glm::length(high - low) * .5f);
            for (const auto& instance : result.model.instances) {
                const auto& mat = instance.primitive->material;
                result.originals.emplace(mat.get(), mat->data);
                if (!instance.betaEmitter) result.triangles += instance.primitive->indices.size() / 3;
            }
            return result;
        }

        // Only PALE exports may implicitly pull in a neighboring reconstruction.
        std::filesystem::path runDirectory() const {
            return model.paleExport ? meshRunDirectory(path) : std::filesystem::path{};
        }

        // The camera entities, editable XML lamps and emitting PLY surfels stay
        // in one scene for the entire comparison. Only receiver geometry changes.
        void select(const std::shared_ptr<Pale::Scene>& scene, bool useMesh) {
            if (useMesh == mesh) return;
            if (!useMesh && !paired) throw std::runtime_error("No paired surfel cloud");
            if (useMesh) addGltfGeometry(scene, model, [&](const auto& instance) {
                return !emitters.contains(instance.primitive.get());
            });
            else eraseGltfEntities<Pale::MeshComponent>(scene, [&](auto, const auto& m) {
                return m.primitive && !emitters.contains(m.primitive.get());
            });
            for (auto [id, cloud] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each())
                cloud.emittersOnly = useMesh;
            mesh = useMesh;
        }

        void setEnvironment(const std::shared_ptr<Pale::Scene>& scene,
                            std::shared_ptr<Pale::pbr::Environment> map, float strength) {
            eraseGltfEntities<Pale::PbrEnvironmentComponent>(scene, [](auto, const auto&) { return true; });
            environment = std::move(map);
            environmentStrength = strength;
            if (strength > 0) {
                auto& env = scene->createEntity("Environment").addComponent<Pale::PbrEnvironmentComponent>();
                env.environment = environment;
                env.intensity = strength;
            }
        }

        void addStudio(const std::shared_ptr<Pale::Scene>& scene) {
            for (const auto& source : Pale::pbr::studioLights())
                scene->createEntity("Punctual light").addComponent<Pale::PbrLightComponent>().light = source;
            setEnvironment(scene, {}, .15f);
            lightSource = "Studio";
        }

        static bool hasSurfelLights(const std::shared_ptr<Pale::Scene>& scene, Pale::IAssetAccess& assets) {
            for (auto [id, pc] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) {
                const auto asset = assets.getPointCloud(pc.pointCloudID);
                if (!asset) continue;
                for (const auto& block : asset->points) {
                    if (std::any_of(block.powers.begin(), block.powers.end(), [](float power) { return power > 0; }))
                        return true;
                }
            }
            return false;
        }

        void attach(const std::shared_ptr<Pale::Scene>& scene, Pale::IAssetAccess& assets, bool comparing) {
            paired = !scene->getAllEntitiesWith<Pale::PointCloudComponent>().empty();
            const bool nativeEmitters = hasSurfelLights(scene, assets);
            // Classify once, so editing emission cannot turn an imported light
            // into a receiver or change which entities survive a toggle.
            bool embeddedLighting = !model.lights.empty();
            for (const auto& instance : model.instances) {
                const auto& m = instance.primitive->material->data;
                const bool emits = m.emissiveStrength > 0 &&
                    (m.emissive[0] > 0 || m.emissive[1] > 0 || m.emissive[2] > 0);
                if (instance.betaEmitter || emits) emitters.insert(instance.primitive.get());
                if (emits && !(instance.betaEmitter && nativeEmitters)) embeddedLighting = true;
            }
            if (!comparing) {
                // Pick the two categories independently. Avoid loading the XML
                // receiver geometry twice or summing two copies of a light rig.
                eraseGltfEntities<Pale::MeshComponent>(scene, [&](Pale::Entity e, const auto&) {
                    return embeddedLighting || !e.hasComponent<Pale::AreaLightComponent>();
                });
                if (!model.cameras.empty())
                    eraseGltfEntities<Pale::CameraComponent>(scene, [](auto, const auto&) { return true; });
            }
            if (scene->getAllEntitiesWith<Pale::CameraComponent>().empty()) addGltfCameras(scene, model);
            const bool xmlLights = !scene->getAllEntitiesWith<Pale::AreaLightComponent>().empty();
            const bool existingStudio = comparing && !scene->getAllEntitiesWith<Pale::PbrLightComponent>().empty();
            const bool useEmbedded = embeddedLighting && !(comparing && (xmlLights || nativeEmitters || existingStudio));
            if (useEmbedded) addGltfGeometry(scene, model, [&](const auto& instance) {
                return emitters.contains(instance.primitive.get()) && !(nativeEmitters && instance.betaEmitter);
            });
            const bool studio = !useEmbedded && !nativeEmitters && !xmlLights;
            if (studio && !existingStudio) addStudio(scene);
            if (useEmbedded) {
                for (const auto& source : model.lights)
                    scene->createEntity("Punctual light").addComponent<Pale::PbrLightComponent>().light = source;
            }
            lightSource = studio ? "Studio" : useEmbedded ? "glTF" : "Reconstruction";
            select(scene, true);
            Pale::Log::PA_INFO("glTF: {} receiver triangles, {} lighting, {}",
                triangles, lightSource, paired ? "paired with beta surfels" : "standalone");
        }

        void detach(const std::shared_ptr<Pale::Scene>& scene) {
            if (path.empty() && lightSource.empty()) return;
            eraseGltfEntities<Pale::MeshComponent>(scene, [](auto, const auto& m) { return bool(m.primitive); });
            eraseGltfEntities<Pale::PbrLightComponent>(scene, [](auto, const auto&) { return true; });
            eraseGltfEntities<Pale::PbrEnvironmentComponent>(scene, [](auto, const auto&) { return true; });
            for (auto [id, pc] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) pc.emittersOnly = false;
            *this = {};
        }
    };
}
