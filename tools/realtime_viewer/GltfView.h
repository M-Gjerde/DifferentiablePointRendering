#pragma once

#include "Asset/GltfSceneLoader.h"
#include "Asset/PbrEnvironment.h"
#include "GltfEntities.h"
#include "GeometryView.h"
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
        // Receiver entities are recreated when swapping the preview mesh.
        // Match by scene name so hidden objects survive the round trip.
        struct Visibility {
            std::unordered_set<std::string> hiddenMeshes, hiddenClouds;
            struct Block {
                std::size_t count;
                std::vector<std::uint8_t> hidden;
            };
            std::shared_ptr<Pale::PointAsset> editable;
            std::vector<Block> blocks;

            explicit Visibility(const std::shared_ptr<Pale::Scene>& scene, std::shared_ptr<Pale::PointAsset> cloud = {})
                : editable(std::move(cloud)) {
                for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each())
                    if (!mesh.visible) hiddenMeshes.insert(tag.tag);
                for (auto [id, cloud, tag] : scene->getAllEntitiesWith<Pale::PointCloudComponent, Pale::TagComponent>().each())
                    if (!cloud.visible) hiddenClouds.insert(tag.tag);
                if (editable)
                    for (const auto& block : editable->points)
                        blocks.push_back({block.positions.size(), block.hidden});
            }

            void restore(const std::shared_ptr<Pale::Scene>& scene) const {
                for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each())
                    mesh.visible = !hiddenMeshes.contains(tag.tag);
                for (auto [id, cloud, tag] : scene->getAllEntitiesWith<Pale::PointCloudComponent, Pale::TagComponent>().each())
                    cloud.visible = !hiddenClouds.contains(tag.tag);
                // A user may have edited the cloud during inspection. Never
                // apply the old mask to a differently sized set of vertices.
                if (editable && blocks.size() == editable->points.size())
                    for (std::size_t i = 0; i < blocks.size(); ++i)
                        if (auto& block = editable->points[i]; block.positions.size() == blocks[i].count)
                            block.hidden = blocks[i].hidden;
            }
        };

        std::filesystem::path path;
        Pale::pbr::Scene model;
        std::unordered_map<const Pale::pbr::MaterialAsset*, Pale::pbr::Material> originals;
        struct MeshPose {
            Pale::TransformComponent transform;
            glm::mat4 primitiveTransform;
        };
        std::unordered_map<std::string, MeshPose> meshTransforms;
        std::unordered_set<std::string> removedReceivers;
        std::unordered_set<const Pale::pbr::Primitive*> emitters;
        GeometryView geometry = GeometryView::Combined;
        bool paired = false;
        bool meshOnly() const { return geometry == GeometryView::Mesh; }
        Pale::pbr::Display channel = Pale::pbr::Display::Rendered;
        glm::vec3 center{};
        float radius = 1.f;
        size_t triangles{};
        std::string lightSource;
        std::shared_ptr<Pale::pbr::Environment> environment;
        float environmentStrength = 0.f;
        std::shared_ptr<const GltfView> beforeTrainingMesh;
        std::shared_ptr<const Visibility> previousVisibility;

        static GltfView read(const std::filesystem::path& file) {
            GltfView result;
            result.path = file;
            if (isPlyPath(file)) {
                // A completed extraction can lack a texture bake. Use the same
                // removable receiver geometry as a GLB for training previews.
                Pale::AssimpMeshLoader loader;
                auto mesh = loader.load({}, {.type = Pale::AssetType::Mesh, .path = file});
                if (!mesh) throw std::runtime_error("Could not read mesh " + file.string());
                for (auto& part : mesh->submeshes) {
                    if (part.indices.empty()) continue;
                    auto shape = std::make_shared<Pale::pbr::Primitive>();
                    shape->positions = std::move(part.positions);
                    shape->normals = std::move(part.normals);
                    shape->indices = std::move(part.indices);
                    shape->vertices.resize(shape->positions.size());
                    shape->material = std::make_shared<Pale::pbr::MaterialAsset>();
                    shape->material->data.metallic = 0.f;
                    result.model.instances.push_back({mesh->name, glm::mat4(1.f), shape});
                }
                if (result.model.instances.empty()) throw std::runtime_error("No triangles in " + file.string());
            } else result.model = Pale::pbr::loadScene(file);
            for (const auto& message : result.model.warnings) Pale::Log::PA_WARN("glTF: {}", message);
            result.describeModel();
            return result;
        }

        void describeModel() {
            const auto [low, high] = gltfBounds(model);
            center = .5f * (low + high);
            radius = std::max(.001f, glm::length(high - low) * .5f);
            originals.clear();
            triangles = 0;
            for (const auto& instance : model.instances) {
                const auto& mat = instance.primitive->material;
                originals.emplace(mat.get(), mat->data);
                if (!instance.betaEmitter) triangles += instance.primitive->indices.size() / 3;
            }
        }

        static constexpr float cubeHalfExtent = .75f;

        static Pale::pbr::Instance cube() {
            auto shape = std::make_shared<Pale::pbr::Primitive>();
            shape->material = std::make_shared<Pale::pbr::MaterialAsset>();
            shape->material->name = "Cube material";
            shape->material->data.metallic = 0.f;
            shape->material->data.roughness = .5f;
            // Separate vertices per face keep edges sharp and give each face a full UV square.
            const glm::mat3 axes(1.f);
            for (int axis = 0; axis < 3; ++axis) for (float sign : {-1.f, 1.f}) {
                const auto n = sign * axes[axis];
                const auto u = axes[(axis + 1) % 3], v = glm::cross(n, u);
                const auto base = static_cast<uint32_t>(shape->positions.size());
                for (const glm::vec2 uv : {glm::vec2{0,0}, {1,0}, {1,1}, {0,1}}) {
                    shape->positions.push_back(cubeHalfExtent * (n + (2.f * uv.x - 1.f) * u + (2.f * uv.y - 1.f) * v));
                    shape->normals.push_back(n);
                    auto& vertex = shape->vertices.emplace_back();
                    vertex.uv[0] = uv.x;
                    vertex.uv[1] = uv.y;
                }
                for (uint32_t corner : {0u, 1u, 2u, 0u, 2u, 3u}) shape->indices.push_back(base + corner);
            }
            return {"Cube", glm::mat4(1.f), shape};
        }

        // Standalone meshes can accept new surfels without a companion PLY.
        static void ensureCloud(const std::shared_ptr<Pale::Scene>& scene, auto createEmptyCloud) {
            if (!scene->getAllEntitiesWith<Pale::PointCloudComponent>().empty()) return;
            const auto handle = createEmptyCloud();
            scene->createEntity("RealtimePointCloud").addComponent<Pale::PointCloudComponent>().pointCloudID = handle;
        }

        static void hideSurfels(const std::shared_ptr<Pale::Scene>& scene) {
            for (auto [id, cloud] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each())
                cloud.visible = false;
        }

        // The published PLY can change under the same filename. Read it afresh
        // before touching the scene and keep the original rig and cloud in place.
        void inspectTrainingMesh(const std::shared_ptr<Pale::Scene>& scene, const std::filesystem::path& file,
                                 std::shared_ptr<const Visibility> visibility = {}) {
            auto preview = read(file);
            preview.channel = Pale::pbr::Display::Clay;
            preview.paired = !scene->getAllEntitiesWith<Pale::PointCloudComponent>().empty();
            preview.emitters = emitters;
            preview.lightSource = lightSource.empty() ? "Reconstruction" : lightSource;
            preview.previousVisibility = visibility ? std::move(visibility) : std::make_shared<Visibility>(scene);
            select(scene, GeometryView::Surfels);
            preview.beforeTrainingMesh = std::make_shared<GltfView>(std::move(*this));
            *this = std::move(preview);
            geometry = GeometryView::Surfels;
            select(scene, GeometryView::Combined);
            hideSurfels(scene);
        }

        void closeTrainingMesh(const std::shared_ptr<Pale::Scene>& scene) {
            if (!beforeTrainingMesh) return;
            select(scene, GeometryView::Surfels);
            auto prior = beforeTrainingMesh;
            auto visibility = std::move(previousVisibility);
            *this = *prior;
            select(scene, GeometryView::Combined);
            if (visibility) visibility->restore(scene);
        }

        // Only PALE exports may implicitly pull in a neighboring reconstruction.
        std::filesystem::path runDirectory() const {
            return model.paleExport ? meshRunDirectory(path) : std::filesystem::path{};
        }

        // Isolate receivers for headless comparisons and swap training meshes
        // without replacing the cameras, editable XML lamps or emitting surfels.
        void select(const std::shared_ptr<Pale::Scene>& scene, GeometryView target) {
            if (target == geometry) return;
            if (geometry == GeometryView::Surfels) {
                addGltfGeometry(scene, model, [&](const auto& instance) {
                    return !emitters.contains(instance.primitive.get());
                });
                // Assign all names first so deleting "Mesh" leaves "Mesh.2" intact.
                if (!removedReceivers.empty())
                    eraseGltfEntities<Pale::MeshComponent>(scene, [&](Pale::Entity entity, const auto& m) {
                        return m.primitive && !emitters.contains(m.primitive.get()) && removedReceivers.contains(entity.getName());
                    });
                for (auto [id, m, pose, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TransformComponent, Pale::TagComponent>().each()) {
                    if (!m.primitive || emitters.contains(m.primitive.get())) continue;
                    if (auto it = meshTransforms.find(tag.tag); it != meshTransforms.end()) {
                        pose = it->second.transform;
                        m.primitiveTransform = it->second.primitiveTransform;
                    }
                }
            } else if (target == GeometryView::Surfels) {
                eraseGltfEntities<Pale::MeshComponent>(scene, [&](Pale::Entity entity, const auto& m) {
                    if (!m.primitive || emitters.contains(m.primitive.get())) return false;
                    meshTransforms[entity.getComponent<Pale::TagComponent>().tag] =
                        {entity.getComponent<Pale::TransformComponent>(), m.primitiveTransform};
                    return true;
                });
            }
            const bool isolateMesh = target == GeometryView::Mesh;
            for (auto [id, m] : scene->getAllEntitiesWith<Pale::MeshComponent>().each())
                if (!m.primitive && !Pale::Entity(id, scene.get()).hasComponent<Pale::AreaLightComponent>())
                    m.visible = target != GeometryView::Surfels;
            for (auto [id, cloud] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each())
                cloud.emittersOnly = isolateMesh;
            geometry = target;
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

        void attach(const std::shared_ptr<Pale::Scene>& scene, Pale::IAssetAccess& assets, bool comparing,
                    GeometryView target = GeometryView::Combined) {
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
            geometry = GeometryView::Surfels;
            select(scene, target);
            Pale::Log::PA_INFO("glTF: {} receiver triangles, {} lighting, {}",
                triangles, lightSource, paired ? "paired with beta surfels" : "standalone");
        }

        void detach(const std::shared_ptr<Pale::Scene>& scene) {
            if (path.empty() && lightSource.empty()) {
                select(scene, GeometryView::Combined);
                *this = {};
                return;
            }
            eraseGltfEntities<Pale::MeshComponent>(scene, [](auto, const auto& m) { return bool(m.primitive); });
            for (auto [id, m] : scene->getAllEntitiesWith<Pale::MeshComponent>().each()) m.visible = true;
            eraseGltfEntities<Pale::PbrLightComponent>(scene, [](auto, const auto&) { return true; });
            eraseGltfEntities<Pale::PbrEnvironmentComponent>(scene, [](auto, const auto&) { return true; });
            for (auto [id, pc] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) pc.emittersOnly = false;
            *this = {};
        }
    };
}
