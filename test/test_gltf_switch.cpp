// Standalone scene-switch regression. Pass the horse run, its mesh directory
// or reconstruction.glb for the real-data check. --device also reads back SYCL buffers.
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <sycl/sycl.hpp>
#include <spdlog/spdlog.h>
#include "Renderer/GPUDataStructures.h"
#include "Renderer/Kernels/KernelHelpers.h"
#include "Renderer/Kernels/PrimalKernels.h"
#include "tools/realtime_viewer/OptimizationSnapshots.h"
#include "tools/realtime_viewer/MeshSelection.h"

import Pale.Assets;
import Pale.Assets.Core;
import Pale.Log;
import Pale.Render.SceneBuild;
import Pale.Render.SceneUpload;
import Pale.Render.Sensors;
import Pale.Scene;
import Pale.Scene.Components;
import Pale.SceneSerializer;

#include "tools/realtime_viewer/GltfView.h"

namespace {
    using namespace Pale;
    using Build = SceneBuild::BuildProducts;
    namespace fs = std::filesystem;

    #define CHECK(expr) do { if (!(expr)) throw std::runtime_error("Check failed: " #expr); } while (false)

    void checkCamera(const CameraGPU &a, const CameraGPU &b) {
        CHECK(a.width == b.width && a.height == b.height && a.orthographic == b.orthographic);
        CHECK(a.hasPinholeIntrinsics == b.hasPinholeIntrinsics);
        CHECK(a.fx == b.fx && a.fy == b.fy && a.cx == b.cx && a.cy == b.cy);
        CHECK(a.pos == b.pos && a.forward == b.forward && std::strcmp(a.name, b.name) == 0);
        CHECK(std::memcmp(&a.invView, &b.invView, sizeof(a.invView)) == 0);
        CHECK(std::memcmp(&a.proj, &b.proj, sizeof(a.proj)) == 0);
    }

    float3 lightVertex(const Build &data, const GPULightRecord &light, uint32_t index, int corner) {
        const auto &tri = data.triangles[data.emissiveTriangles[light.triangleOffset + index].globalTriangleIndex];
        const auto &v = data.vertices[corner == 0 ? tri.v0 : corner == 1 ? tri.v1 : tri.v2];
        return toWorldPoint(v.pos, data.transforms[light.transformIndex]);
    }

    void checkHorseRig(const Build &s, const Build &m) {
        CHECK(s.cameraGPUs.size() == 16 && s.lights.size() == 3);
        CHECK(m.cameraGPUs.size() == s.cameraGPUs.size() && m.lights.size() == s.lights.size());
        CHECK(s.pbrLights.empty() && m.pbrLights.empty());
        CHECK(s.pbrEnvironmentIntensity == 0.f && m.pbrEnvironmentIntensity == 0.f);
        for (size_t i = 0; i < s.cameraGPUs.size(); ++i)
            checkCamera(s.cameraGPUs[i], m.cameraGPUs[i]);
        for (size_t i = 0; i < s.lights.size(); ++i) {
            const auto &a = s.lights[i], &b = m.lights[i];
            CHECK(a.lightType == LightType::Mesh && b.lightType == LightType::Mesh);
            CHECK(a.radiance == b.radiance && a.totalAreaWorld == b.totalAreaWorld);
            CHECK(a.twoSided == b.twoSided && a.triangleCount == b.triangleCount);
            for (uint32_t j = 0; j < a.triangleCount; ++j)
                for (int k = 0; k < 3; ++k)
                    CHECK(lightVertex(s, a, j, k) == lightVertex(m, b, j, k));
        }
    }

    std::vector<float4> render(sycl::queue queue, GPUSceneBuffers gpu, CameraGPU camera,
                               pbr::Display mode = pbr::Display::Rendered, viewer::MeshSelectionMap* selection = nullptr) {
        Build film;
        film.cameraGPUs.push_back(camera);
        RenderPackage package{queue};
        package.scene = gpu;
        package.settings.emitterSamples = 2;
        package.sensors = makeSensorsForScene(queue, film, false, false, false);
        CHECK(package.sensors.size() == 1);
        package.numSensors = 1;
        package.cameraArguments = sycl::malloc_device<CameraGatherArguments>(1, queue);
        CHECK(package.cameraArguments);
        std::vector<float4> pixels(size_t(camera.width) * camera.height);
        auto& sensor = package.sensors[0];
        const bool diagnostic = mode != pbr::Display::Rendered;
        if (diagnostic) {
            package.settings.meshDisplay = mode;
            package.settings.computeSurfaceDiagnostics = true;
            package.settings.emitterSamples = 0;
        }
        if (selection) {
            sensor.meshInstanceIndexBuffer = sycl::malloc_device<uint32_t>(pixels.size(), queue);
            CHECK(sensor.meshInstanceIndexBuffer);
        }
        launchCameraGatherKernel(package, 0, diagnostic);
        if (selection) {
            selection->instances.resize(pixels.size());
            queue.memcpy(selection->instances.data(), sensor.meshInstanceIndexBuffer, pixels.size() * sizeof(uint32_t)).wait_and_throw();
        }
        queue.memcpy(pixels.data(), package.sensors[0].framebuffer, pixels.size() * sizeof(float4)).wait_and_throw();
        sycl::free(package.cameraArguments, queue);
        freeSensorsForScene(queue, package.sensors);
        return pixels;
    }

    void compareHorseFrames(const std::vector<float4> &surfels, const std::vector<float4> &mesh) {
        CHECK(surfels.size() == mesh.size() && !surfels.empty());
        size_t overlap = 0, covered = 0, lit = 0;
        for (size_t i = 0; i < surfels.size(); ++i) {
            const auto &a = surfels[i], &b = mesh[i];
            for (int c = 0; c < 4; ++c) CHECK(std::isfinite(a[c]) && std::isfinite(b[c]));
            covered += a.w() > .5f || b.w() > .5f;
            overlap += a.w() > .5f && b.w() > .5f;
            lit += a.x() + a.y() + a.z() > 0.f && b.x() + b.y() + b.z() > 0.f;
        }
        CHECK(covered > surfels.size() / 10 && lit > covered / 4);
        const auto iou = double(overlap) / covered;
        std::cout << "Horse silhouette IoU " << iou << " with " << lit << " jointly lit pixels.\n";
        CHECK(iou > .9);
    }

    void checkUpload(const Build &surfels, const Build &mesh, bool checkFrames = false) {
        // The interactive viewer reports async errors and attempts recovery.
        // For this check an asynchronous kernel failure must fail the test.
        sycl::queue queue{sycl::default_selector_v,
            [](sycl::exception_list errors) {
                for (auto error : errors) std::rethrow_exception(error);
            }, sycl::property_list{sycl::property::queue::in_order{}}};
        auto gpu = SceneUpload::allocateAndUpload(surfels, queue);
        std::vector<float4> surfelFrame;
        if (checkFrames) surfelFrame = render(queue, gpu, surfels.cameraGPUs.front());
        for (unsigned i = 0; i < 2; ++i) {
            SceneUpload::uploadOrReallocate(mesh, gpu, queue);
            CHECK(gpu.pointCount == mesh.points.size() && gpu.pbrVertices && gpu.pbrTextures && gpu.pbrMaterials);
            std::vector<uint32_t> texels(gpu.pbrTexelCount);
            queue.memcpy(texels.data(), gpu.pbrTexels, sizeof(uint32_t) * texels.size()).wait_and_throw();
            CHECK(texels == mesh.pbrTexels);
            if (!i) {
                const auto& camera = mesh.cameraGPUs.front();
                viewer::MeshSelectionMap map{camera.width, camera.height, {}, mesh.meshInstanceNames};
                const auto solid = render(queue, gpu, camera, pbr::Display::Solid, &map);
                std::vector<size_t> visible(map.names.size());
                size_t misses = 0;
                for (size_t j = 0; j < solid.size(); ++j) {
                    if (map.instances[j] == UINT32_MAX) { ++misses; continue; }
                    if (map.instances[j] & viewportSurfelBit) {
                        CHECK((map.instances[j] & ~viewportSurfelBit) < mesh.points.size());
                        CHECK(solid[j].x() > solid[j].y() && solid[j].y() > solid[j].z());
                        continue;
                    }
                    CHECK(map.instances[j] < map.names.size());
                    ++visible[map.instances[j]];
                    CHECK(solid[j].x() > 0 && solid[j].x() == solid[j].y() && solid[j].w() > 0);
                }
                CHECK(misses > 0 && misses < solid.size());
                if (!checkFrames) {
                    CHECK(visible.size() == 2 && visible[0] && visible[1]);
                    CHECK(map.names[0] != map.names[1]);
                    const auto left = map.pick(.125f, .55f), right = map.pick(.725f, .55f);
                    CHECK(left < 2 && right < 2 && left != right);
                    CHECK(map.pick(.5f, .5f) == UINT32_MAX);
                    CHECK(map.pickLight(.5f, .5f) == -1);
                    map.emitterIndices = {1}; // The non-emissive first point was filtered out.
                    CHECK(map.pickLight(.5f, .5f) == 1 && map.pickLight(.125f, .55f) == -1);
                    auto other = map;
                    for (auto mode : {pbr::Display::Rendered, pbr::Display::Normal, pbr::Display::GeometricNormal}) {
                        const auto image = render(queue, gpu, camera, mode, &other);
                        CHECK(map.instances == other.instances);
                        if (mode == pbr::Display::Rendered) continue;
                        const auto& n = image[55 * camera.width + 12];
                        CHECK(n.x() == .5f && n.y() == .5f && n.z() == 1.f);
                    }
                }
            }
            if (checkFrames && !i) compareHorseFrames(surfelFrame, render(queue, gpu, mesh.cameraGPUs.front()));
            SceneUpload::uploadOrReallocate(surfels, gpu, queue);
            CHECK(!gpu.pbrMaterials && !gpu.pbrTextures && !gpu.pbrVertices && !gpu.pbrTexels);
            CHECK(gpu.pointCount == surfels.points.size());
        }
        SceneUpload::freeBuffers(gpu, queue);
        std::cout << "Passed two SYCL upload and texture readback round trips.\n";
    }

    void horse(const fs::path &file, bool device) {
        const auto glb = viewer::gltfPath(fs::absolute(file));
        const auto run = viewer::meshRunDirectory(glb);
        const auto drop = viewer::resolveFolderDrop(run);
        CHECK(drop.cloud == run / "points_final.ply" && drop.xml == run / "scene.xml");
        CHECK(drop.mesh == glb && viewer::pairedMesh(drop.cloud) == glb);
        AssetManager assets;
        assets.registerLoader<Mesh>(AssetType::Mesh, std::make_shared<AssimpMeshLoader>());
        assets.registerLoader<Material>(AssetType::Material, std::make_shared<YamlMaterialLoader>());
        assets.registerLoader<PointAsset>(AssetType::PointCloud, std::make_shared<PLYPointLoader>());
        AssetIndexFromRegistry index(assets.registry());
        AssetAccessFromManager access(assets);
        auto scene = std::make_shared<Scene>();
        SceneSerializer serializer(scene, index);
        CHECK(serializer.deserialize(drop.xml));
        auto &pc = scene->createEntity("RealtimePointCloud").addComponent<PointCloudComponent>();
        pc.pointCloudID = index.importPath(drop.cloud, AssetType::PointCloud);
        const auto surfels = SceneBuild::build(scene, access, {});
        CHECK(!surfels.points.empty() && surfels.pbrTextures.empty());
        auto view = viewer::GltfView::read(drop.mesh);
        CHECK(view.runDirectory() == run);
        view.attach(scene, access, true);
        CHECK(view.mesh && view.paired && view.lightSource == "Reconstruction");
        const auto mesh = SceneBuild::build(scene, access, {});
        checkHorseRig(surfels, mesh);
        CHECK(mesh.triangles.size() == surfels.triangles.size() + 717020);
        CHECK(mesh.points.empty() && mesh.pbrVertices.size() == mesh.vertices.size());
        CHECK(mesh.pbrMaterials.size() == 1 && mesh.pbrTextures.size() == 2);
        CHECK(mesh.pbrTexels.size() == 2 * 1024 * 1024);
        CHECK(mesh.pbrMaterials[0].baseColorTex.texture == 0 && mesh.pbrMaterials[0].metallicRoughnessTex.texture == 1);
        view.select(scene, false);
        const auto restored = SceneBuild::build(scene, access, {});
        checkHorseRig(restored, mesh);
        CHECK(restored.pbrMaterials.empty() && restored.points.size() == surfels.points.size());
        std::cout << "Verified " << surfels.points.size() << " surfels and " << view.triangles
                  << " receiver triangles. All 16 camera poses and intrinsics match. "
                  << "All three lights match in world geometry, sidedness and radiance.\n";
        if (device) checkUpload(restored, mesh, true);
    }

    struct TestAssets : IAssetAccess {
        std::shared_ptr<PointAsset> cloud = std::make_shared<PointAsset>();
        AssetPtr<Mesh> getMesh(AssetHandle) override { return {}; }
        AssetPtr<Material> getMaterial(AssetHandle) override { return {}; }
        AssetPtr<PointAsset> getPointCloud(AssetHandle) override { return cloud; }
    };

    void defaultMesh(bool device) {
        TestAssets assets;
        assets.cloud->points.emplace_back();
        auto scene = std::make_shared<Scene>();
        scene->createEntity("Empty cloud").addComponent<PointCloudComponent>();
        pbr::Scene rig;
        auto& camera = rig.cameras.emplace_back();
        camera.width = camera.height = 100;
        camera.fx = camera.fy = 120.f;
        camera.cx = camera.cy = 49.5f;
        camera.transform[3] = {0.f, 0.f, 5.f, 1.f};
        camera.znear = .01f;
        camera.zfar = 10.f;
        viewer::addGltfCameras(scene, rig);

        viewer::GltfView view;
        view.showLocalMesh(scene, assets);
        CHECK(view.mesh && view.defaultCube && view.path.empty() && view.paired);
        CHECK(view.triangles == 12 && view.channel == pbr::Display::Solid);
        const auto cube = view.model.instances.at(0).primitive;
        CHECK(cube->positions.size() == 24 && cube->vertices.size() == 24);
        for (size_t i = 0; i < cube->indices.size(); i += 3) {
            const auto a = cube->indices[i], b = cube->indices[i+1], c = cube->indices[i+2];
            const auto normal = glm::normalize(glm::cross(cube->positions[b] - cube->positions[a],
                                                          cube->positions[c] - cube->positions[a]));
            CHECK(normal == cube->normals[a] && glm::dot(normal, cube->positions[a]) == .75f);
        }
        auto mesh = SceneBuild::build(scene, assets, {});
        CHECK(mesh.triangles.size() == 12 && mesh.meshInstanceNames.at(0) == "Cube" && !mesh.pbrLights.empty());
        if (device) {
            sycl::queue queue{sycl::default_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
            auto gpu = SceneUpload::allocateAndUpload(mesh, queue);
            viewer::MeshSelectionMap map{100, 100, {}, mesh.meshInstanceNames};
            const auto solid = render(queue, gpu, mesh.cameraGPUs.at(0), pbr::Display::Solid, &map);
            CHECK(map.pick(.45f, .5f) == 0 && map.pick(.05f, .05f) == UINT32_MAX);
            CHECK(solid[5045].x() > 0.f && solid[5045].w() == 1.f);
            auto clayMap = map;
            const auto clay = render(queue, gpu, mesh.cameraGPUs.at(0), pbr::Display::Clay, &clayMap);
            CHECK(clayMap.instances == map.instances);
            for (size_t i = 0; i < clay.size(); ++i) {
                CHECK(clay[i].w() == solid[i].w());
                if (solid[i].w() > 0.f)
                    CHECK(clay[i].x() > clay[i].y() && clay[i].y() > clay[i].z() && clay[i].z() > 0.f);
                else CHECK(clay[i].x() == 0.f && clay[i].y() == 0.f && clay[i].z() == 0.f);
            }
            // The fast path must move both the ray hits and the pick IDs without
            // rebuilding or re-uploading the bottom-level geometry.
            for (auto [id, m, transform] : scene->getAllEntitiesWith<MeshComponent, TransformComponent>().each()) {
                transform.translation = {1.25f, 0.f, 0.f};
                transform.setRotationEuler({0.f, 0.f, 30.f});
                transform.scale = {.5f, .75f, .5f};
            }
            const auto rebuilt = SceneBuild::build(scene, assets, {});
            const auto* triangles = mesh.triangles.data();
            CHECK(!SceneBuild::updateMeshTransform(mesh, {}, "Missing", rebuilt.transforms.at(0)));
            CHECK(SceneBuild::updateMeshTransform(mesh, {}, "Cube", rebuilt.transforms.at(0)));
            CHECK(triangles == mesh.triangles.data() && mesh.diffuseSurfaceArea == rebuilt.diffuseSurfaceArea);
            CHECK(mesh.topLevelNodes.front().aabbMin == rebuilt.topLevelNodes.front().aabbMin);
            CHECK(mesh.topLevelNodes.front().aabbMax == rebuilt.topLevelNodes.front().aabbMax);
            SceneUpload::uploadOrReallocate(mesh, gpu, queue, true);
            render(queue, gpu, mesh.cameraGPUs.at(0), pbr::Display::Solid, &map);
            CHECK(map.pick(.45f, .5f) == UINT32_MAX && map.pick(.8f, .5f) == 0);
            SceneUpload::freeBuffers(gpu, queue);
        }
        cube->material->data.roughness = .25f;
        TransformComponent pose;
        pose.translation = {1.f, 2.f, -1.f};
        pose.setRotationEuler({0.f, 0.f, 45.f});
        pose.scale = {.5f, 1.5f, 2.f};
        for (auto [id, m, transform] : scene->getAllEntitiesWith<MeshComponent, TransformComponent>().each())
            transform = pose;
        view.showSurfels(scene, []() -> AssetHandle { throw std::runtime_error("Replaced an existing empty cloud"); });
        const auto empty = SceneBuild::build(scene, assets, {});
        CHECK(empty.triangles.empty() && empty.pbrLights.empty() && empty.points.empty());
        checkCamera(mesh.cameraGPUs.at(0), empty.cameraGPUs.at(0));
        view.showLocalMesh(scene, assets);
        CHECK(view.model.instances.at(0).primitive == cube);
        CHECK(view.originals.at(cube->material.get()).roughness == .5f && cube->material->data.roughness == .25f);
        CHECK(SceneBuild::build(scene, assets, {}).triangles.size() == 12);
        for (auto [id, m, transform] : scene->getAllEntitiesWith<MeshComponent, TransformComponent>().each())
            CHECK(transform.getTransform() == pose.getTransform());
        view.detach(scene);
        CHECK(!view.mesh && scene->getAllEntitiesWith<MeshComponent>().empty());

        // A geometry-only final PLY must switch like an exported GLB.
        auto fold = viewer::GltfView::read(fs::path(__FILE__).parent_path() / "fixtures/crease.ply");
        fold.attach(scene, assets, true);
        CHECK(fold.paired && fold.mesh && fold.triangles == 4);
        if (device) {
            sycl::queue queue{sycl::default_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
            const auto folded = SceneBuild::build(scene, assets, {});
            auto gpu = SceneUpload::allocateAndUpload(folded, queue);
            const auto clay = render(queue, gpu, folded.cameraGPUs.at(0), pbr::Display::Clay);
            SceneUpload::freeBuffers(gpu, queue);
            // Same normal across the right plate. Only the crease should darken.
            const auto red = [&](int x) { return clay[50 * camera.width + x].x(); };
            CHECK(red(51) > 0.f && red(51) < .99f * red(60));
            CHECK(std::abs(red(60) - red(70)) < 1e-4f);
        }
        fold.detach(scene);
        CHECK(scene->getAllEntitiesWith<MeshComponent>().empty());
        scene->createEntity("Existing PLY").addComponent<MeshComponent>();
        view.showLocalMesh(scene, assets);
        CHECK(view.mesh && !view.defaultCube && view.model.instances.empty());
    }

    void synthetic(bool device) {
        TestAssets assets;
        auto &cloud = assets.cloud->points.emplace_back();
        cloud.positions = {{0.f, 0.f, 0.f}, {1.5f, .5f, 1.f}};
        cloud.scales.resize(2, glm::vec2(.1f));
        cloud.quat.resize(2, glm::quat(1.f, 0.f, 0.f, 0.f));
        cloud.albedos.resize(2, glm::vec3(.5f));
        cloud.opacities.resize(2, 1.f);
        cloud.betas.resize(2, 0.f);
        cloud.powers = {0.f, 1.f};
        cloud.emission = {glm::vec3(0.f), glm::vec3(2.f)};

        auto scene = std::make_shared<Scene>();
        scene->createEntity("Receiver and lamp").addComponent<PointCloudComponent>();
        viewer::GltfView preview;
        preview.showLocalMesh(scene, assets);
        const auto local = SceneBuild::build(scene, assets, {});
        CHECK(local.triangles.size() == 12 && local.points.size() == 1 && local.pbrLights.empty());
        preview.showSurfels(scene, []() -> AssetHandle { throw std::runtime_error("Replaced a hidden cloud"); });
        CHECK(SceneBuild::build(scene, assets, {}).points.size() == 2);
        const auto previousCube = preview.model.instances.at(0).primitive;
        const auto checkpoint = fs::path(__FILE__).parent_path() / "fixtures/crease.ply";
        std::shared_ptr<const pbr::Primitive> lastMesh;
        for (int i = 0; i < 2; ++i) {
            preview.inspectTrainingMesh(scene, checkpoint);
            CHECK(preview.beforeTrainingMesh && preview.mesh && preview.paired && preview.channel == pbr::Display::Clay);
            CHECK(preview.model.instances.at(0).primitive != lastMesh);
            lastMesh = preview.model.instances.at(0).primitive;
            const auto inspecting = SceneBuild::build(scene, assets, {});
            CHECK(inspecting.triangles.size() == 4 && inspecting.points.size() == 1);
            preview.showSurfels(scene, []() -> AssetHandle { throw std::runtime_error("Lost training cloud"); });
            const auto back = SceneBuild::build(scene, assets, {});
            CHECK(!preview.mesh && !preview.beforeTrainingMesh && preview.model.instances.at(0).primitive == previousCube);
            CHECK(back.points.size() == 2 && back.triangles.empty());
        }
        viewer::GltfView view;
        auto triangle = std::make_shared<pbr::Primitive>();
        triangle->positions = {{0,0,0}, {1,0,0}, {0,1,0}};
        triangle->normals.resize(3, glm::vec3(0,0,1));
        triangle->vertices.resize(3);
        triangle->indices = {0,1,2};
        triangle->material = std::make_shared<pbr::MaterialAsset>();
        auto &material = *triangle->material;
        material.data.baseColorTex.texture = material.data.metallicRoughnessTex.texture = 0;
        auto image = std::make_shared<pbr::Image>();
        image->width = image->height = 2;
        image->pixels = {0, 0xffffffff, 0, 0xffffffff};
        material.textures = std::make_shared<std::vector<pbr::TextureAsset>>();
        material.textures->push_back({image, {}});
        view.model.instances.push_back({"Shared", glm::mat4(1.f), triangle});
        auto copy = glm::mat4(1.f);
        copy[3].x = 2.f;
        view.model.instances.push_back({"Shared", copy, triangle});
        auto standalone = std::make_shared<Scene>();
        TestAssets scratch;
        scratch.cloud->points.emplace_back();
        viewer::GltfView single;
        single.model = view.model;
        single.attach(standalone, scratch, false);
        CHECK(!single.paired && single.mesh);
        int created = 0;
        const auto createCloud = [&] { ++created; return AssetHandle{}; };
        int moved = 0;
        for (auto [id, m, pose] : standalone->getAllEntitiesWith<MeshComponent, TransformComponent>().each()) {
            CHECK(m.primitiveTransform[3] == glm::vec4(0.f, 0.f, 0.f, 1.f));
            if (pose.translation.x != 2.f) continue;
            pose.setRotationEuler({0.f, 90.f, 0.f});
            pose.scale = glm::vec3(.5f);
            CHECK(glm::vec3((pose.getTransform() * m.primitiveTransform)[3]) == glm::vec3(2.f, 0.f, 0.f));
            ++moved;
        }
        CHECK(moved == 1);
        single.showSurfels(standalone, createCloud);
        CHECK(!single.mesh && standalone->getAllEntitiesWith<MeshComponent>().empty());
        CHECK(created == 1 && SceneBuild::build(standalone, scratch, {}).points.empty());
        scratch.cloud->points.front() = cloud;
        scratch.cloud->points.front().positions[0][0] = -2.25f;
        single.select(standalone, true);
        CHECK(single.mesh && SceneBuild::build(standalone, scratch, {}).triangles.size() == 1);
        for (auto [id, m, pose] : standalone->getAllEntitiesWith<MeshComponent, TransformComponent>().each())
            CHECK(pose.scale == glm::vec3(pose.translation.x == 2.f ? .5f : 1.f));
        single.showSurfels(standalone, createCloud);
        const auto edited = SceneBuild::build(standalone, scratch, {});
        CHECK(created == 1 && edited.points.size() == 2);
        CHECK(edited.points[0].position[0] == -2.25f || edited.points[1].position[0] == -2.25f);
        auto &camera = view.model.cameras.emplace_back();
        camera.width = camera.height = 100;
        camera.fx = camera.fy = 120.f;
        camera.cx = camera.cy = 49.5f;
        camera.transform[3] = {1.5f, .5f, 4.f, 1.f};
        camera.znear = .01f;
        camera.zfar = 10.f;
        view.attach(scene, assets, true);
        const auto mesh = SceneBuild::build(scene, assets, {});
        CHECK(mesh.points.size() == 1 && mesh.points[0].isEmissive());
        CHECK(mesh.instances.size() == 3 && mesh.meshRanges.size() == 1);
        CHECK(mesh.pbrMaterials.size() == 1 && mesh.pbrTextures.size() == 2 && mesh.pbrTexels.size() == 10);
        // Equal black/white coverage yields 188 in sRGB and 128 as linear data.
        CHECK(mesh.pbrTexels[4] == 0x80bcbcbcu && mesh.pbrTexels[9] == 0x80808080u);
        CHECK(mesh.cameraGPUs.size() == 1 && mesh.cameraGPUs[0].fx == camera.fx && mesh.cameraGPUs[0].cx == camera.cx);
        view.select(scene, false);
        const auto surfels = SceneBuild::build(scene, assets, {});
        CHECK(surfels.points.size() == 2 && surfels.triangles.empty() && surfels.cameraGPUs.size() == 1);
        CHECK(surfels.lights.size() == 1 && mesh.lights.size() == 1);
        const auto &lamp = surfels.points.at(surfels.lights[0].primitiveIndex);
        CHECK(lamp.position == mesh.points[0].position && lamp.emission == mesh.points[0].emission);
        checkCamera(surfels.cameraGPUs[0], mesh.cameraGPUs[0]);
        view.select(scene, true);
        view.select(scene, true);
        CHECK(SceneBuild::build(scene, assets, {}).instances.size() == mesh.instances.size());
        if (device) checkUpload(surfels, mesh);
        // A generic emissive glTF primitive stays visible and illuminates both
        // representations when no native lamps are available.
        cloud.powers[1] = 0.f;
        cloud.emission[1] = glm::vec3(0.f);
        auto noRig = std::make_shared<Scene>();
        noRig->createEntity("Unlit cloud").addComponent<PointCloudComponent>();
        viewer::GltfView fallback;
        fallback.addStudio(noRig);
        const auto studio = SceneBuild::build(noRig, assets, {});
        CHECK(!studio.pbrLights.empty() && !studio.points.empty());
        viewer::GltfView attached;
        attached.model = view.model;
        attached.attach(noRig, assets, true);
        CHECK(SceneBuild::build(noRig, assets, {}).pbrLights.size() == studio.pbrLights.size());
        attached.select(noRig, false);
        CHECK(SceneBuild::build(noRig, assets, {}).points.size() == studio.points.size());

        auto paired = std::make_shared<Scene>();
        paired->createEntity("Receiver").addComponent<PointCloudComponent>();
        viewer::GltfView imported;
        imported.model = view.model;
        auto emitter = std::make_shared<pbr::Primitive>(*triangle);
        emitter->material = std::make_shared<pbr::MaterialAsset>();
        emitter->material->data.emissive[0] = 1.f;
        imported.model.instances.push_back({"Light", copy, emitter});
        imported.attach(paired, assets, true);
        for (bool selectMesh : {true, false, true}) {
            imported.select(paired, selectMesh);
            const auto checked = SceneBuild::build(paired, assets, {});
            CHECK(checked.lights.size() == 1 && checked.lights.front().lightType == LightType::Mesh);
            CHECK(checked.meshRanges.size() == (selectMesh ? 2 : 1));
        }
        std::cout << "Synthetic glTF switch passed.\n";
    }
}

int main(int argc, char **argv) {
    Pale::Log::init(3);
    bool device = false;
    std::filesystem::path file;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--device") device = true;
        else file = argv[i];
    }
    defaultMesh(device);
    synthetic(device);
    if (!file.empty()) horse(file, device);
}
