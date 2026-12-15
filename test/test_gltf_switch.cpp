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

    std::vector<float4> render(sycl::queue queue, GPUSceneBuffers gpu, CameraGPU camera) {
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
        launchCameraGatherKernel(package, 0);
        std::vector<float4> pixels(size_t(camera.width) * camera.height);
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

    void synthetic(bool device) {
        TestAssets assets;
        auto &cloud = assets.cloud->points.emplace_back();
        cloud.positions = {{0.f, 0.f, 0.f}, {1.f, 2.f, 3.f}};
        cloud.scales.resize(2, glm::vec2(.1f));
        cloud.quat.resize(2, glm::quat(1.f, 0.f, 0.f, 0.f));
        cloud.albedos.resize(2, glm::vec3(.5f));
        cloud.opacities.resize(2, 1.f);
        cloud.betas.resize(2, 0.f);
        cloud.powers = {0.f, 1.f};
        cloud.emission = {glm::vec3(0.f), glm::vec3(2.f)};

        auto scene = std::make_shared<Scene>();
        scene->createEntity("Receiver and lamp").addComponent<PointCloudComponent>();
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
        auto &camera = view.model.cameras.emplace_back();
        camera.width = camera.height = 100;
        camera.fx = camera.fy = 120.f;
        camera.cx = camera.cy = 49.5f;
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
    synthetic(device);
    if (!file.empty()) horse(file, device);
}
