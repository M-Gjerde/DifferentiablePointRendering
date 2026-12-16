// Device smoke test for the viewer. --reference additionally runs the profiled
// gather and non-debug backward kernels, best exercised on the CPU backend.
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <sycl/sycl.hpp>
#include <spdlog/spdlog.h>
#include "Renderer/RenderPackage.h"

import Pale.Assets;
import Pale.Assets.Core;
import Pale.Log;
import Pale.Render.PathTracer;
import Pale.Render.SceneBuild;
import Pale.Render.SceneUpload;
import Pale.Render.Sensors;
import Pale.Scene;
import Pale.Scene.Components;
import Pale.SceneSerializer;

namespace {
    using namespace Pale;
    #define CHECK(expr) do { if (!(expr)) throw std::runtime_error("Check failed: " #expr); } while (false)

    template<class T>
    std::vector<T> readback(sycl::queue &queue, const T *ptr, size_t count) {
        std::vector<T> result(count);
        queue.memcpy(result.data(), ptr, sizeof(T)*count).wait_and_throw();
        return result;
    }

    auto starterScene() {
        const auto run = std::filesystem::path(__FILE__).parent_path().parent_path() / "Assets/Starter";
        AssetManager assets;
        assets.registerLoader<Mesh>(AssetType::Mesh, std::make_shared<AssimpMeshLoader>());
        assets.registerLoader<Material>(AssetType::Material, std::make_shared<YamlMaterialLoader>());
        assets.registerLoader<PointAsset>(AssetType::PointCloud, std::make_shared<PLYPointLoader>());
        AssetIndexFromRegistry index(assets.registry());
        AssetAccessFromManager access(assets);
        auto scene = std::make_shared<Scene>();
        SceneSerializer serializer(scene, index);
        CHECK(serializer.deserialize(run / "scene.xml"));
        auto &pc = scene->createEntity("RealtimePointCloud").addComponent<PointCloudComponent>();
        pc.pointCloudID = index.importPath(run / "points.ply", AssetType::PointCloud);
        auto data = SceneBuild::build(scene, access, {});
        CHECK(data.cameraGPUs.size() == 1 && !data.lights.empty());
        CHECK(std::any_of(data.points.begin(), data.points.end(), [](const auto &p) {
            const float exponent = 4.f * std::exp(p.beta);
            return !p.isEmissive() && p.opacity > 0.f && exponent > 0.f && exponent <= .5f;
        }));
        auto &camera = data.cameraGPUs.front();
        camera.useForAdjointPass = 1;
        const float sx = 64.f / camera.width, sy = 40.f / camera.height;
        camera.fx *= sx;
        camera.fy *= sy;
        camera.cx *= sx;
        camera.cy *= sy;
        camera.width = 64;
        camera.height = 40;
        return data;
    }
}

int main(int argc, char **argv) {
    using namespace Pale;
    Log::init(3);
    const bool reference = argc == 2 && std::string_view(argv[1]) == "--reference";
    CHECK(argc == 1 || reference);
    sycl::queue queue{sycl::default_selector_v, [](sycl::exception_list errors) {
        for (auto error : errors) std::rethrow_exception(error);
    }, sycl::property_list{sycl::property::queue::in_order{}}};
    auto data = starterScene();
    auto gpu = SceneUpload::allocateAndUpload(data, queue);
    CHECK(gpu.tlasNodeCount && gpu.pointCount);
    auto sensors = makeSensorsForScene(queue, data);
    CHECK(sensors.size() == 1);
    auto &sensor = sensors.front();
    const size_t pixels = sensor.width * sensor.height;
    ensureFrontDepthBuffer(queue, sensor);

    PathTracer tracer(queue);
    tracer.setScene(gpu, data);
    auto &settings = tracer.getSettings();
    settings.integratorKind = IntegratorKind::pathTracing;
    settings.pathSamples = 2;
    settings.pathBounces = settings.maxAdjointBounces = 2;
    settings.pathLightSamples = settings.adjointSamplesPerPixel = 1;
    settings.adjointShortPathCache = true;
    settings.adjointShadowFootprintSamples = 1;
    settings.surfelIndexForDebugImages = 0;
    settings.lastSurfelIndexForDebugImages = gpu.pointCount - 1;

    auto forward = [&] {
        tracer.renderForward(sensors);
        queue.wait_and_throw();
        return readback(queue, sensor.framebuffer, pixels);
    };
    const auto plain = forward();
    const auto diagnostics = [&] {
        return std::array{
            downloadFloatBuffer(queue, sensor.meanDepthBuffer, pixels),
            downloadFloatBuffer(queue, sensor.medianDepthBuffer, pixels),
            downloadFloatBuffer(queue, sensor.frontDepthBuffer, pixels),
            downloadFloatBuffer(queue, sensor.depthDistortionBuffer, pixels),
            downloadFloatBuffer(queue, sensor.intraSlabDepthBuffer, pixels),
            downloadFloat4Buffer(queue, sensor.visibleNormalBuffer, pixels),
            downloadFloat4Buffer(queue, sensor.normalFromDepthBuffer, pixels)};
    };
    const auto expected = diagnostics();
    const auto& depth = expected.front();
    const auto rgba = downloadSensorRGBA(queue, sensor);
    const auto original = settings;
    for (auto kind : {IntegratorKind::pathTracing, IntegratorKind::hybrid, IntegratorKind::direct}) {
        settings.integratorKind = kind;
        settings.pathSamples = 512;
        // A stale buffer from the full render must not pass the comparison.
        for (auto* buffer : {sensor.meanDepthBuffer, sensor.medianDepthBuffer, sensor.frontDepthBuffer,
                             sensor.depthDistortionBuffer, sensor.intraSlabDepthBuffer})
            queue.fill(buffer, -1.f, pixels);
        for (auto* buffer : {sensor.visibleNormalBuffer, sensor.normalFromDepthBuffer})
            queue.fill(buffer, float4{-1.f}, pixels);
        queue.memset(sensor.outputFramebuffer, 0, pixels * sizeof(sycl::uchar4));
        tracer.renderCameraDiagnostics(sensor);
        const auto actual = diagnostics();
        for (size_t j = 0; j < actual.size(); ++j)
            for (size_t i = 0; i < actual[j].size(); ++i)
                CHECK(std::abs(actual[j][i] - expected[j][i]) < 1.e-5f);
        const auto frame = readback(queue, sensor.framebuffer, pixels);
        const auto preview = downloadSensorRGBA(queue, sensor);
        for (size_t i = 0; i < pixels; ++i) {
            for (int c = 0; c < 3; ++c) CHECK(frame[i][c] == 0.f);
            CHECK(preview[4*i+3] == rgba[4*i+3]);
        }
        CHECK(settings.pathSamples == 512 && settings.emitterSamples == original.emitterSamples);
    }
    settings = original;
    auto compare = [&](const auto &frame) {
        const auto current = readback(queue, sensor.meanDepthBuffer, pixels);
        size_t lit = 0;
        for (size_t i = 0; i < pixels; ++i) {
            CHECK(std::abs(current[i] - depth[i]) < 1.e-4f);
            CHECK(std::abs(frame[i].w() - plain[i].w()) < 1.e-5f);
            for (int c = 0; c < 3; ++c) {
                CHECK(std::isfinite(frame[i][c]) && std::isfinite(plain[i][c]));
                CHECK(std::abs(frame[i][c] - plain[i][c]) <= 1.e-5f * (1.f + std::abs(plain[i][c])));
            }
            lit += plain[i].w() > .5f && depth[i] > 0.f && frame[i].x() > 0.f;
        }
        CHECK(lit > 0);
    };
    sensor.denoiseGuides = sycl::malloc_device<DenoiseGuides>(pixels, queue);
    CHECK(sensor.denoiseGuides);
    queue.memset(sensor.denoiseGuides, 0, pixels * sizeof(DenoiseGuides));
    compare(forward());
    const auto guides = readback(queue, sensor.denoiseGuides, pixels);
    CHECK(std::any_of(guides.begin(), guides.end(), [](const auto &g) {
        return g.albedo.x() > 0.f && sycl::dot(g.normal.v, g.normal.v) > 0.f;
    }));
    queue.memset(sensor.denoiseGuides, 0, pixels * sizeof(DenoiseGuides));
    tracer.renderDenoiseGuides(gpu, settings, sensor.camera, sensor.denoiseGuides);
    const auto refreshed = readback(queue, sensor.denoiseGuides, pixels);
    for (size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < 4; ++c) {
            CHECK(std::abs(guides[i].normal[c] - refreshed[i].normal[c]) < 1.e-5f);
            CHECK(std::abs(guides[i].albedo[c] - refreshed[i].albedo[c]) < 1.e-5f);
        }
    }
    sycl::free(sensor.denoiseGuides, queue);
    sensor.denoiseGuides = nullptr;
    if (reference) {
        gpu.profileCounters = sycl::malloc_device<RenderProfilingCounters>(1, queue);
        CHECK(gpu.profileCounters);
        queue.memset(gpu.profileCounters, 0, sizeof(RenderProfilingCounters));
        tracer.setScene(gpu, data);
        settings.integratorKind = IntegratorKind::direct;
        tracer.renderCameraDiagnostics(sensor);
        auto counters = readback(queue, gpu.profileCounters, 1).front();
        CHECK(counters.forwardGatherPixels == pixels);
        CHECK(counters.forwardGatherDirectLightCalls == 0);
        settings = original;
        queue.memset(gpu.profileCounters, 0, sizeof(RenderProfilingCounters));
        compare(forward());
        counters = readback(queue, gpu.profileCounters, 1).front();
        CHECK(counters.forwardGatherPixels == pixels);
        sycl::free(gpu.profileCounters, queue);
        gpu.profileCounters = nullptr;
        tracer.setScene(gpu, data);
    }
    std::cout << "Forward coverage passed for " << pixels << " pixels." << std::endl;

    auto backward = [&](bool debug) {
        DebugImages images{};
        auto *outputs = debug ? &images : nullptr;
        settings.renderDebugGradientImages = debug;
        auto gradients = makeGradientsForScene(queue, data, outputs);
        queue.fill(sensor.framebuffer, float4{1.f, 1.f, 1.f, 0.f}, pixels);
        tracer.renderBackward(sensors, gradients, outputs, true, false);
        queue.wait_and_throw();
        if (debug) {
            double total = 0.;
            for (float v : readback(queue, images.framebufferAlbedo, pixels)) total += std::abs(v);
            CHECK(std::isfinite(total) && total > 0.);
            freeDebugImagesForScene(queue, outputs, 1);
        }
        auto magnitude = [&](const float3 *buffer) {
            double total = 0.;
            for (const auto &v : readback(queue, buffer, gpu.pointCount))
                for (int c = 0; c < 3; ++c) total += std::abs(v[c]);
            CHECK(std::isfinite(total) && total > 0.);
            return total;
        };
        std::array totals{magnitude(gradients.gradPosition), magnitude(gradients.gradAlbedo),
                          magnitude(gradients.gradEmission)};
        freeGradientsForScene(queue, gradients);
        return totals;
    };
    auto compareGradientTotals = [&](const auto &debug) {
        const auto standard = backward(false);
        for (size_t i = 0; i < debug.size(); ++i)
            CHECK(std::abs(debug[i] - standard[i]) <= 1.e-4 * standard[i] + 1.e-6);
    };
    const auto debug = backward(true);
    if (reference) {
        compareGradientTotals(debug);
        settings.adjointShortPathCache = false;
        compareGradientTotals(backward(true));
    }
    std::cout << "Gradient L1 totals for position, albedo and emission: "
              << debug[0] << ", " << debug[1] << ", " << debug[2] << '\n';
    freeSensorsForScene(queue, sensors);
    SceneUpload::freeBuffers(gpu, queue);
}
