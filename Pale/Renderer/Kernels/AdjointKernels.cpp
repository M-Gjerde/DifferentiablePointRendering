//
// Created by magnus on 9/8/25.
//
#include "Renderer/Kernels/AdjointKernels.h"
#include "Renderer/AdjointKernelProgress.h"
#include "AdjointGradientKernels.h"
#include "Core/ScopedTimer.h"
#include "CameraCoverage.h"
#include "CameraPixelList.h"
#include "SelectedLayerDepth.h"
#include "Renderer/Kernels/KernelHelpers.h"
#include "spdlog/fmt/bundled/base.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
import Pale.Log;
namespace Pale {
    namespace {
        using ProgressClock = std::chrono::steady_clock;
        struct TrackedAdjointKernel {
            std::string_view name;
            ProgressClock::time_point started;
            std::optional<sycl::event> event;
            bool ready = false;
        };

        std::atomic_bool trackAdjointKernels{false};
        std::mutex adjointProgressMutex;
        std::vector<TrackedAdjointKernel> adjointKernelDispatches;
        bool waitForKernelCompletion = false;
        std::uint64_t currentAdjointPass = 0;
        thread_local std::uint64_t trackedAdjointPass = 0;
    }

    void enableAdjointKernelProgress(bool enabled) {
        trackAdjointKernels.store(enabled, std::memory_order_relaxed);
        if (!enabled) {
            std::lock_guard lock(adjointProgressMutex);
            adjointKernelDispatches.clear();
            ++currentAdjointPass;
        }
    }

    AdjointKernelProgressScope::AdjointKernelProgressScope(const sycl::queue& queue) {
        if (!trackAdjointKernels.load(std::memory_order_relaxed)) return;
        std::lock_guard lock(adjointProgressMutex);
        adjointKernelDispatches.clear();
        waitForKernelCompletion = queue.get_device().is_cpu();
        trackedAdjointPass = pass_ = ++currentAdjointPass;
        exceptions_ = std::uncaught_exceptions();
    }

    AdjointKernelProgressScope::~AdjointKernelProgressScope() {
        if (!pass_) return;
        trackedAdjointPass = 0;
        if (std::uncaught_exceptions() > exceptions_) {
            std::lock_guard lock(adjointProgressMutex);
            if (pass_ == currentAdjointPass) adjointKernelDispatches.clear();
        }
    }

    AdjointKernelDispatch::AdjointKernelDispatch(std::string_view name) {
        if (!trackedAdjointPass) return;
        std::lock_guard lock(adjointProgressMutex);
        if (trackedAdjointPass != currentAdjointPass) return;
        for (const auto& kernel : adjointKernelDispatches) {
            if (kernel.name == name) return;
        }
        index_ = adjointKernelDispatches.size();
        adjointKernelDispatches.push_back({name, ProgressClock::now(), std::nullopt});
        pass_ = trackedAdjointPass;
    }

    void AdjointKernelDispatch::submitted(const sycl::event& event) const {
        if (!pass_) return;
        std::lock_guard lock(adjointProgressMutex);
        if (pass_ == currentAdjointPass) adjointKernelDispatches[index_].event = event;
    }

    std::string adjointKernelProgressMessage() {
        using Status = sycl::info::event_command_status;
        std::lock_guard lock(adjointProgressMutex);
        const TrackedAdjointKernel* pending = nullptr;
        bool pendingDispatch = false;
        for (auto& kernel : adjointKernelDispatches) {
            bool dispatched = false;
            if (kernel.event) {
                const auto status = kernel.event->get_info<sycl::info::event::command_execution_status>();
                dispatched = status == Status::running;
                if (status == Status::complete || (!waitForKernelCompletion && dispatched)) {
                    kernel.ready = true;
                    kernel.event.reset();
                }
            }
            if (!kernel.ready && !pending) {
                pending = &kernel;
                pendingDispatch = !dispatched;
            }
        }
        // A dispatch can also be pending behind earlier work on a warm queue.
        if (!pending || ProgressClock::now() - pending->started < std::chrono::milliseconds(200)) return {};
        if (pendingDispatch) {
            // GPU submission follows AdaptiveCpp's JIT or cache load. SYCL only
            // exposes submission state, so it cannot tell which is underway.
            return "Adjoint pass · Waiting for kernel dispatch (JIT compilation or cache load) · " +
                   std::string(pending->name);
        }
        return "Adjoint pass · " + std::string(pending->name);
    }

    static void waitForAdjointKernelTiming(sycl::event &event) {
        // DeviceSelector uses an in-order queue. Intermediate consumers are
        // ordered without a host barrier; retain barriers for scoped timings.
        if (ScopedTimerDetail::isProfilingEnabled() ||
            ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug)) {
            event.wait();
        }
    }
    void computePerPrimitiveCloneSignalStats(RenderPackage &pkg) {
        auto &queue = pkg.queue;
        auto gradients = pkg.gradients;
        const uint32_t pointCount = static_cast<uint32_t>(gradients.numPoints);
        const uint32_t cameraSlotCount = static_cast<uint32_t>(gradients.cameraSlotCount);
        const AdjointKernelDispatch dispatch("Clone statistics");
        sycl::event kernelEvent6 = queue.parallel_for<class ComputePerPrimitiveCloneSignalStatsKernel>(
            sycl::range<1>(pointCount), [=](sycl::id<1> globalId) {
                const uint32_t primitiveIndex = static_cast<uint32_t>(globalId[0]);
                float3 cloneSignalSum{0.0f, 0.0f, 0.0f};
                float cloneSignalNormSum = 0.0f;
                float cloneSignalSquaredNormSum = 0.0f;
                uint32_t cloneSignalActiveCameraCount = 0u;
                for (uint32_t cameraIndex = 0u; cameraIndex < cameraSlotCount; ++cameraIndex) {
                    const uint32_t primitiveCameraIndex = primitiveIndex * cameraSlotCount + cameraIndex;
                    if (gradients.cloneSignalRecordCountPerPrimitivePerCamera[primitiveCameraIndex] == 0u) { continue; }
                    const float3 cameraCloneSignal = gradients.cloneSignalPerPrimitivePerCamera[primitiveCameraIndex];
                    const float cameraCloneSignalSquaredNorm =
                            cameraCloneSignal.x() * cameraCloneSignal.x() + cameraCloneSignal.y() * cameraCloneSignal.
                            y() + cameraCloneSignal.z() * cameraCloneSignal.z();
                    const float cameraCloneSignalNorm = sycl::sqrt(cameraCloneSignalSquaredNorm);
                    cloneSignalSum += cameraCloneSignal;
                    cloneSignalNormSum += cameraCloneSignalNorm;
                    cloneSignalSquaredNormSum += cameraCloneSignalSquaredNorm;
                    cloneSignalActiveCameraCount += 1u;
                }
                if (cloneSignalActiveCameraCount == 0u) {
                    gradients.cloneSignalMeanNorm[primitiveIndex] = 0.0f;
                    gradients.cloneSignalStd[primitiveIndex] = 0.0f;
                    gradients.cloneSignalCoherence[primitiveIndex] = 0.0f;
                    gradients.cloneSignalDisagreement[primitiveIndex] = 0.0f;
                    gradients.cloneSignalActiveCameraCount[primitiveIndex] = 0u;
                    return;
                }
                const float inverseCloneSignalActiveCameraCount =
                        1.0f / static_cast<float>(cloneSignalActiveCameraCount);
                const float3 meanCloneSignal = cloneSignalSum * inverseCloneSignalActiveCameraCount;
                const float meanCloneSignalSquaredNorm =
                        meanCloneSignal.x() * meanCloneSignal.x() + meanCloneSignal.y() * meanCloneSignal.y() +
                        meanCloneSignal.z() * meanCloneSignal.z();
                const float meanCloneSignalNorm = sycl::sqrt(meanCloneSignalSquaredNorm);
                const float meanPerCameraCloneSignalNorm = cloneSignalNormSum * inverseCloneSignalActiveCameraCount;
                const float expectedCloneSignalSquaredNorm =
                        cloneSignalSquaredNormSum * inverseCloneSignalActiveCameraCount;
                const float cloneSignalVariance = sycl::fmax(
                    0.0f, expectedCloneSignalSquaredNorm - meanCloneSignalSquaredNorm);
                const float cloneSignalStd = sycl::sqrt(cloneSignalVariance);
                constexpr float epsilon = 1.0e-12f;
                const float cloneSignalCoherence = meanCloneSignalNorm / (meanPerCameraCloneSignalNorm + epsilon);
                const float clampedCloneSignalCoherence = sycl::fmin(1.0f, sycl::fmax(0.0f, cloneSignalCoherence));
                const float cloneSignalDisagreement =
                        meanPerCameraCloneSignalNorm * (1.0f - clampedCloneSignalCoherence);
                gradients.cloneSignalMeanNorm[primitiveIndex] = meanPerCameraCloneSignalNorm;
                gradients.cloneSignalStd[primitiveIndex] = cloneSignalStd;
                gradients.cloneSignalCoherence[primitiveIndex] = clampedCloneSignalCoherence;
                gradients.cloneSignalDisagreement[primitiveIndex] = cloneSignalDisagreement;
                gradients.cloneSignalActiveCameraCount[primitiveIndex] = cloneSignalActiveCameraCount;
            });
        dispatch.submitted(kernelEvent6);
        waitForAdjointKernelTiming(kernelEvent6);
    }

    struct AlphaKernelEval {
        float value = 0.0f; // alpha_geom
        float dValue_dU = 0.0f; // d alpha_geom / du
        float dValue_dV = 0.0f; // d alpha_geom / dv
        float dValue_dBeta = 0.0f; // d alpha_geom / d beta
    };

    SYCL_EXTERNAL inline AlphaKernelEval evaluateAlphaKernelAndDerivatives(const Point &surfel, float u, float v) {
        AlphaKernelEval out{};
        const float r2 = u * u + v * v;
        if (r2 >= 1.0f) { return out; }
        const float oneMinusRadiusSquared = 1.0f - r2;
        const float sSafe = sycl::fmax(oneMinusRadiusSquared, 1e-8f);
        // b(beta) = 4 * exp(beta)
        const float betaScale = 4.0f * sycl::exp(surfel.beta);
        // alpha_geom = (1 - r^2)^b
        const float alphaGeom = sycl::pow(sSafe, betaScale);
        out.value = alphaGeom;
        // d alpha_geom / du = -(2 b u / (1-r^2)) * alpha_geom
        out.dValue_dU = -2.0f * betaScale * u * alphaGeom / sSafe;
        // d alpha_geom / dv = -(2 b v / (1-r^2)) * alpha_geom
        out.dValue_dV = -2.0f * betaScale * v * alphaGeom / sSafe;
        // d alpha_geom / d beta = b * log(1-r^2) * alpha_geom
        out.dValue_dBeta = betaScale * sycl::log(sSafe) * alphaGeom;
        return out;
    }

    static inline bool isZero3(const float3 &v) {
        return v.x() == 0.0f && v.y() == 0.0f && v.z() == 0.0f;
    }

    static inline float3 loadFloat4Rgb(const float4 &v) {
        return float3{v.x(), v.y(), v.z()};
    }

    void launchNormalFromDepthAdjointKernel(RenderPackage &pkg, uint32_t cameraIndex) {
        auto &queue = pkg.queue;
        auto &sensor = pkg.sensors[cameraIndex];
        const uint32_t width = sensor.width;
        const uint32_t height = sensor.height;
        const uint32_t pixelCount = width * height;
        const bool useMeanDepth = pkg.settings.normalFromDepthUseMeanDepth;
        const AdjointKernelDispatch dispatch("Depth normals");
        sycl::event kernelEvent7 = queue.parallel_for<class NormalFromDepthAdjointKernel>(
            sycl::range<1>(pixelCount), [=](sycl::id<1> tid) {
                const uint32_t pixelIndex = tid[0];
                const uint32_t x = pixelIndex % width;
                const uint32_t y = pixelIndex / width;
                if (x == 0u || y == 0u || x + 1u >= width || y + 1u >= height) { return; }
                const float4 gN4 = sensor.normalFromDepthAdjointBuffer[pixelIndex];
                const float3 gN = loadFloat4Rgb(gN4);
                if (isZero3(gN)) { return; }
                const uint32_t idxL = y * width + (x - 1u);
                const uint32_t idxR = y * width + (x + 1u);
                const uint32_t idxU = (y - 1u) * width + x;
                const uint32_t idxD = (y + 1u) * width + x;
                const float zC = useMeanDepth
                                     ? sensor.meanDepthBuffer[pixelIndex]
                                     : sensor.medianDepthBuffer[pixelIndex];
                const float zL = useMeanDepth ? sensor.meanDepthBuffer[idxL] : sensor.medianDepthBuffer[idxL];
                const float zR = useMeanDepth ? sensor.meanDepthBuffer[idxR] : sensor.medianDepthBuffer[idxR];
                const float zU = useMeanDepth ? sensor.meanDepthBuffer[idxU] : sensor.medianDepthBuffer[idxU];
                const float zD = useMeanDepth ? sensor.meanDepthBuffer[idxD] : sensor.medianDepthBuffer[idxD];
                if (zC <= 0.0f || zL <= 0.0f || zR <= 0.0f || zU <= 0.0f || zD <= 0.0f) { return; }
                const float3 pL = reconstructWorldPositionFromDepthCenter(sensor.camera, x - 1u, y, zL);
                const float3 pR = reconstructWorldPositionFromDepthCenter(sensor.camera, x + 1u, y, zR);
                const float3 pU = reconstructWorldPositionFromDepthCenter(sensor.camera, x, y - 1u, zU);
                const float3 pD = reconstructWorldPositionFromDepthCenter(sensor.camera, x, y + 1u, zD);
                const float3 dx = pR - pL;
                const float3 dy = pD - pU;
                // Forward uses normalize(tangentY x tangentX), without an
                // optical-axis face-forward operation. Differentiate that
                // same orientation, including off-axis grazing surfaces.
                const float3 m = cross(dy, dx);
                const float mLen = length(m);
                if (mLen <= 1e-12f) { return; }
                const float3 n = m / mLen;
                const float3 projected = gN - n * dot(n, gN);
                const float3 gM = projected / mLen;
                const float3 gPR = cross(gM, dy);
                const float3 gPL = -gPR;
                const float3 gPD = cross(dx, gM);
                const float3 gPU = -gPD;
                auto rayDirForPixel = [&](uint32_t px, uint32_t py) -> float3 {
                    Ray ray = makePrimaryRayFromPixelJitteredFov(sensor.camera, static_cast<float>(px),
                                                                 static_cast<float>(py), 0.0f, 0.0f);
                    return ray.direction;
                };
                const float3 dL = rayDirForPixel(x - 1u, y);
                const float3 dR = rayDirForPixel(x + 1u, y);
                const float3 dU = rayDirForPixel(x, y - 1u);
                const float3 dD = rayDirForPixel(x, y + 1u);
                const float denomL = dot(sensor.camera.forward, dL);
                const float denomR = dot(sensor.camera.forward, dR);
                const float denomU = dot(sensor.camera.forward, dU);
                const float denomD = dot(sensor.camera.forward, dD);
                if (sycl::fabs(denomL) <= 1e-8f || sycl::fabs(denomR) <= 1e-8f || sycl::fabs(denomU) <= 1e-8f ||
                    sycl::fabs(denomD) <= 1e-8f) { return; }
                const float gZL = dot(gPL, dL / denomL);
                const float gZR = dot(gPR, dR / denomR);
                const float gZU = dot(gPU, dU / denomU);
                const float gZD = dot(gPD, dD / denomD);
                atomicAddFloat(sensor.medianDepthAdjointBuffer[idxL], gZL);
                atomicAddFloat(sensor.medianDepthAdjointBuffer[idxR], gZR);
                atomicAddFloat(sensor.medianDepthAdjointBuffer[idxU], gZU);
                atomicAddFloat(sensor.medianDepthAdjointBuffer[idxD], gZD);
            });
        dispatch.submitted(kernelEvent7);
        waitForAdjointKernelTiming(kernelEvent7);
    }

    struct SurfaceRegularizerConstituentGradient {
        float3 position{0.0f};
        float3 tangentU{0.0f};
        float3 tangentV{0.0f};
        float scaleU = 0.0f;
        float scaleV = 0.0f;
        float opacity = 0.0f;
        float beta = 0.0f;
    };

    // Per-pixel storage can span every traversal layer. As with the local
    // hit batch, initialize only the prefix actually written by the ray.
    struct SurfaceRegularizerHitRecord {
        uint32_t primitiveIndex;
        float px, py, pz, u, v, alphaGeom;
        float alphaEffective, transmittanceBefore, compositeWeight, depth, ndcDepth;
        float nx, ny, nz;
        void setFootprint(float3 position, float2 uv, float profile) {
            px = position.x(); py = position.y(); pz = position.z();
            u = uv.x(); v = uv.y();
            alphaGeom = profile;
        }
    };
    static_assert(std::is_trivially_default_constructible_v<SurfaceRegularizerHitRecord>);

    SYCL_EXTERNAL inline SurfaceRegularizerConstituentGradient differentiateSurfaceRegularizerConstituent(
        const Point &surfel, const SurfaceRegularizerHitRecord &hit, const float3 &rayDir, const float3 &depthDirection,
        const CameraGPU &camera, float barAlphaEffective, float barDepth, const float3 &barOrientedNormal) {
        constexpr float kDenomEps = 1.0e-8f;
        SurfaceRegularizerConstituentGradient gradient{};
        const float3 position = surfel.position;
        const float3 tangentU = surfel.tanU;
        const float3 tangentV = surfel.tanV;
        const float scaleU = surfel.scale.x();
        const float scaleV = surfel.scale.y();
        const float opacity = surfel.opacity;
        const float3 hitPosition{hit.px, hit.py, hit.pz};
        if (sycl::fabs(scaleU) <= kDenomEps || sycl::fabs(scaleV) <= kDenomEps) { return gradient; }
        const float2 uv{hit.u, hit.v};
        const float u = uv.x();
        const float v = uv.y();
        // alphaEffective = opacity * alphaGeom
        const float barAlphaGeom = barAlphaEffective * opacity;
        gradient.opacity = barAlphaEffective * hit.alphaGeom;
        float barU = 0.0f;
        float barV = 0.0f;
        const AlphaKernelEval kernelEval = evaluateAlphaKernelAndDerivatives(surfel, u, v);
        gradient.beta = barAlphaGeom * kernelEval.dValue_dBeta;
        barU = barAlphaGeom * kernelEval.dValue_dU;
        barV = barAlphaGeom * kernelEval.dValue_dV;
        const float3 hitOffset = hitPosition - position;
        // z = dot(x - depthOrigin, depthDirection). Most callers use camera
        // forward depth; the intra-slab term uses primary-ray depth t.
        float3 barHitPosition = barDepth * depthDirection;
        float3 barHitOffset{0.0f};
        // u = dot(x-p, tangentU) / scaleU
        // v = dot(x-p, tangentV) / scaleV
        barHitOffset += (barU / scaleU) * tangentU;
        barHitOffset += (barV / scaleV) * tangentV;
        gradient.tangentU += (barU / scaleU) * hitOffset;
        gradient.tangentV += (barV / scaleV) * hitOffset;
        gradient.scaleU += -barU * u / scaleU;
        gradient.scaleV += -barV * v / scaleV;
        barHitPosition += barHitOffset;
        gradient.position -= barHitOffset;
        // -------------------------------------------------------------------------
        // Reverse through ray-plane intersection.
        //
        // x = rayOrigin + lambda * rayDir
        //
        // lambda = dot(n, p - rayOrigin) / dot(n, rayDir)
        // -------------------------------------------------------------------------
        const float3 normalRaw = cross(tangentU, tangentV);
        const float normalRawLength = sycl::sqrt(dot(normalRaw, normalRaw));
        if (normalRawLength > kDenomEps) {
            const float3 normal = normalRaw / normalRawLength;
            float3 barNormal{0.0f};
            const float normalDotRay = dot(normal, rayDir);
            if (sycl::fabs(normalDotRay) > kDenomEps) {
                const float barLambda = dot(barHitPosition, rayDir);
                gradient.position += (barLambda / normalDotRay) * normal;
                barNormal += (barLambda / normalDotRay) * (position - hitPosition);
            }
            // ---------------------------------------------------------------------
            // Direct derivative through the rendered camera-oriented normal.
            //
            // The sign selection itself is discrete.
            // ---------------------------------------------------------------------
            const float orientationSign = dot(normal, -rayDir) < 0.0f ? -1.0f : 1.0f;
            barNormal += orientationSign * barOrientedNormal;
            const float3 barNormalRaw = (barNormal - normal * dot(normal, barNormal)) / normalRawLength;
            gradient.tangentU += cross(tangentV, barNormalRaw);
            gradient.tangentV += cross(barNormalRaw, tangentU);
        }
        return gradient;
    }

    // Differentiate the local plane fit separately from the ordered stream:
    // members behind an opaque winner can still belong to its physical slab.
    inline bool propagateSelectedLayerDepth(
        const GPUSceneBuffers &scene, const PathTracerSettings &settings, const CameraGPU &camera,
        const Ray &ray, uint32_t owner, float ownerDepth, float barDepth, const PointGradients &gradients,
        const DebugImages &debugImage, uint32_t pixel) {
        return visitSelectedDepthLayer(scene, settings, camera, ray, owner, ownerDepth,
            [&](const PointCloudLocalLayer &layer, const Transform &transform, const SelectedLayerFit &fit) {
                const auto toLocal = linearPart(transform.worldToObject);
                const auto localDepthDirection = transpose(linearPart(transform.objectToWorld)) * camera.forward;
                const auto localRay = toObjectSpace(ray, transform);
                for (uint32_t i = 0; i < layer.hitCount; ++i) {
                    const auto &member = layer.hits[i];
                    const uint32_t id = member.primitiveIndex;
                    const Point &surfel = scene.points[id];
                    const auto normalLocal = normalize(cross(surfel.tanU, surfel.tanV));
                    const auto normalRaw = selectedDepthNormal(surfel, transform);
                    const float normalLength = sycl::sqrt(dot(normalRaw, normalRaw));
                    if (!(normalLength > 0.0f)) continue;
                    const auto n = normalRaw / normalLength;
                    const float c = dot(n, ray.direction);
                    const float z = dot(member.position() - camera.pos, camera.forward);
                    const float delta = (z - ownerDepth) - fit.offset;
                    const float barWeight = barDepth * delta / fit.weight;
                    const float alpha = layer.alphaEff[i];
                    const float barZ = barDepth * alpha * c * c / fit.weight;
                    const float rawAlpha = surfel.opacity * member.alphaGeom;
                    const float barAlpha = rawAlpha >= 0.0f && rawAlpha <= 1.0f ? barWeight * c * c : 0.0f;
                    const auto barN = (2.0f * barWeight * alpha * c) * ray.direction;
                    const auto barLocalN = toLocal * ((barN - n * dot(barN, n)) / normalLength);
                    const float sign = dot(normalLocal, -localRay.direction) < 0.0f ? -1.0f : 1.0f;
                    SurfaceRegularizerHitRecord hit{};
                    const auto position = transformPoint(transform.worldToObject, member.position());
                    hit.setFootprint(position, phiInverse(position, surfel), member.alphaGeom);
                    const auto g = differentiateSurfaceRegularizerConstituent(surfel, hit, localRay.direction,
                        localDepthDirection, camera, barAlpha, barZ, sign * barLocalN);
                    const auto rotation = computeLocalRotationGradientFromTangentGradients(
                        surfel.tanU, surfel.tanV, g.tangentU, g.tangentV);
                    atomicAddFloat3(gradients.gradPosition[id], g.position);
                    atomicAddFloat3(gradients.gradRotation[id], rotation);
                    atomicAddFloat2(gradients.gradScale[id], float2{g.scaleU, g.scaleV});
                    atomicAddFloat(gradients.gradOpacity[id], g.opacity);
                    atomicAddFloat(gradients.gradBeta[id], g.beta);
                    if (settings.renderDebugGradientImages && debugImage.numPixels > pixel) {
                        SurfelGradientRecord record{};
                        record.primitiveIndex = id;
                        record.gradPositionX = g.position.x();
                        record.gradPositionY = g.position.y();
                        record.gradPositionZ = g.position.z();
                        record.gradRotationX = rotation.x();
                        record.gradRotationY = rotation.y();
                        record.gradRotationZ = rotation.z();
                        record.gradScaleU = g.scaleU;
                        record.gradScaleV = g.scaleV;
                        record.gradEta = g.opacity;
                        record.gradBeta = g.beta;
                        accumulateDebugGradientIfSelected(debugImage, settings, pixel, record);
                    }
                }
            });
    }

    void launchCameraCoverageBackwardKernel(RenderPackage &pkg, uint32_t cameraIndex) {
        const auto sensor = pkg.sensors[cameraIndex];
        if (!sensor.alphaAdjointEnabled) return;
        requireCameraCoverageSupport(pkg.settings);
        auto scene = pkg.scene;
        scene.profileCounters = nullptr;
        const auto settings = pkg.settings;
        const auto gradients = pkg.gradients;
        const bool writeDebugImages = settings.renderDebugGradientImages && pkg.debugImages != nullptr;
        const DebugImages debug = writeDebugImages ? pkg.debugImages[cameraIndex] : DebugImages{};
        const auto primary = pkg.primaryHits;
        const AdjointKernelDispatch dispatch("Camera coverage");
        auto event = pkg.queue.parallel_for<class CameraCoverageBackwardKernelTag>(
            sycl::range<1>(sensor.width * sensor.height), [=](sycl::id<1> id) {
                const auto pixel = static_cast<uint32_t>(id[0]);
                const float barCoverage = sensor.framebuffer[pixel].w();
                if (barCoverage == 0.f) return;
                const Ray ray = makePrimaryRayFromPixelJitteredFov(sensor.camera,
                    float(pixel % sensor.width), float(pixel / sensor.width), 0.0f, 0.0f);
                struct Record {
                    LocalSurfelLayerHit hit;
                    uint32_t instanceIndex;
                    float alpha, prefix;
                };
                // Cache the last window of hits, not the product of both traversal
                // limits per GPU lane. Longer rays replay earlier windows in reverse
                // order, preserving the prefix products even for opaque members.
                constexpr uint32_t window = 96u;
                Record records[window];
                uint32_t remaining = kMaxCameraOccluderRecords;
                uint32_t firstCached = remaining;
                float barNextTransmission = -barCoverage;
                while (remaining > 0u) {
                    if (remaining == firstCached) {
                        uint32_t count = 0u;
                        float prefix = 1.0f;
                        const auto result = traceCameraCoverage(ray, scene, settings,
                            [&](const PointCloudLocalLayer &layer, uint32_t instanceIndex) {
                                for (uint32_t i = 0u; i < layer.hitCount && count < remaining; ++i) {
                                    records[count % window] = Record{layer.hits[i], instanceIndex, layer.alphaEff[i], prefix};
                                    ++count;
                                    prefix *= 1.0f - layer.alphaEff[i];
                                }
                            }, primary, pixel);
                        if (result.opaqueMesh || !count) return;
                        remaining = count;
                        firstCached = count > window ? count - window : 0u;
                    }
                    --remaining;
                    const auto &record = records[remaining % window];
                    const float barAlpha = -record.prefix * barNextTransmission;
                    barNextTransmission *= 1.0f - record.alpha;
                    const auto primitive = record.hit.primitiveIndex;
                    const Point &surfel = scene.points[primitive];
                    const float rawAlpha = surfel.opacity * record.hit.alphaGeom;
                    // Use the interior one-sided derivative at opacity 0 and 1;
                    // zero-opacity geometric intersections must remain trainable.
                    if (rawAlpha < 0.0f || rawAlpha > 1.0f) continue;
                    SurfaceRegularizerConstituentGradient gradient{};
                    float3 rotation{0.0f};
                    if (sensor.alphaLossOpacityOnly) {
                        // Same forward coverage and exact opacity derivative;
                        // all other alpha dependencies are explicitly detached.
                        gradient.opacity = barAlpha * record.hit.alphaGeom;
                    } else {
                        const auto &transform = scene.transforms[scene.instances[record.instanceIndex].transformIndex];
                        const float4 localPosition = transform.worldToObject * float4{record.hit.position(), 1.0f};
                        const Ray localRay = toObjectSpace(ray, transform);
                        SurfaceRegularizerHitRecord hit{};
                        const float3 position{localPosition.x(), localPosition.y(), localPosition.z()};
                        hit.setFootprint(position, phiInverse(position, surfel), record.hit.alphaGeom);
                        gradient = differentiateSurfaceRegularizerConstituent(
                            surfel, hit, localRay.direction, float3{0.0f}, sensor.camera,
                            barAlpha, 0.0f, float3{0.0f});
                        rotation = computeLocalRotationGradientFromTangentGradients(
                            surfel.tanU, surfel.tanV, gradient.tangentU, gradient.tangentV);
                        atomicAddFloat3(gradients.gradPosition[primitive], gradient.position);
                        atomicAddFloat3(gradients.gradRotation[primitive], rotation);
                        atomicAddFloat2(gradients.gradScale[primitive], float2{gradient.scaleU, gradient.scaleV});
                        if (sensor.alphaLossBetaGradients)
                            atomicAddFloat(gradients.gradBeta[primitive], gradient.beta);
                        else
                            gradient.beta = 0.0f; // Match the applied gradient in debug images.
                    }
                    atomicAddFloat(gradients.gradOpacity[primitive], gradient.opacity);
                    // Deliberately leave RGB-only densification statistics alone.
                    if (writeDebugImages) {
                        SurfelGradientRecord debugRecord{};
                        debugRecord.primitiveIndex = primitive;
                        debugRecord.gradPositionX = gradient.position.x();
                        debugRecord.gradPositionY = gradient.position.y();
                        debugRecord.gradPositionZ = gradient.position.z();
                        debugRecord.gradRotationX = rotation.x();
                        debugRecord.gradRotationY = rotation.y();
                        debugRecord.gradRotationZ = rotation.z();
                        debugRecord.gradScaleU = gradient.scaleU;
                        debugRecord.gradScaleV = gradient.scaleV;
                        debugRecord.gradEta = gradient.opacity;
                        debugRecord.gradBeta = gradient.beta;
                        accumulateDebugGradientIfSelected(debug, settings, pixel, debugRecord);
                    }
                }
            });
        dispatch.submitted(event);
        waitForAdjointKernelTiming(event);
    }

    void launchSurfaceRegularizersBackwardKernel(RenderPackage &pkg, uint32_t cameraIndex) {
        auto &queue = pkg.queue;
        auto &scene = pkg.scene;
        auto &settings = pkg.settings;
        SensorGPU sensor = pkg.sensors[cameraIndex];
        DebugImages debugImage{};
        const bool writeDebugImages = settings.renderDebugGradientImages && pkg.debugImages != nullptr;
        if (writeDebugImages) { debugImage = pkg.debugImages[cameraIndex]; }
        const uint32_t imageWidth = sensor.camera.width;
        const uint32_t imageHeight = sensor.camera.height;
        const uint32_t pixelCount = imageWidth * imageHeight;
        PointGradients depthGradients = pkg.depthDistortionGradients;
        PointGradients normalGradients = pkg.normalConsistencyGradients;
        PointGradients intraSlabDepthGradients = pkg.intraSlabDepthGradients;
        const uint32_t pointCount = scene.pointCount;
        const bool enableDepthDistortionRegularizer = settings.depthDistortionWeight != 0.0f;
        const bool enableNormalConsistencyRegularizer = settings.normalConsistencyWeight != 0.0f;
        const bool enableIntraSlabDepthRegularizer =
                settings.intraSlabDepthRegularizerWeight != 0.0f;
        const bool normalFromDepthUseMeanDepth = settings.normalFromDepthUseMeanDepth;
        const uint32_t maxSurfaceHits = rendererDebugMaxSplatEventsPerRay(settings);
        const uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
        const uint32_t pointHitBatchSize = rendererDebugPointHitBatchSize(settings);
        const uint32_t pointHitBatchLookaheadCapacity =
                rendererDebugPointHitBatchLookaheadCapacity(settings);
        const float localLayerDepthEpsilon = rendererDebugLocalLayerDepthEpsilon(settings);
        const float localLayerNormalCosineThreshold =
                rendererDebugLocalLayerNormalCosineThreshold(settings);
        const AdjointKernelDispatch dispatch("Surface regularizers");
        sycl::event kernelEvent8 = queue.parallel_for<class SurfaceRegularizersBackwardKernel>(
            sycl::range<1>(pixelCount), [=](sycl::id<1> tid) {
                constexpr float kAlphaEpsilon = 1.0e-8f;


                const uint32_t pixelIndex = cameraPixelIndex(tid[0], imageWidth, imageHeight);
                const uint32_t pixelX = pixelIndex % imageWidth;
                const uint32_t pixelY = pixelIndex / imageWidth;
                const float depthDistortionAdjoint = sensor.depthDistortionAdjointBuffer[pixelIndex];
                const float intraSlabDepthAdjoint = sensor.intraSlabDepthAdjointBuffer[pixelIndex];
                const float3 visibleNormalAdjoint{
                    sensor.visibleNormalAdjointBuffer[pixelIndex].x(),
                    sensor.visibleNormalAdjointBuffer[pixelIndex].y(), sensor.visibleNormalAdjointBuffer[pixelIndex].z()
                };
                const float selectedDepthAdjoint = sensor.medianDepthAdjointBuffer[pixelIndex];
                const bool useDepthDistortion = enableDepthDistortionRegularizer && depthDistortionAdjoint != 0.0f;
                const bool useVisibleNormal = !isZero3(visibleNormalAdjoint);
                const bool useSelectedDepth = selectedDepthAdjoint != 0.0f;
                const bool useNormalConsistency =
                        enableNormalConsistencyRegularizer && (useVisibleNormal || useSelectedDepth);
                const bool useIntraSlabDepth = enableIntraSlabDepthRegularizer &&
                        intraSlabDepthAdjoint != 0.0f;
                if (!useDepthDistortion && !useNormalConsistency &&
                    !useIntraSlabDepth) {
                    return;
                }
                const Ray originalRay = makePrimaryRayFromPixelJitteredFov(
                    sensor.camera, static_cast<float>(pixelX), static_cast<float>(pixelY), 0.0f, 0.0f);
                const float3 rayDirection = originalRay.direction;
                // =============================================================
                // PASS 1:
                //
                // Reconstruct exactly the individual-surface 2DGS compositing
                // stream used by the regularizer forward pass.
                // =============================================================
                SurfaceRegularizerHitRecord hits[kMaxSplatEventsPerRay];
                uint32_t hitCount = 0u;
                uint32_t medianHitIndex = kInvalidIndex;
                float transmittance = 1.0f;
                float accumulatedWeight = 0.0f;
                float accumulatedWeightedDepth = 0.0f;
                Ray regularizerRay = originalRay;
                uint32_t directPointInstanceIndex = kInvalidIndex;
                const bool canUsePointHitBatches =
                        pointHitBatchSize > 1u &&
                        tryGetSinglePointCloudInstance(scene, directPointInstanceIndex);

                auto recordRegularizerHit =
                    [&](const LocalSurfelLayerHit &surfaceHit) -> bool {
                    const uint32_t primitiveIndex = surfaceHit.primitiveIndex;
                    if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) {
                        return true;
                    }
                    const Point &surfel = scene.points[primitiveIndex];
                    const float2 uv = surfaceHit.uv();
                    const float alphaGeom = surfaceHit.alphaGeom;
                    if (alphaGeom <= kAlphaEpsilon) {
                        return true;
                    }
                    const float alphaEffective = alphaGeom * surfel.opacity;
                    if (alphaEffective <= kAlphaEpsilon && !useIntraSlabDepth) {
                        return true;
                    }
                    const float depth = dot(surfaceHit.position() - sensor.camera.pos, sensor.camera.forward);
                    if (depth <= 0.0f) {
                        return true;
                    }
                    const float ndcDepth = depthDistortionCoordinate(depth, settings.depthDistortionWorldSpace);
                    const float compositeWeight = transmittance * alphaEffective;
                    SurfaceRegularizerHitRecord &record = hits[hitCount];
                    record.primitiveIndex = primitiveIndex;
                    record.setFootprint(surfaceHit.position(), uv, alphaGeom);
                    record.alphaEffective = alphaEffective;
                    record.transmittanceBefore = transmittance;
                    record.compositeWeight = compositeWeight;
                    record.depth = depth;
                    record.ndcDepth = ndcDepth;
                    float3 orientedNormal = normalize(cross(surfel.tanU, surfel.tanV));
                    if (dot(orientedNormal, -rayDirection) < 0.0f) { orientedNormal = -orientedNormal; }
                    record.nx = orientedNormal.x();
                    record.ny = orientedNormal.y();
                    record.nz = orientedNormal.z();
                    // ---------------------------------------------------------
                    // Select the first hit reaching the accumulated-opacity threshold.
                    //
                    // The median selection is discrete. Only the selected hit
                    // receives the median-depth adjoint below. If the threshold
                    // is not reached, retain the last valid candidate for either
                    // forward fallback. Invalid forward depths receive no adjoint.
                    // ---------------------------------------------------------
                    // Other regularizers may retain zero-opacity records;
                    // those cannot become the forward depth fallback.
                    const bool positiveMedianCandidate = alphaEffective > kAlphaEpsilon;
                    if (positiveMedianCandidate &&
                        (medianHitIndex == kInvalidIndex || accumulatedWeight < settings.medianDepthThreshold)) {
                        medianHitIndex = hitCount;
                    }
                    accumulatedWeight += compositeWeight;
                    accumulatedWeightedDepth += compositeWeight * depth;
                    ++hitCount;
                    transmittance *= 1.0f - alphaEffective;
                    return transmittance > kAlphaEpsilon;
                };

                if (canUsePointHitBatches) {
                    for (uint32_t traversalIndex = 0u;
                         traversalIndex < maxSurfaceHits && hitCount < kMaxSplatEventsPerRay;) {
                        LocalSurfelLayerHit pointHits[kMaxPointHitBatch];
                        uint32_t pointInstanceIndex = kInvalidIndex;
                        const uint32_t remainingTraversalBudget = maxSurfaceHits - traversalIndex;
                        const uint32_t batchCapacity =
                                pointHitBatchSize < remainingTraversalBudget
                                    ? pointHitBatchSize
                                    : remainingTraversalBudget;
                        const uint32_t batchHitCount = collectScenePointHitsDirect(
                            regularizerRay,
                            scene,
                            RayEpsilon,
                            std::numeric_limits<float>::infinity(),
                            pointHits,
                            batchCapacity,
                            pointInstanceIndex);

                        if (batchHitCount == 0u) {
                            break;
                        }

                        float furthestConsumedT = 0.0f;
                        bool keepTracingRegularizer = true;
                        for (uint32_t batchIndex = 0u;
                             batchIndex < batchHitCount &&
                             traversalIndex < maxSurfaceHits &&
                             hitCount < kMaxSplatEventsPerRay;
                             ++batchIndex) {
                            const LocalSurfelLayerHit &surfaceHit = pointHits[batchIndex];
                            furthestConsumedT = sycl::fmax(furthestConsumedT, surfaceHit.tWorld);
                            keepTracingRegularizer = recordRegularizerHit(surfaceHit);
                            ++traversalIndex;
                            if (!keepTracingRegularizer) {
                                break;
                            }
                        }

                        if (furthestConsumedT <= 0.0f) {
                            break;
                        }

                        advanceRayPast(regularizerRay, furthestConsumedT, RayEpsilon);
                        if (!keepTracingRegularizer || batchHitCount < batchCapacity) {
                            break;
                        }
                    }
                } else {
                    for (uint32_t traversalIndex = 0u;
                         traversalIndex < maxSurfaceHits && hitCount < kMaxSplatEventsPerRay;
                         ++traversalIndex) {
                        WorldHit worldHit{};
                        intersectScene(regularizerRay, &worldHit, scene);
                        if (!worldHit.hit) { break; }
                        buildIntersectionNormal(scene, worldHit);
                        const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
                        if (instance.geometryType != GeometryType::PointCloud) {
                            break;
                        }

                        LocalSurfelLayerHit surfaceHit{};
                        surfaceHit.tWorld = worldHit.t;
                        surfaceHit.primitiveIndex = worldHit.primitiveIndex;
                        surfaceHit.alphaGeom = worldHit.alphaGeom;
                        surfaceHit.setPosition(worldHit.hitPositionW);
                        surfaceHit.setUV(phiInverse(worldHit.hitPositionW, scene.points[worldHit.primitiveIndex]));

                        const bool keepTracingRegularizer = recordRegularizerHit(surfaceHit);
                        advanceRayPast(regularizerRay, worldHit.t);
                        if (!keepTracingRegularizer) { break; }
                    }
                }
                if (hitCount == 0u && !useIntraSlabDepth) { return; }
                const bool usedConsensus = useNormalConsistency && useSelectedDepth && !normalFromDepthUseMeanDepth
                        && settings.surfaceDepthUseSlabConsensus && medianHitIndex != kInvalidIndex
                        && propagateSelectedLayerDepth(scene, settings, sensor.camera, originalRay,
                            hits[medianHitIndex].primitiveIndex, hits[medianHitIndex].depth,
                            selectedDepthAdjoint, normalGradients, debugImage, pixelIndex);
                const float selectedMeanDepth = accumulatedWeight > kAlphaEpsilon
                                                    ? accumulatedWeightedDepth / accumulatedWeight
                                                    : 0.0f;
                // =============================================================
                // PASS 2:
                //
                // Reverse through the ordered individual-surface stream.
                //
                // Depth distortion:
                //
                //   Gamma = sum_{i<j} w_i w_j penalty(m_i-m_j)
                //   World mode: absolute or squared camera-forward depth differences.
                //   NDC mode: squared differences, as in 2DGS.
                //
                // Normal:
                //
                //   N_render = sum_i w_i n_i
                //
                // gives:
                //
                //   dL/dw_i = barN dot n_i
                //   dL/dn_i = w_i barN
                // =============================================================
                float barNextTransmittanceDepth = 0.0f;
                float barNextTransmittanceNormal = 0.0f;
                for (int32_t reverseIndex = static_cast<int32_t>(hitCount) - 1; reverseIndex >= 0; --reverseIndex) {
                    const uint32_t hitIndex = static_cast<uint32_t>(reverseIndex);
                    const SurfaceRegularizerHitRecord &hit = hits[hitIndex];
                    const Point &surfel = scene.points[hit.primitiveIndex];
                    // =========================================================
                    // DEPTH DISTORTION
                    // =========================================================
                    float barWeightDepth = 0.0f;
                    float barDepthDepth = 0.0f;
                    if (useDepthDistortion && depthDistortionDepthAccepted(
                            hit.depth, settings.depthDistortionWorldSpace)) {
                        const float depthToNdcDerivative =
                            depthDistortionCoordinateDerivative(hit.depth, settings.depthDistortionWorldSpace);
                        for (uint32_t otherIndex = 0u; otherIndex < hitCount; ++otherIndex) {
                            if (otherIndex == hitIndex) { continue; }
                            if (!depthDistortionDepthAccepted(hits[otherIndex].depth,
                                    settings.depthDistortionWorldSpace)) {
                                continue;
                            }

                            const bool hitIsUpper = otherIndex < hitIndex;
                            const SurfaceRegularizerHitRecord &lowerHit = hitIsUpper ? hits[otherIndex] : hit;
                            const SurfaceRegularizerHitRecord &upperHit = hitIsUpper ? hit : hits[otherIndex];
                            const float ndcDepthDelta = upperHit.ndcDepth - lowerHit.ndcDepth;
                            const float absoluteDepthDelta = sycl::fabs(ndcDepthDelta);
                            const float pairPenalty = settings.depthDistortionWorldSpace && !settings.depthDistortionSquared
                                ? absoluteDepthDelta : ndcDepthDelta * ndcDepthDelta;
                            // Choose the zero subgradient at coincident depths.
                            const float depthDeltaSign = ndcDepthDelta > 0.0f ? 1.0f :
                                (ndcDepthDelta < 0.0f ? -1.0f : 0.0f);
                            const float depthPairWeight =
                                    lowerHit.compositeWeight * upperHit.compositeWeight * depthDistortionAdjoint *
                                    (settings.depthDistortionWorldSpace && !settings.depthDistortionSquared ? 1.0f : 2.0f * absoluteDepthDelta);

                            if (hitIsUpper) {
                                barDepthDepth += depthPairWeight * depthDeltaSign * depthToNdcDerivative;
                                barWeightDepth += lowerHit.compositeWeight *
                                                  pairPenalty * depthDistortionAdjoint;

                            } else {
                                barDepthDepth -= depthPairWeight * depthDeltaSign * depthToNdcDerivative;
                                barWeightDepth += upperHit.compositeWeight *
                                                  pairPenalty * depthDistortionAdjoint;

                            }
                        }
                    }
                    // =========================================================
                    // NORMAL CONSISTENCY
                    // =========================================================
                    float barWeightNormal = 0.0f;
                    float barDepthNormal = 0.0f;
                    float3 barOrientedNormal{0.0f};
                    if (useNormalConsistency) {
                        if (useVisibleNormal) {
                            barWeightNormal = dot(visibleNormalAdjoint, float3{hit.nx, hit.ny, hit.nz});
                            barOrientedNormal = hit.compositeWeight * visibleNormalAdjoint;
                        }
                        if (useSelectedDepth && normalFromDepthUseMeanDepth && accumulatedWeight > kAlphaEpsilon) {
                            const float invAccumulatedWeight = 1.0f / accumulatedWeight;
                            barDepthNormal += hit.compositeWeight * invAccumulatedWeight * selectedDepthAdjoint;
                            barWeightNormal += (hit.depth - selectedMeanDepth) * invAccumulatedWeight *
                                    selectedDepthAdjoint;
                        }
                        if (useSelectedDepth && !normalFromDepthUseMeanDepth && !usedConsensus && hitIndex == medianHitIndex) {
                            barDepthNormal += selectedDepthAdjoint;
                        }
                    }
                    // =========================================================
                    // Reverse alpha compositing independently for the depth and
                    // normal losses so their gradients remain in separate
                    // PointGradients buffers.
                    //
                    // w_i     = T_i alpha_i
                    // T_{i+1} = T_i (1-alpha_i)
                    //
                    // barAlpha_i =
                    //     T_i (barW_i - barT_{i+1})
                    //
                    // barT_i =
                    //     alpha_i barW_i +
                    //     (1-alpha_i) barT_{i+1}
                    // =========================================================
                    float barAlphaDepth = 0.0f;
                    if (useDepthDistortion) {
                        barAlphaDepth = hit.transmittanceBefore * (barWeightDepth - barNextTransmittanceDepth);
                        barNextTransmittanceDepth =
                                hit.alphaEffective * barWeightDepth + (1.0f - hit.alphaEffective) *
                                barNextTransmittanceDepth;
                    }
                    float barAlphaNormal = 0.0f;
                    if (useNormalConsistency) {
                        barAlphaNormal = hit.transmittanceBefore * (barWeightNormal - barNextTransmittanceNormal);
                        barNextTransmittanceNormal =
                                hit.alphaEffective * barWeightNormal + (1.0f - hit.alphaEffective) *
                                barNextTransmittanceNormal;
                    }
                    const SurfaceRegularizerConstituentGradient depthGradient =
                            differentiateSurfaceRegularizerConstituent(surfel, hit, rayDirection, sensor.camera.forward,
                                                                       sensor.camera, barAlphaDepth, barDepthDepth,
                                                                       float3{0.0f});
                    const SurfaceRegularizerConstituentGradient normalGradient =
                            differentiateSurfaceRegularizerConstituent(surfel, hit, rayDirection, sensor.camera.forward,
                                                                       sensor.camera, barAlphaNormal, barDepthNormal,
                                                                       barOrientedNormal);
                    // =========================================================
                    // DEPTH DISTORTION OUTPUT
                    //
                    // =========================================================
                    float3 depthRotationGradient{0.0f};
                    if (useDepthDistortion) {
                        atomicAddFloat3(depthGradients.gradPosition[hit.primitiveIndex], depthGradient.position);
                        depthRotationGradient = computeLocalRotationGradientFromTangentGradients(
                            surfel.tanU, surfel.tanV, depthGradient.tangentU, depthGradient.tangentV);
                        atomicAddFloat3(depthGradients.gradRotation[hit.primitiveIndex], depthRotationGradient);
                        atomicAddFloat2(depthGradients.gradScale[hit.primitiveIndex], float2{depthGradient.scaleU, depthGradient.scaleV});
                        atomicAddFloat(depthGradients.gradOpacity[hit.primitiveIndex], depthGradient.opacity);
                        //atomicAddFloat(depthGradients.gradBeta[hit.primitiveIndex], depthGradient.beta);
                    }
                    // =========================================================
                    // NORMAL CONSISTENCY OUTPUT
                    // =========================================================
                    float3 normalRotationGradient{0.0f};
                    if (useNormalConsistency) {
                        // Treat opacity and profile beta as fixed in the normal loss.
                        atomicAddFloat3(normalGradients.gradPosition[hit.primitiveIndex], normalGradient.position);
                        normalRotationGradient = computeLocalRotationGradientFromTangentGradients(
                            surfel.tanU, surfel.tanV, normalGradient.tangentU, normalGradient.tangentV);
                        atomicAddFloat3(normalGradients.gradRotation[hit.primitiveIndex], normalRotationGradient);
                        atomicAddFloat2(normalGradients.gradScale[hit.primitiveIndex],
                                        float2{normalGradient.scaleU, normalGradient.scaleV});
                        //atomicAddFloat(normalGradients.gradOpacity[hit.primitiveIndex], normalGradient.opacity);
                        //atomicAddFloat(normalGradients.gradBeta[hit.primitiveIndex], normalGradient.beta);
                    }
                    // =========================================================
                    // DEBUG
                    // =========================================================
                    if (writeDebugImages) {
                        const float appliedDepthScaleU = depthGradient.scaleU;
                        const float appliedDepthScaleV = depthGradient.scaleV;
                        const float appliedDepthOpacity = depthGradient.opacity;
                        const float appliedDepthBeta = depthGradient.beta;
                        const float3 totalPosition = depthGradient.position + normalGradient.position;
                        const float3 totalRotation = depthRotationGradient + normalRotationGradient;
                        SurfelGradientRecord debugRecord{};
                        debugRecord.primitiveIndex = hit.primitiveIndex;
                        debugRecord.gradPositionX = totalPosition.x();
                        debugRecord.gradPositionY = totalPosition.y();
                        debugRecord.gradPositionZ = totalPosition.z();
                        debugRecord.gradScaleU = appliedDepthScaleU + normalGradient.scaleU;
                        debugRecord.gradScaleV = appliedDepthScaleV + normalGradient.scaleV;
                        debugRecord.gradRotationX = totalRotation.x();
                        debugRecord.gradRotationY = totalRotation.y();
                        debugRecord.gradRotationZ = totalRotation.z();
                        debugRecord.gradEta = appliedDepthOpacity;
                        debugRecord.gradBeta = appliedDepthBeta;
                        accumulateDebugGradientIfSelected(debugImage, settings, pixelIndex, debugRecord);
                    }
                }

                // =============================================================
                // INTRA-SLAB DEPTH CONCENTRATION
                //
                // Rebuild the same local slabs as the forward renderer and
                // reverse
                //
                //     L_Q = 1/|Q| sum_i
                //           (n_i . (stop_gradient(x_Q) - p_i) / h)^2,
                //
                // where x_Q is the least-squares common point on the camera
                // ray. Membership and x_Q are discrete/stop-gradient. Every
                // member receives position/rotation derivatives;
                // opacity/profile weights do not enter the loss.
                // =============================================================
                if (useIntraSlabDepth) {
                    auto accumulateIntraSlabMemberGradient =
                        [&](const LocalSurfelLayerHit &memberHit,
                            const float3 &consensusPositionW,
                            float barSignedPlaneDistance) {
                        const uint32_t primitiveIndex = memberHit.primitiveIndex;
                        if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount ||
                            sycl::fabs(barSignedPlaneDistance) <= 1.0e-20f) {
                            return;
                        }

                        const Point &surfel = scene.points[primitiveIndex];
                        const float3 tangentU = surfel.tanU;
                        const float3 tangentV = surfel.tanV;
                        const float3 normalRaw = cross(tangentU, tangentV);
                        const float normalRawLengthSquared = dot(normalRaw, normalRaw);
                        if (normalRawLengthSquared <= 1.0e-16f) {
                            return;
                        }

                        const float normalRawLength = sycl::sqrt(normalRawLengthSquared);
                        const float3 memberNormalW = normalRaw / normalRawLength;
                        const float3 consensusOffsetW = consensusPositionW - surfel.position;

                        const float3 positionGradient =
                                -barSignedPlaneDistance * memberNormalW;
                        const float3 barMemberNormalW =
                                barSignedPlaneDistance * consensusOffsetW;
                        const float3 barNormalRaw =
                                (barMemberNormalW -
                                 memberNormalW * dot(memberNormalW, barMemberNormalW)) /
                                normalRawLength;
                        const float3 tangentUGradient = cross(tangentV, barNormalRaw);
                        const float3 tangentVGradient = cross(barNormalRaw, tangentU);

                        atomicAddFloat3(
                            intraSlabDepthGradients.gradPosition[primitiveIndex],
                            positionGradient);
                        const float3 rotationGradient = computeLocalRotationGradientFromTangentGradients(
                            tangentU, tangentV, tangentUGradient, tangentVGradient);
                        atomicAddFloat3(intraSlabDepthGradients.gradRotation[primitiveIndex], rotationGradient);

                        if (writeDebugImages) {
                            SurfelGradientRecord debugRecord{};
                            debugRecord.primitiveIndex = primitiveIndex;
                            debugRecord.gradPositionX = positionGradient.x();
                            debugRecord.gradPositionY = positionGradient.y();
                            debugRecord.gradPositionZ = positionGradient.z();
                            debugRecord.gradRotationX = rotationGradient.x();
                            debugRecord.gradRotationY = rotationGradient.y();
                            debugRecord.gradRotationZ = rotationGradient.z();
                            accumulateDebugGradientIfSelected(debugImage, settings, pixelIndex, debugRecord);
                        }
                    };

                    auto accumulateIntraSlabLayerGradient =
                        [&](const PointCloudLocalLayer &localLayer) {
                        if (localLayer.hitCount <= 1u) {
                            return;
                        }

                        const PointCloudLocalLayerConsensus slabConsensus =
                                computePointCloudLocalLayerConsensus(
                                    localLayer,
                                    originalRay,
                                    scene);
                        if (slabConsensus.valid == 0u) {
                            return;
                        }

                        const float inverseMemberCount =
                                1.0f / static_cast<float>(localLayer.hitCount);
                        const float inverseSlabThicknessSquared =
                                1.0f / (localLayerDepthEpsilon * localLayerDepthEpsilon);
                        for (uint32_t localHitIndex = 0u;
                             localHitIndex < localLayer.hitCount;
                             ++localHitIndex) {
                            const LocalSurfelLayerHit &localHit = localLayer.hits[localHitIndex];
                            const Point &memberSurfel = scene.points[localHit.primitiveIndex];
                            const float3 normalRaw = cross(memberSurfel.tanU, memberSurfel.tanV);
                            const float normalRawLengthSquared = dot(normalRaw, normalRaw);
                            if (normalRawLengthSquared <= 1.0e-16f) {
                                continue;
                            }
                            const float3 memberNormalW =
                                    normalRaw / sycl::sqrt(normalRawLengthSquared);
                            const float signedPlaneDistance =
                                    dot(memberNormalW,
                                        slabConsensus.pointW - memberSurfel.position);
                            const float barSignedPlaneDistance =
                                    2.0f * intraSlabDepthAdjoint * signedPlaneDistance *
                                    inverseMemberCount * inverseSlabThicknessSquared;
                            accumulateIntraSlabMemberGradient(
                                localHit,
                                slabConsensus.pointW,
                                barSignedPlaneDistance);
                        }
                    };

                    Ray slabRay = originalRay;
                    float slabRenderingTransmittance = 1.0f;
                    if (canUsePointHitBatches) {
                        for (uint32_t traversalIndex = 0u;
                             traversalIndex < maxSurfaceHits;) {
                            LocalSurfelLayerHit pointHits[kMaxPointHitBatchWithLookahead];
                            uint32_t pointInstanceIndex = kInvalidIndex;
                            const uint32_t hitCount = collectScenePointHitsDirect(
                                slabRay,
                                scene,
                                RayEpsilon,
                                std::numeric_limits<float>::infinity(),
                                pointHits,
                                pointHitBatchLookaheadCapacity,
                                pointInstanceIndex);
                            if (hitCount == 0u) {
                                break;
                            }

                            const uint32_t coreHitCount =
                                    hitCount < pointHitBatchSize ? hitCount : pointHitBatchSize;
                            uint32_t hitCursor = 0u;
                            float furthestConsumedT = 0.0f;
                            while (hitCursor < coreHitCount && traversalIndex < maxSurfaceHits) {
                                const uint32_t oldHitCursor = hitCursor;
                                const LocalSurfelLayerHit &anchorHit = pointHits[hitCursor];
                                const PointCloudLocalLayer localLayer = buildPointCloudLocalLayerFromHits(
                                    slabRay,
                                    anchorHit,
                                    pointHits + hitCursor,
                                    hitCount - hitCursor,
                                    scene,
                                    localLayerDepthEpsilon,
                                    maxLocalSurfelHits,
                                    localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepth);
                                accumulateIntraSlabLayerGradient(localLayer);
                                ++traversalIndex;
                                furthestConsumedT = sycl::fmax(furthestConsumedT, localLayer.furthestT);
                                slabRenderingTransmittance *= localLayer.transmission;

                                while (hitCursor < hitCount &&
                                       pointHits[hitCursor].tWorld <= localLayer.furthestT + RayEpsilon) {
                                    ++hitCursor;
                                }
                                if (hitCursor == oldHitCursor) {
                                    ++hitCursor;
                                }
                                if (slabRenderingTransmittance <= kAlphaEpsilon) {
                                    break;
                                }
                            }

                            const bool consumedAllFetchedHits = hitCursor >= hitCount;
                            if (furthestConsumedT <= 0.0f) {
                                break;
                            }
                            advanceRayPast(slabRay, furthestConsumedT, RayEpsilon);
                            if (slabRenderingTransmittance <= kAlphaEpsilon ||
                                (consumedAllFetchedHits && hitCount < pointHitBatchLookaheadCapacity)) {
                                break;
                            }
                        }
                    } else {
                        for (uint32_t traversalIndex = 0u;
                             traversalIndex < maxSurfaceHits;
                             ++traversalIndex) {
                            WorldHit worldHit{};
                            intersectScene(slabRay, &worldHit, scene);
                            if (!worldHit.hit) {
                                break;
                            }
                            buildIntersectionNormal(scene, worldHit);
                            const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
                            if (instance.geometryType != GeometryType::PointCloud) {
                                break;
                            }

                            const PointCloudLocalLayer localLayer = collectPointCloudLocalLayer(
                                slabRay,
                                worldHit,
                                instance,
                                scene,
                                localLayerDepthEpsilon,
                                maxLocalSurfelHits,
                                localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepth);
                            accumulateIntraSlabLayerGradient(localLayer);
                            advanceRayPast(slabRay, localLayer.furthestT, RayEpsilon);
                        }
                    }
                }

            });
        dispatch.submitted(kernelEvent8);
        waitForAdjointKernelTiming(kernelEvent8);
    }
}
