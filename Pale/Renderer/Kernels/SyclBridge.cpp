#include <sycl/sycl.hpp>
#include <stdexcept>
#include <string>

#include "PostprocessKernel.h"
#include "Core/ScopedTimer.h"
#include "Renderer/GPUDataStructures.h"
#include "Renderer/Kernels/KernelHelpers.h"
#include "Renderer/Kernels/PrimalKernels.h"
#include "Renderer/Kernels/AdjointKernels.h"
#include "Renderer/Kernels/SyclBridge.h"
#include "ForwardPathTracing.h"

import Pale.Log;

namespace Pale {
    static void waitForProfiling(sycl::queue& queue) {
        if (ScopedTimerDetail::isProfilingEnabled() ||
            ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug)) {
            queue.wait();
        }
    }

    void submitDirectLighting(RenderPackage& pkg) {
        ScopedTimer timer("Forward direct lighting", spdlog::level::debug);
        if (!pkg.settings.pathSamples ||
            uint64_t(pkg.settings.pathSampleOffset) + pkg.settings.pathSamples - 1 > UINT32_MAX)
            throw std::invalid_argument("Invalid direct lighting sample interval");
        if (uint64_t(pkg.settings.pathSamples) * pkg.settings.emitterSamples > UINT32_MAX)
            throw std::invalid_argument("Too many direct samples per emitter");
        // Primary geometry, coverage and activity are independent of the light samples.
        for (uint32_t camera = 0; camera < pkg.numSensors; ++camera) {
            launchCameraGatherKernel(pkg, camera);
            waitForProfiling(pkg.queue);
        }
        ScopedTimer postprocess("Post Processing launch+wait", spdlog::level::debug);
        launchPostProcessKernel(pkg);
        waitForProfiling(pkg.queue);
    }

    static void clearAdjointPointGradients(RenderPackage& pkg) {
        auto& queue = pkg.queue;
        auto& gradients = pkg.gradients;
        const size_t pointCount = gradients.numPoints;
        const size_t cameraSlotCount = gradients.cameraSlotCount;
        const size_t primitiveCameraCount = pointCount * cameraSlotCount;
        if (pointCount == 0u) {
            return;
        }
        queue.fill(gradients.gradPosition, float3{0.0f, 0.0f, 0.0f}, pointCount);
        // A null cloneSignal disables footprint writes and preserves the
        // statistics of a separate density replay across the optimizer pass.
        if (gradients.cloneSignal)
            queue.fill(gradients.cloneSignal, float3{0.0f, 0.0f, 0.0f}, pointCount);
        queue.fill(gradients.gradRotation, float3{0.0f, 0.0f, 0.0f}, pointCount);
        queue.fill(gradients.gradScale, float2{0.0f, 0.0f}, pointCount);
        queue.fill(gradients.gradAlbedo, float3{0.0f, 0.0f, 0.0f}, pointCount);
        queue.fill(gradients.gradEmission, float3{0.0f, 0.0f, 0.0f}, pointCount);
        queue.fill(gradients.gradOpacity, 0.0f, pointCount);
        queue.fill(gradients.gradBeta, 0.0f, pointCount);
        queue.fill(gradients.gradRoughness, 0.0f, pointCount);
        queue.fill(gradients.gradMetalness, 0.0f, pointCount);
        // The optional derived-statistics kernel overwrites every output row,
        // including points with no contributing cameras. No preclear is needed.
        if (cameraSlotCount > 0u) {
            if (gradients.gradPositionPerPrimitivePerCamera) {
                queue.fill(gradients.gradPositionPerPrimitivePerCamera, float3{0.0f, 0.0f, 0.0f}, primitiveCameraCount);
                queue.fill(gradients.gradPositionRecordCountPerPrimitivePerCamera, 0u, primitiveCameraCount);
            }
            if (gradients.cloneSignal) {
                queue.fill(gradients.cloneSignalPerPrimitivePerCamera, float3{0.0f, 0.0f, 0.0f}, primitiveCameraCount);
                queue.fill(gradients.cloneImageSignalPerPrimitivePerCamera, float3{0.0f, 0.0f, 0.0f}, primitiveCameraCount);
                queue.fill(gradients.cloneSignalRecordCountPerPrimitivePerCamera, 0u, primitiveCameraCount);
            }
        }
    }

    // ---- Orchestrator -------------------------------------------------------
    void submitAdjointKernel(RenderPackage& pkg, bool computeCloneStatistics, const PlanarLightGuide& replayGuide,
                             ReplayLaunchArguments* arguments) {
        if (pkg.settings.sharedHeightEnabled)
            throw std::runtime_error("Shared-height rendering is forward-only; its adjoint is not implemented.");
        {
            ScopedTimer timer("Adjoint setup: clear point gradients", spdlog::level::debug);
            clearAdjointPointGradients(pkg);
            if (ScopedTimerDetail::isProfilingEnabled()) pkg.queue.wait_and_throw();
        }

        for (size_t cameraIndex = 0; cameraIndex < pkg.numSensors; ++cameraIndex) {
            if (pkg.settings.renderDebugGradientImages && pkg.debugImages != nullptr) {
                ScopedTimer timer("Adjoint setup: clear debug gradient images", spdlog::level::debug);
                const auto& d = pkg.debugImages[cameraIndex];
                for (auto* channel : {d.framebufferPosX, d.framebufferPosY, d.framebufferPosZ,
                                      d.framebufferRotX, d.framebufferRotY, d.framebufferRotZ,
                                      d.framebufferScaleU, d.framebufferScaleV, d.framebufferOpacity,
                                      d.framebufferAlbedo, d.framebufferBeta})
                    pkg.queue.fill(channel, 0.0f, d.numPixels);
                waitForProfiling(pkg.queue);
            }

            // Deterministic coverage is differentiated once, independently of
            // the number of sampled radiance paths or secondary bounces.
            {
                ScopedTimer coverage("Adjoint: coverage");
                launchCameraCoverageBackwardKernel(pkg, static_cast<uint32_t>(cameraIndex));
                if (ScopedTimerDetail::isProfilingEnabled()) pkg.queue.wait_and_throw();
            }
            ScopedTimer replay("Adjoint: path replay");
            launchPathReplayCamera(pkg, static_cast<uint32_t>(cameraIndex), replayGuide, arguments);
            if (ScopedTimerDetail::isProfilingEnabled()) pkg.queue.wait_and_throw();
        }

        if (computeCloneStatistics && pkg.gradients.cloneSignal) {
            ScopedTimer timer("Adjoint compute clone signal stats", spdlog::level::debug);
            computePerPrimitiveCloneSignalStats(pkg);
            if (ScopedTimerDetail::isProfilingEnabled()) pkg.queue.wait_and_throw();
        }
    }


    static void clearPointGradients(sycl::queue& queue, PointGradients& gradients) {
        const size_t pointCount = gradients.numPoints;
        if (pointCount == 0) {
            return;
        }
        if (gradients.gradPosition) {
            queue.fill(gradients.gradPosition, float3{0.0f, 0.0f, 0.0f}, pointCount);
        }
        if (gradients.cloneSignal) {
            queue.fill(gradients.cloneSignal, float3{0.0f, 0.0f, 0.0f}, pointCount);
        }
        if (gradients.gradRotation) {
            queue.fill(gradients.gradRotation, float3{0.0f, 0.0f, 0.0f}, pointCount);
        }
        if (gradients.gradScale) {
            queue.fill(gradients.gradScale, float2{0.0f, 0.0f}, pointCount);
        }
        if (gradients.gradAlbedo) {
            queue.fill(gradients.gradAlbedo, float3{0.0f, 0.0f, 0.0f}, pointCount);
            queue.fill(gradients.gradEmission, float3{0.0f, 0.0f, 0.0f}, pointCount);
        }
        if (gradients.gradOpacity) {
            queue.fill(gradients.gradOpacity, 0.0f, pointCount);
        }
        if (gradients.gradBeta) {
            queue.fill(gradients.gradBeta, 0.0f, pointCount);
        }
        if (gradients.gradRoughness) {
            queue.fill(gradients.gradRoughness, 0.0f, pointCount);
        }
        if (gradients.gradMetalness) {
            queue.fill(gradients.gradMetalness, 0.0f, pointCount);
        }
    }

    void submitSurfaceRegularizersKernel(RenderPackage& pkg) {
        if (pkg.settings.sharedHeightEnabled)
            throw std::runtime_error("Shared-height rendering has no surface-regularizer adjoint yet.");
        {
            ScopedTimer timer("Surface regularizer clear gradients", spdlog::level::debug);
            clearPointGradients(pkg.queue, pkg.depthDistortionGradients);
            clearPointGradients(pkg.queue, pkg.normalConsistencyGradients);
            clearPointGradients(pkg.queue, pkg.intraSlabDepthGradients);
            waitForProfiling(pkg.queue);
        }

        for (uint32_t cameraIndex = 0; cameraIndex < pkg.numSensors; ++cameraIndex) {
            auto& sensor = pkg.sensors[cameraIndex];
            const uint32_t pixelCount = sensor.width * sensor.height;

            if (!sensor.hasPlaneDepthSeed) {
                ScopedTimer timer("Surface regularizer clear median depth adjoint", spdlog::level::debug);
                pkg.queue.fill(sensor.medianDepthAdjointBuffer, 0.0f, pixelCount);
                waitForProfiling(pkg.queue);
            }

            if (!sensor.planeDepthOnly && pkg.settings.normalConsistencyWeight != 0.0f) {
                ScopedTimer timer("launchNormalFromDepthAdjointKernel", spdlog::level::debug);
                launchNormalFromDepthAdjointKernel(pkg, cameraIndex);
            }

            {
                ScopedTimer timer("launchSurfaceRegularizersBackwardKernel", spdlog::level::debug);
                launchSurfaceRegularizersBackwardKernel(pkg, cameraIndex);
            }
        }

        {
            ScopedTimer timer("Surface regularizer final wait", spdlog::level::debug);
            waitForProfiling(pkg.queue);
        }
    }

}
