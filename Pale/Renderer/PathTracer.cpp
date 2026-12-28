//
// Created by magnus-desktop on 8/28/25.
//
module;

#include <sycl/sycl.hpp>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include "Kernels/SyclBridge.h"
#include "Kernels/ForwardPathTracing.h"
#include "Kernels/PostprocessKernel.h"
#include "Kernels/PrimalKernels.h"
#include "Kernels/KernelHelpers.h"
#include "AdjointKernelProgress.h"
#include "Core/ScopedTimer.h"

module Pale.Render.PathTracer;

import Pale.Log;
import Pale.Render.BVH;

namespace Pale {
    PathTracer::PathTracer(sycl::queue q, const PathTracerSettings &settings)
        : m_queue(q), m_settings(settings) {
        m_cameraArguments = sycl::malloc_device<CameraGatherArguments>(1, m_queue);
        if (!m_cameraArguments) throw std::bad_alloc();
    }

    static PlanarLightGuide makeReflectedLightGuide(const SceneBuild::BuildProducts& bp) {
        PlanarLightGuide guide;
        if (bp.lights.empty()) return guide;
        // Rank finite reflectors by effective world area times their specular peak.
        // This keeps the per-bounce cost independent of the number of scene surfels.
        double best = 0.0;
        for (const auto& instance : bp.instances) {
            if (instance.geometryType != GeometryType::PointCloud) continue;
            const auto& range = bp.pointCloudRanges[instance.geometryIndex];
            const auto& tf = bp.transforms[instance.transformIndex];
            for (uint32_t j = 0; j < range.visibleCount(); ++j) {
                const auto& p = bp.points[range.firstPoint + range.localIndex(j)];
                if (p.metalness <= 0.f || p.opacity <= 0.f || p.isEmissive()) continue;
                const auto u = transformDisplacement(tf.objectToWorld, p.scale.x()*p.tanU);
                const auto v = transformDisplacement(tf.objectToWorld, p.scale.y()*p.tanV);
                const auto areaVector = cross(u,v);
                const float area = length(areaVector);
                const float exponent = 4.f*std::exp(p.beta);
                const float rough = std::max(p.roughness, kMinimumGgxRoughness);
                const float alpha = rough*rough;
                const float color = std::max({p.albedo.x(), p.albedo.y(), p.albedo.z()});
                const double score = double(area)*p.opacity*p.metalness*color*(1.f-alpha*alpha) /
                                     ((1.0+exponent)*alpha*alpha);
                if (!(score > best) || !std::isfinite(score)) continue;
                best = score;
                guide.center = toWorldPoint(p.position,tf);
                guide.normal = areaVector/area;
                guide.dualU = cross(v,guide.normal)/area;
                guide.dualV = cross(guide.normal,u)/area;
                guide.alpha = alpha;
                guide.opacity = p.opacity;
                guide.betaExponent = exponent;
            }
        }
        if (best == 0.0) return guide;
        for (const auto& light : bp.lights) {
            if (light.lightType != LightType::Surfel) continue;
            const auto& p = bp.points[light.primitiveIndex];
            const auto& tf = bp.transforms[light.transformIndex];
            const auto u = transformDisplacement(tf.objectToWorld, p.scale.x()*p.tanU);
            const auto v = transformDisplacement(tf.objectToWorld, p.scale.y()*p.tanV);
            const float area = length(cross(u,v));
            const float k = 4.f*std::exp(p.beta);
            const float power = area*p.opacity*(p.emission.x()+p.emission.y()+p.emission.z())/(1.f+k);
            if (!(power > 0.f) || !std::isfinite(power)) continue;
            uint32_t slot = guide.count;
            if (slot == PlanarLightGuide::maxLamps) {
                slot = 0;
                for (uint32_t i = 1; i < guide.count; ++i)
                    if (guide.lamps[i].power < guide.lamps[slot].power) slot = i;
                if (power <= guide.lamps[slot].power) continue;
            } else ++guide.count;
            auto& lamp = guide.lamps[slot];
            const auto center = toWorldPoint(p.position,tf);
            lamp.height = dot(center-guide.center,guide.normal);
            lamp.image = center-2.f*lamp.height*guide.normal;
            const auto normal = cross(u,v)/area;
            lamp.normal = normal-2.f*dot(normal,guide.normal)*guide.normal;
            lamp.rmsRadius = std::sqrt((dot(u,u)+dot(v,v))/(2.f*(k+2.f)));
            lamp.power = power;
        }
        return guide;
    }

    void PathTracer::setScene(const GPUSceneBuffers &scene, const SceneBuild::BuildProducts &bp) {
        m_sceneGPU = scene;
        m_reflectedLightGuide = makeReflectedLightGuide(bp);
    }

    PathTracer::~PathTracer() {
        m_queue.wait();
        freeForwardPaths(m_queue, m_forwardPaths);
        sycl::free(m_cameraArguments, m_queue);
        m_replayWorkspace.release(m_queue);
        if (m_hasShadowRims) sycl::free(m_hasShadowRims, m_queue);
        if (m_replayArguments) sycl::free(m_replayArguments, m_queue);
    }

    void PathTracer::renderCameraDiagnostics(const SensorGPU& sensor) {
        ScopedTimer timer("Camera diagnostics", spdlog::level::debug);
        RenderPackage pkg{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .cameraArguments = m_cameraArguments,
            .sensors = {sensor},
            .numSensors = 1u
        };
        pkg.settings.computeSurfaceDiagnostics = true;
        pkg.settings.emitterSamples = 0u; // The shared-height experiment has its own lighting loop.
        launchCameraGatherKernel(pkg, 0u, /*pathCoverage=*/true);
        launchPostProcessKernel(pkg); // Preserve coverage alpha for transparent screenshots.
        m_queue.wait_and_throw();
    }

    void PathTracer::renderDenoiseGuides(const GPUSceneBuffers& scene, PathTracerSettings settings,
                                         CameraGPU camera, DenoiseGuides* output) {
        submitCameraDenoiseGuides(m_queue, scene, settings, camera, output, m_cameraArguments);
    }

    PrimaryHitCache PathTracer::renderForward(std::vector<SensorGPU> &sensor, bool waitForCompletion) {
        if (m_settings.ggxSlabShadingNormal &&
            (m_settings.integratorKind != IntegratorKind::pathTracing || m_settings.surfelBrdfKind != SurfelBrdfKind::Ggx))
            throw std::invalid_argument("ggx_slab_shading_normal requires path_tracing with ggx");
        ScopedTimer forwardTimer("Rendering time", spdlog::level::debug);
        if (m_primalActivityStats) {
            clearPrimalActivityStats(m_queue, *m_primalActivityStats);
        }

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .cameraArguments = m_cameraArguments,
            .replayWorkspace = &m_replayWorkspace,
            .gradients = {},
            .primalActivityStats = m_primalActivityStats
                ? *m_primalActivityStats
                : PrimalActivityStats{},
            .sensors = sensor,
            .debugImages = nullptr,
            .numSensors = static_cast<uint32_t>(sensor.size())
        };

        Log::PA_TRACE("Rendering {} point(s)", renderPackage.scene.pointCount);

        switch (m_settings.integratorKind) {
            case IntegratorKind::hybrid:
            case IntegratorKind::pathTracing:
                submitForwardPaths(renderPackage, m_forwardPaths, m_reflectedLightGuide);
                break;
            case IntegratorKind::direct:
                submitDirectLighting(renderPackage);
                break;
        }

        if (waitForCompletion) {
            ScopedTimer timer("Forward final queue wait", spdlog::level::debug);
            m_queue.wait();
        }
        return renderPackage.primaryHits;
    }

    void PathTracer::renderBackward(std::vector<SensorGPU> &sensors, PointGradients &gradients,
                                    DebugImages *debugImages, bool waitForCompletion,
                                    bool computeCloneStatistics, PrimaryHitCache primaryHits) {
        const AdjointKernelProgressScope kernelProgress(m_queue);
        if (!m_replayArguments) {
            m_replayArguments = sycl::malloc_device<ReplayLaunchArguments>(1, m_queue);
            if (!m_replayArguments) throw std::bad_alloc();
        }
        if (m_settings.adjointShortPathCache && m_settings.adjointShadowFootprintSamples && !m_hasShadowRims) {
            m_hasShadowRims = sycl::malloc_device<uint32_t>(1, m_queue);
            if (!m_hasShadowRims) throw std::bad_alloc();
        }
        Log::PA_DEBUG("Submitting Adjoint rendering pass");

        ScopedTimer adjointTimer("Adjoint pass total", spdlog::level::debug);

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .hasShadowRims = m_hasShadowRims,
            .replayWorkspace = &m_replayWorkspace,
            .primaryHits = primaryHits,
            .gradients = gradients,
            .sensors = sensors,
            .debugImages = debugImages,
            .numSensors = static_cast<uint32_t>(sensors.size()),
        };
        submitAdjointKernel(renderPackage, computeCloneStatistics, m_reflectedLightGuide, m_replayArguments);
        if (waitForCompletion) m_queue.wait();
    }

    void PathTracer::renderSurfaceRegularizersBackward(
        std::vector<SensorGPU> &sensors,
        PointGradients &depthDistortionGradients,
        PointGradients &normalConsistencyGradients,
        PointGradients &intraSlabDepthGradients,
        DebugImages *debugImages, bool waitForCompletion) {
        const AdjointKernelProgressScope kernelProgress(m_queue);
        Log::PA_DEBUG("Submitting surface regularizer backward pass");

        ScopedTimer regularizerTimer("Surface regularizer backward total", spdlog::level::debug);

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .gradients = depthDistortionGradients,
            .depthDistortionGradients = depthDistortionGradients,
            .normalConsistencyGradients = normalConsistencyGradients,
            .intraSlabDepthGradients = intraSlabDepthGradients,
            .sensors = sensors,
            .debugImages = debugImages,
            .numSensors = static_cast<uint32_t>(sensors.size()),
        };

        submitSurfaceRegularizersKernel(renderPackage);
        if (waitForCompletion) m_queue.wait();
    }

}
