//
// Created by magnus on 9/8/25.
//
#include "Renderer/Kernels/AdjointKernels.h"
#include "Renderer/AdjointSampling.h"
#include "Renderer/AdjointKernelProgress.h"
#include "AdjointGradientKernels.h"
#include "Core/ScopedTimer.h"
#include "IntersectionKernels.h"
#include "CameraCoverage.h"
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
        std::size_t ready = 0;
        for (auto& kernel : adjointKernelDispatches) {
            if (kernel.event) {
                const auto status = kernel.event->get_info<sycl::info::event::command_execution_status>();
                // On GPUs AdaptiveCpp submits after JIT/cache work. Its CPU
                // backend queues that work on a worker, so wait for completion.
                if (status == Status::complete || (!waitForKernelCompletion && status == Status::running)) {
                    kernel.ready = true;
                    kernel.event.reset();
                }
            }
            if (kernel.ready) ++ready;
            else if (!pending) pending = &kernel;
        }
        // A warm queue usually dispatches faster than the user can read this.
        if (!pending || ProgressClock::now() - pending->started < std::chrono::milliseconds(200)) return {};
        return "Preparing adjoint kernels · " + std::to_string(ready) + "/" +
            std::to_string(adjointKernelDispatches.size()) + " ready · " + std::string(pending->name);
    }

    static void waitForAdjointKernelTiming(sycl::event &event) {
        // DeviceSelector uses an in-order queue. Intermediate consumers are
        // ordered without a host barrier; retain barriers for scoped timings.
        if (ScopedTimerDetail::isProfilingEnabled() ||
            ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug)) {
            event.wait();
        }
    }
    SYCL_EXTERNAL inline float3 evaluateOutgoingRadianceWithLocalAlpha(const Point &surfel,
                                                                       const PointCloudSurfaceRecord &surfaceRecord,
                                                                       const ReconstructedSurfelState &
                                                                       reconstructedState,
                                                                       const DeviceSurfacePhotonMapGrid &photonMap,
                                                                       const GPUSceneBuffers &scene,
                                                                       const PathTracerSettings &settings,
                                                                       rng::Xorshift128 &rng128) {
        const float alpha = surfaceRecord.alphaGeom * surfel.opacity;
        const float3 indirectIrradiance = gatherDiffuseIrradianceAtPoint(
            reconstructedState.position, reconstructedState.orientedNormal, photonMap);
        const float3 indirectRadiance = indirectIrradiance * (surfel.alpha_r * surfel.albedo * M_1_PIf) * alpha;
        /*
        const float3 directRadiance =
                estimateDirectAreaLightAtDiffuseSurface(
                    scene,
                    reconstructedState.position,
                    reconstructedState.orientedNormal,
                    surfel.alpha_r * surfel.albedo, settings, rng128) * alpha;
        */
        const float3 directRadiance = estimateDirectAreaLights(
                                          scene, settings, surfaceRecord.pathId, reconstructedState.position,
                                          reconstructedState.orientedNormal, surfel.alpha_r * surfel.albedo) * alpha;
        const auto emittedRadiance = surfaceRecord.emitterFrontFacing ?
            projectEmission(settings.emitterResponse, surfel.emission) * alpha : float3{0.0f};
        return emittedRadiance + directRadiance + indirectRadiance;
    }

    SYCL_EXTERNAL inline float3 evaluateOutgoingRadianceWithLocalAlphaNoEmitters(
        const Point &surfel, const PointCloudSurfaceRecord &surfaceRecord,
        const ReconstructedSurfelState &reconstructedState, const DeviceSurfacePhotonMapGrid &photonMap,
        const GPUSceneBuffers &scene, const PathTracerSettings &settings, rng::Xorshift128 &rng128) {
        const float alpha = surfaceRecord.alphaGeom * surfel.opacity;
        const float3 indirectIrradiance = gatherDiffuseIrradianceAtPoint(
            reconstructedState.position, reconstructedState.orientedNormal, photonMap);
        const float3 indirectRadiance = indirectIrradiance * (surfel.alpha_r * surfel.albedo * M_1_PIf) * alpha;
        /*
        const float3 directRadiance =
            estimateDirectAreaLightAtDiffuseSurface(
                scene,
                reconstructedState.position,
                reconstructedState.orientedNormal,
                surfel.alpha_r * surfel.albedo, settings, rng128) * alpha;
        */
        const float3 directRadiance = estimateDirectAreaLights(
                                          scene, settings, surfaceRecord.pathId, reconstructedState.position,
                                          reconstructedState.orientedNormal, surfel.alpha_r * surfel.albedo) * alpha;
        return directRadiance + indirectRadiance;
    }

    SYCL_EXTERNAL inline float3 evaluateOutgoingRadianceWithoutLocalAlpha(
        const Point &surfel, const PointCloudSurfaceRecord &surfaceRecord,
        const ReconstructedSurfelState &reconstructedState, const DeviceSurfacePhotonMapGrid &photonMap,
        const GPUSceneBuffers &scene, const PathTracerSettings &settings, rng::Xorshift128 &rng128) {
        const float3 indirectIrradiance = gatherDiffuseIrradianceAtPoint(
            reconstructedState.position, reconstructedState.orientedNormal, photonMap);
        const float3 indirectRadiance = indirectIrradiance * (surfel.alpha_r * surfel.albedo * M_1_PIf);
        /*
        const float3 directRadiance =
            estimateDirectAreaLightAtDiffuseSurface(
                scene,
                reconstructedState.position,
                reconstructedState.orientedNormal,
                surfel.alpha_r * surfel.albedo, settings, rng128);
        */
        const float3 directRadiance = estimateDirectAreaLights(
            scene, settings, surfaceRecord.pathId, reconstructedState.position, reconstructedState.orientedNormal,
            surfel.alpha_r * surfel.albedo);
        return directRadiance + indirectRadiance;
    }

    // Add these helpers in the same file above launchAdjointIntersectKernel.
    struct AdjointAuxiliaryEndpoint {
        bool found = false;
        PointCloudSurfaceRecord surface{};
        float discreteSelectionPdf = 1.0f;
    };

    SYCL_EXTERNAL inline bool traceAdjointShadowTransmission(const GPUSceneBuffers &scene, Ray shadowRay,
                                                             const float3 &segmentOrigin, float targetDistance,
                                                             uint32_t skipPrimitiveA, uint32_t skipPrimitiveB,
                                                             float &transmissionOut) {
        transmissionOut = 1.0f;
        for (uint32_t traversalIndex = 0u; traversalIndex < kMaxSplatEventsPerRay; ++traversalIndex) {
            WorldHit shadowHit{};
            intersectScene(shadowRay, &shadowHit, scene, SurfelIntersectMode::FirstHit);
            if (!shadowHit.hit) { break; }
            const float3 hitVector = shadowHit.hitPositionW - segmentOrigin;
            const float hitDistance = sycl::sqrt(dot(hitVector, hitVector));
            if (hitDistance >= targetDistance - RayEpsilon) { break; }
            buildIntersectionNormal(scene, shadowHit);
            const InstanceRecord &hitInstance = scene.instances[shadowHit.instanceIndex];
            if (hitInstance.geometryType == GeometryType::Mesh) { return false; }
            if (shadowHit.primitiveIndex == skipPrimitiveA || shadowHit.primitiveIndex == skipPrimitiveB) {
                advanceRayPast(shadowRay, shadowHit.t);
                continue;
            }
            if (hitInstance.geometryType == GeometryType::PointCloud) {
                const Point &shadowSurfel = scene.points[shadowHit.primitiveIndex];
                transmissionOut *= 1.0f - shadowHit.alphaGeom * shadowSurfel.opacity;
                advanceRayPast(shadowRay, shadowHit.t);
                continue;
            }
            return false;
        }
        return true;
    }

    SYCL_EXTERNAL inline AdjointAuxiliaryEndpoint sampleAdjointAuxiliaryPointEndpoint(
        const GPUSceneBuffers &scene, Ray auxiliaryRay, rng::Xorshift128 &rng128, float qNull, float qReflect,
        uint32_t startPrimitiveIndex, uint32_t pathId, uint32_t pixelIndex, bool includeSelectionPdf) {
        AdjointAuxiliaryEndpoint endpoint{};
        for (uint32_t traversalIndex = 0u; traversalIndex < kMaxSplatEventsPerRay; ++traversalIndex) {
            WorldHit auxiliaryHit{};
            intersectScene(auxiliaryRay, &auxiliaryHit, scene, SurfelIntersectMode::FirstHit);
            if (!auxiliaryHit.hit) { break; }
            buildIntersectionNormal(scene, auxiliaryHit);
            const InstanceRecord &auxiliaryInstance = scene.instances[auxiliaryHit.instanceIndex];
            if (auxiliaryInstance.geometryType == GeometryType::Mesh || auxiliaryInstance.geometryType !=
                GeometryType::PointCloud) { break; }
            if (auxiliaryHit.primitiveIndex == startPrimitiveIndex) {
                advanceRayPast(auxiliaryRay, auxiliaryHit.t);
                continue;
            }
            const Point &auxiliarySurfel = scene.points[auxiliaryHit.primitiveIndex];
            if (rng128.nextFloat() < qNull) {
                if (includeSelectionPdf) { endpoint.discreteSelectionPdf *= qNull; }
                advanceRayPast(auxiliaryRay, auxiliaryHit.t);
                continue;
            }
            if (includeSelectionPdf) { endpoint.discreteSelectionPdf *= qReflect; }
            RayState auxiliaryRayState{};
            auxiliaryRayState.ray = auxiliaryRay;
            auxiliaryRayState.pathId = pathId;
            auxiliaryRayState.pixelIndex = pixelIndex;
            // endpoint.surface = makePointCloudSurfaceRecord(auxiliaryHit, auxiliaryRayState, scene);
            endpoint.found = true;
            break;
        }
        return endpoint;
    }

    static inline void clearAdjointLocalPendingState(PendingCameraSegment &pendingCameraSegment,
                                                     PendingAdjointStageX &pendingAdjointStage) {
        clearPendingCameraSegment(pendingCameraSegment);
        clearPendingAdjointStageX(pendingAdjointStage);
    }

    template<typename IntermediatesType>
    static inline void storeAdjointPendingState(const IntermediatesType &intermediates, uint32_t pathId,
                                                bool hasPendingState, const PendingCameraSegment &pendingCameraSegment,
                                                const PendingAdjointStageX &pendingAdjointStage) {
        if (!hasPendingState) { return; }
        if (pendingCameraSegment.valid) {
            intermediates.pendingCameraSegments[pathId] = pendingCameraSegment;
        } else {
            clearPendingCameraSegment(intermediates.pendingCameraSegments[pathId]);
        }
        if (pendingAdjointStage.valid) {
            intermediates.pendingStageX[pathId] = pendingAdjointStage;
        } else {
            clearPendingAdjointStageX(intermediates.pendingStageX[pathId]);
        }
    }

    template<typename IntermediatesType>
    static inline void enqueueAdjointNextRayState(const IntermediatesType &intermediates,
                                                  bool shouldEnqueueNextRayState, const RayState &nextRayState) {
        if (!shouldEnqueueNextRayState) { return; }
        auto extensionCounter = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space>(*intermediates.countExtensionOut);
        const uint32_t outIndex = extensionCounter.fetch_add(1u);
        if (outIndex < intermediates.maxRayQueueCapacity) { intermediates.extensionRaysA[outIndex] = nextRayState; }
    }

    struct SharedSlabDirectLightVertex {
        float3 positionW{0.0f};
        float3 anchorNormalW{0.0f};
        float directLightEpsilon = RayEpsilon;
        uint32_t valid = 0u;
    };

    // Reconstruct the least-squares point on the camera ray used by the
    // primal shared-lighting path. Choosing the first stored hit as the ray
    // origin is equivalent to using the camera origin because both lie on the
    // same ray. The returned transport vertex is deliberately detached.
    template<typename EventType, typename SceneType>
    SYCL_EXTERNAL static inline SharedSlabDirectLightVertex reconstructSharedSlabDirectLightVertex(
        const EventType &eventRecord,
        const SceneType &scene,
        uint32_t pointCount) {
        SharedSlabDirectLightVertex vertex{};
        const uint32_t slabCount = eventRecord.surfelSlabCount;
        if (slabCount == 0u || slabCount > kMaxLocalSurfelHits) {
            return vertex;
        }

        if (eventRecord.sharedDirectLightVertexValid != 0u) {
            const float3 storedPositionW = eventRecord.sharedDirectLightPositionW;
            const float3 storedAnchorNormalW = eventRecord.sharedDirectLightAnchorNormalW;
            if (sycl::isfinite(storedPositionW.x()) &&
                sycl::isfinite(storedPositionW.y()) &&
                sycl::isfinite(storedPositionW.z()) &&
                dot(storedAnchorNormalW, storedAnchorNormalW) > 1.0e-16f) {
                vertex.positionW = storedPositionW;
                vertex.anchorNormalW = storedAnchorNormalW;
                vertex.directLightEpsilon = eventRecord.sharedDirectLightEps;
                vertex.valid = 1u;
                return vertex;
            }
        }

        const PointCloudSurfaceRecord &anchorSurface = eventRecord.xSurface[0];
        if (anchorSurface.primitiveIndex == kInvalidIndex ||
            anchorSurface.primitiveIndex >= pointCount) {
            return vertex;
        }

        const Point &anchorSurfel = scene.points[anchorSurface.primitiveIndex];
        const float3 anchorNormalRaw = cross(anchorSurfel.tanU, anchorSurfel.tanV);
        const float anchorNormalLengthSquared = dot(anchorNormalRaw, anchorNormalRaw);
        if (anchorNormalLengthSquared <= 1.0e-16f) {
            return vertex;
        }

        const float3 rayDirection = anchorSurface.incomingDirection;
        if (dot(rayDirection, rayDirection) <= 1.0e-16f) {
            return vertex;
        }

        const float3 rayOrigin = anchorSurface.hitPositionW;
        float3 anchorNormalW = anchorNormalRaw / sycl::sqrt(anchorNormalLengthSquared);
        if (dot(anchorNormalW, -rayDirection) < 0.0f) {
            anchorNormalW = -anchorNormalW;
        }

        vertex.positionW = rayOrigin;
        vertex.anchorNormalW = anchorNormalW;
        vertex.directLightEpsilon = eventRecord.directLightEps[0];
        vertex.valid = 1u;

        float numerator = 0.0f;
        float denominator = 0.0f;
        for (uint32_t localIndex = 0u; localIndex < slabCount; ++localIndex) {
            const uint32_t primitiveIndex = eventRecord.xSurface[localIndex].primitiveIndex;
            if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) {
                return vertex;
            }
            const Point &surfel = scene.points[primitiveIndex];
            const float3 normalRaw = cross(surfel.tanU, surfel.tanV);
            const float normalLengthSquared = dot(normalRaw, normalRaw);
            if (normalLengthSquared <= 1.0e-16f) {
                return vertex;
            }
            const float3 normalW = normalRaw / sycl::sqrt(normalLengthSquared);
            const float viewCosine = dot(normalW, rayDirection);
            denominator += viewCosine * viewCosine;
            numerator += viewCosine * dot(normalW, surfel.position - rayOrigin);
        }

        if (!sycl::isfinite(numerator) || !sycl::isfinite(denominator) ||
            denominator <= IntraSlabConsensusDenominatorEpsilon) {
            return vertex;
        }

        const float consensusT = numerator / denominator;
        const float3 consensusPositionW = rayOrigin + consensusT * rayDirection;
        if (!sycl::isfinite(consensusT) ||
            !sycl::isfinite(consensusPositionW.x()) ||
            !sycl::isfinite(consensusPositionW.y()) ||
            !sycl::isfinite(consensusPositionW.z())) {
            return vertex;
        }

        vertex.positionW = consensusPositionW;
        return vertex;
    }

    // Evaluate the per-member direct-light response used by slab-weight and
    // albedo derivatives. Shared mode casts one shadow ray per slab/light from
    // x_Q, while every member retains its own normal cosine and BRDF:
    //
    //   R_i = I_l tau(x_Q,l) / r^2 * max(0,n_i.omega_l) * f_i.
    template<typename SceneType, typename SettingsType, typename EventType>
    SYCL_EXTERNAL static inline void computeMeasurementSlabDirectLighting(
        const SceneType &scene,
        const SettingsType &settings,
        const EventType &eventRecord,
        uint32_t pointCount,
        float *alphaEffOut,
        SurfelBrdfMaterialDerivatives *materialOut,
        float3 *directRadianceOut,
        AdjointPrimarySlabCacheEntry *primaryCache = nullptr) {
        const uint32_t slabCount = eventRecord.surfelSlabCount;
        const bool ggx = settings.surfelBrdfKind == SurfelBrdfKind::Ggx;
        float3 orientedNormals[kMaxLocalSurfelHits];

        for (uint32_t i = 0u; i < kMaxLocalSurfelHits; ++i) {
            alphaEffOut[i] = 0.0f;
            materialOut[i] = {};
            directRadianceOut[i] = float3{0.0f};
            orientedNormals[i] = float3{0.0f};
        }

        if (slabCount == 0u || slabCount > kMaxLocalSurfelHits) {
            return;
        }

        for (uint32_t i = 0u; i < slabCount; ++i) {
            const PointCloudSurfaceRecord &surface = eventRecord.xSurface[i];
            const uint32_t primitiveIndex = surface.primitiveIndex;
            if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) {
                continue;
            }
            const Point &surfel = scene.points[primitiveIndex];
            const ReconstructedSurfelState state = reconstructSurfelState(surfel, surface);
            orientedNormals[i] = state.orientedNormal;
            alphaEffOut[i] = sycl::clamp(surfel.opacity * surface.alphaGeom, 0.0f, 1.0f);
        }

        if (!ggx && primaryCache != nullptr && primaryCache->lightingValid != 0u) {
            for (uint32_t i = 0u; i < slabCount; ++i) {
                materialOut[i].baseColor = primaryCache->incidentIrradiance[i];
            }
        } else if (settings.rendererDebugShareLocalLayerDirectLighting) {
            const SharedSlabDirectLightVertex sharedVertex =
                    reconstructSharedSlabDirectLightVertex(eventRecord, scene, pointCount);
            if (sharedVertex.valid != 0u) {
                for (uint32_t lightIndex = 0u; lightIndex < scene.lightCount; ++lightIndex) {
                    for (uint32_t j = 0; j < settings.numShadowRays; ++j) {
                        const auto sample = sampleDirectEmitter(scene, settings, eventRecord.xSurface[0].pathId, lightIndex, j);
                        if (!sample.valid) continue;
                        const float3 toLight = sample.positionW - sharedVertex.positionW;
                        const float distanceSquared = dot(toLight, toLight);
                        if (distanceSquared <= 1.0e-12f) {
                            continue;
                        }
                        const float3 lightDirection = toLight / sycl::sqrt(distanceSquared);
                        const float shadowTransmission = traceShadowTransmissionToPoint(
                            scene,
                            settings,
                            sharedVertex.positionW,
                            sharedVertex.anchorNormalW,
                            sample.positionW, sharedVertex.directLightEpsilon, nullptr, 0, nullptr, 1,
                            sample.surface.primitiveIndex, scene.lights[lightIndex].transformIndex);
                        if (shadowTransmission <= 0.0f) {
                            continue;
                        }

                        const float3 radiantIntensity =
                                sample.radianceOverPdf * (sycl::fmax(0.f,dot(sample.normalW,-lightDirection)) / settings.numShadowRays);
                        const float3 sharedIncident =
                                radiantIntensity * shadowTransmission * (1.0f / distanceSquared);
                        for (uint32_t i = 0u; i < slabCount; ++i) {
                            const float surfaceCosine =
                                    sycl::fmax(0.0f, dot(orientedNormals[i], lightDirection));
                            const uint32_t primitiveIndex = eventRecord.xSurface[i].primitiveIndex;
                            if (surfaceCosine <= 0.0f || primitiveIndex >= pointCount) continue;
                            const float3 incident = sharedIncident * surfaceCosine;
                            if (ggx) {
                                SurfelBrdfMaterialDerivatives material;
                                const auto &surface = eventRecord.xSurface[i];
                                const float3 brdf = evaluateSurfelBrdf(
                                    settings.stableGgx, settings.surfelBrdfKind, scene.points[primitiveIndex], orientedNormals[i],
                                    lightDirection, -surface.incomingDirection, &material);
                                directRadianceOut[i] += incident * brdf;
                                materialOut[i].baseColor += incident * material.baseColor;
                                materialOut[i].roughness += incident * material.roughness;
                                materialOut[i].metalness += incident * material.metalness;
                            } else {
                                materialOut[i].baseColor += incident;
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t i = 0u; i < slabCount; ++i) {
                const PointCloudSurfaceRecord &surface = eventRecord.xSurface[i];
                const uint32_t primitiveIndex = surface.primitiveIndex;
                if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) {
                    continue;
                }
                const ReconstructedSurfelState state =
                        reconstructSurfelState(scene.points[primitiveIndex], surface);
                if (ggx) {
                    directRadianceOut[i] = estimateDirectSurfelAreaLights(
                        scene, settings, surface.pathId, state.position, state.orientedNormal, scene.points[primitiveIndex],
                        -surface.incomingDirection, eventRecord.directLightEps[i],
                        nullptr, 0u, nullptr, 1.0f, &materialOut[i]);
                } else {
                    materialOut[i].baseColor = estimateDirectAreaLights(
                        scene, settings, surface.pathId, state.position, state.orientedNormal, float3{M_PIf}, eventRecord.directLightEps[i]);
                }
            }
        }

        if (!ggx && primaryCache != nullptr && primaryCache->lightingValid == 0u) {
            for (uint32_t i = 0u; i < slabCount; ++i) {
                primaryCache->incidentIrradiance[i] = materialOut[i].baseColor;
            }
            primaryCache->lightingValid = 1u;
        }
        for (uint32_t i = 0u; i < slabCount; ++i) {
            const uint32_t primitiveIndex = eventRecord.xSurface[i].primitiveIndex;
            if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) {
                continue;
            }
            const Point &surfel = scene.points[primitiveIndex];
            if (!ggx) {
                directRadianceOut[i] = materialOut[i].baseColor * (surfel.alpha_r * surfel.albedo * M_1_PIf);
                materialOut[i].baseColor *= surfel.alpha_r * M_1_PIf;
            }
            if (eventRecord.xSurface[i].emitterFrontFacing)
                directRadianceOut[i] += projectEmission(settings.emitterResponse, surfel.emission);
        }
    }

    static inline bool adjointAreaLightEventsEnabled(const PathTracerSettings &settings) {
        return settings.enableAdjointDirectLight &&
               settings.numAdjointPathShadowRays > 0u && settings.numShadowRays > 0u;
    }

    template<typename SettingsType, typename SceneType, typename IntermediatesType>
    static inline void appendAdjointMeasurementAreaLightEvents(
        const SettingsType &settings, const SceneType &scene, const IntermediatesType &intermediates,
        const MeasurementGradientEvent &slabEvent, const RayState &currentRayState, float qReflect) {
        if (!adjointAreaLightEventsEnabled(settings) || slabEvent.surfelSlabCount == 0u) { return; }
        SharedSlabDirectLightVertex sharedVertex{};
        if (settings.rendererDebugShareLocalLayerDirectLighting) {
            sharedVertex = reconstructSharedSlabDirectLightVertex(
                slabEvent,
                scene,
                scene.pointCount);
            if (sharedVertex.valid == 0u) {
                return;
            }
        }
        for (uint32_t lightIndex = 0u; lightIndex < scene.lightCount; ++lightIndex) {
            for (uint32_t j = 0; j < settings.numAdjointPathShadowRays; ++j) {
                const auto sample = sampleDirectEmitter(scene, settings, currentRayState.pathId, lightIndex, j);
                if (!sample.valid) continue;
                const auto lightPositionW = sample.positionW;
                uint32_t surfaceLightGeometryMask = 0u;
                float3 sharedLightDirection{0.0f};
                bool validSharedLightDirection = false;
                if (settings.rendererDebugShareLocalLayerDirectLighting) {
                    const float3 toLight = lightPositionW - sharedVertex.positionW;
                    const float distanceSquared = dot(toLight, toLight);
                    if (distanceSquared > 1.0e-12f) {
                        sharedLightDirection = toLight / sycl::sqrt(distanceSquared);
                        validSharedLightDirection = dot(sample.normalW, -sharedLightDirection) > 0;
                    }
                }
                for (uint32_t i = 0u; i < slabEvent.surfelSlabCount; ++i) {
                    const PointCloudSurfaceRecord &surface = slabEvent.xSurface[i];
                    const uint32_t primitiveIndex = surface.primitiveIndex;
                    if (primitiveIndex == kInvalidIndex || primitiveIndex >= scene.pointCount) {
                        continue;
                    }

                    const Point &surfel = scene.points[primitiveIndex];
                    const ReconstructedSurfelState state = reconstructSurfelState(surfel, surface);
                    if (settings.rendererDebugShareLocalLayerDirectLighting) {
                        if (validSharedLightDirection &&
                            dot(state.orientedNormal, sharedLightDirection) > 0.0f) {
                            surfaceLightGeometryMask |= 1u << i;
                        }
                    } else {
                        AreaLightGeometry geometry{};
                        if (computeAreaLightGeometry(state.position, state.orientedNormal, lightPositionW, sample.normalW, geometry)) {
                            surfaceLightGeometryMask |= 1u << i;
                        }
                    }
                }

                if (surfaceLightGeometryMask == 0u) {
                    continue;
                }

                // -------------------------------------------------------------
                // An XY event is only needed if at least one constituent of the
                // target slab has an opacity-bearing surfel on its shadow segment.
                // -------------------------------------------------------------
                MeasurementGradientEventXY event{};
                event.sampleMultiplicity = slabEvent.sampleMultiplicity;
                event.surfelSlabCount = slabEvent.surfelSlabCount;
                for (uint32_t i = 0u; i < slabEvent.surfelSlabCount; ++i) {
                    event.xSurface[i] = slabEvent.xSurface[i];
                    event.layerWeights[i] = slabEvent.layerWeights[i];
                    event.directLightEps[i] = slabEvent.directLightEps[i];
                }
                event.sharedDirectLightPositionW = slabEvent.sharedDirectLightPositionW;
                event.sharedDirectLightAnchorNormalW = slabEvent.sharedDirectLightAnchorNormalW;
                event.sharedDirectLightEps = slabEvent.sharedDirectLightEps;
                event.sharedDirectLightVertexValid = slabEvent.sharedDirectLightVertexValid;
                event.xPathThroughput = currentRayState.transmission * currentRayState.pathThroughput / qReflect;
                event.emitterPositionW = lightPositionW;
                event.emitterNormalW = sample.normalW;
                event.emitterRadianceOverPdf = sample.radianceOverPdf / float(settings.numAdjointPathShadowRays);
                event.emitterOpacityOverPdf = sample.opacityOverPdf / settings.numAdjointPathShadowRays;
                event.emitterPrimitiveIndex = sample.surface.primitiveIndex;
                event.emitterTransform = scene.lights[lightIndex].transformIndex;
                event.surfaceLightGeometryMask = surfaceLightGeometryMask;
                appendEventAtomic(intermediates.countMeasurementTwoPointEvents, intermediates.measurementTwoPointEvents,
                                  intermediates.maxMeasurementTwoPointEventCount, event);
            }
        }
    }

    template<typename IntermediatesType>
    static inline void appendAdjointMaterialVertexEvent(const IntermediatesType &intermediates,
                                                        const PointCloudSurfaceRecord &currentSurface,
                                                        const RayState &currentRayState, float qReflect) {
        MaterialVertexGradientEvent materialVertexEvent{};
        materialVertexEvent.surface = currentSurface;
        materialVertexEvent.adjointWeightAtVertex =
                currentRayState.pathThroughput * currentRayState.transmission / qReflect;
        materialVertexEvent.pathId = currentRayState.pathId;
        materialVertexEvent.bounceIndex = currentRayState.bounceIndex;
        appendEventAtomic(intermediates.countMaterialVertexEvents, intermediates.materialVertexEvents,
                          intermediates.maxMaterialVertexEventCount, materialVertexEvent);
    }

    template<typename IntermediatesType>
    static inline void appendAdjointMaterialEdgeXYEvent(const IntermediatesType &intermediates,
                                                        const PendingAdjointStageX &previousAdjointStage,
                                                        const PointCloudSurfaceRecord &currentSurface,
                                                        const RayState &currentRayState,
                                                        float segmentAreaPdfFromStoredVertex,
                                                        float segmentUvJacobianAtEnd, float qReflect) {
        MaterialEdgeGradientEvent materialEdgeEventXY{};
        materialEdgeEventXY.startSurface = previousAdjointStage.current.surface;
        materialEdgeEventXY.endSurface = currentSurface;
        const float invSegmentUvPdf = 1.0f / (segmentAreaPdfFromStoredVertex * segmentUvJacobianAtEnd);
        materialEdgeEventXY.sampledEdgeThroughput =
                previousAdjointStage.current.pathThroughput * previousAdjointStage.current.transmission *
                previousAdjointStage.current.bsdf * previousAdjointStage.current.alpha * invSegmentUvPdf / qReflect;
        materialEdgeEventXY.isDirectLightSample = false;
        materialEdgeEventXY.writeOcclusionGradients = currentRayState.bounceIndex > 1;
        materialEdgeEventXY.pathId = currentRayState.pathId;
        materialEdgeEventXY.startBounceIndex = previousAdjointStage.current.bounceIndex;
        appendEventAtomic(intermediates.countMaterialEndEdgeEvents, intermediates.materialEndEdgeEvents,
                          intermediates.maxMaterialEndEdgeEventCount, materialEdgeEventXY);
    }

    template<typename SettingsType, typename SceneType, typename IntermediatesType>
    static inline void appendAdjointMaterialDirectLightEdgeSamples(const SettingsType &settings, const SceneType &scene,
                                                                   const IntermediatesType &intermediates,
                                                                   const Point &surfel,
                                                                   const PointCloudSurfaceRecord &currentSurface,
                                                                   const WorldHit &worldHit,
                                                                   const RayState &currentRayState,
                                                                   const float3 &surfelBsdf, uint64_t renderSeed,
                                                                   uint32_t spp, float invQReflect) {
        const ReconstructedSurfelState startState = reconstructSurfelState(surfel, currentSurface);
        const uint32_t samplesPerLight = settings.numAdjointPathShadowRays;
        if (samplesPerLight == 0u) { return; }
        const float invSamplesPerLight = 1.0f / static_cast<float>(samplesPerLight);
        for (uint32_t lightIndex = 0u; lightIndex < scene.lightCount; ++lightIndex) {
            const GPULightRecord light = scene.lights[lightIndex];
            if (light.lightType != LightType::Surfel) { continue; }
            for (uint32_t shadowRaySample = 0u; shadowRaySample < samplesPerLight; ++shadowRaySample) {
                const uint64_t lightSampleSeed = rng::makeSeed(renderSeed, currentRayState.pathId, spp,
                                                               rng::kStreamDirectLight,
                                                               currentRayState.traversalIndex * 1315423911u + lightIndex
                                                               * 9781u + shadowRaySample + 0x7f4a7c15u);
                rng::Xorshift128 directLightSampleRng(lightSampleSeed);
                const AreaLightSample lightSample = sampleAreaLightByIndex(scene, settings, lightIndex, directLightSampleRng);
                if (!lightSample.valid || lightSample.pdfArea <= 1.0e-12f) { continue; }
                const uint32_t lightPrimitiveIndex = lightSample.surface.primitiveIndex;
                if (lightPrimitiveIndex == kInvalidIndex) { continue; }
                const float3 lightVector = lightSample.positionW - startState.position;
                const float lightDistanceSquared = dot(lightVector, lightVector);
                if (lightDistanceSquared <= 1.0e-12f) { continue; }
                const float lightDistance = sycl::sqrt(lightDistanceSquared);
                const float3 lightDirection = lightVector / lightDistance;
                const float cosineAtStart = sycl::fmax(0.0f, dot(lightDirection, startState.orientedNormal));
                if (cosineAtStart <= 1.0e-8f || dot(lightSample.normalW, -lightDirection) <= 0) continue;
                Ray shadowRay{};
                shadowRay.origin = startState.position + lightDirection * RayEpsilon;
                shadowRay.direction = lightDirection;
                float shadowTransmission = 1.0f;
                if (!traceAdjointShadowTransmission(scene, shadowRay, startState.position, lightDistance,
                                                    currentSurface.primitiveIndex, lightPrimitiveIndex,
                                                    shadowTransmission)) { continue; }
                MaterialEdgeGradientEvent materialDirectLightEdgeEvent{};
                materialDirectLightEdgeEvent.startSurface = currentSurface;
                materialDirectLightEdgeEvent.endSurface = lightSample.surface;
                materialDirectLightEdgeEvent.betaIncrement =
                        currentRayState.pathThroughput * currentRayState.transmission;
                materialDirectLightEdgeEvent.alpha = worldHit.alphaGeom * surfel.opacity;
                materialDirectLightEdgeEvent.bsdf = surfelBsdf;
                materialDirectLightEdgeEvent.invSamplePDF =
                        (1.0f / lightSample.pdfArea) * invQReflect * invSamplesPerLight;
                materialDirectLightEdgeEvent.segmentTransmittance = shadowTransmission;
                materialDirectLightEdgeEvent.directLightRadiance =
                        lightSample.radianceOverPdf * lightSample.pdfArea;
                materialDirectLightEdgeEvent.isDirectLightSample = true;
                materialDirectLightEdgeEvent.writeOcclusionGradients = true;
                materialDirectLightEdgeEvent.pathId = currentRayState.pathId;
                materialDirectLightEdgeEvent.startBounceIndex = currentRayState.bounceIndex;
                appendEventAtomic(intermediates.countMaterialStartEdgeEvents, intermediates.materialStartEdgeEvents,
                                  intermediates.maxMaterialStartEdgeEventCount, materialDirectLightEdgeEvent);
            }
        }
    }

    template<typename SceneType, typename IntermediatesType>
    static inline void appendAdjointMaterialAuxiliaryStartEdgeSample(const SceneType &scene,
                                                                     const IntermediatesType &intermediates,
                                                                     const Point &surfel,
                                                                     const PointCloudSurfaceRecord &currentSurface,
                                                                     const WorldHit &worldHit,
                                                                     const RayState &currentRayState,
                                                                     const float3 &orientedNormal,
                                                                     const float3 &surfelBsdf, uint64_t renderSeed,
                                                                     uint32_t spp, float qNull, float qReflect) {
        const ReconstructedSurfelState startState = reconstructSurfelState(surfel, currentSurface);
        const uint64_t auxiliaryRecursiveSeed = rng::makeSeed(renderSeed, currentRayState.pathId, spp,
                                                              rng::kStreamDirection,
                                                              currentRayState.traversalIndex * 2246822519u +
                                                              0x51ed270bu);
        rng::Xorshift128 auxiliaryRecursiveRng(auxiliaryRecursiveSeed);
        float3 auxiliaryDirectionWorld{0.0f, 0.0f, 0.0f};
        float auxiliaryDirectionPdf = 1.0f / (2.0f * M_PIf);
        sampleUniformHemisphereAroundNormal(auxiliaryRecursiveRng, orientedNormal, auxiliaryDirectionWorld,
                                            auxiliaryDirectionPdf);
        if (auxiliaryDirectionPdf <= 1.0e-12f) { return; }
        Ray auxiliaryRay{};
        auxiliaryRay.origin = startState.position + startState.orientedNormal * RayEpsilon;
        auxiliaryRay.direction = auxiliaryDirectionWorld;
        AdjointAuxiliaryEndpoint endpoint = sampleAdjointAuxiliaryPointEndpoint(
            scene, auxiliaryRay, auxiliaryRecursiveRng, qNull, qReflect, currentSurface.primitiveIndex,
            currentRayState.pathId, currentRayState.pixelIndex, true);
        if (!endpoint.found) { return; }
        const Point &auxiliarySurfel = scene.points[endpoint.surface.primitiveIndex];
        const ReconstructedSurfelState auxiliaryState = reconstructSurfelState(auxiliarySurfel, endpoint.surface);
        const float3 yzVector = auxiliaryState.position - startState.position;
        const float yzDistanceSquared = dot(yzVector, yzVector);
        if (yzDistanceSquared <= 1.0e-12f) { return; }
        const float yzDistance = sycl::sqrt(yzDistanceSquared);
        const float3 yzDirection = yzVector / yzDistance;
        const float cosineAtEnd = sycl::fmax(0.0f, dot(auxiliaryState.orientedNormal, -yzDirection));
        if (cosineAtEnd <= 1.0e-8f) { return; }
        const float auxiliaryAreaPdf = auxiliaryDirectionPdf * qReflect * cosineAtEnd / yzDistanceSquared;
        if (auxiliaryAreaPdf <= 1.0e-12f) { return; }
        MaterialEdgeGradientEvent innerIntegralStartEdge{};
        innerIntegralStartEdge.startSurface = currentSurface;
        innerIntegralStartEdge.endSurface = endpoint.surface;
        innerIntegralStartEdge.betaIncrement = currentRayState.pathThroughput * currentRayState.transmission;
        innerIntegralStartEdge.alpha = worldHit.alphaGeom * surfel.opacity;
        innerIntegralStartEdge.bsdf = surfelBsdf;
        innerIntegralStartEdge.invSamplePDF = 1.0f / auxiliaryAreaPdf;
        innerIntegralStartEdge.segmentTransmittance = 1.0f;
        innerIntegralStartEdge.directLightRadiance = float3{0.0f, 0.0f, 0.0f};
        innerIntegralStartEdge.isDirectLightSample = false;
        innerIntegralStartEdge.writeOcclusionGradients = true;
        innerIntegralStartEdge.pathId = currentRayState.pathId;
        innerIntegralStartEdge.startBounceIndex = currentRayState.bounceIndex;
        appendEventAtomic(intermediates.countMaterialStartEdgeEvents, intermediates.materialStartEdgeEvents,
                          intermediates.maxMaterialStartEdgeEventCount, innerIntegralStartEdge);
    }

    SYCL_EXTERNAL inline SurfelGradientRecord makeZeroSurfelGradientRecord(uint32_t primitiveIndex = kInvalidIndex) {
        SurfelGradientRecord record{};
        record.primitiveIndex = primitiveIndex;
        record.gradBeta = 0.0f;
        record.gradEta = 0.0f;
        record.gradAlbedoR = 0.0f;
        record.gradAlbedoG = 0.0f;
        record.gradAlbedoB = 0.0f;
        record.gradPositionX = 0.0f;
        record.gradPositionY = 0.0f;
        record.gradPositionZ = 0.0f;
        record.cloneSignalX = 0.0f;
        record.cloneSignalY = 0.0f;
        record.cloneSignalZ = 0.0f;
        record.hasCloneSignal = 0u;
        record.gradScaleU = 0.0f;
        record.gradScaleV = 0.0f;
        record.gradRotationX = 0.0f;
        record.gradRotationY = 0.0f;
        record.gradRotationZ = 0.0f;
        return record;
    }

    SYCL_EXTERNAL inline void setRelativeDensificationSignal(
        SurfelGradientRecord &record, const SensorGPU &sensor, uint32_t pathId) {
        if (!sensor.relativeDensification || !sensor.relativeDensificationWeightBuffer ||
            pathId >= sensor.width * sensor.height) return;
        // A path retains its originating pixel index through every bounce.
        // For half-MSE, q_D = q_photo / B^2. Weight each pixel's contribution
        // before the surfel/camera reduction, never the accumulated gradient.
        const float weight = sensor.relativeDensificationWeightBuffer[pathId];
        if (sensor.densificationFullPosition) {
            record.cloneSignalX = record.gradPositionX;
            record.cloneSignalY = record.gradPositionY;
            record.cloneSignalZ = record.gradPositionZ;
            record.hasCloneSignal = 1u;
        }
        record.cloneSignalX *= weight;
        record.cloneSignalY *= weight;
        record.cloneSignalZ *= weight;
        record.cloneImageSignalX *= weight;
        record.cloneImageSignalY *= weight;
    }

    // Slab/light producers and the scratch-record reduction share this
    // accumulator, including validation and per-camera densification statistics.
    // All writes remain device atomics.
    template<typename GradientsType>
    SYCL_EXTERNAL inline bool accumulateSurfelGradientRecordDirect(
        const GradientsType &gradients,
        const SurfelGradientRecord &gradientRecord,
        uint32_t cameraSlot,
        uint32_t cameraSlotCount) {
        if (gradientRecord.primitiveIndex == kInvalidIndex) return false;
        const auto isValidGradientComponent = [](float value) -> bool {
            return sycl::isfinite(value);
        };
        const bool validGradientRecord =
                isValidGradientComponent(gradientRecord.gradPositionX) &&
                isValidGradientComponent(gradientRecord.gradPositionY) &&
                isValidGradientComponent(gradientRecord.gradPositionZ) &&
                isValidGradientComponent(gradientRecord.gradScaleU) &&
                isValidGradientComponent(gradientRecord.gradScaleV) &&
                isValidGradientComponent(gradientRecord.gradRotationX) &&
                isValidGradientComponent(gradientRecord.gradRotationY) &&
                isValidGradientComponent(gradientRecord.gradRotationZ) &&
                isValidGradientComponent(gradientRecord.gradEta) &&
                isValidGradientComponent(gradientRecord.gradBeta) &&
                isValidGradientComponent(gradientRecord.gradAlbedoR) &&
                isValidGradientComponent(gradientRecord.gradAlbedoG) &&
                isValidGradientComponent(gradientRecord.gradAlbedoB) &&
                isValidGradientComponent(gradientRecord.gradRoughness) &&
                isValidGradientComponent(gradientRecord.gradMetalness);
        const bool validCloneSignal =
                gradientRecord.hasCloneSignal == 0u ||
                (sycl::isfinite(gradientRecord.cloneSignalX) &&
                 sycl::isfinite(gradientRecord.cloneSignalY) &&
                 sycl::isfinite(gradientRecord.cloneSignalZ));
        const uint32_t primitiveIndex = gradientRecord.primitiveIndex;
        if (primitiveIndex >= gradients.numPoints || cameraSlot >= cameraSlotCount) {
            return false;
        }
        const bool writePhotometric = validGradientRecord && gradientRecord.accumulatePhotometric != 0u;
        const uint32_t primitiveCameraIndex = primitiveIndex * cameraSlotCount + cameraSlot;
        for (uint32_t sample = 0u; sample < gradientRecord.sampleMultiplicity; ++sample) {
            if (writePhotometric) {
                atomicAddFloat(gradients.gradPosition[primitiveIndex].x(), gradientRecord.gradPositionX);
                atomicAddFloat(gradients.gradPosition[primitiveIndex].y(), gradientRecord.gradPositionY);
                atomicAddFloat(gradients.gradPosition[primitiveIndex].z(), gradientRecord.gradPositionZ);
                atomicAddFloat(
                    gradients.gradPositionPerPrimitivePerCamera[primitiveCameraIndex].x(),
                    gradientRecord.gradPositionX);
                atomicAddFloat(
                    gradients.gradPositionPerPrimitivePerCamera[primitiveCameraIndex].y(),
                    gradientRecord.gradPositionY);
                atomicAddFloat(
                    gradients.gradPositionPerPrimitivePerCamera[primitiveCameraIndex].z(),
                    gradientRecord.gradPositionZ);
                atomicAddUint32(
                    gradients.gradPositionRecordCountPerPrimitivePerCamera[primitiveCameraIndex],
                    1u);
            }
            // An invalid auxiliary statistic must never suppress an optimizer update.
            if (gradientRecord.hasCloneSignal != 0u && validCloneSignal) {
                atomicAddFloat(gradients.cloneSignal[primitiveIndex].x(), gradientRecord.cloneSignalX);
                atomicAddFloat(gradients.cloneSignal[primitiveIndex].y(), gradientRecord.cloneSignalY);
                atomicAddFloat(gradients.cloneSignal[primitiveIndex].z(), gradientRecord.cloneSignalZ);
                atomicAddFloat(
                    gradients.cloneSignalPerPrimitivePerCamera[primitiveCameraIndex].x(),
                    gradientRecord.cloneSignalX);
                atomicAddFloat(
                    gradients.cloneSignalPerPrimitivePerCamera[primitiveCameraIndex].y(),
                    gradientRecord.cloneSignalY);
                atomicAddFloat(
                    gradients.cloneSignalPerPrimitivePerCamera[primitiveCameraIndex].z(),
                    gradientRecord.cloneSignalZ);
                if ((gradientRecord.cloneImageSignalX != 0.0f || gradientRecord.cloneImageSignalY != 0.0f) &&
                    sycl::isfinite(gradientRecord.cloneImageSignalX) && sycl::isfinite(gradientRecord.cloneImageSignalY)) {
                    atomicAddFloat(gradients.cloneImageSignalPerPrimitivePerCamera[primitiveCameraIndex].x(),
                                   gradientRecord.cloneImageSignalX);
                    atomicAddFloat(gradients.cloneImageSignalPerPrimitivePerCamera[primitiveCameraIndex].y(),
                                   gradientRecord.cloneImageSignalY);
                }
                atomicAddUint32(
                    gradients.cloneSignalRecordCountPerPrimitivePerCamera[primitiveCameraIndex],
                    1u);
            }
            if (writePhotometric) {
                atomicAddFloat(gradients.gradScale[primitiveIndex].x(), gradientRecord.gradScaleU);
                atomicAddFloat(gradients.gradScale[primitiveIndex].y(), gradientRecord.gradScaleV);
                atomicAddFloat(gradients.gradRotation[primitiveIndex].x(), gradientRecord.gradRotationX);
                atomicAddFloat(gradients.gradRotation[primitiveIndex].y(), gradientRecord.gradRotationY);
                atomicAddFloat(gradients.gradRotation[primitiveIndex].z(), gradientRecord.gradRotationZ);
                atomicAddFloat(gradients.gradOpacity[primitiveIndex], gradientRecord.gradEta);
                atomicAddFloat(gradients.gradBeta[primitiveIndex], gradientRecord.gradBeta);
                atomicAddFloat(gradients.gradAlbedo[primitiveIndex].x(), gradientRecord.gradAlbedoR);
                atomicAddFloat(gradients.gradAlbedo[primitiveIndex].y(), gradientRecord.gradAlbedoG);
                atomicAddFloat(gradients.gradAlbedo[primitiveIndex].z(), gradientRecord.gradAlbedoB);
                if (gradientRecord.gradRoughness != 0.0f) {
                    atomicAddFloat(gradients.gradRoughness[primitiveIndex], gradientRecord.gradRoughness);
                }
                if (gradientRecord.gradMetalness != 0.0f) {
                    atomicAddFloat(gradients.gradMetalness[primitiveIndex], gradientRecord.gradMetalness);
                }
            }
        }
        return true;
    }

    // Shared by first-bounce emission and the camera-event kernel. Lighting is
    // supplied by the caller so target and visibility derivatives can reuse it.
    template<typename SceneType>
    SYCL_EXTERNAL inline SurfelGradientRecord makeMeasurementTargetGradientRecord(
        const SceneType &scene,
        const SensorGPU &sensor,
        const MeasurementGradientEvent &eventRecord,
        uint32_t parameterIndex,
        float invSpp,
        const float *alphaEff,
        const SurfelBrdfMaterialDerivatives *slabMaterial,
        const float3 *slabDirectRadiance,
        const SlabWeightNormalization &slabWeightNormalization,
        const spectrum::Response* emissionOnly = nullptr) {
        const uint32_t slabCount = eventRecord.surfelSlabCount;
        const PointCloudSurfaceRecord &xSurface = eventRecord.xSurface[parameterIndex];
        const uint32_t primitiveIndex = xSurface.primitiveIndex;
        const float3 pathWeightAtTarget = eventRecord.xPathThroughput * eventRecord.transmission;
        const Point &surfelX = scene.points[primitiveIndex];
        const ReconstructedSurfelState xState = reconstructSurfelState(surfelX, xSurface);
        float weightDerivatives[kMaxLocalSurfelHits];
        computeNormalizedSlabWeightDerivativeColumn(
            alphaEff, slabCount, parameterIndex, slabWeightNormalization, weightDerivatives);
        float3 dSlabRadianceDAlphaK{0.0f};
        for (uint32_t contributionIndex = 0u; contributionIndex < slabCount; ++contributionIndex) {
            auto radiance = slabDirectRadiance[contributionIndex];
            if (emissionOnly) {
                const auto& hit = eventRecord.xSurface[contributionIndex];
                radiance = hit.emitterFrontFacing ? projectEmission(*emissionOnly, scene.points[hit.primitiveIndex].emission)
                                                  : float3{0.f};
            }
            dSlabRadianceDAlphaK += radiance * weightDerivatives[contributionIndex];
        }

        const float dLossDAlphaK = dot(pathWeightAtTarget, dSlabRadianceDAlphaK) * invSpp;
        const float3 dAlphaEffDPosition =
                computeAlphaEffectiveGradientWrtTranslation(surfelX, xSurface, xState, sensor.camera);
        const float3 gradPosition = dLossDAlphaK * dAlphaEffDPosition;
        const float2 dAlphaEffDScale = computeAlphaEffectiveGradientWrtScale(surfelX, xSurface);
        const float gradScaleU = dLossDAlphaK * dAlphaEffDScale.x();
        const float gradScaleV = dLossDAlphaK * dAlphaEffDScale.y();
        const float3 dAlphaEffDWorldRotation = computeAlphaEffectiveGradientWrtWorldRotation(
            surfelX,
            xSurface,
            xState,
            cameraRayOriginAtPoint(sensor.camera, xState.position));
        const float3 gradWorldRotation = dLossDAlphaK * dAlphaEffDWorldRotation;
        const float3 gradRotation = computeLocalRotationGradientFromWorldRotationGradient(
            surfelX.tanU,
            surfelX.tanV,
            gradWorldRotation);
        const float gradEta = dLossDAlphaK * xSurface.alphaGeom;
        const float u = xSurface.uv.x();
        const float v = xSurface.uv.y();
        const float oneMinusR2 = 1.0f - u * u - v * v;
        float gradBeta = 0.0f;
        if (oneMinusR2 > 1.0e-8f) {
            const float betaScale = 4.0f * sycl::exp(surfelX.beta);
            const float dAlphaGeomDBeta =
                betaScale * sycl::log(oneMinusR2) * xSurface.alphaGeom;
            gradBeta = dLossDAlphaK * surfelX.opacity * dAlphaGeomDBeta;
        }

        const auto &material = slabMaterial[parameterIndex];
        const float albedoScale = emissionOnly ? 0.f : eventRecord.layerWeights[parameterIndex] * invSpp;
        SurfelGradientRecord gradientRecord = makeZeroSurfelGradientRecord(primitiveIndex);
        gradientRecord.sampleMultiplicity = eventRecord.sampleMultiplicity;
        gradientRecord.gradPositionX = gradPosition.x();
        gradientRecord.gradPositionY = gradPosition.y();
        gradientRecord.gradPositionZ = gradPosition.z();
        gradientRecord.cloneSignalX = gradPosition.x();
        gradientRecord.cloneSignalY = gradPosition.y();
        gradientRecord.cloneSignalZ = gradPosition.z();
        gradientRecord.hasCloneSignal = 1u;
        if (sensor.densificationImageSpace) {
            const float2 imageGradient = footprintTranslationGradientNdc(gradPosition, xSurface.hitPositionW, sensor.camera);
            gradientRecord.cloneImageSignalX = imageGradient.x();
            gradientRecord.cloneImageSignalY = imageGradient.y();
        }
        gradientRecord.gradScaleU = gradScaleU;
        gradientRecord.gradScaleV = gradScaleV;
        gradientRecord.gradRotationX = gradRotation.x();
        gradientRecord.gradRotationY = gradRotation.y();
        gradientRecord.gradRotationZ = gradRotation.z();
        gradientRecord.gradEta = gradEta;
        gradientRecord.gradBeta = gradBeta;
        gradientRecord.gradAlbedoR = pathWeightAtTarget.x() * material.baseColor.x() * albedoScale;
        gradientRecord.gradAlbedoG = pathWeightAtTarget.y() * material.baseColor.y() * albedoScale;
        gradientRecord.gradAlbedoB = pathWeightAtTarget.z() * material.baseColor.z() * albedoScale;
        gradientRecord.gradRoughness = dot(pathWeightAtTarget, material.roughness) * albedoScale;
        gradientRecord.gradMetalness = dot(pathWeightAtTarget, material.metalness) * albedoScale;
        setRelativeDensificationSignal(gradientRecord, sensor, xSurface.pathId);
        return gradientRecord;
    }

    inline bool slabHasVisibleEmitter(const MeasurementGradientEvent& event) {
        for (uint32_t i = 0; i < event.surfelSlabCount; ++i)
            if (event.xSurface[i].emitterFrontFacing) return true;
        return false;
    }

    template<typename SceneType, typename SettingsType>
    SYCL_EXTERNAL inline void appendFusedFirstBounceMeasurementGradientRecords(
        const SceneType &scene,
        const SettingsType &settings,
        const SensorGPU &sensor,
        const MeasurementGradientEvent &eventRecord,
        uint32_t pointCount,
        uint32_t *gradientRecordCounter,
        SurfelGradientRecord *gradientRecords,
        uint32_t gradientRecordCapacity,
        AdjointPrimarySlabCacheEntry *primaryCache) {
        const uint32_t slabCount = eventRecord.surfelSlabCount;
        if (slabCount == 0u ||
            slabCount > kMaxLocalSurfelHits ||
            settings.adjointSamplesPerPixel == 0u) {
            return;
        }
        // In shared direct-light mode the per-light XY event owns every
        // area-light derivative and reuses its single shadow traversal.
        const bool sharedEvents = settings.rendererDebugShareLocalLayerDirectLighting && adjointAreaLightEventsEnabled(settings);
        if (sharedEvents && !slabHasVisibleEmitter(eventRecord)) {
            return;
        }

        const float invSpp = 1.0f / static_cast<float>(settings.adjointSamplesPerPixel);
        float alphaEff[kMaxLocalSurfelHits];
        SurfelBrdfMaterialDerivatives slabMaterial[kMaxLocalSurfelHits];
        float3 slabDirectRadiance[kMaxLocalSurfelHits];

        computeMeasurementSlabDirectLighting(
            scene,
            settings,
            eventRecord,
            pointCount,
            alphaEff,
            slabMaterial,
            slabDirectRadiance,
            primaryCache);

        const SlabWeightNormalization slabWeightNormalization =
            computeSlabWeightNormalization(alphaEff, slabCount);
        for (uint32_t parameterIndex = 0u; parameterIndex < slabCount; ++parameterIndex) {
            const PointCloudSurfaceRecord &xSurface = eventRecord.xSurface[parameterIndex];
            const uint32_t primitiveIndex = xSurface.primitiveIndex;
            if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) {
                continue;
            }

            const SurfelGradientRecord gradientRecord = makeMeasurementTargetGradientRecord(
                scene, sensor, eventRecord, parameterIndex, invSpp,
                alphaEff, slabMaterial, slabDirectRadiance, slabWeightNormalization, sharedEvents ? &settings.emitterResponse : nullptr);
            appendGradientRecordBounded(
                gradientRecordCounter,
                gradientRecords,
                gradientRecordCapacity,
                gradientRecord);
        }
    }

    void launchRayGenAdjointKernel(RenderPackage &pkg, int spp, uint32_t cameraIndex) {
        auto &queue = pkg.queue;
        auto &settings = pkg.settings;
        auto &intermediates = pkg.intermediates;
        auto &sensor = pkg.sensors[cameraIndex];
        const uint32_t imageWidth = sensor.camera.width;
        const uint32_t imageHeight = sensor.camera.height;
        uint32_t raysPerSet = imageWidth * imageHeight;
        const AdjointKernelDispatch dispatch("Ray generation");
        sycl::event kernelEvent1 = queue.parallel_for<struct RayGenAdjointKernelTag>(
            sycl::range<1>(raysPerSet), [=](sycl::id<1> globalId) {
                const auto globalRayIndex = static_cast<uint32_t>(globalId[0]);
                // Map to pixel
                const uint32_t pixelLinearIndexWithinImage = globalRayIndex; // 0..raysPerSet-1
                uint32_t pixelX = pixelLinearIndexWithinImage % imageWidth;
                uint32_t pixelY = pixelLinearIndexWithinImage / imageWidth;
                const uint32_t pixelIndex = pixelLinearIndexWithinImage;
                // Adjoint source weight
                const float4 dLoss_dI = sensor.framebuffer[pixelIndex];
                float3 dLoss_dI3 = float3{dLoss_dI.x(), dLoss_dI.y(), dLoss_dI.z()}; // (I - T)
                float3 initialAdjointWeight = dLoss_dI3;
                // Base slot for this pixel’s N samples
                const uint32_t baseOutputSlot = pixelIndex;
                // --- Sample 0: forced Transmit (background path) ---
                // The primal framebuffer is a deterministic one-sample pixel
                // estimate at (0,0), so its adjoint must use the same ray.
                constexpr float jitterX = 0.0f;
                constexpr float jitterY = 0.0f;
                Ray primaryRay = makePrimaryRayFromPixelJitteredFov(sensor.camera, static_cast<float>(pixelX),
                                                                    static_cast<float>(pixelY), jitterX, jitterY);
                // if (isWatchedPixel(pixelX, pixelY)) {
                //     int debug = 1;
                // } else {fin
                //     return;
                // }
                // primaryRay.direction = normalize(float3{-0.001, 0.982122211, 0.277827293});    // a
                // primaryRay.direction = normalize(float3{-0.01, 1.0, 0.04}); // b
                // primaryRay.origin = float3{0.0, -4.0, 1.0};
                float cameraCosine = dot(sensor.camera.forward, primaryRay.direction);
                // initialAdjointWeight *= cameraCosine;
                RayState rayState{};
                rayState.ray = primaryRay;
                rayState.pathThroughput = initialAdjointWeight;
                rayState.bounceIndex = 0;
                rayState.pixelIndex = pixelIndex;

                rayState.traversalIndex = 0u;
                rayState.transmission = 1.0f;
                rayState.pathId = pixelIndex; // 0 .. (W*H-1)
                intermediates.primaryRays[baseOutputSlot] = rayState;
                if (rayState.pathId < intermediates.maxPendingAdjointStateCount) {
                    PendingCameraSegment pendingCameraSegment{};
                    pendingCameraSegment.valid = true;
                    pendingCameraSegment.pathId = rayState.pathId;
                    pendingCameraSegment.pixelIndex = rayState.pixelIndex;
                    pendingCameraSegment.cameraPathThroughput = initialAdjointWeight;
                    pendingCameraSegment.cameraOriginWorld = primaryRay.origin;
                    pendingCameraSegment.cameraDirectionWorld = primaryRay.direction;
                    intermediates.pendingCameraSegments[rayState.pathId] = pendingCameraSegment;
                    clearPendingAdjointStageX(intermediates.pendingStageX[rayState.pathId]);
                }
            });
        dispatch.submitted(kernelEvent1);
        waitForAdjointKernelTiming(kernelEvent1);
    }

    template<bool ProfileCounters>
    class AdjointIntersectKernel;

    template<bool ProfileCounters>
    static void launchAdjointIntersectKernelImpl(RenderPackage &pkg, uint32_t spp, uint32_t activeRayCount, uint32_t cameraIndex) {
        auto &queue = pkg.queue;
        const auto& settings = pkg.settings;
        auto* gradEmission = pkg.gradients.gradEmission;
        auto &intermediates = pkg.intermediates;
        const auto sceneCapture = pkg.scene;
        auto &sensor = pkg.sensors[cameraIndex];
        SurfelGradientRecord *gradientRecords = intermediates.gradientRecords;
        uint32_t *gradientRecordCounter = intermediates.countGradientRecords;
        const uint32_t gradientRecordCapacity = intermediates.maxGradientRecordCount;
        const uint32_t pointCount = static_cast<uint32_t>(pkg.gradients.numPoints);
        const uint64_t renderSeed = settings.random.seed;
        const bool usePrimarySlabCache = settings.numGatherPasses <= 1u && settings.adjointPrimarySlabCache &&
            settings.maxAdjointBounces == 1u && settings.adjointSamplesPerPixel > 1u &&
            pkg.singlePointCloudInstance && rendererDebugPointHitBatchSize(settings) > 1u &&
            intermediates.adjointPrimarySlabCache != nullptr &&
            activeRayCount <= intermediates.adjointPrimarySlabCacheCapacity;
        const AdjointKernelDispatch dispatch("Ray intersection");
        sycl::event kernelEvent2 = queue.parallel_for<AdjointIntersectKernel<ProfileCounters>>(
            sycl::range<1>(activeRayCount), [=](sycl::id<1> globalId) {
                GPUSceneBuffers scene = sceneCapture;
                if constexpr (!ProfileCounters) scene.profileCounters = nullptr;
                const uint32_t rayIndex = static_cast<uint32_t>(globalId[0]);
                RayState currentRayState = intermediates.primaryRays[rayIndex];
                const uint32_t pathId = currentRayState.pathId;
                const bool hasPendingState = pathId < intermediates.maxPendingAdjointStateCount;
                PendingCameraSegment pendingCameraSegment{};
                PendingAdjointStageX pendingAdjointStage{};
                clearPendingCameraSegment(pendingCameraSegment);
                clearPendingAdjointStageX(pendingAdjointStage);
                if (hasPendingState) {
                    pendingCameraSegment = intermediates.pendingCameraSegments[pathId];
                    pendingAdjointStage = intermediates.pendingStageX[pathId];
                }
                RayState nextRayState{};
                bool shouldEnqueueNextRayState = false;
                const float localLayerDepthEpsilon = rendererDebugLocalLayerDepthEpsilon(settings);
                const uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
                const uint32_t maxSplatEvents = rendererDebugMaxSplatEventsPerRay(settings);
                const uint32_t pointHitBatchSize = rendererDebugPointHitBatchSize(settings);
                const uint32_t pointHitBatchLookaheadCapacity =
                    rendererDebugPointHitBatchLookaheadCapacity(settings);
                const float localLayerNormalCosineThreshold = rendererDebugLocalLayerNormalCosineThreshold(settings);
                uint32_t directPointInstanceIndex = kInvalidIndex;
                const bool canUsePointHitBatches =
                    pointHitBatchSize > 1u &&
                    tryGetSinglePointCloudInstance(scene, directPointInstanceIndex);
                uint32_t profileLayers = 0u, profileNulls = 0u;
                uint32_t profileReflects = 0u, profileMisses = 0u, profileLimits = 0u;
                for (uint32_t inlineTraversalIndex = 0u; inlineTraversalIndex < maxSplatEvents; ++
                     inlineTraversalIndex) {
                    (void) inlineTraversalIndex;
                    const uint64_t stepSeed = rng::makeSeed(renderSeed, currentRayState.pathId, spp,
                                                            rng::kStreamTraversal, currentRayState.traversalIndex);
                    rng::Xorshift128 rng(stepSeed);
                    WorldHit worldHit{};
                    PointCloudLocalLayer prebuiltPointLayer{};
                    bool hasPrebuiltPointLayer = false;
                    const bool initialCachedSlab = usePrimarySlabCache && canUsePointHitBatches &&
                        currentRayState.bounceIndex == 0u && currentRayState.traversalIndex == 0u;
                    if (initialCachedSlab && spp > 0u) {
                        // Primary rays have identical zero jitter for all SPP.
                        // Geometry and deterministic lighting can be reused;
                        // the sampling RNG and throughput remain sample-specific.
                        prebuiltPointLayer = intermediates.adjointPrimarySlabCache[rayIndex].layer;
                        hasPrebuiltPointLayer = true;
                        if (prebuiltPointLayer.hitCount > 0u) {
                            const LocalSurfelLayerHit &anchorHit = prebuiltPointLayer.hits[0];
                            worldHit.hit = true;
                            worldHit.t = anchorHit.tWorld;
                            worldHit.instanceIndex = directPointInstanceIndex;
                            worldHit.primitiveIndex = anchorHit.primitiveIndex;
                            worldHit.alphaGeom = anchorHit.alphaGeom;
                            worldHit.hitPositionW = anchorHit.hitPositionW;
                        }
                    } else if (canUsePointHitBatches) {
                        LocalSurfelLayerHit pointHits[kMaxPointHitBatchWithLookahead];
                        uint32_t pointInstanceIndex = kInvalidIndex;
                        const uint32_t hitCount = collectScenePointHitsDirect(
                            currentRayState.ray,
                            scene,
                            RayEpsilon,
                            std::numeric_limits<float>::infinity(),
                            pointHits,
                            pointHitBatchLookaheadCapacity,
                            pointInstanceIndex);

                        if (hitCount > 0u) {
                            const LocalSurfelLayerHit &anchorHit = pointHits[0];
                            worldHit.hit = true;
                            worldHit.t = anchorHit.tWorld;
                            worldHit.instanceIndex = pointInstanceIndex;
                            worldHit.primitiveIndex = anchorHit.primitiveIndex;
                            worldHit.alphaGeom = anchorHit.alphaGeom;
                            worldHit.hitPositionW = anchorHit.hitPositionW;
                            prebuiltPointLayer = buildPointCloudLocalLayerFromHits(
                                currentRayState.ray,
                                anchorHit,
                                pointHits,
                                hitCount,
                                scene,
                                localLayerDepthEpsilon,
                                maxLocalSurfelHits,
                                localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
                            hasPrebuiltPointLayer = true;
                        }
                        if (initialCachedSlab) {
                            // spp0 overwrites misses too, preventing stale hits
                            // after camera, geometry or topology changes.
                            intermediates.adjointPrimarySlabCache[rayIndex].layer = prebuiltPointLayer;
                            intermediates.adjointPrimarySlabCache[rayIndex].lightingValid = 0u;
                            intermediates.adjointPrimarySlabCache[rayIndex].reflectionContributionsEmitted = 0u;
                        }
                    } else {
                        intersectScene(currentRayState.ray, &worldHit, scene, SurfelIntersectMode::FirstHit);
                    }
                    if (!worldHit.hit) {
                        if (scene.profileCounters) ++profileMisses;
                        clearAdjointLocalPendingState(pendingCameraSegment, pendingAdjointStage);
                        break;
                    }
                    if (!hasPrebuiltPointLayer) {
                        buildIntersectionNormal(scene, worldHit);
                    }
                    const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
                    if (instance.geometryType == GeometryType::PointCloud) {
                        const PointCloudLocalLayer localLayer =
                            hasPrebuiltPointLayer
                                ? prebuiltPointLayer
                                : collectPointCloudLocalLayer(
                                    currentRayState.ray,
                                    worldHit,
                                    instance,
                                    scene,
                                    localLayerDepthEpsilon,
                                    maxLocalSurfelHits,
                                    localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
                        // One decision per slab. Carry inverse selection PDFs
                        // in pathThroughput (also used by camera-occluder VJPs).
                        // These PDFs are sampling choices, not differentiated terms.
                        const AdjointSlabSampling sampling = settings.adjointOpacitySampling
                            ? opacitySlabSampling(localLayer.opacity, localLayer.transmission,
                                                  settings.adjointOpacityUniformMix)
                            : AdjointSlabSampling{settings.sampling.qNull, settings.sampling.qReflect};
                        const float qNull = sampling.qNull;
                        const float qReflect = sampling.qReflect;
                        const float selectionDraw = rng.nextFloat();
                        const bool takeNull = sampling.takeNull(selectionDraw);
                        float3 sampledOutgoingDirectionWorld{0.0f};
                        float3 throughputMultiplier{0.0f};
                        float3 slabNormal{0.0f};
                        MeasurementGradientEvent measurementEvent{};
                        uint32_t slabRecordCount = 0;
                        if (scene.profileCounters) ++profileLayers;
                        if (takeNull) {
                            if (scene.profileCounters) ++profileNulls;
                            currentRayState.transmission *= localLayer.transmission;
                            if (currentRayState.bounceIndex == 0u &&
                                currentRayState.transmission <= kCameraTransmittanceCutoff) {
                                clearAdjointLocalPendingState(pendingCameraSegment, pendingAdjointStage);
                                break;
                            }
                            if (scene.profileCounters) {
                                if (inlineTraversalIndex + 1u == maxSplatEvents) ++profileLimits;
                            }
                            advanceRayPast(currentRayState.ray, localLayer.furthestT);
                            currentRayState.pathThroughput *= 1.0f / qNull;
                            currentRayState.traversalIndex++;
                            continue;
                        }
                        if (scene.profileCounters) ++profileReflects;
                        // With one bounce, identical primary reflection samples
                        // have identical deterministic area-light derivatives.
                        // Evaluate those derivatives once, then replay every
                        // original accumulation, including densification counts.
                        // Null samples still trace their original paths. Predict
                        // their first choice using the very same per-SPP seed;
                        // no probability, sample, or inverse-PDF weight changes.
                        if (initialCachedSlab && settings.adjointPrimarySampleCoalescing &&
                            !settings.renderDebugGradientImages &&
                            !settings.rendererDebugShareLocalLayerDirectLighting &&
                            gradientRecords != nullptr && gradientRecordCounter != nullptr &&
                            gradientRecordCapacity > 0u) {
                            auto &cache = intermediates.adjointPrimarySlabCache[rayIndex];
                            if (cache.reflectionContributionsEmitted != 0u) break;
                            cache.reflectionContributionsEmitted = 1u;
                            for (uint32_t futureSpp = spp + 1u;
                                 futureSpp < settings.adjointSamplesPerPixel; ++futureSpp) {
                                rng::Xorshift128 futureRng(rng::makeSeed(
                                    renderSeed, currentRayState.pathId, futureSpp,
                                    rng::kStreamTraversal, currentRayState.traversalIndex));
                                const float futureDraw = futureRng.nextFloat();
                                const bool reflects = !sampling.takeNull(futureDraw);
                                if (reflects) ++measurementEvent.sampleMultiplicity;
                            }
                        }
                        if (settings.rendererDebugShareLocalLayerDirectLighting &&
                            localLayer.hitCount > 0u) {
                            const PointCloudLocalLayerConsensus slabConsensus =
                                    computePointCloudLocalLayerConsensus(
                                        localLayer,
                                        currentRayState.ray,
                                        scene); measurementEvent.sharedDirectLightPositionW =
                                    slabConsensus.valid != 0u
                                        ? slabConsensus.pointW
                                        : localLayer.hits[0].hitPositionW;
                            measurementEvent.sharedDirectLightAnchorNormalW =
                                    localLayer.referenceNormalW;
                            measurementEvent.sharedDirectLightEps =
                                    localLayer.directLightEpsilon[0];
                            measurementEvent.sharedDirectLightVertexValid = 1u;
                        }
                        for (uint32_t localHitIndex = 0u; localHitIndex < localLayer.hitCount; ++localHitIndex) {
                            const float layerWeight = localLayer.weight[localHitIndex];
                            const LocalSurfelLayerHit &localHit = localLayer.hits[localHitIndex];
                            const Point &surfel = scene.points[localHit.primitiveIndex];
                            const float3 orientedNormal = computePointCloudOrientedNormal(
                                surfel, currentRayState.ray.direction);
                            // First accepted hit decides the slab normal for continuation.
                            if (localHitIndex == 0) slabNormal = orientedNormal;
                            const PointCloudSurfaceRecord currentSurface = makePointCloudSurfaceRecord(
                                localHit, currentRayState, scene);
                            if (localHit.emitterFrontFacing) {
                                const float weight = currentRayState.transmission * layerWeight * measurementEvent.sampleMultiplicity /
                                    (settings.adjointSamplesPerPixel * qReflect);
                                accumulateEmissionGradient(gradEmission, localHit.primitiveIndex, settings.emitterResponse,
                                                           currentRayState.pathThroughput * weight);
                            }
                            float uniformHemispherePdf = 1.0f / (2.0f * M_PIf);
                            sampleUniformHemisphereAroundNormal(rng, orientedNormal, sampledOutgoingDirectionWorld,
                                                                uniformHemispherePdf);
                            const float alpha = localHit.alphaGeom * surfel.opacity;
                            const float3 surfelBsdf = surfel.alpha_r * surfel.albedo * M_1_PIf;
                            const float cosineTheta = sycl::fmax(
                                0.0f, dot(sampledOutgoingDirectionWorld, orientedNormal));
                            throughputMultiplier =
                                    ((alpha / qReflect) * surfelBsdf * cosineTheta) / uniformHemispherePdf;
                            if (hasPendingState) {
                                const PendingCameraSegment previousCameraSegment = pendingCameraSegment;
                                const PendingAdjointStageX previousAdjointStage = pendingAdjointStage;
                                float segmentGeometryFromStoredVertex = 1.0f;
                                float segmentAreaPdfFromStoredVertex = 1.0f;
                                float segmentUvJacobianAtEnd = surfel.scale.x() * surfel.scale.y();
                                if (previousAdjointStage.valid) {
                                    const Point &storedSurfel = scene.points[previousAdjointStage.current.surface.
                                        primitiveIndex];
                                    const ReconstructedSurfelState storedState = reconstructSurfelState(
                                        storedSurfel, previousAdjointStage.current.surface);
                                    const ReconstructedSurfelState liveState = reconstructSurfelState(
                                        surfel, currentSurface);
                                    segmentGeometryFromStoredVertex = computeGeometricTermValue(
                                        storedState.position, liveState.position, storedState.orientedNormal,
                                        liveState.orientedNormal);
                                    segmentAreaPdfFromStoredVertex = computeSegmentAreaPdfFromUniformHemisphere(
                                        storedState, liveState, uniformHemispherePdf);
                                }
                                if (previousCameraSegment.valid) {
                                    measurementEvent.xSurface[slabRecordCount] = currentSurface;
                                    measurementEvent.layerWeights[slabRecordCount] = layerWeight;
                                    measurementEvent.directLightEps[slabRecordCount] = localLayer.directLightEpsilon[
                                        localHitIndex];
                                    ++slabRecordCount;
                                    /*
                                    if (settings.maxAdjointBounces > 1)
                                        appendAdjointMeasurementAuxiliarySample(
                                            scene, intermediates, surfel, currentSurface, currentRayState,
                                            orientedNormal,
                                            renderSeed, spp, qNull, qReflect);
                                    */
                                }
                            }
                            // Indirect bounces
                            /*
                            if (previousAdjointStage.valid && currentRayState.bounceIndex >= 1u) {
                                appendAdjointMaterialVertexEvent(
                                    intermediates, currentSurface, currentRayState, qReflect);
                                appendAdjointMaterialEdgeXYEvent(
                                    intermediates, previousAdjointStage, currentSurface, currentRayState,
                                    segmentAreaPdfFromStoredVertex, segmentUvJacobianAtEnd, qReflect);
                                appendAdjointMaterialDirectLightEdgeSamples(
                                    settings, scene, intermediates, surfel, currentSurface, worldHit,
                                    currentRayState,
                                    surfelBsdf, renderSeed, spp, invQReflect);
                                appendAdjointMaterialAuxiliaryStartEdgeSample(
                                    scene, intermediates, surfel, currentSurface, worldHit, currentRayState,
                                    orientedNormal, surfelBsdf, renderSeed, spp, qNull, qReflect);
                            }
                            clearPendingCameraSegment(pendingCameraSegment);
                            const float cosineFromPrevious =
                                    previousCameraSegment.valid
                                        ? dot(sensor.camera.forward, currentRayState.ray.direction)
                                        : 1.0f;
                            const PendingAdjointVertex newCurrentVertex = makePendingAdjointVertex(
                                currentSurface,
                                currentRayState.bounceIndex,
                                currentRayState.pathThroughput / qReflect,
                                currentRayState.transmission,
                                segmentGeometryFromStoredVertex,
                                segmentAreaPdfFromStoredVertex,
                                surfelBsdf,
                                alpha,
                                cosineFromPrevious);
                            pushPendingAdjointVertex(
                                pendingAdjointStage,
                                currentRayState.pathId,
                                currentRayState.pixelIndex,
                                previousCameraSegment.valid,
                                newCurrentVertex);
                            */
                        }
                        if (slabRecordCount > 0u) {
                            measurementEvent.surfelSlabCount = slabRecordCount;
                            measurementEvent.transmission = currentRayState.transmission;
                            measurementEvent.xPathThroughput = currentRayState.pathThroughput / qReflect;
                            const bool canFuseFirstBounceMeasurement =
                                    !settings.renderDebugGradientImages &&
                                    currentRayState.bounceIndex == 0u &&
                                    currentRayState.traversalIndex == 0u &&
                                    gradientRecords != nullptr &&
                                    gradientRecordCounter != nullptr &&
                                    gradientRecordCapacity > 0u;
                            if (canFuseFirstBounceMeasurement) {
                                appendFusedFirstBounceMeasurementGradientRecords(
                                    scene,
                                    settings,
                                    sensor,
                                    measurementEvent,
                                    pointCount,
                                    gradientRecordCounter,
                                    gradientRecords,
                                    gradientRecordCapacity,
                                    initialCachedSlab ? &intermediates.adjointPrimarySlabCache[rayIndex] : nullptr);
                            } else {
                                appendEventAtomic(
                                    intermediates.countMeasurementEvents,
                                    intermediates.measurementEvents,
                                    intermediates.maxMeasurementEventCount,
                                    measurementEvent);
                            }
                            appendAdjointMeasurementAreaLightEvents(
                                settings, scene, intermediates, measurementEvent, currentRayState, qReflect);
                        }
                        nextRayState.ray.origin = worldHit.hitPositionW + slabNormal * RayEpsilon;
                        nextRayState.ray.direction = sampledOutgoingDirectionWorld;
                        nextRayState.bounceIndex = currentRayState.bounceIndex + 1u;
                        nextRayState.pixelIndex = currentRayState.pixelIndex;
                        nextRayState.pathId = currentRayState.pathId;
                        nextRayState.pathThroughput =
                                currentRayState.pathThroughput * throughputMultiplier * currentRayState.transmission;
                        nextRayState.traversalIndex = currentRayState.traversalIndex + 1u;
                        nextRayState.transmission = 1.0f;
                        if (applyRussianRoulette(rng, nextRayState.bounceIndex, nextRayState.pathThroughput,
                                                 settings.russianRouletteStart)) {
                            shouldEnqueueNextRayState = true;
                        } else {
                            clearAdjointLocalPendingState(pendingCameraSegment, pendingAdjointStage);
                        }
                        // Finished qNull events, go to next bounce.
                        break;
                    }
                    storeAdjointPendingState(intermediates, pathId, hasPendingState, pendingCameraSegment,
                                             pendingAdjointStage);
                    enqueueAdjointNextRayState(intermediates, shouldEnqueueNextRayState, nextRayState);
                }
                if (auto* counters = scene.profileCounters) {
                    addRenderProfileCounter(&counters->adjointIntersectionRays, 1u);
                    addRenderProfileCounter(&counters->adjointLocalLayers, profileLayers);
                    addRenderProfileCounter(&counters->adjointNullEvents, profileNulls);
                    addRenderProfileCounter(&counters->adjointReflectEvents, profileReflects);
                    addRenderProfileCounter(&counters->adjointNoHitTerminations, profileMisses);
                    addRenderProfileCounter(&counters->adjointMaxSplatTerminations, profileLimits);
                }
            });
        dispatch.submitted(kernelEvent2);
        waitForAdjointKernelTiming(kernelEvent2);
    }

    void launchAdjointIntersectKernel(RenderPackage &pkg, uint32_t spp, uint32_t activeRayCount, uint32_t cameraIndex) {
        if (pkg.scene.profileCounters != nullptr)
            launchAdjointIntersectKernelImpl<true>(pkg, spp, activeRayCount, cameraIndex);
        else
            launchAdjointIntersectKernelImpl<false>(pkg, spp, activeRayCount, cameraIndex);
    }

    // Camera visibility does not differentiate segment endpoints. Retain all
    // occluders, but omit the three unused endpoint derivative vectors.
    struct CameraOccluderDerivative {
        float3 gradPosition{0.0f};
        float gradScaleU = 0.0f;
        float gradScaleV = 0.0f;
        float gradEta = 0.0f;
        float gradBeta = 0.0f;
        float3 gradRotation{0.0f};
        float prefixTransmittance = 1.0f;
        float oneMinusAlpha = 1.0f;
        uint32_t primitiveIndex = kInvalidIndex;
    };
    static_assert(sizeof(CameraOccluderDerivative) == 64u);

    template<bool ProfileCounters>
    static void measurementGradientEvent(RenderPackage &pkg, uint32_t cameraIndex, uint32_t measurementEventCount) {
        auto &queue = pkg.queue;
        const auto sceneCapture = pkg.scene;
        auto &settings = pkg.settings;
        auto &sensor = pkg.sensors[cameraIndex];
        DebugImages debugImage{};
        if (settings.renderDebugGradientImages && pkg.debugImages != nullptr) {
            debugImage = pkg.debugImages[cameraIndex];
        }
        MeasurementGradientEvent *measurementEvents = pkg.intermediates.measurementEvents;
        const auto gradients = pkg.gradients;
        const uint32_t cameraSlot = sensor.cameraSlotIndex;
        const uint32_t cameraSlotCount = static_cast<uint32_t>(gradients.cameraSlotCount);
        const float invSpp = 1.0f / settings.adjointSamplesPerPixel;
        const uint32_t pointCount = pkg.gradients.numPoints;
        // One work item evaluates each slab's lighting once, then emits both
        // target and camera-visibility gradients. Each member keeps its own
        // shadow connection when lighting is not shared.
        const AdjointKernelDispatch dispatch("Surface gradients");
        sycl::event kernelEvent = queue.parallel_for(sycl::range<1>(measurementEventCount), [=](sycl::id<1> globalId) {
            GPUSceneBuffers scene = sceneCapture;
            if constexpr (!ProfileCounters) scene.profileCounters = nullptr;
            const uint32_t eventIndex = static_cast<uint32_t>(globalId[0]);
            const MeasurementGradientEvent eventRecord = measurementEvents[eventIndex];
            const uint32_t slabCount = eventRecord.surfelSlabCount;
            if (slabCount == 0u || slabCount > kMaxLocalSurfelHits) return;
            const float3 pathWeight = eventRecord.xPathThroughput;
            float alphaEff[kMaxLocalSurfelHits];
            SurfelBrdfMaterialDerivatives slabMaterial[kMaxLocalSurfelHits];
            float3 slabDirectRadiance[kMaxLocalSurfelHits];
            computeMeasurementSlabDirectLighting(
                scene,
                settings,
                eventRecord,
                pointCount,
                alphaEff,
                slabMaterial,
                slabDirectRadiance);
            // Shared XY events already own the target's area-light terms.
            const bool sharedEvents = settings.rendererDebugShareLocalLayerDirectLighting && adjointAreaLightEventsEnabled(settings);
            if (!sharedEvents || slabHasVisibleEmitter(eventRecord)) {
                const SlabWeightNormalization slabWeightNormalization =
                    computeSlabWeightNormalization(alphaEff, slabCount);
                for (uint32_t parameterIndex = 0u; parameterIndex < slabCount; ++parameterIndex) {
                    const PointCloudSurfaceRecord &surface = eventRecord.xSurface[parameterIndex];
                    if (surface.primitiveIndex == kInvalidIndex || surface.primitiveIndex >= pointCount) continue;
                    const SurfelGradientRecord gradientRecord = makeMeasurementTargetGradientRecord(
                        scene, sensor, eventRecord, parameterIndex, invSpp,
                        alphaEff, slabMaterial, slabDirectRadiance, slabWeightNormalization, sharedEvents ? &settings.emitterResponse : nullptr);
                    if (accumulateSurfelGradientRecordDirect(gradients, gradientRecord, cameraSlot, cameraSlotCount)) {
                        accumulateDebugGradientIfSelected(debugImage, settings.renderDebugGradientImages,
                                                          settings.surfelIndexForDebugImages, surface.pathId,
                                                          gradientRecord);
                    }
                }
            }
            // Emit target gradients before visibility's early exits: even a
            // black slab can have a nonzero derivative with respect to albedo.
            float3 targetSlabRadiance{0.0f}, targetAnchorPosition{0.0f};
            float targetDistance = 1.0e30f;
            uint32_t anchorSurfaceIndex = 0u;
            bool foundTargetSurface = false;
            for (uint32_t i = 0u; i < slabCount; ++i) {
                const PointCloudSurfaceRecord &surface = eventRecord.xSurface[i];
                const uint32_t primitiveIndex = surface.primitiveIndex;
                if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) continue;
                const Point &surfel = scene.points[primitiveIndex];
                const ReconstructedSurfelState state = reconstructSurfelState(surfel, surface);
                targetSlabRadiance += eventRecord.layerWeights[i] * slabDirectRadiance[i];
                const float3 cameraToSurface = state.position - cameraRayOriginAtPoint(sensor.camera, state.position);
                const float distance = sycl::sqrt(dot(cameraToSurface, cameraToSurface));
                if (distance < targetDistance) {
                    targetDistance = distance;
                    targetAnchorPosition = state.position;
                    anchorSurfaceIndex = i;
                    foundTargetSurface = true;
                }
            }
            if (!foundTargetSurface || targetDistance <= 1.0e-8f) return;
            const float scalarWeightOcclusion = dot(pathWeight, targetSlabRadiance);
            if (scalarWeightOcclusion == 0.0f) return;
            CameraOccluderDerivative occluderDerivatives[kMaxCameraOccluderRecords];
            uint32_t storedOccluderCount = 0u;
            const float localLayerDepthEpsilon = rendererDebugLocalLayerDepthEpsilon(settings);
            const uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
            const uint32_t maxSplatEventsPerRay = rendererDebugMaxSplatEventsPerRay(settings);
            const uint32_t pointHitBatchSize = rendererDebugPointHitBatchSize(settings);
            const uint32_t pointLayerCandidateCapacity =
                    rendererDebugPointLayerCandidateCapacity(settings);
            const float localLayerNormalCosineThreshold = rendererDebugLocalLayerNormalCosineThreshold(settings);
            uint32_t directPointInstanceIndex = kInvalidIndex;
            const bool canUsePointHitBatches =
                    pointHitBatchSize > 1u &&
                    tryGetSinglePointCloudInstance(scene, directPointInstanceIndex);
            const auto cameraRayOrigin = cameraRayOriginAtPoint(sensor.camera, targetAnchorPosition);
            const float3 cameraToTarget = targetAnchorPosition - cameraRayOrigin;
            const float3 rayDirection = normalize(cameraToTarget);
            Ray ray{};
            ray.origin = cameraRayOrigin + rayDirection * RayEpsilon;
            ray.direction = rayDirection;
            float segmentTransmittance = 1.0f;
            for (uint32_t traversalIndex = 0u; traversalIndex < maxSplatEventsPerRay; ++traversalIndex) {
                WorldHit worldHit{};
                PointCloudLocalLayer prebuiltPointLayer{};
                bool hasPrebuiltPointLayer = false;
                if (canUsePointHitBatches) {
                    const float remainingTargetDistance = dot(targetAnchorPosition - ray.origin, ray.direction);
                    if (remainingTargetDistance <= RayEpsilon) break;

                    LocalSurfelLayerHit pointHits[kMaxPointLayerCandidates];
                    uint32_t pointInstanceIndex = kInvalidIndex;
                    const uint32_t hitCount = collectScenePointHitsDirect(
                        ray,
                        scene,
                        RayEpsilon,
                        remainingTargetDistance - RayEpsilon,
                        pointHits,
                        pointLayerCandidateCapacity,
                        pointInstanceIndex);

                    if (hitCount > 0u) {
                        const LocalSurfelLayerHit &anchorHit = pointHits[0];
                        worldHit.hit = true;
                        worldHit.t = anchorHit.tWorld;
                        worldHit.instanceIndex = pointInstanceIndex;
                        worldHit.primitiveIndex = anchorHit.primitiveIndex;
                        worldHit.alphaGeom = anchorHit.alphaGeom;
                        worldHit.hitPositionW = anchorHit.hitPositionW;
                        prebuiltPointLayer = buildPointCloudLocalLayerFromHits(
                            ray,
                            anchorHit,
                            pointHits,
                            hitCount,
                            scene,
                            localLayerDepthEpsilon,
                            maxLocalSurfelHits,
                            localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
                        hasPrebuiltPointLayer = true;
                    }
                } else {
                    intersectScene(ray, &worldHit, scene, SurfelIntersectMode::FirstHit);
                }
                if (!worldHit.hit) break;
                const float3 cameraToHit = worldHit.hitPositionW - cameraRayOrigin;
                const float hitDistance = sycl::sqrt(dot(cameraToHit, cameraToHit));
                if (hitDistance >= targetDistance - RayEpsilon) break;
                if (!hasPrebuiltPointLayer) {
                    buildIntersectionNormal(scene, worldHit);
                }
                const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
                if (instance.geometryType != GeometryType::PointCloud) break;
                const PointCloudLocalLayer occludingLayer =
                        hasPrebuiltPointLayer
                            ? prebuiltPointLayer
                            : collectPointCloudLocalLayer(
                                ray,
                                worldHit,
                                instance,
                                scene,
                                localLayerDepthEpsilon,
                                maxLocalSurfelHits,
                                localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
                const Point &referenceSurfel = scene.points[worldHit.primitiveIndex];
                float3 referenceNormal = normalize(cross(referenceSurfel.tanU, referenceSurfel.tanV));
                if (dot(referenceNormal, -rayDirection) < 0.0f) referenceNormal = -referenceNormal;
                float prefixWithinLayer = 1.0f;
                for (uint32_t hitIndex = 0u; hitIndex < occludingLayer.hitCount; ++hitIndex) {
                    const LocalSurfelLayerHit &localHit = occludingLayer.hits[hitIndex];
                    if (localHit.primitiveIndex == kInvalidIndex || localHit.primitiveIndex >= pointCount) continue;
                    const Point &occluderSurfel = scene.points[localHit.primitiveIndex];
                    float3 occluderNormal = normalize(cross(occluderSurfel.tanU, occluderSurfel.tanV));
                    if (dot(occluderNormal, -rayDirection) < 0.0f) occluderNormal = -occluderNormal;
                    if (dot(referenceNormal, occluderNormal) < localLayerNormalCosineThreshold) continue;
                    const float alphaGeom = localHit.alphaGeom;
                    const float alphaEffective = sycl::clamp(occluderSurfel.opacity * alphaGeom, 0.0f, 1.0f);
                    const float oneMinusAlpha = sycl::fmax(0.0f, 1.0f - alphaEffective);
                    const float2 uv = localHit.uv;
                    const float u = uv.x(), v = uv.y();
                    const float oneMinusR2 = 1.0f - u * u - v * v;
                    float3 gradPosition{0.0f}, gradWorldRotation{0.0f};
                    float gradScaleU = 0.0f, gradScaleV = 0.0f, gradBeta = 0.0f;
                    if (oneMinusR2 > 1.0e-8f) {
                        const float scaleU = occluderSurfel.scale.x();
                        const float scaleV = occluderSurfel.scale.y();
                        const float betaScale = 4.0f * sycl::exp(occluderSurfel.beta);
                        gradBeta = betaScale * sycl::log(oneMinusR2) * alphaEffective;
                        const float dAlphaGeomDu = -2.0f * betaScale * u * alphaGeom / oneMinusR2;
                        const float dAlphaGeomDv = -2.0f * betaScale * v * alphaGeom / oneMinusR2;
                        const float nDotD = dot(occluderNormal, rayDirection);
                        if (sycl::fabs(nDotD) > 1.0e-8f && scaleU > 1.0e-12f && scaleV > 1.0e-12f) {
                            const float3 dUdP =
                                    occluderNormal * (dot(rayDirection, occluderSurfel.tanU) / (scaleU * nDotD)) -
                                    occluderSurfel.tanU / scaleU;
                            const float3 dVdP =
                                    occluderNormal * (dot(rayDirection, occluderSurfel.tanV) / (scaleV * nDotD)) -
                                    occluderSurfel.tanV / scaleV;
                            gradPosition = occluderSurfel.opacity * (dAlphaGeomDu * dUdP + dAlphaGeomDv * dVdP);
                            gradScaleU = 2.0f * betaScale * u * u * alphaEffective / (scaleU * oneMinusR2);
                            gradScaleV = 2.0f * betaScale * v * v * alphaEffective / (scaleV * oneMinusR2);
                            const float3 hitMinusP = localHit.hitPositionW - occluderSurfel.position;
                            const float3 a = occluderSurfel.position - cameraRayOrigin;
                            const float nDotA = dot(occluderNormal, a);
                            const float invNDotD = 1.0f / nDotD;
                            const float3 q = (cross(occluderNormal, a) * nDotD - nDotA * cross(
                                                  occluderNormal, rayDirection)) * (invNDotD * invNDotD);
                            const float3 dUdRotation = q * (dot(rayDirection, occluderSurfel.tanU) / scaleU) + cross(
                                                           occluderSurfel.tanU, hitMinusP) / scaleU;
                            const float3 dVdRotation = q * (dot(rayDirection, occluderSurfel.tanV) / scaleV) + cross(
                                                           occluderSurfel.tanV, hitMinusP) / scaleV;
                            gradWorldRotation = occluderSurfel.opacity * (
                                                    dAlphaGeomDu * dUdRotation + dAlphaGeomDv * dVdRotation);
                        }
                    }
                    if (storedOccluderCount < kMaxCameraOccluderRecords) {
                        CameraOccluderDerivative &record = occluderDerivatives[storedOccluderCount++];
                        record = CameraOccluderDerivative{};
                        record.primitiveIndex = localHit.primitiveIndex;
                        record.gradPosition = gradPosition;
                        record.gradRotation = computeLocalRotationGradientFromWorldRotationGradient(
                            occluderSurfel.tanU, occluderSurfel.tanV, gradWorldRotation);
                        record.gradScaleU = gradScaleU;
                        record.gradScaleV = gradScaleV;
                        record.gradEta = alphaGeom;
                        record.gradBeta = gradBeta;
                        record.prefixTransmittance = segmentTransmittance * prefixWithinLayer;
                        record.oneMinusAlpha = oneMinusAlpha;
                    }
                    prefixWithinLayer *= oneMinusAlpha;
                }
                segmentTransmittance *= prefixWithinLayer;
                advanceRayPast(ray, occludingLayer.furthestT, RayEpsilon);
            }
            // Camera -> target slab transmission.
            float suffixTransmittance = 1.0f;
            for (uint32_t reverseIndex = storedOccluderCount; reverseIndex > 0u; --reverseIndex) {
                const uint32_t occluderIndex = reverseIndex - 1u;
                const CameraOccluderDerivative &occluder = occluderDerivatives[occluderIndex];
                const float scale = -occluder.prefixTransmittance * suffixTransmittance * scalarWeightOcclusion *
                                    invSpp;
                SurfelGradientRecord gradientRecord = makeZeroSurfelGradientRecord(occluder.primitiveIndex);
                const float3 position = scale * occluder.gradPosition;
                const float3 rotation = scale * occluder.gradRotation;
                gradientRecord.gradPositionX = position.x();
                gradientRecord.gradPositionY = position.y();
                gradientRecord.gradPositionZ = position.z();
                gradientRecord.gradScaleU = scale * occluder.gradScaleU;
                gradientRecord.gradScaleV = scale * occluder.gradScaleV;
                gradientRecord.gradRotationX = rotation.x();
                gradientRecord.gradRotationY = rotation.y();
                gradientRecord.gradRotationZ = rotation.z();
                gradientRecord.gradEta = scale * occluder.gradEta;
                gradientRecord.gradBeta = scale * occluder.gradBeta;
                setRelativeDensificationSignal(
                    gradientRecord, sensor, eventRecord.xSurface[anchorSurfaceIndex].pathId);
                if (accumulateSurfelGradientRecordDirect(gradients, gradientRecord, cameraSlot, cameraSlotCount)) {
                    accumulateDebugGradientIfSelected(debugImage, settings.renderDebugGradientImages,
                                                      settings.surfelIndexForDebugImages,
                                                      eventRecord.xSurface[anchorSurfaceIndex].pathId, gradientRecord);
                }
                suffixTransmittance *= occluder.oneMinusAlpha;
            }
        });
        dispatch.submitted(kernelEvent);
        waitForAdjointKernelTiming(kernelEvent);
    }

    // The shared lighting vertex is detached, so these records need only the
    // occluder's own parameter derivatives, not derivatives of segment ends.
    struct SharedShadowOccluderDerivative {
        float3 gradPosition{0.0f};
        float gradScaleU = 0.0f;
        float gradScaleV = 0.0f;
        float gradEta = 0.0f;
        float gradBeta = 0.0f;
        float3 gradRotation{0.0f};
        float prefixTransmittance = 1.0f;
        float oneMinusAlpha = 1.0f;
        uint32_t primitiveIndex = kInvalidIndex;
    };

    // Individual lighting additionally differentiates the segment start. The
    // two other endpoint fields of OccluderDerivative are unused by this path.
    struct ShadowOccluderDerivative {
        float3 gradPosition{0.0f};
        float gradScaleU = 0.0f;
        float gradScaleV = 0.0f;
        float gradEta = 0.0f;
        float gradBeta = 0.0f;
        float3 gradRotation{0.0f};
        float3 gradAlphaWrtSegmentStart{0.0f};
        float prefixTransmittance = 1.0f;
        float oneMinusAlpha = 1.0f;
        uint32_t primitiveIndex = kInvalidIndex;
    };

    template<bool Batched>
    static void measurementGradientEventXYShared(RenderPackage &pkg, uint32_t eventCount, uint32_t cameraIndex) {
        // Batched traversal counts individual hits; the fallback counts slabs.
        constexpr uint32_t occluderCapacity = Batched ? kMaxSplatEventsPerRay : kMaxShadowOccluderRecords;
        auto &queue = pkg.queue;
        auto &scene = pkg.scene;
        auto &settings = pkg.settings;
        auto &sensor = pkg.sensors[cameraIndex];
        DebugImages debugImage{};
        if (settings.renderDebugGradientImages && pkg.debugImages != nullptr) {
            debugImage = pkg.debugImages[cameraIndex];
        }
        MeasurementGradientEventXY *measurementEvents = pkg.intermediates.measurementTwoPointEvents;
        const auto gradients = pkg.gradients;
        const uint32_t cameraSlot = sensor.cameraSlotIndex;
        const uint32_t cameraSlotCount = static_cast<uint32_t>(pkg.gradients.cameraSlotCount);
        const float invSpp = 1.0f / settings.adjointSamplesPerPixel;
        const uint32_t pointCount = pkg.gradients.numPoints;
        const uint32_t maxSplatEventsPerRay = rendererDebugMaxSplatEventsPerRay(settings);
        const uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
        const uint32_t pointHitBatchSize = rendererDebugPointHitBatchSize(settings);
        if (eventCount == 0u || maxLocalSurfelHits == 0u) {
            return;
        }

        // One work item owns one slab/light event. It traverses the shared
        // x_Q-to-light segment once and distributes the result over all slab
        // members. x_Q, the anchor normal, and the launch offset are detached.
        const AdjointKernelDispatch dispatch("Area-light gradients");
        sycl::event kernelEvent = queue.parallel_for(
            sycl::range<1>(eventCount),
            [=](sycl::id<1> globalId) {
                const uint32_t eventIndex = static_cast<uint32_t>(globalId[0]);
                const MeasurementGradientEventXY eventRecord = measurementEvents[eventIndex];
                const uint32_t slabCount = eventRecord.surfelSlabCount;
                if (slabCount == 0u || slabCount > kMaxLocalSurfelHits) return;

                const SharedSlabDirectLightVertex sharedVertex =
                        reconstructSharedSlabDirectLightVertex(eventRecord, scene, pointCount);
                if (sharedVertex.valid == 0u) return;

                const float3 lightPositionW = eventRecord.emitterPositionW;
                const float3 pathWeight = eventRecord.xPathThroughput;
                const float3 segmentVector = lightPositionW - sharedVertex.positionW;
                const float targetDistanceSquared = dot(segmentVector, segmentVector);
                if (targetDistanceSquared <= 1.0e-12f) return;
                const float targetDistance = sycl::sqrt(targetDistanceSquared);
                const float3 rayDirection = segmentVector / targetDistance;
                const float emitterCosine = dot(eventRecord.emitterNormalW, -rayDirection);
                if (emitterCosine <= 0) return;
                const float3 weightedEmission = eventRecord.emitterRadianceOverPdf * emitterCosine;
                const float inverseDistanceSquared = 1.0f / targetDistanceSquared;

                float alphaEff[kMaxLocalSurfelHits]{};
                float memberSurfaceCosine[kMaxLocalSurfelHits]{};
                float3 memberBrdf[kMaxLocalSurfelHits]{};
                float memberScalarWithoutTauAndGeometric[kMaxLocalSurfelHits]{};
                float visibilityScalarWithoutTau = 0.0f;
                bool hasActiveMember = false;
                for (uint32_t localIndex = 0u; localIndex < slabCount; ++localIndex) {
                    const PointCloudSurfaceRecord &surface = eventRecord.xSurface[localIndex];
                    const uint32_t primitiveIndex = surface.primitiveIndex;
                    if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) continue;
                    const Point &surfel = scene.points[primitiveIndex];
                    alphaEff[localIndex] = sycl::clamp(
                        surfel.opacity * surface.alphaGeom,
                        0.0f,
                        1.0f);
                    if ((eventRecord.surfaceLightGeometryMask & (1u << localIndex)) == 0u) continue;
                    const ReconstructedSurfelState state = reconstructSurfelState(surfel, surface);
                    const float surfaceCosine = sycl::fmax(0.0f, dot(state.orientedNormal, rayDirection));
                    if (surfaceCosine <= 0.0f) continue;
                    memberSurfaceCosine[localIndex] = surfaceCosine;
                    hasActiveMember = true;
                    const float3 brdf = evaluateSurfelBrdf(
                        settings.stableGgx, settings.surfelBrdfKind, surfel, state.orientedNormal,
                        rayDirection, -surface.incomingDirection);
                    memberBrdf[localIndex] = brdf;
                    const float layerWeight = eventRecord.layerWeights[localIndex];
                    if (layerWeight <= 0.0f) continue;
                    const float3 transportWithoutTauAndGeometric =
                            weightedEmission * layerWeight * brdf;
                    const float memberScalar = dot(pathWeight, transportWithoutTauAndGeometric);
                    memberScalarWithoutTauAndGeometric[localIndex] = memberScalar;
                    visibilityScalarWithoutTau += memberScalar * surfaceCosine * inverseDistanceSquared;
                }
                if (!hasActiveMember) return;

                Ray ray{};
                if (makeEmitterShadowRay(sharedVertex.positionW, sharedVertex.anchorNormalW, lightPositionW,
                                         sharedVertex.directLightEpsilon, ray) == 0.f) return;
                const auto shadowDirection = ray.direction;

                SharedShadowOccluderDerivative occluderDerivatives[occluderCapacity];
                uint32_t storedOccluderCount = 0u;
                float segmentTransmittance = 1.0f;
                float unrecordedSuffixTransmittance = 1.0f;
                auto accumulateOccludingHit = [&](const LocalSurfelLayerHit &localHit) {
                    const uint32_t occluderPrimitiveIndex = localHit.primitiveIndex;
                    if (occluderPrimitiveIndex == kInvalidIndex || occluderPrimitiveIndex >= pointCount) return;

                    const Point &occluderSurfel = scene.points[occluderPrimitiveIndex];
                    const float3 normalRaw = cross(occluderSurfel.tanU, occluderSurfel.tanV);
                    const float normalLengthSquared = dot(normalRaw, normalRaw);
                    const bool normalValid = normalLengthSquared > 1.0e-16f;
                    float3 occluderNormal{0.0f};
                    if (normalValid) {
                        occluderNormal = normalRaw / sycl::sqrt(normalLengthSquared);
                        if (dot(occluderNormal, -shadowDirection) < 0.0f) occluderNormal = -occluderNormal;
                    }

                    const float alphaGeom = localHit.alphaGeom;
                    const float rawAlpha = occluderSurfel.opacity * alphaGeom;
                    constexpr float maximumAlpha = 1.0f - 1.0e-6f;
                    const float alphaEffective = sycl::clamp(rawAlpha, 0.0f, maximumAlpha);
                    const float oneMinusAlpha = sycl::fmax(0.0f, 1.0f - alphaEffective);
                    const bool alphaDerivativeActive = rawAlpha > 0.0f && rawAlpha < maximumAlpha;
                    const float2 uv = phiInverse(localHit.hitPositionW, occluderSurfel);
                    const float u = uv.x();
                    const float v = uv.y();
                    const float oneMinusR2 = 1.0f - u * u - v * v;
                    float3 gradPosition{0.0f};
                    float3 gradWorldRotation{0.0f};
                    float gradScaleU = 0.0f;
                    float gradScaleV = 0.0f;
                    float gradBeta = 0.0f;
                    if (alphaDerivativeActive && oneMinusR2 > 1.0e-8f) {
                        const float scaleU = occluderSurfel.scale.x();
                        const float scaleV = occluderSurfel.scale.y();
                        const float betaScale = 4.0f * sycl::exp(occluderSurfel.beta);
                        gradBeta = betaScale * sycl::log(oneMinusR2) * alphaEffective;
                        const float dAlphaGeomDu = -2.0f * betaScale * u * alphaGeom / oneMinusR2;
                        const float dAlphaGeomDv = -2.0f * betaScale * v * alphaGeom / oneMinusR2;
                        const float nDotD = dot(occluderNormal, shadowDirection);
                        if (normalValid && sycl::fabs(nDotD) > 1.0e-8f &&
                            scaleU > 1.0e-12f && scaleV > 1.0e-12f) {
                            const float3 dUdP =
                                    occluderNormal *
                                    (dot(shadowDirection, occluderSurfel.tanU) / (scaleU * nDotD)) -
                                    occluderSurfel.tanU / scaleU;
                            const float3 dVdP =
                                    occluderNormal *
                                    (dot(shadowDirection, occluderSurfel.tanV) / (scaleV * nDotD)) -
                                    occluderSurfel.tanV / scaleV;
                            gradPosition = occluderSurfel.opacity *
                                           (dAlphaGeomDu * dUdP + dAlphaGeomDv * dVdP);
                            gradScaleU =
                                    2.0f * betaScale * u * u * alphaEffective / (scaleU * oneMinusR2);
                            gradScaleV =
                                    2.0f * betaScale * v * v * alphaEffective / (scaleV * oneMinusR2);
                            const float3 hitMinusP = localHit.hitPositionW - occluderSurfel.position;
                            // localHit was intersected from the current,
                            // already-offset/advanced shadow-ray origin.
                            const float3 a = occluderSurfel.position - ray.origin;
                            const float nDotA = dot(occluderNormal, a);
                            const float invNDotD = 1.0f / nDotD;
                            const float3 q =
                                    (cross(occluderNormal, a) * nDotD -
                                     nDotA * cross(occluderNormal, shadowDirection)) *
                                    (invNDotD * invNDotD);
                            const float3 dUdRotation =
                                    q * (dot(shadowDirection, occluderSurfel.tanU) / scaleU) +
                                    cross(occluderSurfel.tanU, hitMinusP) / scaleU;
                            const float3 dVdRotation =
                                    q * (dot(shadowDirection, occluderSurfel.tanV) / scaleV) +
                                    cross(occluderSurfel.tanV, hitMinusP) / scaleV;
                            gradWorldRotation = occluderSurfel.opacity *
                                                (dAlphaGeomDu * dUdRotation +
                                                 dAlphaGeomDv * dVdRotation);
                        }
                    }

                    if (storedOccluderCount < occluderCapacity) {
                        SharedShadowOccluderDerivative &record = occluderDerivatives[storedOccluderCount++];
                        record = SharedShadowOccluderDerivative{};
                        record.primitiveIndex = occluderPrimitiveIndex;
                        record.gradPosition = gradPosition;
                        record.gradRotation = computeLocalRotationGradientFromWorldRotationGradient(
                            occluderSurfel.tanU,
                            occluderSurfel.tanV,
                            gradWorldRotation);
                        record.gradScaleU = gradScaleU;
                        record.gradScaleV = gradScaleV;
                        record.gradEta = alphaDerivativeActive ? alphaGeom : 0.0f;
                        record.gradBeta = gradBeta;
                        record.prefixTransmittance = segmentTransmittance;
                        record.oneMinusAlpha = oneMinusAlpha;
                    } else {
                        // These later factors still belong to the suffix of
                        // every stored occluder's product derivative.
                        unrecordedSuffixTransmittance *= oneMinusAlpha;
                    }
                    segmentTransmittance *= oneMinusAlpha;
                };

                const float eps = sharedVertex.directLightEpsilon;
                bool blockedByOpaqueGeometry = false;
                bool canUsePointHitBatches = Batched;
                if constexpr (!Batched) {
                    uint32_t directPointInstanceIndex = kInvalidIndex;
                    canUsePointHitBatches = pointHitBatchSize > 1u &&
                        tryGetSinglePointCloudInstance(scene, directPointInstanceIndex);
                }
                if (canUsePointHitBatches) {
                    for (uint32_t hitIndex = 0u; hitIndex < maxSplatEventsPerRay;) {
                        const float remainingTargetDistance = dot(lightPositionW - ray.origin, ray.direction);
                        if (remainingTargetDistance <= eps) break;

                        LocalSurfelLayerHit pointHits[kMaxPointHitBatch];
                        uint32_t pointInstanceIndex = kInvalidIndex;
                        const uint32_t remainingHitBudget = maxSplatEventsPerRay - hitIndex;
                        const uint32_t batchCapacity =
                                pointHitBatchSize < remainingHitBudget ? pointHitBatchSize : remainingHitBudget;
                        const uint32_t hitCount = collectScenePointHitsDirect(
                            ray,
                            scene,
                            eps,
                            remainingTargetDistance - eps,
                            pointHits,
                            batchCapacity,
                            pointInstanceIndex);
                        if (hitCount == 0u) break;

                        float furthestConsumedT = 0.0f;
                        for (uint32_t batchIndex = 0u; batchIndex < hitCount; ++batchIndex) {
                            const LocalSurfelLayerHit &pointHit = pointHits[batchIndex];
                            if (pointHit.tWorld >= remainingTargetDistance - eps) break;
                            furthestConsumedT = sycl::fmax(furthestConsumedT, pointHit.tWorld);
                            if (pointHit.primitiveIndex != eventRecord.emitterPrimitiveIndex ||
                                scene.instances[pointInstanceIndex].transformIndex != eventRecord.emitterTransform)
                                accumulateOccludingHit(pointHit);
                            ++hitIndex;
                            if (segmentTransmittance <= 1.0e-6f) break;
                        }

                        if (furthestConsumedT <= 0.0f || segmentTransmittance <= 1.0e-6f) break;
                        advanceRayPast(ray, furthestConsumedT, eps);
                        if (hitCount < batchCapacity) break;
                    }
                } else {
                    for (uint32_t traversalIndex = 0u;
                         traversalIndex < maxSplatEventsPerRay;
                         ++traversalIndex) {
                        const float remainingTargetDistance = dot(lightPositionW - ray.origin, ray.direction);
                        if (remainingTargetDistance <= eps) break;

                        WorldHit shadowHit{};
                        intersectScene(ray, &shadowHit, scene, SurfelIntersectMode::FirstHit);
                        if (!shadowHit.hit || shadowHit.t >= remainingTargetDistance - eps) break;

                        const InstanceRecord &instance = scene.instances[shadowHit.instanceIndex];
                        if (instance.geometryType != GeometryType::PointCloud) {
                            blockedByOpaqueGeometry = true;
                            break;
                        }

                        const Transform &transform = scene.transforms[instance.transformIndex];
                        const Ray shadowRayObject = toObjectSpace(ray, transform);
                        const float localLayerStartSlack = 4.0f * eps;
                        const float localTMin = sycl::fmax(eps, shadowHit.t - localLayerStartSlack);
                        const float localTMax = sycl::fmin(
                            shadowHit.t + eps,
                            remainingTargetDistance - eps);
                        LocalSurfelLayerHit localHits[kMaxLocalSurfelHits];
                        uint32_t localHitCount = collectBLASPointCloudLocalLayer(
                            ray,
                            shadowRayObject,
                            instance.blasRangeIndex,
                            transform,
                            localTMin,
                            localTMax,
                            localHits,
                            maxLocalSurfelHits,
                            scene);

                        if (localHitCount == 0u) {
                            localHits[0].tWorld = shadowHit.t;
                            localHits[0].primitiveIndex = shadowHit.primitiveIndex;
                            localHits[0].alphaGeom = shadowHit.alphaGeom;
                            localHits[0].hitPositionW = shadowHit.hitPositionW;
                            localHits[0].uv = phiInverse(
                                shadowHit.hitPositionW,
                                scene.points[shadowHit.primitiveIndex]);
                            localHitCount = 1u;
                        }

                        float furthestLayerT = shadowHit.t;
                        for (uint32_t localHitIndex = 0u;
                             localHitIndex < localHitCount;
                             ++localHitIndex) {
                            const LocalSurfelLayerHit &localHit = localHits[localHitIndex];
                            if (localHit.tWorld >= remainingTargetDistance - eps) continue;
                            furthestLayerT = sycl::fmax(furthestLayerT, localHit.tWorld);
                            if (localHit.primitiveIndex != eventRecord.emitterPrimitiveIndex ||
                                instance.transformIndex != eventRecord.emitterTransform) accumulateOccludingHit(localHit);
                        }

                        if (segmentTransmittance <= 1.0e-6f) break;
                        advanceRayPast(ray, furthestLayerT, eps);
                    }
                }

                if (blockedByOpaqueGeometry) return;
                float3 rgbAdjoint{0.f};
                for (uint32_t i = 0; i < slabCount; ++i)
                    rgbAdjoint += eventRecord.layerWeights[i] * memberBrdf[i] * memberSurfaceCosine[i];
                accumulateEmissionGradient(gradients.gradEmission, eventRecord.emitterPrimitiveIndex, settings.emitterResponse,
                    rgbAdjoint * pathWeight * (segmentTransmittance * inverseDistanceSquared * emitterCosine *
                    eventRecord.emitterOpacityOverPdf * invSpp * eventRecord.sampleMultiplicity));

                float suffixTransmittance = unrecordedSuffixTransmittance;
                for (uint32_t reverseIndex = storedOccluderCount; reverseIndex > 0u; --reverseIndex) {
                    const SharedShadowOccluderDerivative &occluder = occluderDerivatives[reverseIndex - 1u];
                    const float dTauDAlpha = -occluder.prefixTransmittance * suffixTransmittance;
                    const float visibilityScale = dTauDAlpha * visibilityScalarWithoutTau * invSpp;
                    SurfelGradientRecord gradientRecord = makeZeroSurfelGradientRecord(occluder.primitiveIndex);
                    const float3 position = visibilityScale * occluder.gradPosition;
                    const float3 rotation = visibilityScale * occluder.gradRotation;
                    gradientRecord.gradPositionX = position.x();
                    gradientRecord.gradPositionY = position.y();
                    gradientRecord.gradPositionZ = position.z();
                    gradientRecord.gradScaleU = visibilityScale * occluder.gradScaleU;
                    gradientRecord.gradScaleV = visibilityScale * occluder.gradScaleV;
                    gradientRecord.gradRotationX = rotation.x();
                    gradientRecord.gradRotationY = rotation.y();
                    gradientRecord.gradRotationZ = rotation.z();
                    gradientRecord.gradEta = visibilityScale * occluder.gradEta;
                    gradientRecord.gradBeta = visibilityScale * occluder.gradBeta;
                    setRelativeDensificationSignal(gradientRecord, sensor, eventRecord.xSurface[0].pathId);
                    if (accumulateSurfelGradientRecordDirect(
                            gradients,
                            gradientRecord,
                            cameraSlot,
                            cameraSlotCount)) {
                        accumulateDebugGradientIfSelected(
                            debugImage,
                            settings.renderDebugGradientImages,
                            settings.surfelIndexForDebugImages,
                            eventRecord.xSurface[0].pathId,
                            gradientRecord);
                    }
                    suffixTransmittance *= occluder.oneMinusAlpha;
                }

                // This per-light event also owns the target slab derivatives,
                // reusing the shadow transmission computed above. x_Q remains
                // detached; members retain camera-hit alpha/weight derivatives,
                // albedo, and their individual normal-cosine derivative.
                const SlabWeightNormalization slabWeightNormalization =
                        computeSlabWeightNormalization(alphaEff, slabCount);
                for (uint32_t parameterIndex = 0u; parameterIndex < slabCount; ++parameterIndex) {
                    const PointCloudSurfaceRecord &surface = eventRecord.xSurface[parameterIndex];
                    const uint32_t primitiveIndex = surface.primitiveIndex;
                    if (primitiveIndex == kInvalidIndex || primitiveIndex >= pointCount) continue;
                    const Point &surfel = scene.points[primitiveIndex];
                    const ReconstructedSurfelState state = reconstructSurfelState(surfel, surface);

                    float normalizedWeightDerivatives[kMaxLocalSurfelHits];
                    computeNormalizedSlabWeightDerivativeColumn(
                        alphaEff, slabCount, parameterIndex, slabWeightNormalization, normalizedWeightDerivatives);
                    float3 dSlabRadianceDAlphaK{0.0f};
                    for (uint32_t contributionIndex = 0u;
                         contributionIndex < slabCount;
                         ++contributionIndex) {
                        const float3 contributionDirectRadiance =
                                weightedEmission * segmentTransmittance * inverseDistanceSquared *
                                memberSurfaceCosine[contributionIndex] * memberBrdf[contributionIndex];
                        const float dWeightDAlphaK = normalizedWeightDerivatives[contributionIndex];
                        dSlabRadianceDAlphaK += contributionDirectRadiance * dWeightDAlphaK;
                    }

                    const float dLossDAlphaK = dot(pathWeight, dSlabRadianceDAlphaK) * invSpp;
                    const float3 dAlphaEffDPosition = computeAlphaEffectiveGradientWrtTranslation(
                        surfel,
                        surface,
                        state,
                        sensor.camera);
                    const float3 gradPosition = dLossDAlphaK * dAlphaEffDPosition;
                    const float2 dAlphaEffDScale = computeAlphaEffectiveGradientWrtScale(surfel, surface);
                    const float gradScaleU = dLossDAlphaK * dAlphaEffDScale.x();
                    const float gradScaleV = dLossDAlphaK * dAlphaEffDScale.y();
                    const float3 dAlphaEffDWorldRotation = computeAlphaEffectiveGradientWrtWorldRotation(
                        surfel,
                        surface,
                        state,
                        cameraRayOriginAtPoint(sensor.camera, state.position));
                    float3 gradWorldRotation = dLossDAlphaK * dAlphaEffDWorldRotation;

                    if (memberSurfaceCosine[parameterIndex] > 0.0f) {
                        const float3 normalGradient = rayDirection * inverseDistanceSquared;
                        gradWorldRotation +=
                                memberScalarWithoutTauAndGeometric[parameterIndex] *
                                segmentTransmittance *
                                cross(state.orientedNormal, normalGradient) * invSpp;
                        if (settings.surfelBrdfKind == SurfelBrdfKind::Ggx) {
                            const float3 brdfAdjoint = pathWeight * weightedEmission *
                                (eventRecord.layerWeights[parameterIndex] * segmentTransmittance *
                                 inverseDistanceSquared * memberSurfaceCosine[parameterIndex] * invSpp);
                            const auto gradient = differentiateSurfelGgxDirections(
                                settings.stableGgx, surfel, state.orientedNormal, rayDirection, -surface.incomingDirection, brdfAdjoint);
                            gradWorldRotation += cross(state.orientedNormal, gradient.normal);
                        }
                    }
                    const float3 gradRotation = computeLocalRotationGradientFromWorldRotationGradient(
                        surfel.tanU,
                        surfel.tanV,
                        gradWorldRotation);
                    const float gradEta = dLossDAlphaK * surface.alphaGeom;
                    const float u = surface.uv.x();
                    const float v = surface.uv.y();
                    const float oneMinusR2 = 1.0f - u * u - v * v;
                    float gradBeta = 0.0f;
                    if (oneMinusR2 > 1.0e-8f) {
                        const float betaScale = 4.0f * sycl::exp(surfel.beta);
                        const float dAlphaGeomDBeta =
                                betaScale * sycl::log(oneMinusR2) * surface.alphaGeom;
                        gradBeta = dLossDAlphaK * surfel.opacity * dAlphaGeomDBeta;
                    }

                    const float3 incidentIrradiance =
                            weightedEmission * segmentTransmittance * inverseDistanceSquared *
                            memberSurfaceCosine[parameterIndex];
                    SurfelBrdfMaterialDerivatives material{.baseColor = float3{surfel.alpha_r * M_1_PIf}};
                    if (settings.surfelBrdfKind == SurfelBrdfKind::Ggx) {
                        evaluateSurfelBrdf(
                            settings.stableGgx, settings.surfelBrdfKind, surfel, state.orientedNormal,
                            rayDirection, -surface.incomingDirection, &material);
                    }
                    const float albedoScale = eventRecord.layerWeights[parameterIndex] * invSpp;
                    SurfelGradientRecord targetRecord = makeZeroSurfelGradientRecord(primitiveIndex);
                    targetRecord.gradPositionX = gradPosition.x();
                    targetRecord.gradPositionY = gradPosition.y();
                    targetRecord.gradPositionZ = gradPosition.z();
                    targetRecord.cloneSignalX = gradPosition.x();
                    targetRecord.cloneSignalY = gradPosition.y();
                    targetRecord.cloneSignalZ = gradPosition.z();
                    targetRecord.hasCloneSignal = 1u;
                    if (sensor.densificationImageSpace) {
                        const float2 imageGradient = footprintTranslationGradientNdc(gradPosition, surface.hitPositionW, sensor.camera);
                        targetRecord.cloneImageSignalX = imageGradient.x();
                        targetRecord.cloneImageSignalY = imageGradient.y();
                    }
                    targetRecord.gradScaleU = gradScaleU;
                    targetRecord.gradScaleV = gradScaleV;
                    targetRecord.gradRotationX = gradRotation.x();
                    targetRecord.gradRotationY = gradRotation.y();
                    targetRecord.gradRotationZ = gradRotation.z();
                    targetRecord.gradEta = gradEta;
                    targetRecord.gradBeta = gradBeta;
                    targetRecord.gradAlbedoR =
                            pathWeight.x() * incidentIrradiance.x() * material.baseColor.x() * albedoScale;
                    targetRecord.gradAlbedoG =
                            pathWeight.y() * incidentIrradiance.y() * material.baseColor.y() * albedoScale;
                    targetRecord.gradAlbedoB =
                            pathWeight.z() * incidentIrradiance.z() * material.baseColor.z() * albedoScale;
                    targetRecord.gradRoughness = dot(pathWeight * incidentIrradiance, material.roughness) * albedoScale;
                    targetRecord.gradMetalness = dot(pathWeight * incidentIrradiance, material.metalness) * albedoScale;
                    setRelativeDensificationSignal(targetRecord, sensor, surface.pathId);
                    if (accumulateSurfelGradientRecordDirect(
                            gradients,
                            targetRecord,
                            cameraSlot,
                            cameraSlotCount)) {
                        accumulateDebugGradientIfSelected(
                            debugImage,
                            settings.renderDebugGradientImages,
                            settings.surfelIndexForDebugImages,
                            surface.pathId,
                            targetRecord);
                    }
                }
            });
        dispatch.submitted(kernelEvent);
        waitForAdjointKernelTiming(kernelEvent);
    }

    template<bool Batched, bool ProfileCounters>
    static void measurementGradientEventXYIndividual(RenderPackage &pkg, uint32_t eventCount, uint32_t cameraIndex) {
        constexpr uint32_t occluderCapacity = Batched ? kMaxSplatEventsPerRay : kMaxShadowOccluderRecords;
        auto &queue = pkg.queue;
        const auto sceneCapture = pkg.scene;
        auto &settings = pkg.settings;
        auto &sensor = pkg.sensors[cameraIndex];
        DebugImages debugImage{};
        if (settings.renderDebugGradientImages && pkg.debugImages != nullptr) {
            debugImage = pkg.debugImages[cameraIndex];
        }
        MeasurementGradientEventXY *measurementEvents = pkg.intermediates.measurementTwoPointEvents;
        const auto gradients = pkg.gradients;
        const uint32_t cameraSlot = sensor.cameraSlotIndex;
        const uint32_t cameraSlotCount = static_cast<uint32_t>(gradients.cameraSlotCount);
        const float invSpp = 1.0f / settings.adjointSamplesPerPixel;
        const uint32_t pointCount = pkg.gradients.numPoints;
        const uint32_t maxSplatEventsPerRay = rendererDebugMaxSplatEventsPerRay(settings);
        const uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
        const uint32_t pointHitBatchSize = rendererDebugPointHitBatchSize(settings);
        if (eventCount == 0u || maxLocalSurfelHits == 0u) {
            return;
        }
        // Own an event per work item and visit only its actual members. Most
        // slabs are sparse; reserving a work item (and traversal private state)
        // for every possible member leaves most lanes inactive. Each member
        // still reconstructs and differentiates its own light connection.
        const AdjointKernelDispatch dispatch("Area-light gradients");
        sycl::event kernelEvent4 = queue.parallel_for(sycl::range<1>(eventCount), [=](sycl::id<1> globalId) {
            GPUSceneBuffers scene = sceneCapture;
            if constexpr (!ProfileCounters) scene.profileCounters = nullptr;
            const uint32_t eventIndex = static_cast<uint32_t>(globalId[0]);
            const MeasurementGradientEventXY eventRecord = measurementEvents[eventIndex];
            const uint32_t slabCount = eventRecord.surfelSlabCount;
            if (slabCount == 0u || slabCount > kMaxLocalSurfelHits) return;
            const float3 lightPositionW = eventRecord.emitterPositionW;
            const float3 weightedEmission = eventRecord.emitterRadianceOverPdf;
            const float3 pathWeight = eventRecord.xPathThroughput;
            for (uint32_t localIndex = 0u; localIndex < sycl::min(slabCount, maxLocalSurfelHits); ++localIndex) {
                if ((eventRecord.surfaceLightGeometryMask & (1u << localIndex)) == 0u) continue;
                const PointCloudSurfaceRecord &xSurface = eventRecord.xSurface[localIndex];
                const uint32_t xPrimitiveIndex = xSurface.primitiveIndex;
                if (xPrimitiveIndex == kInvalidIndex || xPrimitiveIndex >= pointCount) continue;
                const float layerWeight = eventRecord.layerWeights[localIndex];
                if (layerWeight <= 0.0f) continue;
                const Point &surfelX = scene.points[xPrimitiveIndex];
                const ReconstructedSurfelState xState = reconstructSurfelState(surfelX, xSurface);
                AreaLightGeometry lightGeometry{};
                if (!computeAreaLightGeometry(xState.position, xState.orientedNormal, lightPositionW, eventRecord.emitterNormalW, lightGeometry))
                    continue;
                const float3 segmentVector = lightPositionW - xState.position;
                const float targetDistanceSquared = dot(segmentVector, segmentVector);
                if (targetDistanceSquared <= 1.0e-12f) continue;
                const float targetDistance = sycl::sqrt(targetDistanceSquared);
                const float3 rayDirection = segmentVector / targetDistance;
                const float3 outgoing = -xSurface.incomingDirection;
                const float3 brdfX = evaluateSurfelBrdf(
                    settings.stableGgx, settings.surfelBrdfKind, surfelX, xState.orientedNormal, rayDirection, outgoing);
                const float3 transportWithoutTauAndGeometric = weightedEmission * layerWeight * brdfX;
                const float scalarWeightWithoutTauAndGeometric = dot(pathWeight, transportWithoutTauAndGeometric);
                const bool ggx = settings.surfelBrdfKind == SurfelBrdfKind::Ggx;

                const float eps = eventRecord.directLightEps[localIndex];
                Ray ray{};
                const float shadowDistance = makeEmitterShadowRay(xState.position, xState.orientedNormal,
                                                                  lightPositionW, eps, ray);
                if (shadowDistance == 0.f) continue;
                const auto shadowDirection = ray.direction;
                const auto shadowSegmentOrigin = ray.origin;
                ShadowOccluderDerivative occluderDerivatives[occluderCapacity];
                uint32_t storedOccluderCount = 0u;
                float segmentTransmittance = 1.0f;
                float unrecordedSuffixTransmittance = 1.0f;
                auto accumulateOccludingHit = [&](const LocalSurfelLayerHit &localHit) {
                    const uint32_t occluderPrimitiveIndex = localHit.primitiveIndex;
                    if (occluderPrimitiveIndex == kInvalidIndex || occluderPrimitiveIndex >= pointCount) return;

                    const Point &occluderSurfel = scene.points[occluderPrimitiveIndex];
                    const float3 normalRaw = cross(occluderSurfel.tanU, occluderSurfel.tanV);
                    const float normalLengthSquared = dot(normalRaw, normalRaw);
                    const bool normalValid = normalLengthSquared > 1.0e-16f;
                    float3 occluderNormal{0.0f};
                    if (normalValid) {
                        occluderNormal = normalRaw / sycl::sqrt(normalLengthSquared);
                        if (dot(occluderNormal, -shadowDirection) < 0.0f) occluderNormal = -occluderNormal;
                    }

                    const float alphaGeom = localHit.alphaGeom;
                    const float rawAlpha = occluderSurfel.opacity * alphaGeom;
                    constexpr float maximumAlpha = 1.0f - 1.0e-6f;
                    const float alphaEffective = sycl::clamp(rawAlpha, 0.0f, maximumAlpha);
                    const float oneMinusAlpha = sycl::fmax(0.0f, 1.0f - alphaEffective);
                    const bool alphaDerivativeActive = rawAlpha > 0.0f && rawAlpha < maximumAlpha;
                    const float2 uv = phiInverse(localHit.hitPositionW, occluderSurfel);
                    const float u = uv.x();
                    const float v = uv.y();
                    const float oneMinusR2 = 1.0f - u * u - v * v;
                    float3 gradPosition{0.0f};
                    float3 gradWorldRotation{0.0f};
                    float gradScaleU = 0.0f;
                    float gradScaleV = 0.0f;
                    float gradBeta = 0.0f;
                    if (alphaDerivativeActive && oneMinusR2 > 1.0e-8f) {
                        const float scaleU = occluderSurfel.scale.x();
                        const float scaleV = occluderSurfel.scale.y();
                        const float betaScale = 4.0f * sycl::exp(occluderSurfel.beta);
                        gradBeta = betaScale * sycl::log(oneMinusR2) * alphaEffective;
                        const float dAlphaGeomDu = -2.0f * betaScale * u * alphaGeom / oneMinusR2;
                        const float dAlphaGeomDv = -2.0f * betaScale * v * alphaGeom / oneMinusR2;
                        const float nDotD = dot(occluderNormal, shadowDirection);
                        if (normalValid && sycl::fabs(nDotD) > 1.0e-8f &&
                            scaleU > 1.0e-12f && scaleV > 1.0e-12f) {
                            const float3 dUdP =
                                    occluderNormal *
                                    (dot(shadowDirection, occluderSurfel.tanU) / (scaleU * nDotD)) -
                                    occluderSurfel.tanU / scaleU;
                            const float3 dVdP =
                                    occluderNormal *
                                    (dot(shadowDirection, occluderSurfel.tanV) / (scaleV * nDotD)) -
                                    occluderSurfel.tanV / scaleV;
                            gradPosition = occluderSurfel.opacity *
                                           (dAlphaGeomDu * dUdP + dAlphaGeomDv * dVdP);
                            gradScaleU =
                                    2.0f * betaScale * u * u * alphaEffective / (scaleU * oneMinusR2);
                            gradScaleV =
                                    2.0f * betaScale * v * v * alphaEffective / (scaleV * oneMinusR2);
                            const float3 hitMinusP = localHit.hitPositionW - occluderSurfel.position;
                            const float3 a = occluderSurfel.position - ray.origin;
                            const float nDotA = dot(occluderNormal, a);
                            const float invNDotD = 1.0f / nDotD;
                            const float3 q =
                                    (cross(occluderNormal, a) * nDotD -
                                     nDotA * cross(occluderNormal, shadowDirection)) *
                                    (invNDotD * invNDotD);
                            const float3 dUdRotation =
                                    q * (dot(shadowDirection, occluderSurfel.tanU) / scaleU) +
                                    cross(occluderSurfel.tanU, hitMinusP) / scaleU;
                            const float3 dVdRotation =
                                    q * (dot(shadowDirection, occluderSurfel.tanV) / scaleV) +
                                    cross(occluderSurfel.tanV, hitMinusP) / scaleV;
                            gradWorldRotation = occluderSurfel.opacity *
                                                (dAlphaGeomDu * dUdRotation +
                                                 dAlphaGeomDv * dVdRotation);
                        }
                    }

                    if (storedOccluderCount < occluderCapacity) {
                        ShadowOccluderDerivative &record = occluderDerivatives[storedOccluderCount++];
                        record = ShadowOccluderDerivative{};
                        record.primitiveIndex = occluderPrimitiveIndex;
                        record.gradPosition = gradPosition;
                        record.gradRotation = computeLocalRotationGradientFromWorldRotationGradient(
                            occluderSurfel.tanU,
                            occluderSurfel.tanV,
                            gradWorldRotation);
                        record.gradScaleU = gradScaleU;
                        record.gradScaleV = gradScaleV;
                        record.gradEta = alphaDerivativeActive ? alphaGeom : 0.0f;
                        record.gradBeta = gradBeta;
                        // Translating the ray origin is the opposite of translating
                        // the occluder. Moving x also rotates d = normalize(light-x):
                        // dy/dx = (1-t/r) (I-d n^T/(n.d)), measured from the original
                        // offset origin, not the origin advanced by traversal.
                        const float hitFraction = dot(
                            localHit.hitPositionW - shadowSegmentOrigin, shadowDirection) / shadowDistance;
                        record.gradAlphaWrtSegmentStart = -(1.0f - hitFraction) * gradPosition;
                        record.prefixTransmittance = segmentTransmittance;
                        record.oneMinusAlpha = oneMinusAlpha;
                    } else {
                        unrecordedSuffixTransmittance *= oneMinusAlpha;
                    }
                    segmentTransmittance *= oneMinusAlpha;
                };

                bool blockedByOpaqueGeometry = false;
                bool canUsePointHitBatches = Batched;
                if constexpr (!Batched) {
                    uint32_t directPointInstanceIndex = kInvalidIndex;
                    canUsePointHitBatches = pointHitBatchSize > 1u &&
                        tryGetSinglePointCloudInstance(scene, directPointInstanceIndex);
                }
                if (canUsePointHitBatches) {
                    for (uint32_t hitIndex = 0u; hitIndex < maxSplatEventsPerRay;) {
                        const float remainingTargetDistance = dot(lightPositionW - ray.origin, ray.direction);
                        if (remainingTargetDistance <= eps) break;

                        LocalSurfelLayerHit pointHits[kMaxPointHitBatch];
                        uint32_t pointInstanceIndex = kInvalidIndex;
                        const uint32_t remainingHitBudget = maxSplatEventsPerRay - hitIndex;
                        const uint32_t batchCapacity =
                                pointHitBatchSize < remainingHitBudget ? pointHitBatchSize : remainingHitBudget;
                        const uint32_t hitCount = collectScenePointHitsDirect(
                            ray,
                            scene,
                            eps,
                            remainingTargetDistance - eps,
                            pointHits,
                            batchCapacity,
                            pointInstanceIndex);
                        if (hitCount == 0u) break;

                        float furthestConsumedT = 0.0f;
                        for (uint32_t batchIndex = 0u; batchIndex < hitCount; ++batchIndex) {
                            const LocalSurfelLayerHit &pointHit = pointHits[batchIndex];
                            if (pointHit.tWorld >= remainingTargetDistance - eps) break;
                            furthestConsumedT = sycl::fmax(furthestConsumedT, pointHit.tWorld);
                            if (pointHit.primitiveIndex != eventRecord.emitterPrimitiveIndex ||
                                scene.instances[pointInstanceIndex].transformIndex != eventRecord.emitterTransform)
                                accumulateOccludingHit(pointHit);
                            ++hitIndex;
                            if (segmentTransmittance <= 1.0e-6f) break;
                        }

                        if (furthestConsumedT <= 0.0f || segmentTransmittance <= 1.0e-6f) break;
                        advanceRayPast(ray, furthestConsumedT, eps);
                        if (hitCount < batchCapacity) break;
                    }
                } else {
                    for (uint32_t traversalIndex = 0u;
                         traversalIndex < maxSplatEventsPerRay;
                         ++traversalIndex) {
                        const float remainingTargetDistance = dot(lightPositionW - ray.origin, ray.direction);
                        if (remainingTargetDistance <= eps) break;

                        WorldHit shadowHit{};
                        intersectScene(ray, &shadowHit, scene, SurfelIntersectMode::FirstHit);
                        if (!shadowHit.hit || shadowHit.t >= remainingTargetDistance - eps) break;

                        const InstanceRecord &instance = scene.instances[shadowHit.instanceIndex];
                        if (instance.geometryType != GeometryType::PointCloud) {
                            blockedByOpaqueGeometry = true;
                            break;
                        }

                        const Transform &transform = scene.transforms[instance.transformIndex];
                        const Ray shadowRayObject = toObjectSpace(ray, transform);
                        const float localLayerStartSlack = 4.0f * eps;
                        const float localTMin = sycl::fmax(eps, shadowHit.t - localLayerStartSlack);
                        const float localTMax = sycl::fmin(
                            shadowHit.t + eps,
                            remainingTargetDistance - eps);
                        LocalSurfelLayerHit localHits[kMaxLocalSurfelHits];
                        uint32_t localHitCount = collectBLASPointCloudLocalLayer(
                            ray,
                            shadowRayObject,
                            instance.blasRangeIndex,
                            transform,
                            localTMin,
                            localTMax,
                            localHits,
                            maxLocalSurfelHits,
                            scene);

                        if (localHitCount == 0u) {
                            localHits[0].tWorld = shadowHit.t;
                            localHits[0].primitiveIndex = shadowHit.primitiveIndex;
                            localHits[0].alphaGeom = shadowHit.alphaGeom;
                            localHits[0].hitPositionW = shadowHit.hitPositionW;
                            localHits[0].uv = phiInverse(
                                shadowHit.hitPositionW,
                                scene.points[shadowHit.primitiveIndex]);
                            localHitCount = 1u;
                        }

                        float furthestLayerT = shadowHit.t;
                        for (uint32_t localHitIndex = 0u;
                             localHitIndex < localHitCount;
                             ++localHitIndex) {
                            const LocalSurfelLayerHit &localHit = localHits[localHitIndex];
                            if (localHit.tWorld >= remainingTargetDistance - eps) continue;
                            furthestLayerT = sycl::fmax(furthestLayerT, localHit.tWorld);
                            if (localHit.primitiveIndex != eventRecord.emitterPrimitiveIndex ||
                                instance.transformIndex != eventRecord.emitterTransform) accumulateOccludingHit(localHit);
                        }

                        if (segmentTransmittance <= 1.0e-6f) break;
                        advanceRayPast(ray, furthestLayerT, eps);
                    }
                }

                if (blockedByOpaqueGeometry) continue;
                accumulateEmissionGradient(gradients.gradEmission, eventRecord.emitterPrimitiveIndex, settings.emitterResponse,
                    pathWeight * brdfX * (layerWeight * segmentTransmittance * lightGeometry.geometricTerm *
                    eventRecord.emitterOpacityOverPdf * invSpp * eventRecord.sampleMultiplicity));

                float suffixTransmittance = unrecordedSuffixTransmittance;
                float3 gradTauWrtSegmentStart{0.0f};
                float3 gradTauWrtLaunchNormal{0.0f};
                for (uint32_t reverseIndex = storedOccluderCount; reverseIndex > 0u; --reverseIndex) {
                    const ShadowOccluderDerivative &occluder = occluderDerivatives[reverseIndex - 1u];
                    const float dTauDAlpha = -occluder.prefixTransmittance * suffixTransmittance;
                    gradTauWrtSegmentStart += dTauDAlpha * occluder.gradAlphaWrtSegmentStart;
                    // Moving the launch normal moves the shadow segment start by eps*dN.
                    gradTauWrtLaunchNormal += dTauDAlpha * eps * occluder.gradAlphaWrtSegmentStart;
                    const float visibilityScale =
                            dTauDAlpha * lightGeometry.geometricTerm * scalarWeightWithoutTauAndGeometric * invSpp;
                    SurfelGradientRecord gradientRecord = makeZeroSurfelGradientRecord(occluder.primitiveIndex);
                    const float3 position = visibilityScale * occluder.gradPosition, rotation =
                            visibilityScale * occluder.gradRotation;
                    gradientRecord.gradPositionX = position.x();
                    gradientRecord.gradPositionY = position.y();
                    gradientRecord.gradPositionZ = position.z();
                    gradientRecord.gradScaleU = visibilityScale * occluder.gradScaleU;
                    gradientRecord.gradScaleV = visibilityScale * occluder.gradScaleV;
                    gradientRecord.gradRotationX = rotation.x();
                    gradientRecord.gradRotationY = rotation.y();
                    gradientRecord.gradRotationZ = rotation.z();
                    gradientRecord.gradEta = visibilityScale * occluder.gradEta;
                    gradientRecord.gradBeta = visibilityScale * occluder.gradBeta;
                    gradientRecord.sampleMultiplicity = eventRecord.sampleMultiplicity;
                    setRelativeDensificationSignal(gradientRecord, sensor, xSurface.pathId);
                    if (accumulateSurfelGradientRecordDirect(
                            gradients, gradientRecord, cameraSlot, cameraSlotCount)) {
                        accumulateDebugGradientIfSelected(debugImage, settings.renderDebugGradientImages,
                                                          settings.surfelIndexForDebugImages, xSurface.pathId,
                                                          gradientRecord);
                    }
                    suffixTransmittance *= occluder.oneMinusAlpha;
                }
                float3 gradEdgeWrtHitPosition =
                        scalarWeightWithoutTauAndGeometric * (
                            segmentTransmittance * lightGeometry.gradientWrtSurfacePosition + lightGeometry.
                            geometricTerm * gradTauWrtSegmentStart) * invSpp;
                float3 gradBrdfWrtNormal{0.0f};
                if (ggx) {
                    const float3 brdfAdjoint = pathWeight * weightedEmission *
                        (layerWeight * segmentTransmittance * lightGeometry.geometricTerm * invSpp);
                    const auto gradient = differentiateSurfelGgxDirections(
                        settings.stableGgx, surfelX, xState.orientedNormal, rayDirection, outgoing, brdfAdjoint);
                    gradBrdfWrtNormal = gradient.normal;
                    // The light direction is normalize(light position - hit position).
                    gradEdgeWrtHitPosition -=
                        (gradient.incoming - rayDirection * dot(rayDirection, gradient.incoming)) / targetDistance;
                }
                const float3x3 hitPositionJacobian = planeHitPointIntersectionJacobian(
                    xSurface.incomingDirection, xState.orientedNormal);
                const float3 gradPosition = transpose(hitPositionJacobian) * gradEdgeWrtHitPosition;
                const float3x3 hitRotationJacobian = planeHitPointRotationJacobian(
                    cameraRayOriginAtPoint(sensor.camera, xState.position),
                    xSurface.incomingDirection, surfelX.position, xState.orientedNormal);
                const float3 normalRotationContribution =
                        scalarWeightWithoutTauAndGeometric * cross(
                            xState.orientedNormal,
                            segmentTransmittance * lightGeometry.gradientWrtSurfaceNormal +
                            lightGeometry.geometricTerm * gradTauWrtLaunchNormal) * invSpp;
                const float3 gradWorldRotation =
                        transpose(hitRotationJacobian) * gradEdgeWrtHitPosition + normalRotationContribution +
                        cross(xState.orientedNormal, gradBrdfWrtNormal);
                const float3 gradRotation = computeLocalRotationGradientFromWorldRotationGradient(
                    surfelX.tanU, surfelX.tanV, gradWorldRotation);
                SurfelGradientRecord targetRecord = makeZeroSurfelGradientRecord(xPrimitiveIndex);
                targetRecord.gradPositionX = gradPosition.x();
                targetRecord.gradPositionY = gradPosition.y();
                targetRecord.gradPositionZ = gradPosition.z();
                targetRecord.gradRotationX = gradRotation.x();
                targetRecord.gradRotationY = gradRotation.y();
                targetRecord.gradRotationZ = gradRotation.z();
                targetRecord.sampleMultiplicity = eventRecord.sampleMultiplicity;
                setRelativeDensificationSignal(targetRecord, sensor, xSurface.pathId);
                if (accumulateSurfelGradientRecordDirect(
                        gradients, targetRecord, cameraSlot, cameraSlotCount)) {
                    accumulateDebugGradientIfSelected(debugImage, settings.renderDebugGradientImages,
                                                      settings.surfelIndexForDebugImages, xSurface.pathId,
                                                      targetRecord);
                }
            }
        });
        dispatch.submitted(kernelEvent4);
        waitForAdjointKernelTiming(kernelEvent4);
    }

    static void measurementGradientEventXY(RenderPackage &pkg, uint32_t eventCount, uint32_t cameraIndex) {
        const bool batched = pkg.singlePointCloudInstance && rendererDebugPointHitBatchSize(pkg.settings) > 1u;
        if (pkg.settings.rendererDebugShareLocalLayerDirectLighting) {
            if (batched) measurementGradientEventXYShared<true>(pkg, eventCount, cameraIndex);
            else measurementGradientEventXYShared<false>(pkg, eventCount, cameraIndex);
        } else {
            if (pkg.scene.profileCounters != nullptr) {
                if (batched) measurementGradientEventXYIndividual<true, true>(pkg, eventCount, cameraIndex);
                else measurementGradientEventXYIndividual<false, true>(pkg, eventCount, cameraIndex);
            } else {
                if (batched) measurementGradientEventXYIndividual<true, false>(pkg, eventCount, cameraIndex);
                else measurementGradientEventXYIndividual<false, false>(pkg, eventCount, cameraIndex);
            }
        }
    }

    static uint32_t readBoundedGradientRecordCount(RenderPackage &pkg, const char *producerName) {
        uint32_t attemptedGradientRecordCount = 0u;
        pkg.queue.memcpy(&attemptedGradientRecordCount, pkg.intermediates.countGradientRecords,
                         sizeof(uint32_t)).wait();
        const uint32_t storedGradientRecordCount = std::min(attemptedGradientRecordCount,
                                                            pkg.intermediates.maxGradientRecordCount);
        if (attemptedGradientRecordCount > pkg.intermediates.maxGradientRecordCount) {
            throw std::runtime_error(std::string(producerName) +
                " exceeded gradient scratch capacity; refusing incomplete gradients");
        }
        return storedGradientRecordCount;
    }

    static void reduceSurfelGradientRecords(RenderPackage &pkg, uint32_t gradientRecordCount, uint32_t cameraSlot,
                                            uint32_t cameraSlotCount) {
        const auto gradients = pkg.gradients;
        const SurfelGradientRecord *records = pkg.intermediates.gradientRecords;
        const AdjointKernelDispatch dispatch("Gradient reduction");
        auto event = pkg.queue.parallel_for<struct reduceSurfelGradientRecords>(
            sycl::range<1>(gradientRecordCount), [=](sycl::id<1> id) {
                accumulateSurfelGradientRecordDirect(gradients, records[id[0]], cameraSlot, cameraSlotCount);
            });
        dispatch.submitted(event);
        waitForAdjointKernelTiming(event);
    }

    void reduceFusedFirstBounceMeasurementGradientRecords(RenderPackage &pkg, uint32_t cameraIndex) {
        const uint32_t gradientRecordCount =
                readBoundedGradientRecordCount(pkg, "fusedFirstBounceMeasurementGradientRecords");
        reduceFusedFirstBounceMeasurementGradientRecords(pkg, cameraIndex, gradientRecordCount);
    }

    void reduceFusedFirstBounceMeasurementGradientRecords(
        RenderPackage &pkg, uint32_t cameraIndex, uint32_t gradientRecordCount) {
        if (gradientRecordCount > pkg.intermediates.maxGradientRecordCount) {
            throw std::runtime_error("fusedFirstBounceMeasurementGradientRecords exceeded gradient scratch capacity; "
                                     "refusing incomplete gradients");
        }
        if (gradientRecordCount == 0u) {
            return;
        }

        const uint32_t cameraSlotIndex = pkg.sensors[cameraIndex].cameraSlotIndex;
        const uint32_t cameraSlotCount = static_cast<uint32_t>(pkg.gradients.cameraSlotCount);
        reduceSurfelGradientRecords(pkg, gradientRecordCount, cameraSlotIndex, cameraSlotCount);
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

    struct SurfaceRegularizerHitRecord {
        uint32_t primitiveIndex = kInvalidIndex;
        float3 hitPositionW{0.0f};
        float2 uv{0.0f, 0.0f};
        float alphaGeom = 0.0f;
        float alphaEffective = 0.0f;
        float transmittanceBefore = 1.0f;
        float compositeWeight = 0.0f;
        float depth = 0.0f;
        float ndcDepth = 0.0f;
        float3 orientedNormal{0.0f};
    };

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
        const float3 hitPosition = hit.hitPositionW;
        if (sycl::fabs(scaleU) <= kDenomEps || sycl::fabs(scaleV) <= kDenomEps) { return gradient; }
        const float2 uv = hit.uv;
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
                    const float z = dot(member.hitPositionW - camera.pos, camera.forward);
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
                    hit.hitPositionW = transformPoint(transform.worldToObject, member.hitPositionW);
                    hit.uv = phiInverse(hit.hitPositionW, surfel);
                    hit.alphaGeom = member.alphaGeom;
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
                        accumulateDebugGradientIfSelected(debugImage, true, settings.surfelIndexForDebugImages, pixel, record);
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
        const AdjointKernelDispatch dispatch("Camera coverage");
        auto event = pkg.queue.parallel_for<class CameraCoverageBackwardKernelTag>(
            sycl::range<1>(sensor.width * sensor.height), [=](sycl::id<1> id) {
                const auto pixel = static_cast<uint32_t>(id[0]);
                const float barCoverage = sensor.framebuffer[pixel].w();
                if (barCoverage == 0.0f) return;
                const Ray ray = makePrimaryRayFromPixelJitteredFov(sensor.camera,
                    float(pixel % sensor.width), float(pixel / sensor.width), 0.0f, 0.0f);
                struct Record {
                    LocalSurfelLayerHit hit;
                    uint32_t instanceIndex;
                    float alpha, prefix;
                };
                Record records[kMaxCameraOccluderRecords];
                uint32_t count = 0u;
                float prefix = 1.0f;
                const auto result = traceCameraCoverage(ray, scene, settings,
                    [&](const PointCloudLocalLayer &layer, uint32_t instanceIndex) {
                        for (uint32_t i = 0u; i < layer.hitCount; ++i) {
                            records[count++] = Record{layer.hits[i], instanceIndex, layer.alphaEff[i], prefix};
                            prefix *= 1.0f - layer.alphaEff[i];
                        }
                    });
                // A terminal opaque mesh absorbs all remaining transmission;
                // coverage cannot change by adjusting earlier surfels.
                if (result.opaqueMesh) return;
                float barNextTransmission = -barCoverage;
                for (uint32_t i = count; i > 0u; --i) {
                    const auto &record = records[i - 1u];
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
                        const float4 localPosition = transform.worldToObject * float4{record.hit.hitPositionW, 1.0f};
                        const Ray localRay = toObjectSpace(ray, transform);
                        SurfaceRegularizerHitRecord hit{};
                        hit.hitPositionW = float3{localPosition.x(), localPosition.y(), localPosition.z()};
                        hit.uv = phiInverse(hit.hitPositionW, surfel);
                        hit.alphaGeom = record.hit.alphaGeom;
                        gradient = differentiateSurfaceRegularizerConstituent(
                            surfel, hit, localRay.direction, float3{0.0f}, sensor.camera,
                            barAlpha, 0.0f, float3{0.0f});
                        rotation = computeLocalRotationGradientFromTangentGradients(
                            surfel.tanU, surfel.tanV, gradient.tangentU, gradient.tangentV);
                        atomicAddFloat3(gradients.gradPosition[primitive], gradient.position);
                        atomicAddFloat3(gradients.gradRotation[primitive], rotation);
                        atomicAddFloat2(gradients.gradScale[primitive], float2{gradient.scaleU, gradient.scaleV});
                        atomicAddFloat(gradients.gradBeta[primitive], gradient.beta);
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
                        accumulateDebugGradientIfSelected(debug, true, settings.surfelIndexForDebugImages, pixel, debugRecord);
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
        const bool legacyGather = settings.cameraGatherKernelKind == CameraGatherKernelKind::CameraGatherKernel;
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


                const uint32_t pixelIndex = static_cast<uint32_t>(tid[0]);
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
                const bool useLegacyNormalStream = legacyGather && useNormalConsistency;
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
                float terminalMeshDepth = 0.0f;
                float terminalMeshNormalSeed = 0.0f;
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
                    const float2 uv = surfaceHit.uv;
                    const float alphaGeom = surfaceHit.alphaGeom;
                    if (alphaGeom <= (useLegacyNormalStream ? 0.0f : kAlphaEpsilon)) {
                        return true;
                    }
                    const float alphaEffective = alphaGeom * surfel.opacity;
                    if (alphaEffective <= kAlphaEpsilon && !useIntraSlabDepth && !useLegacyNormalStream) {
                        return true;
                    }
                    const float depth = dot(surfaceHit.hitPositionW - sensor.camera.pos, sensor.camera.forward);
                    if (depth <= 0.0f) {
                        return true;
                    }
                    const float ndcDepth = depthDistortionCoordinate(depth, settings.depthDistortionWorldSpace);
                    const float compositeWeight = transmittance * alphaEffective;
                    SurfaceRegularizerHitRecord &record = hits[hitCount];
                    record.primitiveIndex = primitiveIndex;
                    record.hitPositionW = surfaceHit.hitPositionW;
                    record.uv = uv;
                    record.alphaGeom = alphaGeom;
                    record.alphaEffective = alphaEffective;
                    record.transmittanceBefore = transmittance;
                    record.compositeWeight = compositeWeight;
                    record.depth = depth;
                    record.ndcDepth = ndcDepth;
                    float3 orientedNormal = normalize(cross(surfel.tanU, surfel.tanV));
                    if (dot(orientedNormal, -rayDirection) < 0.0f) { orientedNormal = -orientedNormal; }
                    record.orientedNormal = orientedNormal;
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
                    const bool positiveMedianCandidate = useLegacyNormalStream ? compositeWeight > 0.0f :
                        alphaEffective > kAlphaEpsilon;
                    if (positiveMedianCandidate &&
                        (medianHitIndex == kInvalidIndex || accumulatedWeight < settings.medianDepthThreshold)) {
                        medianHitIndex = hitCount;
                    }
                    accumulatedWeight += compositeWeight;
                    accumulatedWeightedDepth += compositeWeight * depth;
                    ++hitCount;
                    transmittance *= 1.0f - alphaEffective;
                    return useLegacyNormalStream || transmittance > kAlphaEpsilon;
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
                        intersectScene(regularizerRay, &worldHit, scene, SurfelIntersectMode::FirstHit);
                        if (!worldHit.hit) { break; }
                        buildIntersectionNormal(scene, worldHit);
                        const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
                        if (instance.geometryType != GeometryType::PointCloud) {
                            if (useLegacyNormalStream && instance.geometryType == GeometryType::Mesh) {
                                // The legacy gather composites the static mesh with all remaining transmittance.
                                terminalMeshDepth = dot(worldHit.hitPositionW - sensor.camera.pos, sensor.camera.forward);
                                const float3 meshNormal = dot(rayDirection, worldHit.geometricNormalW) > 0.0f
                                    ? -worldHit.geometricNormalW : worldHit.geometricNormalW;
                                terminalMeshNormalSeed = dot(visibleNormalAdjoint, meshNormal);
                                if (accumulatedWeight < settings.medianDepthThreshold)
                                    medianHitIndex = kInvalidIndex;
                                accumulatedWeightedDepth += transmittance * terminalMeshDepth;
                                accumulatedWeight += transmittance;
                            }
                            break;
                        }

                        LocalSurfelLayerHit surfaceHit{};
                        surfaceHit.tWorld = worldHit.t;
                        surfaceHit.primitiveIndex = worldHit.primitiveIndex;
                        surfaceHit.alphaGeom = worldHit.alphaGeom;
                        surfaceHit.hitPositionW = worldHit.hitPositionW;
                        surfaceHit.uv = phiInverse(worldHit.hitPositionW, scene.points[worldHit.primitiveIndex]);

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
                float barNextTransmittanceNormal = terminalMeshNormalSeed;
                if (terminalMeshDepth > 0.0f && normalFromDepthUseMeanDepth && useSelectedDepth)
                    barNextTransmittanceNormal += (terminalMeshDepth - selectedMeanDepth) *
                        selectedDepthAdjoint / accumulatedWeight;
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
                            barWeightNormal = dot(visibleNormalAdjoint, hit.orientedNormal);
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
                        atomicAddFloat3(normalGradients.gradPosition[hit.primitiveIndex], normalGradient.position);
                        normalRotationGradient = computeLocalRotationGradientFromTangentGradients(
                            surfel.tanU, surfel.tanV, normalGradient.tangentU, normalGradient.tangentV);
                        atomicAddFloat3(normalGradients.gradRotation[hit.primitiveIndex], normalRotationGradient);
                        atomicAddFloat2(normalGradients.gradScale[hit.primitiveIndex],
                                        float2{normalGradient.scaleU, normalGradient.scaleV});
                        atomicAddFloat(normalGradients.gradOpacity[hit.primitiveIndex], normalGradient.opacity);
                        atomicAddFloat(normalGradients.gradBeta[hit.primitiveIndex], normalGradient.beta);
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
                        debugRecord.gradEta = appliedDepthOpacity + normalGradient.opacity;
                        debugRecord.gradBeta = appliedDepthBeta + normalGradient.beta;
                        accumulateDebugGradientIfSelected(debugImage, settings.renderDebugGradientImages,
                                                          settings.surfelIndexForDebugImages, pixelIndex, debugRecord);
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
                            accumulateDebugGradientIfSelected(
                                debugImage,
                                settings.renderDebugGradientImages,
                                settings.surfelIndexForDebugImages,
                                pixelIndex,
                                debugRecord);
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
                                    localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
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
                            intersectScene(slabRay, &worldHit, scene, SurfelIntersectMode::FirstHit);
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
                                localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
                            accumulateIntraSlabLayerGradient(localLayer);
                            advanceRayPast(slabRay, localLayer.furthestT, RayEpsilon);
                        }
                    }
                }

            });
        dispatch.submitted(kernelEvent8);
        waitForAdjointKernelTiming(kernelEvent8);
    }

    void adjointContributionKernels(
        RenderPackage &pkg, uint32_t measurementEventCount, uint32_t measurementTwoPointEventCount,
        uint32_t materialVertexEventCount, uint32_t materialEndEdgeEventCount, uint32_t materialStartEdgeEventCount,
        uint32_t cameraIndex) {
        const uint32_t safeMeasurementEventCount = sycl::min(measurementEventCount,
                                                             pkg.intermediates.maxMeasurementEventCount);
        const uint32_t safeMeasurementTwoPointEventCount = sycl::min(measurementTwoPointEventCount,
                                                                     pkg.intermediates.
                                                                     maxMeasurementTwoPointEventCount);
        const uint32_t safeMaterialVertexEventCount = sycl::min(materialVertexEventCount,
                                                                pkg.intermediates.maxMaterialVertexEventCount);
        const uint32_t safeMaterialEndEdgeEventCount = sycl::min(materialEndEdgeEventCount,
                                                                 pkg.intermediates.maxMaterialEndEdgeEventCount);
        const uint32_t safeMaterialStartEdgeEventCount = sycl::min(materialStartEdgeEventCount,
                                                                   pkg.intermediates.maxMaterialStartEdgeEventCount);
        if (measurementEventCount > safeMeasurementEventCount) {
            Log::PA_ERROR("Overflow: measurementEventCount={} max={}", measurementEventCount,
                          pkg.intermediates.maxMeasurementEventCount);
        }
        if (measurementTwoPointEventCount > safeMeasurementTwoPointEventCount) {
            Log::PA_ERROR("Overflow: measurementTwoPointEventCount={} max={}", measurementTwoPointEventCount,
                          pkg.intermediates.maxMeasurementTwoPointEventCount);
        }
        if (materialVertexEventCount > safeMaterialVertexEventCount) {
            Log::PA_ERROR("Overflow: materialVertexEventCount={} max={}", materialVertexEventCount,
                          pkg.intermediates.maxMaterialVertexEventCount);
        }
        if (materialEndEdgeEventCount > safeMaterialEndEdgeEventCount) {
            Log::PA_ERROR("Overflow: materialEndEdgeEventCount={} max={}", materialEndEdgeEventCount,
                          pkg.intermediates.maxMaterialEndEdgeEventCount);
        }
        if (materialStartEdgeEventCount > safeMaterialStartEdgeEventCount) {
            Log::PA_ERROR("Overflow: materialStartEdgeEventCount={} max={}", materialStartEdgeEventCount,
                          pkg.intermediates.maxMaterialStartEdgeEventCount);
        }
        // Camera -> slab events share lighting across target and visibility
        // derivatives and accumulate through the same atomics as XY events.
        if (safeMeasurementEventCount > 0u) {
            ScopedTimer timer("measurementGradientEvent", spdlog::level::debug);
            if (pkg.scene.profileCounters != nullptr)
                measurementGradientEvent<true>(pkg, cameraIndex, safeMeasurementEventCount);
            else
                measurementGradientEvent<false>(pkg, cameraIndex, safeMeasurementEventCount);
        }
        // -------------------------------------------------------------------------
        // Surface -> area-light events accumulate directly for both lighting
        // modes. Keep each member's lighting/shadow derivative, without sizing
        // batches for the worst-case number of scratch records per member.
        // -------------------------------------------------------------------------
        if (safeMeasurementTwoPointEventCount > 0u) {
            ScopedTimer timer("measurementGradientEventXY", spdlog::level::debug);
            measurementGradientEventXY(pkg, safeMeasurementTwoPointEventCount, cameraIndex);
        }
        // Same pattern later:
        //
        // materialVertexGradientEvent(..., 0u);
        // reduceSurfelGradientRecords(...);
        //
        // materialEndEdgeGradientEvent(..., 0u);
        // reduceSurfelGradientRecords(...);
        //
        // materialStartEdgeGradientEvent(..., 0u);
        // reduceSurfelGradientRecords(...);
    }
} // namespace Pale
