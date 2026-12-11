//
// Created by magnus on 9/12/25.
//
#include "PrimalKernels.h"
#include "CameraDirectLighting.h"
#include "CameraLayerRecord.h"
#include "SelectedLayerDepth.h"
#include "KernelHelpers.h"
#include "SharedHeightForward.h"
#include "Core/ScopedTimer.h"
#include <cmath>

namespace Pale {
    static void waitForForwardKernelTiming(sycl::event &event) {
        // The in-order queue already orders device consumers. Only host timing
        // needs an intermediate barrier; renderForward retains its final wait.
        if (ScopedTimerDetail::isProfilingEnabled() ||
            ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug)) {
            event.wait();
        }
    }

    namespace {
        constexpr float kAlphaEpsilon = 1.0e-8f;

        struct CameraGatherInputs {
            const GPUSceneBuffers &scene;
            const PathTracerSettings &settings;
            const SensorGPU &sensor;
            const PrimalActivityStats &primalActivityStats;
            uint32_t pixelIndex;

            float localLayerDepthEpsilon = rendererDebugLocalLayerDepthEpsilon(settings);
            uint32_t maxSplatEventsPerRay = rendererDebugMaxSplatEventsPerRay(settings);
            uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
            uint32_t pointHitBatchSize = rendererDebugPointHitBatchSize(settings);
            uint32_t pointHitBatchLookaheadCapacity = rendererDebugPointHitBatchLookaheadCapacity(settings);
            float localLayerNormalCosineThreshold = rendererDebugLocalLayerNormalCosineThreshold(settings);
            // Even a faint positive transmission can reveal a bright HDR source.
        };

        struct CameraRadianceAccumulation {
            float3 radiance{0.0f};
            float transmittance = 1.0f;
            float weight = 0.0f;
        };

        struct CameraSurfaceDiagnostics {
            float transmittance = 1.0f;
            float weight = 0.0f;
            float weightedDepth = 0.0f;
            float3 weightedNormal{0.0f};
            float intraSlabDepthLoss = 0.0f;
            float intraSlabRayDepthLoss = 0.0f;
            uint32_t intraSlabDepthActiveSlabCount = 0u;
            float depthDistortionWeights[kMaxSplatEventsPerRay];
            float depthDistortionCoordinates[kMaxSplatEventsPerRay];
            uint32_t depthDistortionHitCount = 0u;
            uint32_t hitCount = 0u;
            float distortion = 0.0f;
            bool medianFound = false;
            float medianDepth = 0.0f;
            uint32_t medianPrimitiveIndex = kInvalidIndex;
            float3 medianWorldPosition{0.0f};
            bool keepTracing = false;
        };

        struct CameraGatherProfile {
            uint64_t pointHitQueries = 0u;
            uint64_t pointHitCandidates = 0u;
            uint64_t localLayers = 0u;
            uint64_t localLayerHits = 0u;
            uint64_t objectProfileHits = 0u;
            uint64_t regularizerHits = 0u;
            uint64_t directLightCalls = 0u;
            uint64_t directLightLightVisits = 0u;
            uint64_t depthPairIterations = 0u;
            uint64_t meshHits = 0u;
            bool stoppedByNoHit = false;
            bool stoppedByOpacity = false;
        };

        struct CameraGatherPixel {
            Ray originalRay;
            CameraRadianceAccumulation rendering;
            CameraSurfaceDiagnostics surface;
            CameraGatherProfile profile;
            DenoiseGuides guides;
        };

        // Surface diagnostics composite individual surfel hits in front-to-back order.
        template<bool ProfileCounters>
        inline bool accumulateRegularizerHit(
            const CameraGatherInputs &inputs,
            const LocalSurfelLayerHit &regularizerHit,
            CameraGatherPixel &pixel) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const auto &camera = inputs.sensor.camera;
            const auto &originalRay = pixel.originalRay;
            auto &surface = pixel.surface;
            auto &profile = pixel.profile;

            if (regularizerHit.primitiveIndex == kInvalidIndex) {
                return true;
            }
            const Point &surfel = scene.points[regularizerHit.primitiveIndex];
            const float alphaGeom = regularizerHit.alphaGeom;
            const float alpha = surfel.opacity * alphaGeom;
            if (alphaGeom <= kAlphaEpsilon) {
                return true;
            }
            const float depth = dot(regularizerHit.hitPositionW - camera.pos, camera.forward);
            if (depth <= 0.0f) {
                return true;
            }
            if (alpha <= kAlphaEpsilon) {
                return true;
            }

            const float compositeWeight = surface.transmittance * alpha;
            surface.weight += compositeWeight;
            surface.weightedDepth += compositeWeight * depth;

            if (!surface.medianFound) {
                // Retain the last valid candidate for the optional transparent-ray
                // fallback and the existing hit-budget fallback.
                surface.medianDepth = depth;
                surface.medianWorldPosition = regularizerHit.hitPositionW;
                surface.medianPrimitiveIndex = regularizerHit.primitiveIndex;
                surface.medianFound = surface.weight >= settings.medianDepthThreshold;
            }

            if (depthDistortionDepthAccepted(depth, settings.depthDistortionWorldSpace)) {
                const float depthCoordinate = depthDistortionCoordinate(depth, settings.depthDistortionWorldSpace);
                if constexpr (ProfileCounters) {
                    profile.regularizerHits += 1u;
                    profile.depthPairIterations += surface.depthDistortionHitCount;
                }
                for (uint32_t previousIndex = 0u; previousIndex < surface.depthDistortionHitCount; ++previousIndex) {
                    const float depthDifference =
                            depthCoordinate - surface.depthDistortionCoordinates[previousIndex];
                    surface.distortion += surface.depthDistortionWeights[previousIndex] * compositeWeight *
                    (settings.depthDistortionWorldSpace && !settings.depthDistortionSquared
                         ? sycl::fabs(depthDifference)
                         : depthDifference * depthDifference);
                }
                if (surface.depthDistortionHitCount < kMaxSplatEventsPerRay) {
                    surface.depthDistortionWeights[surface.depthDistortionHitCount] = compositeWeight;
                    surface.depthDistortionCoordinates[surface.depthDistortionHitCount] = depthCoordinate;
                    ++surface.depthDistortionHitCount;
                }
            }

            float3 orientedNormalW = normalize(cross(surfel.tanU, surfel.tanV));
            if (dot(orientedNormalW, -originalRay.direction) < 0.0f) { orientedNormalW = -orientedNormalW; }
            surface.weightedNormal += compositeWeight * orientedNormalW;

            surface.transmittance *= 1.0f - alpha;
            return surface.transmittance > kAlphaEpsilon;
        }

        inline void recordCameraSlabActivity(
            const PrimalActivityStats &primalActivityStats,
            const PointCloudLocalLayer &localLayer,
            size_t pointCount,
            float transmittance) {
            // A camera ray deterministically reached this physical slab before
            // opacity termination. Mark every member of the exact slab used by
            // rendering. Score its actual symmetric compositing weight as well;
            // neither statistic depends on adjoint sampling or the loss value.
            if (primalActivityStats.cameraSurfaceHitCount != nullptr &&
                primalActivityStats.numPoints == pointCount) {
                for (uint32_t localHitIndex = 0u;
                     localHitIndex < localLayer.hitCount;
                     ++localHitIndex) {
                    const uint32_t primitiveIndex =
                            localLayer.hits[localHitIndex].primitiveIndex;
                    if (primitiveIndex < primalActivityStats.numPoints) {
                        incrementPrimalActivityCounter(
                            primalActivityStats.cameraSurfaceHitCount[primitiveIndex]);
                        if (primalActivityStats.cameraSurfaceScore != nullptr) {
                            accumulatePrimalActivityScore(
                                primalActivityStats.cameraSurfaceScore[primitiveIndex],
                                transmittance * localLayer.weight[localHitIndex]);
                        }
                    }
                }
            }
        }

        inline void accumulateSlabDepthDiagnostics(
            const CameraGatherInputs &inputs,
            const PointCloudLocalLayer &localLayer,
            const PointCloudLocalLayerConsensus &slabConsensus,
            CameraGatherPixel &pixel) {
            const auto &scene = inputs.scene;
            const auto &sensor = inputs.sensor;
            const auto &originalRay = pixel.originalRay;
            const float localLayerDepthEpsilon = inputs.localLayerDepthEpsilon;
            const float3 anchorPositionW = localLayer.hits[0].hitPositionW;
            auto &surface = pixel.surface;

            const float inverseMemberCount = 1.0f / static_cast<float>(localLayer.hitCount);
            if (sensor.intraSlabRayDepthBuffer != nullptr) {
                // Relative world-space ray depths avoid cancellation far from the camera.
                // Every member has equal influence; no opacity or normal-angle weights.
                float meanDepthOffset = 0.0f;
                for (uint32_t i = 0u; i < localLayer.hitCount; ++i) {
                    meanDepthOffset += dot(
                        localLayer.hits[i].hitPositionW - anchorPositionW, originalRay.direction);
                }
                meanDepthOffset *= inverseMemberCount;
                float rayDepthLoss = 0.0f;
                for (uint32_t i = 0u; i < localLayer.hitCount; ++i) {
                    const float depthOffset = dot(
                        localLayer.hits[i].hitPositionW - anchorPositionW, originalRay.direction);
                    const float residual = (depthOffset - meanDepthOffset) / localLayerDepthEpsilon;
                    rayDepthLoss += residual * residual;
                }
                surface.intraSlabRayDepthLoss += rayDepthLoss * inverseMemberCount;
            }
            // Full, unblended point-to-plane consensus constraint:
            //
            //   x_Q = o + d * B_Q/A_Q
            //   delta_i = n_i . (sg(x_Q) - p_i)
            //   L_Q = 1/|Q| sum_i (delta_i/h)^2.
            //
            // A_Q and B_Q are reconstructed every forward pass, but x_Q is a
            // detached target in the corresponding adjoint.
            if (slabConsensus.valid != 0u) {
                const float inverseSlabThicknessSquared =
                        1.0f / (localLayerDepthEpsilon * localLayerDepthEpsilon);
                float slabLoss = 0.0f;
                for (uint32_t localHitIndex = 0u;
                     localHitIndex < localLayer.hitCount;
                     ++localHitIndex) {
                    const LocalSurfelLayerHit &localHit = localLayer.hits[localHitIndex];
                    const Point &memberSurfel = scene.points[localHit.primitiveIndex];
                    const float3 memberNormalW =
                            normalize(cross(memberSurfel.tanU, memberSurfel.tanV));
                    const float signedPlaneDistance =
                            dot(memberNormalW, slabConsensus.pointW - memberSurfel.position);
                    slabLoss += signedPlaneDistance * signedPlaneDistance *
                            inverseSlabThicknessSquared;
                }
                surface.intraSlabDepthLoss += slabLoss * inverseMemberCount;
                ++surface.intraSlabDepthActiveSlabCount;
            }
        }

        template<bool SharedLighting, bool ProfileCounters>
        inline void accumulateSlabMemberRadiance(
            const CameraGatherInputs &inputs,
            const PointCloudLocalLayer &localLayer,
            const Ray &layerRay,
            const Transform* chartTransform,
            CameraGatherPixel &pixel) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const auto &primalActivityStats = inputs.primalActivityStats;
            auto &rendering = pixel.rendering;
            auto &profile = pixel.profile;

            for (uint32_t localHitIndex = 0u; localHitIndex < localLayer.hitCount; ++localHitIndex) {
                const float layerWeight = localLayer.weight[localHitIndex];
                if (layerWeight <= 0.0f) continue;
                const LocalSurfelLayerHit &localHit = localLayer.hits[localHitIndex];
                const Point &surfel = scene.points[localHit.primitiveIndex];
                float3 normalW = normalize(surfelChartNormal(surfel, chartTransform));
                if (dot(normalW, -layerRay.direction) < 0.0f) normalW = -normalW;
                const float compositeWeight = rendering.transmittance * layerWeight;
                const auto emittedRadiance = localHit.emitterFrontFacing && settings.includesScatteringOrder(0u)
                    ? projectEmission(settings.emitterResponse, surfel.emission) : float3{0.0f};
                float3 directRadiance{0.0f};
                if constexpr (!SharedLighting) {
                    if (settings.integratorKind == IntegratorKind::hybrid &&
                        traceHybridPrimaryLighting(settings, surfel, settings.surfelBrdfKind)) {
                        rendering.radiance += compositeWeight * emittedRadiance;
                        continue;
                    }
                    if constexpr (ProfileCounters) {
                        profile.directLightCalls += 1u;
                        profile.directLightLightVisits += scene.lightCount;
                    }
                    directRadiance = estimateDirectSurfelAreaLights(
                        scene, settings, inputs.pixelIndex,
                        localHit.hitPositionW,
                        normalW,
                        surfel, -layerRay.direction,
                        localLayer.directLightEpsilon[localHitIndex],
                        primalActivityStats.shadowOccluderHitCount,
                        primalActivityStats.numPoints,
                        primalActivityStats.shadowOccluderScore,
                        compositeWeight);
                }
                rendering.radiance += compositeWeight * (emittedRadiance + directRadiance);
            }
        }

        template<bool ProfileCounters>
        inline void accumulateSharedSlabDirectLighting(
            const CameraGatherInputs &inputs,
            const PointCloudLocalLayer &localLayer,
            const Ray &layerRay,
            const float3 &sharedSlabPositionW,
            const Transform* chartTransform,
            CameraGatherPixel &pixel) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const auto &primalActivityStats = inputs.primalActivityStats;
            auto &rendering = pixel.rendering;
            auto &profile = pixel.profile;

            if constexpr (ProfileCounters) {
                profile.directLightCalls += 1u;
                profile.directLightLightVisits += scene.lightCount;
            }

            const LocalSurfelLayerHit &anchorHit = localLayer.hits[0];
            float3 anchorNormalW = localLayer.referenceNormalW;
            if (dot(anchorNormalW, anchorNormalW) <= 1.0e-16f) {
                const Point &anchorSurfel = scene.points[anchorHit.primitiveIndex];
                anchorNormalW = normalize(surfelChartNormal(anchorSurfel, chartTransform));
                if (dot(anchorNormalW, -layerRay.direction) < 0.0f) anchorNormalW = -anchorNormalW;
            }
            const float sharedDirectLightEpsilon = localLayer.directLightEpsilon[0];
            const CameraLightSamples samples(settings);
            for (uint32_t lightIndex = 0u; lightIndex < scene.lightCount; ++lightIndex) {
                for (uint32_t j = 0; j < samples.count; ++j) {
                    const auto sample = samples.sample(scene, settings, inputs.pixelIndex, lightIndex, j);
                    if (!sample.valid) continue;
                    const auto lightPositionW = sample.positionW;
                    const float3 toLight = lightPositionW - sharedSlabPositionW;
                    const float distanceSquared = dot(toLight, toLight);
                    if (distanceSquared <= 1.0e-12f) {
                        continue;
                    }

                    const float distance = sycl::sqrt(distanceSquared);
                    const float3 lightDirection = toLight / distance;
                    const float emitterCosine = sample.cosine(-lightDirection);
                    if (emitterCosine <= 0) continue;
                    float surfaceCosines[kMaxLocalSurfelHits]{};
                    bool hasLightFacingMember = false;
                    float shadowReceiverWeight = 0.0f;
                    for (uint32_t localHitIndex = 0u; localHitIndex < localLayer.hitCount; ++localHitIndex) {
                        if (localLayer.weight[localHitIndex] <= 0.0f) continue;
                        const Point &surfel = scene.points[localLayer.hits[localHitIndex].primitiveIndex];
                        if (settings.integratorKind == IntegratorKind::hybrid &&
                            traceHybridPrimaryLighting(settings, surfel, settings.surfelBrdfKind)) continue;
                        float3 normalW = normalize(surfelChartNormal(surfel, chartTransform));
                        if (dot(normalW, -layerRay.direction) < 0.0f) normalW = -normalW;
                        const float surfaceCosine = sycl::fmax(0.0f, dot(normalW, lightDirection));
                        surfaceCosines[localHitIndex] = surfaceCosine;
                        hasLightFacingMember |= surfaceCosine > 0.0f;
                        if (surfaceCosine > 0.0f) {
                            shadowReceiverWeight += rendering.transmittance * localLayer.weight[localHitIndex];
                        }
                    }
                    // Members can have different normals; reject only if none can receive this light.
                    if (!hasLightFacingMember) {
                        continue;
                    }
                    const float shadowTransmission =
                            cameraLightPropagation(scene, settings, sharedSlabPositionW, anchorNormalW,
                                lightIndex, sample, sharedDirectLightEpsilon, primalActivityStats.shadowOccluderHitCount,
                                primalActivityStats.numPoints, primalActivityStats.shadowOccluderScore,
                                shadowReceiverWeight / samples.count);
                    if (shadowTransmission <= 0.0f) {
                        continue;
                    }

                    const float3 radiantIntensity =
                            sample.radianceOverPdf * (emitterCosine / samples.count);
                    const float3 sharedIncident =
                            radiantIntensity * shadowTransmission * (1.0f / distanceSquared);

                    for (uint32_t localHitIndex = 0u; localHitIndex < localLayer.hitCount; ++localHitIndex) {
                        const float layerWeight = localLayer.weight[localHitIndex];
                        if (layerWeight <= 0.0f) continue;
                        const LocalSurfelLayerHit &localHit = localLayer.hits[localHitIndex];
                        const Point &surfel = scene.points[localHit.primitiveIndex];
                        const float surfaceCosine = surfaceCosines[localHitIndex];
                        if (surfaceCosine <= 0.0f) {
                            continue;
                        }
                        float3 brdf = surfel.alpha_r * surfel.albedo * M_1_PIf;
                        if (settings.surfelBrdfKind == SurfelBrdfKind::Ggx) {
                            float3 normalW = normalize(surfelChartNormal(surfel, chartTransform));
                            if (dot(normalW, -layerRay.direction) < 0.0f) normalW = -normalW;
                            brdf = evaluateSurfelBrdf(
                                settings.stableGgx, settings.surfelBrdfKind, surfel, normalW, lightDirection, -layerRay.direction);
                        }
                        const float compositeWeight = rendering.transmittance * layerWeight;
                        rendering.radiance +=
                                compositeWeight * brdf * sharedIncident * surfaceCosine;
                    }
                }
            }
        }

        template<bool SharedLighting, bool ProfileCounters, bool WriteGuides>
        inline void renderPointLocalLayer(
            const CameraGatherInputs &inputs,
            const PointCloudLocalLayer &localLayer,
            const Ray &layerRay,
            uint32_t instanceIndex,
            CameraGatherPixel &pixel) {
            if constexpr (ProfileCounters) {
                pixel.profile.localLayers += 1u;
                pixel.profile.localLayerHits += localLayer.hitCount;
                pixel.profile.objectProfileHits += localLayer.hitCount;
            }
            if (localLayer.hitCount == 0u) {
                return;
            }

            auto &rendering = pixel.rendering;
            recordCameraSlabActivity(
                inputs.primalActivityStats, localLayer, inputs.scene.pointCount, rendering.transmittance);

            PointCloudLocalLayerConsensus slabConsensus{};
            const bool computeSlabDepthDiagnostics =
                    inputs.settings.computeSurfaceDiagnostics && localLayer.hitCount > 1u;
            const Transform* chartTransform = &inputs.scene.transforms[inputs.scene.instances[instanceIndex].transformIndex];
            if (computeSlabDepthDiagnostics) {
                slabConsensus = computePointCloudLocalLayerConsensus(localLayer, pixel.originalRay, inputs.scene);
                accumulateSlabDepthDiagnostics(inputs, localLayer, slabConsensus, pixel);
            }
            if constexpr (SharedLighting && !WriteGuides) {
                slabConsensus = computePointCloudLocalLayerConsensus(localLayer, pixel.originalRay, inputs.scene, chartTransform);
            }

            if constexpr (WriteGuides) {
                // This variant supplies the coverage pass of the path tracer. Path radiance
                // is evaluated separately. Average the attributes of all possible primary hits.
                const auto& scene = inputs.scene;
                const auto& transform = scene.transforms[scene.instances[instanceIndex].transformIndex].objectToWorld;
                for (uint32_t i = 0; i < localLayer.hitCount; ++i) {
                    const auto& point = scene.points[localLayer.hits[i].primitiveIndex];
                    const float weight = rendering.transmittance * localLayer.weight[i];
                    auto normal = normalize(cross(transformDisplacement(transform, point.tanU),
                                                  transformDisplacement(transform, point.tanV)));
                    const float cosine = dot(normal, layerRay.direction);
                    if (cosine > 0.f) normal = -normal;
                    const auto base = point.albedo * (1.f - point.alpha_t) + float3{point.alpha_t};
                    const float3 albedo = point.isEmissive() ? float3{1.f} : float3{sycl::clamp(base.v, 0.f, 1.f)};
                    const float emitter = point.isEmissive() && cosine < 0.f ? 1.f : 0.f;
                    pixel.guides.albedo += float4{albedo, emitter} * weight;
                    pixel.guides.normal += float4{normal, 0.f} * weight;
                }
            } else {
                accumulateSlabMemberRadiance<SharedLighting, ProfileCounters>(inputs, localLayer, layerRay, chartTransform, pixel);
            }
            if constexpr (SharedLighting && !WriteGuides) {
                const float3 sharedSlabPositionW =
                        slabConsensus.valid != 0u ? slabConsensus.pointW : localLayer.hits[0].hitPositionW;
                accumulateSharedSlabDirectLighting<ProfileCounters>(
                    inputs, localLayer, layerRay, sharedSlabPositionW, chartTransform, pixel);
            }

            rendering.weight += rendering.transmittance * localLayer.opacity;
            rendering.transmittance *= localLayer.transmission;
        }

        template<bool SharedLighting, bool ProfileCounters, bool WriteGuides>
        inline void traceBatchedCameraSlabs(const CameraGatherInputs &inputs, CameraGatherPixel &pixel) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const uint32_t maxSplatEventsPerRay = inputs.maxSplatEventsPerRay;
            const uint32_t pointHitBatchSize = inputs.pointHitBatchSize;
            const uint32_t pointHitBatchLookaheadCapacity = inputs.pointHitBatchLookaheadCapacity;
            auto &rendering = pixel.rendering;
            auto &surface = pixel.surface;
            auto &profile = pixel.profile;
            Ray renderingRay = pixel.originalRay;

            for (uint32_t traversalIndex = 0u; traversalIndex < maxSplatEventsPerRay;) {
                LocalSurfelLayerHit pointHits[kMaxPointHitBatchWithLookahead];
                uint32_t pointInstanceIndex = kInvalidIndex;
                const uint32_t hitCount = collectScenePointHitsDirect(
                    renderingRay,
                    scene,
                    RayEpsilon,
                    std::numeric_limits<float>::infinity(),
                    pointHits,
                    pointHitBatchLookaheadCapacity,
                    pointInstanceIndex);
                if constexpr (ProfileCounters) {
                    profile.pointHitQueries += 1u;
                    profile.pointHitCandidates += hitCount;
                }

                if (hitCount == 0u) {
                    if constexpr (ProfileCounters) {
                        profile.stoppedByNoHit = true;
                    }
                    break;
                }

                const uint32_t coreHitCount =
                        hitCount < pointHitBatchSize ? hitCount : pointHitBatchSize;
                uint32_t hitCursor = 0u;
                float furthestConsumedT = 0.0f;
                while (hitCursor < coreHitCount && traversalIndex < maxSplatEventsPerRay) {
                    const uint32_t oldHitCursor = hitCursor;
                    const LocalSurfelLayerHit &anchorHit = pointHits[hitCursor];
                    const PointCloudLocalLayer localLayer = buildPointCloudLocalLayerFromHits(
                        renderingRay,
                        anchorHit,
                        pointHits + hitCursor,
                        hitCount - hitCursor,
                        scene,
                        inputs.localLayerDepthEpsilon,
                        inputs.maxLocalSurfelHits,
                        inputs.localLayerNormalCosineThreshold,
                        settings.rendererDebugLocalLayerDepthMode, &scene.transforms[scene.instances[pointInstanceIndex].transformIndex]);

                    renderPointLocalLayer<SharedLighting, ProfileCounters, WriteGuides>(
                        inputs, localLayer, renderingRay, pointInstanceIndex, pixel);
                    ++traversalIndex;
                    furthestConsumedT = sycl::fmax(furthestConsumedT, localLayer.furthestT);

                    while (hitCursor < hitCount && pointHits[hitCursor].tWorld <= localLayer.furthestT + RayEpsilon) {
                        ++hitCursor;
                    }
                    if (hitCursor == oldHitCursor) {
                        ++hitCursor;
                    }
                    if (rendering.transmittance <= 0.f) {
                        if constexpr (ProfileCounters) {
                            profile.stoppedByOpacity = true;
                        }
                        break;
                    }
                }

                if (surface.keepTracing) {
                    for (uint32_t batchIndex = 0u;
                         batchIndex < hitCount && surface.hitCount < maxSplatEventsPerRay;
                         ++batchIndex) {
                        const LocalSurfelLayerHit &pointHit = pointHits[batchIndex];
                        if (pointHit.tWorld > furthestConsumedT + RayEpsilon) {
                            break;
                        }

                        surface.keepTracing = accumulateRegularizerHit<ProfileCounters>(inputs, pointHit, pixel);
                        ++surface.hitCount;
                        if (!surface.keepTracing) {
                            break;
                        }
                    }
                }

                const bool consumedAllFetchedHits = hitCursor >= hitCount;
                if (furthestConsumedT <= 0.0f) {
                    break;
                }

                advanceRayPast(renderingRay, furthestConsumedT, RayEpsilon);
                if (rendering.transmittance <= 0.f) {
                    break;
                }
                if (consumedAllFetchedHits && hitCount < pointHitBatchLookaheadCapacity) {
                    if constexpr (ProfileCounters) {
                        profile.stoppedByNoHit = rendering.transmittance > 0.f;
                    }
                    break;
                }
            }
        }

        template<bool ProfileCounters>
        inline void renderCameraMeshHit(
            const CameraGatherInputs &inputs,
            const WorldHit &worldHit,
            const InstanceRecord &instance,
            const Ray &renderingRay,
            CameraGatherPixel &pixel) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            auto &rendering = pixel.rendering;
            auto &profile = pixel.profile;

            if constexpr (ProfileCounters) {
                profile.meshHits += 1u;
            }
            const GPUMaterial &material = scene.materials[instance.materialIndex];
            const bool isBackfaceHit = dot(renderingRay.direction, worldHit.geometricNormalW) > 0.0f;
            const float3 normalW = isBackfaceHit ? -worldHit.geometricNormalW : worldHit.geometricNormalW;
            rendering.weight += rendering.transmittance;
            if (material.isEmissive()) {
                if ((!isBackfaceHit || instance.twoSided) && settings.includesScatteringOrder(0u))
                    rendering.radiance += rendering.transmittance * meshEmitterRadiance(scene, instance);
            } else {
                if constexpr (ProfileCounters) {
                    profile.directLightCalls += 1u;
                    profile.directLightLightVisits += scene.lightCount;
                }
                const float3 directRadiance = estimateDirectAreaLights(
                    scene, settings, inputs.pixelIndex, worldHit.hitPositionW, normalW, material.baseColor,
                    inputs.localLayerDepthEpsilon);
                rendering.radiance += rendering.transmittance * directRadiance;
            }
            rendering.transmittance = 0.0f;
            if constexpr (ProfileCounters) {
                profile.stoppedByOpacity = true;
            }
        }

        template <bool SharedLighting, bool ProfileCounters, bool WriteGuides>
        inline void traceCameraScene(const CameraGatherInputs& inputs, CameraGatherPixel& pixel,
                                     PrimaryHitCache cache) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const uint32_t maxSplatEventsPerRay = inputs.maxSplatEventsPerRay;
            auto &rendering = pixel.rendering;
            auto &surface = pixel.surface;
            auto &profile = pixel.profile;
            Ray renderingRay = pixel.originalRay;
            uint32_t write = 0, end = 0;
            const size_t pixels = size_t(inputs.sensor.width) * inputs.sensor.height;
            if (cache.instances)
                cache.instances[inputs.pixelIndex] = kInvalidIndex;

            for (uint32_t traversalIndex = 0u; traversalIndex < maxSplatEventsPerRay; ++traversalIndex) {
                WorldHit worldHit{};
                if constexpr (ProfileCounters) {
                    profile.pointHitQueries += 1u;
                }
                intersectScene(renderingRay, &worldHit, scene);
                if (!worldHit.hit) {
                    if (write < end)
                        cache.records[write].payload.slab = {kInvalidIndex};
                    if constexpr (ProfileCounters) {
                        profile.stoppedByNoHit = true;
                    }
                    break;
                }
                if (traversalIndex == 0 && cache.instances) {
                    const size_t capacity = std::max(size_t(PrimaryHitRecord::recordsPerRay),
                                                     pixels * (PrimaryHitRecord::recordsPerRay / 2));
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        ticket(cache.instances[pixels]);
                    write = ticket.fetch_add(PrimaryHitRecord::recordsPerRay);
                    end = write + PrimaryHitRecord::recordsPerRay;
                    if (end > capacity)
                        end = write;
                    cache.instances[inputs.pixelIndex] = write < end ? write : PrimaryHitRecord::resumeTraversal;
                }
                buildIntersectionNormal(scene, worldHit);
                const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
                if (instance.geometryType == GeometryType::PointCloud) {
                    const PointCloudLocalLayer localLayer = collectPointCloudLocalLayer(
                        renderingRay,
                        worldHit,
                        instance,
                        scene,
                        inputs.localLayerDepthEpsilon,
                        inputs.maxLocalSurfelHits,
                        inputs.localLayerNormalCosineThreshold,
                        settings.rendererDebugLocalLayerDepthMode, true);
                    if (write < end) {
                        // The gather advances to furthestT. Transport also includes its anchor.
                        // Resume native transport if these two rays would advance differently.
                        if (!localLayer.hitCount || localLayer.furthestT < worldHit.t ||
                            write + 1u + localLayer.hitCount >= end) {
                            cache.records[write].payload.slab = {PrimaryHitRecord::resumeTraversal};
                            end = write;
                        } else {
                            writeCameraSlab(cache.records + write, worldHit.instanceIndex, worldHit.t, localLayer);
                            write += 1u + localLayer.hitCount;
                            // Gather can stop at zero opacity before the independent replay draw ends.
                            cache.records[write].payload.slab = {PrimaryHitRecord::resumeTraversal};
                        }
                    }
                    if constexpr (ProfileCounters) {
                        profile.pointHitCandidates += localLayer.hitCount;
                    }
                    if (surface.keepTracing) {
                        for (uint32_t localHitIndex = 0u;
                             localHitIndex < localLayer.hitCount && surface.hitCount < maxSplatEventsPerRay;
                             ++localHitIndex) {
                            surface.keepTracing = accumulateRegularizerHit<ProfileCounters>(
                                inputs, localLayer.hits[localHitIndex], pixel);
                            ++surface.hitCount;
                            if (!surface.keepTracing) {
                                break;
                            }
                        }
                    }
                    renderPointLocalLayer<SharedLighting, ProfileCounters, WriteGuides>(
                        inputs, localLayer, renderingRay, worldHit.instanceIndex, pixel);
                    advanceRayPast(renderingRay, localLayer.furthestT, RayEpsilon);
                    // Match batched traversal: later slabs cannot contribute
                    // after opacity termination, including through their shadow
                    // connections. Do not mark them as live for pruning.
                    if (rendering.transmittance <= 0.f) {
                        if constexpr (ProfileCounters) {
                            profile.stoppedByOpacity = true;
                        }
                        break;
                    }
                    continue;
                }
                if (instance.geometryType == GeometryType::Mesh) {
                    if (write < end) {
                        const auto p = worldHit.hitPositionW, n = worldHit.geometricNormalW;
                        cache.records[write].payload.mesh = {worldHit.instanceIndex,
                                                             PrimaryHitRecord::meshTag,
                                                             worldHit.primitiveIndex,
                                                             worldHit.t,
                                                             worldHit.alphaGeom,
                                                             p.x(),
                                                             p.y(),
                                                             p.z(),
                                                             n.x(),
                                                             n.y(),
                                                             n.z()};
                    }
                    if constexpr (WriteGuides) {
                        const auto& material = scene.materials[instance.materialIndex];
                        const float3 albedo = material.isEmissive() ? float3{1.f} :
                            float3{sycl::clamp(material.baseColor.v, 0.f, 1.f)};
                        auto normal = worldHit.geometricNormalW;
                        const float cosine = dot(normal, renderingRay.direction);
                        if (cosine > 0.f) normal = -normal;
                        const float emitter = material.isEmissive() && (instance.twoSided || cosine < 0.f) ? 1.f : 0.f;
                        pixel.guides.albedo += float4{albedo, emitter} * rendering.transmittance;
                        pixel.guides.normal += float4{normal, 0.f} * rendering.transmittance;
                        rendering.weight += rendering.transmittance;
                        rendering.transmittance = 0.f;
                    } else {
                        renderCameraMeshHit<ProfileCounters>(inputs, worldHit, instance, renderingRay, pixel);
                    }
                    break;
                }
            }
        }

        inline void storeCameraGatherOutputs(
            const CameraGatherInputs &inputs, uint32_t pixelIndex, const CameraGatherPixel &pixel) {
            const auto &sensor = inputs.sensor;
            const auto &settings = inputs.settings;
            const auto &rendering = pixel.rendering;
            const auto &surface = pixel.surface;

            const float4 value{
                rendering.radiance.x(), rendering.radiance.y(), rendering.radiance.z(),
                sycl::clamp(rendering.weight, 0.0f, 1.0f)
            };
            sensor.framebuffer[pixelIndex] = value;

            // Every forward output is overwritten by its producing kernel. Reset
            // only the adjoint inputs here, avoiding 15 separate blocking clears.
            if (sensor.depthDistortionAdjointBuffer) sensor.depthDistortionAdjointBuffer[pixelIndex] = 0.0f;
            if (sensor.intraSlabDepthAdjointBuffer) sensor.intraSlabDepthAdjointBuffer[pixelIndex] = 0.0f;
            if (sensor.visiblePrimitiveIndexBuffer != nullptr) {
                sensor.visiblePrimitiveIndexBuffer[pixelIndex] = UINT32_MAX;
            }
            sensor.depthDistortionBuffer[pixelIndex] = surface.distortion;
            sensor.intraSlabDepthBuffer[pixelIndex] = surface.intraSlabDepthLoss;
            if (sensor.intraSlabRayDepthBuffer != nullptr) {
                sensor.intraSlabRayDepthBuffer[pixelIndex] = surface.intraSlabRayDepthLoss;
            }
            sensor.intraSlabDepthActiveSlabCountBuffer[pixelIndex] =
                    surface.intraSlabDepthActiveSlabCount;
            if (surface.weight > 1.0e-6f) {
                sensor.meanDepthBuffer[pixelIndex] = surface.weightedDepth / surface.weight;
            } else {
                sensor.meanDepthBuffer[pixelIndex] = 0.0f;
            }
            // A truncated stream still supplies a surface depth for diagnostics
            // and normal consistency. Optionally keep the last accepted hit on
            // uncapped transparent rays too. Empty rays still have no depth.
            const bool keepLastDepth =
                    settings.medianDepthRetainLastHit || surface.hitCount >= inputs.maxSplatEventsPerRay;
            const bool surfaceDepthValid = surface.medianFound || (keepLastDepth && surface.medianDepth > 0.0f);
            if (sensor.medianPrimitiveIndexBuffer) {
                sensor.medianPrimitiveIndexBuffer[pixelIndex] =
                        surfaceDepthValid ? surface.medianPrimitiveIndex : kInvalidIndex;
            }
            if (surfaceDepthValid) {
                float depth = surface.medianDepth;
                float3 position = surface.medianWorldPosition;
                refineSelectedSurfaceDepth(inputs.scene, settings, sensor.camera, pixel.originalRay,
                                           surface.medianPrimitiveIndex, depth, position);
                sensor.medianDepthBuffer[pixelIndex] = depth;
                sensor.medianWorldPositionBuffer[pixelIndex] = float4{position, 1.0f};
            } else {
                sensor.medianDepthBuffer[pixelIndex] = 0.0f;
                sensor.medianWorldPositionBuffer[pixelIndex] = float4{0.0f};
            }
            // Normal RGBA stores accumulated opacity in W (zero also marks invalid pixels).
            if (surfaceDepthValid) {
                sensor.visibleNormalBuffer[pixelIndex] = float4{
                    surface.weightedNormal.x(), surface.weightedNormal.y(),
                    surface.weightedNormal.z(), surface.weight
                };
            } else {
                sensor.visibleNormalBuffer[pixelIndex] = float4{0.0f};
            }
        }

        inline void flushCameraGatherProfile(
            RenderProfilingCounters *counters, const CameraGatherPixel &pixel) {
            const auto &profile = pixel.profile;
            const bool reachedSplatLimit =
                    !profile.stoppedByNoHit && !profile.stoppedByOpacity &&
                    pixel.rendering.transmittance > 0.f;
            addRenderProfileCounter(&counters->forwardGatherPixels, 1u);
            addRenderProfileCounter(&counters->forwardGatherPointHitQueries, profile.pointHitQueries);
            addRenderProfileCounter(&counters->forwardGatherPointHitCandidates, profile.pointHitCandidates);
            addRenderProfileCounter(&counters->forwardGatherLocalLayers, profile.localLayers);
            addRenderProfileCounter(&counters->forwardGatherLocalLayerHits, profile.localLayerHits);
            addRenderProfileCounter(&counters->forwardGatherObjectProfileHits, profile.objectProfileHits);
            addRenderProfileCounter(&counters->forwardGatherRegularizerHits, profile.regularizerHits);
            addRenderProfileCounter(&counters->forwardGatherDirectLightCalls, profile.directLightCalls);
            addRenderProfileCounter(&counters->forwardGatherDirectLightLightVisits, profile.directLightLightVisits);
            addRenderProfileCounter(&counters->forwardGatherDepthPairIterations, profile.depthPairIterations);
            addRenderProfileCounter(&counters->forwardGatherMeshHits, profile.meshHits);
            addRenderProfileCounter(&counters->forwardGatherNoHitTerminations, profile.stoppedByNoHit);
            addRenderProfileCounter(&counters->forwardGatherOpacityTerminations, profile.stoppedByOpacity);
            addRenderProfileCounter(&counters->forwardGatherMaxSplatTerminations, reachedSplatLimit);
        }

        template <bool SharedLighting, bool ProfileCounters, bool WriteGuides, bool BatchedTraversal>
        inline void renderCameraGatherPixel(const GPUSceneBuffers& sceneCapture, const PathTracerSettings& settings,
                                            const SensorGPU& sensor, const PrimalActivityStats& primalActivityStats,
                                            uint32_t pixelIndex, PrimaryHitCache cache) {
            GPUSceneBuffers scene = sceneCapture;
            if constexpr (!ProfileCounters) {
                scene.profileCounters = nullptr;
            }
            const CameraGatherInputs inputs{scene, settings, sensor, primalActivityStats, pixelIndex};

            const uint32_t pixelX = pixelIndex % sensor.camera.width;
            const uint32_t pixelY = pixelIndex / sensor.camera.width;
            CameraGatherPixel pixel;
            pixel.originalRay = makePrimaryRayFromPixelJitteredFov(
                sensor.camera, static_cast<float>(pixelX), static_cast<float>(pixelY), 0.0f, 0.0f);
            pixel.surface.keepTracing = settings.computeSurfaceDiagnostics;

            if constexpr (BatchedTraversal) {
                traceBatchedCameraSlabs<SharedLighting, ProfileCounters, WriteGuides>(inputs, pixel);
            } else {
                traceCameraScene<SharedLighting, ProfileCounters, WriteGuides>(inputs, pixel, cache);
            }
            if constexpr (WriteGuides) {
                sensor.denoiseGuides[pixelIndex] = pixel.guides;
                if (!sensor.framebuffer) return; // Refresh guides for an already accumulated image.
            }
            storeCameraGatherOutputs(inputs, pixelIndex, pixel);

            if constexpr (ProfileCounters) {
                flushCameraGatherProfile(scene.profileCounters, pixel);
            }
        }
    } // namespace

    // Select traversal on the host as well as lighting and profiling. Inlining
    // both traversals into one kernel duplicates the whole shadow gather.
    template<bool SharedLighting, bool ProfileCounters, bool WriteGuides, bool BatchedTraversal>
    struct CameraRgbGatherKernel {
        GPUSceneBuffers scene;
        PathTracerSettings settings;
        SensorGPU sensor;
        PrimalActivityStats primalActivityStats;
        PrimaryHitCache cache{};

        void operator()(sycl::id<1> tid) const {
            renderCameraGatherPixel<SharedLighting, ProfileCounters, WriteGuides, BatchedTraversal>(
                scene, settings, sensor, primalActivityStats, static_cast<uint32_t>(tid[0]), cache);
        }
    };

    template<bool SharedLighting, bool ProfileCounters, bool WriteGuides>
    static sycl::event submitCameraGather(sycl::queue& queue, const GPUSceneBuffers& scene,
                                         const PathTracerSettings& settings, const SensorGPU& sensor,
                                         const PrimalActivityStats& activity, PrimaryHitCache cache) {
        const sycl::range<1> pixels(size_t(sensor.width) * sensor.height);
        // The TLAS has one leaf per instance. A sole point cloud and one TLAS
        // node identify the same scene as tryGetSinglePointCloudInstance().
        if (rendererDebugPointHitBatchSize(settings) > 1u && scene.triangleCount == 0u &&
            scene.tlasNodeCount == 1u && scene.soleCloudInstance != kInvalidIndex) {
            using Kernel = CameraRgbGatherKernel<SharedLighting, ProfileCounters, WriteGuides, true>;
            return queue.parallel_for<Kernel>(pixels, Kernel{scene, settings, sensor, activity, cache});
        }
        using Kernel = CameraRgbGatherKernel<SharedLighting, ProfileCounters, WriteGuides, false>;
        return queue.parallel_for<Kernel>(pixels, Kernel{scene, settings, sensor, activity, cache});
    }

    static void submitGuidedCoverage(sycl::queue& queue, const GPUSceneBuffers& scene,
                                     const PathTracerSettings& settings, const SensorGPU& sensor,
                                     PrimaryHitCache cache = {}) {
        submitCameraGather<false, false, true>(queue, scene, settings, sensor, {}, cache);
    }

    void submitCameraDenoiseGuides(sycl::queue& queue, const GPUSceneBuffers& scene,
                                   PathTracerSettings settings, CameraGPU camera, DenoiseGuides* output) {
        SensorGPU sensor{};
        sensor.camera = camera;
        sensor.width = camera.width;
        sensor.height = camera.height;
        sensor.denoiseGuides = output;
        settings.computeSurfaceDiagnostics = false;
        submitGuidedCoverage(queue, scene, settings, sensor);
    }

    template<bool SharedLighting, bool ProfileCounters>
    static void launchCameraRgbGatherKernel(RenderPackage &pkg, uint32_t cameraIndex) {
        const auto &sensor = pkg.sensors[cameraIndex];

        ScopedTimer gatherTimer("Forward camera: RGB gather", spdlog::level::debug);
        sycl::event event = submitCameraGather<SharedLighting, ProfileCounters, false>(
            pkg.queue, pkg.scene, pkg.settings, sensor, pkg.primalActivityStats, pkg.primaryHits);
        waitForForwardKernelTiming(event);
        gatherTimer.stop();
    }

    static void launchCameraRgbGather(RenderPackage &pkg, uint32_t cameraIndex) {
        const bool sharedLighting = pkg.settings.rendererDebugShareLocalLayerDirectLighting;
        const bool profile = pkg.scene.profileCounters != nullptr;
        if (sharedLighting && profile) {
            launchCameraRgbGatherKernel<true, true>(pkg, cameraIndex);
        } else if (sharedLighting) {
            launchCameraRgbGatherKernel<true, false>(pkg, cameraIndex);
        } else if (profile) {
            launchCameraRgbGatherKernel<false, true>(pkg, cameraIndex);
        } else {
            launchCameraRgbGatherKernel<false, false>(pkg, cameraIndex);
        }
    }

    static void computeNormalFromDepth(
        const SensorGPU &sensor, bool useMeanDepth, uint32_t pixelIndex) {
        const uint32_t imageWidth = sensor.camera.width;
        const uint32_t imageHeight = sensor.camera.height;
        const std::uint32_t x = pixelIndex % imageWidth;
        const std::uint32_t y = pixelIndex / imageWidth;
        if (x == 0u || y == 0u || x + 1u >= imageWidth || y + 1u >= imageHeight) {
            sensor.normalFromDepthBuffer[pixelIndex] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            return;
        }
        const uint32_t idxL = y * imageWidth + (x - 1u);
        const uint32_t idxR = y * imageWidth + (x + 1u);
        const uint32_t idxU = (y - 1u) * imageWidth + x;
        const uint32_t idxD = (y + 1u) * imageWidth + x;
        const float zC = useMeanDepth ? sensor.meanDepthBuffer[pixelIndex] : sensor.medianDepthBuffer[pixelIndex];
        const float zL = useMeanDepth ? sensor.meanDepthBuffer[idxL] : sensor.medianDepthBuffer[idxL];
        const float zR = useMeanDepth ? sensor.meanDepthBuffer[idxR] : sensor.medianDepthBuffer[idxR];
        const float zU = useMeanDepth ? sensor.meanDepthBuffer[idxU] : sensor.medianDepthBuffer[idxU];
        const float zD = useMeanDepth ? sensor.meanDepthBuffer[idxD] : sensor.medianDepthBuffer[idxD];
        if (zC <= 0.0f || zL <= 0.0f || zR <= 0.0f || zU <= 0.0f || zD <= 0.0f) {
            sensor.normalFromDepthBuffer[pixelIndex] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            return;
        }
        const float3 pL = reconstructWorldPositionFromDepthCenter(sensor.camera, x - 1u, y, zL);
        const float3 pR = reconstructWorldPositionFromDepthCenter(sensor.camera, x + 1u, y, zR);
        const float3 pU = reconstructWorldPositionFromDepthCenter(sensor.camera, x, y - 1u, zU);
        const float3 pD = reconstructWorldPositionFromDepthCenter(sensor.camera, x, y + 1u, zD);
        // 2DGS depth_to_normal:
        //
        //   dx = points[2:, 1:-1] - points[:-2, 1:-1]
        //   dy = points[1:-1, 2:] - points[1:-1, :-2]
        //   normal = normalize(cross(dx, dy))
        //
        // With image coordinates:
        //
        //   tangentY = P(y + 1, x) - P(y - 1, x)
        //   tangentX = P(y, x + 1) - P(y, x - 1)
        //
        const float3 tangentY = pD - pU;
        const float3 tangentX = pR - pL;
        const float tangentYLengthSquared = dot(tangentY, tangentY);
        const float tangentXLengthSquared = dot(tangentX, tangentX);
        if (tangentYLengthSquared <= 1.0e-16f || tangentXLengthSquared <= 1.0e-16f) {
            sensor.normalFromDepthBuffer[pixelIndex] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            return;
        }
        // Match 2DGS cross-product order exactly:
        //
        //   normal = normalize(cross(tangentY, tangentX))
        //
        // Do not flip toward the camera if you want exact 2DGS behavior.
        const float3 normalW = normalize(cross(tangentY, tangentX));
        sensor.normalFromDepthBuffer[pixelIndex] = float4{normalW.x(), normalW.y(), normalW.z(), 1.0f};
    }

    struct SurfaceDepthNormalKernel {
        SensorGPU sensor;
        bool useMeanDepth;

        void operator()(sycl::id<1> tid) const {
            computeNormalFromDepth(sensor, useMeanDepth, static_cast<uint32_t>(tid[0]));
        }
    };

    static sycl::event submitCameraNormalsFromDepth(
        sycl::queue &queue, const SensorGPU &sensor, bool useMeanDepth) {
        const uint32_t pixelCount = sensor.camera.width * sensor.camera.height;
        return queue.parallel_for<SurfaceDepthNormalKernel>(
            sycl::range<1>(pixelCount), SurfaceDepthNormalKernel{sensor, useMeanDepth});
    }

    static void findVisibleSlabPrimitive(
        const GPUSceneBuffers &scene,
        const PathTracerSettings &settings,
        const SensorGPU &sensor,
        float slabThickness,
        uint32_t pixelIndex) {
        const uint32_t imageWidth = sensor.camera.width;
        const uint32_t pixelX = pixelIndex % imageWidth;
        const uint32_t pixelY = pixelIndex / imageWidth;

        if (slabThickness <= 0.0f) { return; }
        const float centerDepth = settings.normalFromDepthUseMeanDepth
                                      ? sensor.meanDepthBuffer[pixelIndex]
                                      : sensor.medianDepthBuffer[pixelIndex];
        if (!sycl::isfinite(centerDepth) || centerDepth <= 0.0f) { return; }

        // Locate the local slab corresponding to the visible pseudo surface.
        // Retrace the ray and select the slab closest to the pseudo-surface.
        Ray visiblePrimitiveRay = makePrimaryRayFromPixelJitteredFov(
            sensor.camera, static_cast<float>(pixelX), static_cast<float>(pixelY), 0.0f, 0.0f);
        const uint32_t maxSplatEventsPerRay = rendererDebugMaxSplatEventsPerRay(settings);
        const uint32_t maxLocalSurfelHits = rendererDebugMaxLocalSurfelHits(settings);
        const float localLayerNormalCosineThreshold = rendererDebugLocalLayerNormalCosineThreshold(settings);

        float closestSurfaceDepthDifference = std::numeric_limits<float>::infinity();
        PointCloudLocalLayer selectedLayer{};
        bool foundPointSlab = false;

        for (uint32_t traversalIndex = 0u; traversalIndex < maxSplatEventsPerRay; ++traversalIndex) {
            WorldHit worldHit{};
            intersectScene(visiblePrimitiveRay, &worldHit, scene);
            if (!worldHit.hit) { break; }

            buildIntersectionNormal(scene, worldHit);
            const InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
            if (instance.geometryType != GeometryType::PointCloud) { break; }

            const PointCloudLocalLayer localLayer = collectPointCloudLocalLayer(
                visiblePrimitiveRay, worldHit, instance, scene, slabThickness, maxLocalSurfelHits,
                localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepthMode);
            if (localLayer.hitCount == 0u) { break; }

            const LocalSurfelLayerHit &anchorHit = localLayer.hits[0];
            const float anchorSurfaceDepth = dot(anchorHit.hitPositionW - sensor.camera.pos, sensor.camera.forward);
            const float surfaceDepthDifference = sycl::fabs(anchorSurfaceDepth - centerDepth);

            if (surfaceDepthDifference < closestSurfaceDepthDifference) {
                selectedLayer = localLayer;
                closestSurfaceDepthDifference = surfaceDepthDifference;
                foundPointSlab = true;
            }

            advanceRayPast(visiblePrimitiveRay, localLayer.furthestT, RayEpsilon);
        }

        if (!foundPointSlab) {
            return;
        }

        if (sensor.visiblePrimitiveIndexBuffer != nullptr) {
            // Use the strongest renderer contributor as the displayed
            // primitive identity within the selected visible slab.
            uint32_t dominantHitIndex = 0u;
            float dominantWeight = selectedLayer.weight[0];
            for (uint32_t localHitIndex = 1u;
                 localHitIndex < selectedLayer.hitCount;
                 ++localHitIndex) {
                if (selectedLayer.weight[localHitIndex] > dominantWeight) {
                    dominantWeight = selectedLayer.weight[localHitIndex];
                    dominantHitIndex = localHitIndex;
                }
            }
            sensor.visiblePrimitiveIndexBuffer[pixelIndex] =
                    selectedLayer.hits[dominantHitIndex].primitiveIndex;
        }
    }

    struct VisiblePrimitiveKernel {
        GPUSceneBuffers scene;
        PathTracerSettings settings;
        SensorGPU sensor;
        float slabThickness;

        void operator()(sycl::id<1> tid) const {
            findVisibleSlabPrimitive(scene, settings, sensor, slabThickness, static_cast<uint32_t>(tid[0]));
        }
    };

    static void launchVisibleSlabSearch(RenderPackage &pkg, uint32_t cameraIndex) {
        const auto &sensor = pkg.sensors[cameraIndex];
        const float slabThickness = rendererDebugLocalLayerDepthEpsilon(pkg.settings);
        const uint32_t pixelCount = sensor.camera.width * sensor.camera.height;

        ScopedTimer timer("Forward camera: visible slab search", spdlog::level::debug);
        sycl::event event = pkg.queue.parallel_for<VisiblePrimitiveKernel>(
            sycl::range<1>(pixelCount), VisiblePrimitiveKernel{pkg.scene, pkg.settings, sensor, slabThickness});
        waitForForwardKernelTiming(event);
        timer.stop();
    }

    void launchCameraGatherKernel(RenderPackage &pkg, uint32_t cameraIndex) {
        const auto &settings = pkg.settings;
        if (settings.sharedHeightEnabled) {
            launchSharedHeightForward(pkg, cameraIndex);
            return;
        }

        const auto& sensor = pkg.sensors[cameraIndex];
        if (sensor.denoiseGuides && settings.integratorKind == IntegratorKind::pathTracing) {
            submitGuidedCoverage(pkg.queue, pkg.scene, settings, sensor, pkg.primaryHits);
        } else {
            launchCameraRgbGather(pkg, cameraIndex);
            if (sensor.denoiseGuides && settings.integratorKind == IntegratorKind::hybrid)
                submitCameraDenoiseGuides(pkg.queue, pkg.scene, settings, sensor.camera, sensor.denoiseGuides);
        }

        if (settings.computeDepthNormalDiagnostics || settings.normalConsistencyWeight != 0.0f) {
            ScopedTimer timer("Forward camera: normals from depth", spdlog::level::debug);
            sycl::event event = submitCameraNormalsFromDepth(
                pkg.queue, pkg.sensors[cameraIndex], settings.normalFromDepthUseMeanDepth);
            waitForForwardKernelTiming(event);
            timer.stop();
        }
        if (settings.computeVisiblePrimitiveDiagnostics) {
            launchVisibleSlabSearch(pkg, cameraIndex);
        }
    }

}
