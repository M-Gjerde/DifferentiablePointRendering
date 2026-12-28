//
// Created by magnus on 9/12/25.
//
#include "PrimalKernels.h"
#include "CameraDirectLighting.h"
#include "CameraLayerRecord.h"
#include "CameraPixelList.h"
#include "FrontDepth.h"
#include "SelectedLayerDepth.h"
#include "KernelHelpers.h"
#include "SharedHeightForward.h"
#include "Core/ScopedTimer.h"
#include <cmath>
#include <stdexcept>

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
            FrontDepth frontDepth;
            uint32_t medianPrimitiveIndex = kInvalidIndex;
            float3 medianWorldPosition{0.0f};
            bool keepTracing = false;
        };

        struct CameraGatherProfile {
            uint64_t pointHitQueries = 0u;
            uint64_t pointHitCandidates = 0u;
            uint64_t localLayers = 0u;
            uint64_t localLayerHits = 0u;
            uint64_t fullLocalLayers = 0u;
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
            uint32_t viewportId = kInvalidIndex;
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
            uint32_t instanceIndex,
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
            const float depth = dot(regularizerHit.position() - camera.pos, camera.forward);
            if (depth <= 0.0f) {
                return true;
            }
            if (alpha <= kAlphaEpsilon) {
                return true;
            }

            const float compositeWeight = surface.transmittance * alpha;
            surface.weight += compositeWeight;
            surface.weightedDepth += compositeWeight * depth;
            if (inputs.sensor.frontDepthBuffer) surface.frontDepth.observe(surface.weight, depth);

            if (!surface.medianFound) {
                // Retain the last valid candidate for the optional transparent-ray
                // fallback and the existing hit-budget fallback.
                surface.medianDepth = depth;
                surface.medianWorldPosition = regularizerHit.position();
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

            // Clay occlusion compares this normal to world-space offsets, even
            // when the entire cloud has been rotated or scaled in the viewer.
            const auto* transform = settings.meshDisplay == pbr::Display::Clay
                ? &scene.transforms[scene.instances[instanceIndex].transformIndex] : nullptr;
            float3 orientedNormalW = normalize(surfelChartNormal(surfel, transform));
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
            const float3 anchorPositionW = localLayer.hits[0].position();
            auto &surface = pixel.surface;

            const float inverseMemberCount = 1.0f / static_cast<float>(localLayer.hitCount);
            if (sensor.intraSlabRayDepthBuffer != nullptr) {
                // Relative world-space ray depths avoid cancellation far from the camera.
                // Every member has equal influence; no opacity or normal-angle weights.
                float meanDepthOffset = 0.0f;
                for (uint32_t i = 0u; i < localLayer.hitCount; ++i) {
                    meanDepthOffset += dot(
                        localLayer.hits[i].position() - anchorPositionW, originalRay.direction);
                }
                meanDepthOffset *= inverseMemberCount;
                float rayDepthLoss = 0.0f;
                for (uint32_t i = 0u; i < localLayer.hitCount; ++i) {
                    const float depthOffset = dot(
                        localLayer.hits[i].position() - anchorPositionW, originalRay.direction);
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
                        localHit.position(),
                        normalW,
                        surfel, -layerRay.direction,
                        localLayer.directLightEpsilon[localHitIndex],
                        primalActivityStats.shadowOccluderHitCount,
                        primalActivityStats.numPoints,
                        primalActivityStats.shadowOccluderScore,
                        compositeWeight);
                } else if (settings.integratorKind != IntegratorKind::hybrid ||
                           !traceHybridPrimaryLighting(settings, surfel, settings.surfelBrdfKind)) {
                    // Area connections are shared by the slab below. Punctual
                    // and environment connections still use each member's BSDF.
                    directRadiance = cameraPbrLighting(scene, settings, inputs.pixelIndex,
                        localHit.position(), normalW, surfel.albedo, localLayer.directLightEpsilon[localHitIndex],
                        &surfel, -layerRay.direction);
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

        template<bool SharedLighting, bool ProfileCounters, bool CoverageOnly>
        inline void renderPointLocalLayer(
            const CameraGatherInputs &inputs,
            const PointCloudLocalLayer &localLayer,
            const Ray &layerRay,
            uint32_t instanceIndex,
            CameraGatherPixel &pixel) {
            if constexpr (ProfileCounters) {
                pixel.profile.localLayers += 1u;
                pixel.profile.localLayerHits += localLayer.hitCount;
                pixel.profile.fullLocalLayers += localLayer.hitCount == inputs.maxLocalSurfelHits;
                pixel.profile.objectProfileHits += localLayer.hitCount;
            }
            if (localLayer.hitCount == 0u) {
                return;
            }

            auto &rendering = pixel.rendering;
            if (inputs.sensor.meshInstanceIndexBuffer && pixel.viewportId == kInvalidIndex &&
                rendering.transmittance > 0.f) {
                // The first contributing surface owns the click. Within one
                // overlapping slab choose its strongest positive contributor.
                float best = 0.f;
                for (uint32_t i = 0; i < localLayer.hitCount; ++i) {
                    if (localLayer.weight[i] > best) {
                        pixel.viewportId = viewportSurfelBit | localLayer.hits[i].primitiveIndex;
                        best = localLayer.weight[i];
                    }
                }
            }
            recordCameraSlabActivity(
                inputs.primalActivityStats, localLayer, inputs.scene.pointCount, rendering.transmittance);

            const bool computeSlabDepthDiagnostics = inputs.settings.computeSurfaceDiagnostics &&
                    inputs.sensor.computeIntraSlabDepth && localLayer.hitCount > 1u;
            const Transform* chartTransform = &inputs.scene.transforms[inputs.scene.instances[instanceIndex].transformIndex];
            if (computeSlabDepthDiagnostics) {
                const auto slabConsensus = computePointCloudLocalLayerConsensus(localLayer, pixel.originalRay, inputs.scene);
                accumulateSlabDepthDiagnostics(inputs, localLayer, slabConsensus, pixel);
            }

            const auto mode = inputs.settings.meshDisplay;
            if (mode != pbr::Display::Rendered && !pbr::requiresMesh(mode)) {
                for (uint32_t i = 0; i < localLayer.hitCount; ++i) {
                    if (localLayer.weight[i] <= 0.f) continue;
                    const auto& point = inputs.scene.points[localLayer.hits[i].primitiveIndex];
                    // Keep light markers gold in studio previews. Material views
                    // use the same world normals and color mapping as triangles.
                    float3 color{1.f, .78f, .34f};
                    if (!point.isEmissive() || !pbr::usesStudioShading(mode)) {
                        MeshSurface surface;
                        surface.normal = normalize(surfelChartNormal(point, chartTransform));
                        if (dot(surface.normal, layerRay.direction) > 0.f) surface.normal = -surface.normal;
                        surface.baseColor = point.albedo;
                        surface.roughness = point.roughness;
                        surface.metallic = point.metalness;
                        if (mode == pbr::Display::Emission && point.isEmissive())
                            surface.emission = projectEmission(inputs.settings.emitterResponse, point.emission);
                        color = meshDiagnostic(surface, surface.normal, {}, mode, inputs.sensor.camera);
                    }
                    rendering.radiance += rendering.transmittance * localLayer.weight[i] * color;
                }
            } else if constexpr (CoverageOnly) {
                // Paths own RGB. Only the denoiser needs per-member attributes.
                if (inputs.sensor.denoiseGuides) {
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
                }
            } else {
                accumulateSlabMemberRadiance<SharedLighting, ProfileCounters>(inputs, localLayer, layerRay, chartTransform, pixel);
                if constexpr (SharedLighting) {
                    const auto slabConsensus = computePointCloudLocalLayerConsensus(
                        localLayer, pixel.originalRay, inputs.scene, chartTransform);
                    const float3 sharedSlabPositionW =
                            slabConsensus.valid != 0u ? slabConsensus.pointW : localLayer.hits[0].position();
                    accumulateSharedSlabDirectLighting<ProfileCounters>(
                        inputs, localLayer, layerRay, sharedSlabPositionW, chartTransform, pixel);
                }
            }

            rendering.weight += rendering.transmittance * localLayer.opacity;
            rendering.transmittance *= localLayer.transmission;
        }

        // A geometric miss needs just the per-pixel marker. Keep every geometric
        // hit active, even at zero opacity or when the record arena is full.
        struct CameraPrefixWriter {
            PrimaryHitRecord* next = nullptr;
            uint32_t remaining = 0;

            void begin(const CameraGatherInputs& inputs, PrimaryHitCache cache) {
                if (!cache.instances) return;
                const uint32_t pixels = inputs.sensor.width * inputs.sensor.height;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    cursor(*CameraPixelList(cache, pixels).count);
                constexpr auto stride = PrimaryHitRecord::recordsPerActiveRay;
                // Count rays so even a large raster cannot wrap the record cursor.
                const auto slot = cursor.fetch_add(1u);
                if (slot >= cache.recordCapacity / stride) {
                    cache.instances[inputs.pixelIndex] = PrimaryHitRecord::resumeTraversal;
                    return;
                }
                cache.instances[inputs.pixelIndex] = slot * stride;
                next = cache.records + slot * stride;
                remaining = stride;
                next->payload.slab = {PrimaryHitRecord::resumeTraversal};
            }

            void append(uint32_t instance, float anchor, const PointCloudLocalLayer& layer) {
                if (!next) return;
                const auto count = 1u + layer.hitCount;
                // Transport advances past both the anchor and the last member.
                // Keep the preceding resume marker if that would change this ray.
                if (!layer.hitCount || layer.furthestT < anchor || count >= remaining) {
                    next = nullptr;
                    return;
                }
                writeCameraSlab(next, instance, anchor, layer);
                next += count;
                remaining -= count;
                // The independent replay draw can continue past a fully opaque
                // slab. Only a proven end of geometry may replace this marker.
                next->payload.slab = {PrimaryHitRecord::resumeTraversal};
            }

            void miss() const {
                if (!next) return;
                next->payload.slab = {kInvalidIndex};
                // Publish completeness only after all slabs fit. Neither the
                // event limit nor an opaque slab alone proves a geometric miss.
                const auto span = PrimaryHitRecord::recordsPerActiveRay - remaining;
                if (span) (next - span)->payload.slab.completeSpan = span;
            }
        };

        template<bool SharedLighting, bool ProfileCounters, bool CoverageOnly>
        inline void traceBatchedCameraSlabs(const CameraGatherInputs &inputs, CameraGatherPixel &pixel,
                                            PrimaryHitCache cache) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const uint32_t maxSplatEventsPerRay = inputs.maxSplatEventsPerRay;
            const uint32_t pointHitBatchSize = inputs.pointHitBatchSize;
            const uint32_t pointHitBatchLookaheadCapacity = inputs.pointHitBatchLookaheadCapacity;
            auto &rendering = pixel.rendering;
            auto &surface = pixel.surface;
            auto &profile = pixel.profile;
            Ray renderingRay = pixel.originalRay;
            CameraPrefixWriter prefix;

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
                    prefix.miss();
                    if constexpr (ProfileCounters) {
                        profile.stoppedByNoHit = true;
                    }
                    break;
                }

                if (traversalIndex == 0u) prefix.begin(inputs, cache);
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
                        settings.rendererDebugLocalLayerDepth, &scene.transforms[scene.instances[pointInstanceIndex].transformIndex]);

                    // Store the assembled slab, including any members spanning
                    // the core batch boundary, before advancing the cursor.
                    prefix.append(pointInstanceIndex, anchorHit.tWorld, localLayer);
                    renderPointLocalLayer<SharedLighting, ProfileCounters, CoverageOnly>(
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

                        surface.keepTracing = accumulateRegularizerHit<ProfileCounters>(
                            inputs, pointHit, pointInstanceIndex, pixel);
                        ++surface.hitCount;
                        if (!surface.keepTracing) {
                            break;
                        }
                    }
                }

                const bool consumedAllFetchedHits = hitCursor >= hitCount;
                if (consumedAllFetchedHits && hitCount < pointHitBatchLookaheadCapacity)
                    prefix.miss();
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

        template<bool ProfileCounters, bool CoverageOnly>
        inline void renderCameraMeshHit(const CameraGatherInputs& inputs, const WorldHit& hit,
                                        const InstanceRecord& instance, CameraGatherPixel& pixel) {
            const auto& scene = inputs.scene;
            const auto& settings = inputs.settings;
            auto& rendering = pixel.rendering;
            // Use the exact same coverage test as the BVH and stochastic
            // continuation, even if a coarser mip was used for the color.
            const float weight = rendering.transmittance * hit.alphaGeom;
            if (inputs.sensor.meshInstanceIndexBuffer && weight > 0.f && pixel.viewportId == kInvalidIndex)
                pixel.viewportId = hit.instanceIndex;
            rendering.weight += weight;
            rendering.transmittance *= 1.f - hit.alphaGeom;
            if constexpr (ProfileCounters) {
                ++pixel.profile.meshHits;
                pixel.profile.stoppedByOpacity = rendering.transmittance <= 0.f;
            }
            if constexpr (CoverageOnly) {
                if (!inputs.sensor.denoiseGuides && !pixel.surface.keepTracing) return;
            }

            const auto& camera = inputs.sensor.camera;
            const float3 wo = -pixel.originalRay.direction;
            const bool front = dot(hit.geometricNormalW, wo) >= 0.f;
            const float3 geometric = front ? hit.geometricNormalW : -hit.geometricNormalW;
            const auto& binding = scene.materials[instance.materialIndex];
            const bool textured = meshPbrIndex(scene, instance.materialIndex) != kInvalidIndex;
            MeshSurface surface;
            const auto mode = settings.meshDisplay;
            const bool vertexOnly = pbr::usesStudioShading(mode) || mode == pbr::Display::GeometricNormal ||
                                    (!textured && mode == pbr::Display::Normal);
            if (vertexOnly) {
                surface.normal = meshVertexNormal(scene, instance, scene.triangles[hit.primitiveIndex],
                                                  hit.barycentric, geometric);
            } else if (textured) {
                const float footprint = forward_path::meshPixelFootprint(camera, hit.hitPositionW);
                surface = evaluateMeshSurface(scene, instance, hit.primitiveIndex,
                                              hit.barycentric, hit.geometricNormalW, footprint);
                forward_path::orientMeshSurface(surface, hit.geometricNormalW, wo);
            } else {
                surface.normal = geometric;
                surface.baseColor = float3{sycl::clamp(binding.baseColor.v, 0.f, 1.f)};
                if (mode == pbr::Display::Emission && binding.isEmissive())
                    surface.emission = meshEmitterRadiance(scene, instance);
            }

            if ((textured || mode != pbr::Display::Rendered) && pixel.surface.keepTracing) {
                auto& s = pixel.surface;
                const float depth = dot(hit.hitPositionW - camera.pos, camera.forward);
                const float coverage = s.transmittance * hit.alphaGeom;
                s.weight += coverage;
                s.weightedDepth += coverage * depth;
                if (inputs.sensor.frontDepthBuffer) s.frontDepth.observe(s.weight, depth);
                s.weightedNormal += coverage * surface.normal;
                if (!s.medianFound) {
                    s.medianDepth = depth;
                    s.medianWorldPosition = hit.hitPositionW;
                    s.medianPrimitiveIndex = kInvalidIndex; // not a surfel ID
                    s.medianFound = s.weight >= settings.medianDepthThreshold;
                }
                s.transmittance *= 1.f - hit.alphaGeom;
                ++s.hitCount;
                s.keepTracing = s.transmittance > kAlphaEpsilon;
            }
            if (mode != pbr::Display::Rendered) {
                rendering.radiance += weight * meshDiagnostic(surface, geometric, hit.barycentric, mode, camera);
                return;
            }
            if constexpr (CoverageOnly) {
                if (!inputs.sensor.denoiseGuides) return;
                const bool emissive = textured ? forward_path::peak(surface.emission) > 0.f
                                               : binding.isEmissive() && (instance.twoSided || front);
                const auto albedo = (textured ? emissive : binding.isEmissive()) ? float3{1.f} : surface.baseColor;
                pixel.guides.albedo += float4{albedo, emissive ? 1.f : 0.f} * weight;
                pixel.guides.normal += float4{surface.normal, 0.f} * weight;
                return;
            }
            if (!textured && binding.isEmissive()) {
                if ((front || instance.twoSided) && settings.includesScatteringOrder(0u))
                    rendering.radiance += weight * meshEmitterRadiance(scene, instance);
                return;
            }
            if (textured && settings.includesScatteringOrder(0u)) {
                if (surface.unlit) rendering.radiance += weight * surface.baseColor;
                else if (front || instance.twoSided) rendering.radiance += weight * surface.emission;
            }
            if (surface.unlit || !settings.emitterSamples || !settings.includesScatteringOrder(1u)) return;
            const auto point = forward_path::meshBsdfPoint(surface);
            if (textured && settings.integratorKind == IntegratorKind::hybrid &&
                traceHybridPrimaryLighting(settings, point, SurfelBrdfKind::Ggx)) return;

            if constexpr (ProfileCounters) {
                ++pixel.profile.directLightCalls;
                pixel.profile.directLightLightVisits += scene.lightCount;
            }
            const forward_path::Material bsdf(point, SurfelBrdfKind::Ggx, surface.normal, wo,
                                              front ? point.ior : 1.f / point.ior, &surface);
            const float eps = textured ? bsdf.rayOffset(true, inputs.localLayerDepthEpsilon)
                                       : inputs.localLayerDepthEpsilon;
            // Keep a single area-shadow traversal in the compiled mesh gather.
            auto radiance = estimateDirectAreaLights(scene, settings, inputs.pixelIndex, hit.hitPositionW,
                surface.normal, binding.baseColor, eps, nullptr, 0, nullptr, weight, nullptr, wo,
                textured ? &bsdf : nullptr, geometric);
            if (textured) {
                radiance += estimatePbrLights(scene, settings, hit.hitPositionW, surface.normal, eps, [&](float3 wi) {
                    if (dot(wi, geometric) <= 0.f || dot(wi, surface.normal) <= 0.f) return float3{};
                    return forward_path::meshOpaqueReflection(bsdf, wi);
                }, geometric);
                radiance += estimatePbrEnvironment(scene, settings, hit.hitPositionW, eps, bsdf, inputs.pixelIndex, geometric);
            }
            rendering.radiance += weight * radiance;
        }

        template <bool SharedLighting, bool ProfileCounters, bool CoverageOnly>
        inline void traceCameraScene(const CameraGatherInputs& inputs, CameraGatherPixel& pixel,
                                     PrimaryHitCache cache) {
            const auto &scene = inputs.scene;
            const auto &settings = inputs.settings;
            const uint32_t maxSplatEventsPerRay = inputs.maxSplatEventsPerRay;
            auto &rendering = pixel.rendering;
            auto &surface = pixel.surface;
            auto &profile = pixel.profile;
            Ray renderingRay = pixel.originalRay;
            CameraPrefixWriter prefix;

            for (uint32_t traversalIndex = 0u; traversalIndex < maxSplatEventsPerRay; ++traversalIndex) {
                WorldHit worldHit{};
                if constexpr (ProfileCounters) {
                    profile.pointHitQueries += 1u;
                }
                intersectScene(renderingRay, &worldHit, scene);
                if (!worldHit.hit) {
                    prefix.miss();
                    if constexpr (ProfileCounters) {
                        profile.stoppedByNoHit = true;
                    }
                    break;
                }
                if (traversalIndex == 0u) prefix.begin(inputs, cache);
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
                        settings.rendererDebugLocalLayerDepth, true);
                    prefix.append(worldHit.instanceIndex, worldHit.t, localLayer);
                    if constexpr (ProfileCounters) {
                        profile.pointHitCandidates += localLayer.hitCount;
                    }
                    if (surface.keepTracing) {
                        for (uint32_t localHitIndex = 0u;
                             localHitIndex < localLayer.hitCount && surface.hitCount < maxSplatEventsPerRay;
                             ++localHitIndex) {
                            surface.keepTracing = accumulateRegularizerHit<ProfileCounters>(
                                inputs, localLayer.hits[localHitIndex], worldHit.instanceIndex, pixel);
                            ++surface.hitCount;
                            if (!surface.keepTracing) {
                                break;
                            }
                        }
                    }
                    renderPointLocalLayer<SharedLighting, ProfileCounters, CoverageOnly>(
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
                    // A cached mesh record terminates the primary traversal.
                    // Blended hits can reveal more geometry and must be sampled
                    // afresh by each path.
                    if (worldHit.alphaGeom < 1.f) prefix.next = nullptr;
                    if (prefix.next) {
                        const auto p = worldHit.hitPositionW, n = worldHit.geometricNormalW;
                        prefix.next->payload.mesh = {worldHit.instanceIndex, PrimaryHitRecord::meshTag,
                            worldHit.primitiveIndex, worldHit.t, worldHit.barycentric.x(), worldHit.barycentric.y(),
                            p.x(), p.y(), p.z(), n.x(), n.y(), n.z()};
                    }
                    renderCameraMeshHit<ProfileCounters, CoverageOnly>(inputs, worldHit, instance, pixel);
                    if (rendering.transmittance <= 0.f) break;
                    advanceRayPast(renderingRay, worldHit.t, RayEpsilon);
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
            if (sensor.meshInstanceIndexBuffer)
                sensor.meshInstanceIndexBuffer[pixelIndex] = pixel.viewportId;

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
            if (sensor.frontDepthBuffer)
                sensor.frontDepthBuffer[pixelIndex] = surface.frontDepth.resolve(surface.weight);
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
            addRenderProfileCounter(&counters->forwardGatherFullLocalLayers, profile.fullLocalLayers);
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

        template <bool SharedLighting, bool ProfileCounters, bool CoverageOnly, bool BatchedTraversal>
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

            if (cache.instances) cache.instances[pixelIndex] = kInvalidIndex;
            if constexpr (BatchedTraversal) {
                traceBatchedCameraSlabs<SharedLighting, ProfileCounters, CoverageOnly>(inputs, pixel, cache);
            } else {
                traceCameraScene<SharedLighting, ProfileCounters, CoverageOnly>(inputs, pixel, cache);
            }
            if constexpr (CoverageOnly) {
                if (sensor.denoiseGuides) sensor.denoiseGuides[pixelIndex] = pixel.guides;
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
    template<bool SharedLighting, bool ProfileCounters, bool CoverageOnly, bool BatchedTraversal>
    struct CameraRgbGatherKernel {
        const CameraGatherArguments* args;

        void operator()(sycl::id<1> tid) const {
            const auto pixel = cameraPixelIndex(tid[0], args->sensor.width, args->sensor.height);
            renderCameraGatherPixel<SharedLighting, ProfileCounters, CoverageOnly, BatchedTraversal>(
                args->scene, args->settings, args->sensor, args->activity, pixel, args->cache);
        }
    };

    // AdaptiveCpp specializes on pointer alignment, including null vs. allocated.
    // Keep that specialization in this tiny upload kernel, so adding a texture,
    // caching primary hits or enabling guides does not recompile the traversal.
    static void uploadCameraArguments(sycl::queue& queue, CameraGatherArguments* args,
                                      const CameraGatherArguments& values) {
        if (!args) throw std::invalid_argument("Camera gather needs device argument storage");
        queue.single_task([=] { *args = values; });
    }

    template<bool SharedLighting, bool ProfileCounters, bool CoverageOnly>
    static sycl::event submitCameraGather(sycl::queue& queue, const GPUSceneBuffers& scene,
                                         const PathTracerSettings& settings, const SensorGPU& sensor,
                                         const PrimalActivityStats& activity, PrimaryHitCache cache,
                                         CameraGatherArguments* args) {
        uploadCameraArguments(queue, args, {scene, settings, sensor, activity, cache});
        const sycl::range<1> pixels(size_t(sensor.width) * sensor.height);
        // The TLAS has one leaf per instance. A sole point cloud and one TLAS
        // node identify the same scene as tryGetSinglePointCloudInstance().
        if (rendererDebugPointHitBatchSize(settings) > 1u && scene.triangleCount == 0u &&
            scene.tlasNodeCount == 1u && scene.soleCloudInstance != kInvalidIndex) {
            using Kernel = CameraRgbGatherKernel<SharedLighting, ProfileCounters, CoverageOnly, true>;
            return queue.parallel_for<Kernel>(pixels, Kernel{args});
        }
        using Kernel = CameraRgbGatherKernel<SharedLighting, ProfileCounters, CoverageOnly, false>;
        return queue.parallel_for<Kernel>(pixels, Kernel{args});
    }

    // Changing the run-time sample count to zero still makes the device
    // compiler inline every direct-light shadow traversal. Use the same
    // coverage kernel with and without guides, keeping diagnostics and cache.
    static void submitCameraCoverage(sycl::queue& queue, const GPUSceneBuffers& scene,
                                     const PathTracerSettings& settings, const SensorGPU& sensor,
                                     CameraGatherArguments* args, const PrimalActivityStats& activity = {},
                                     PrimaryHitCache cache = {}) {
        if (scene.profileCounters && sensor.framebuffer)
            submitCameraGather<false, true, true>(queue, scene, settings, sensor, activity, cache, args);
        else
            submitCameraGather<false, false, true>(queue, scene, settings, sensor, activity, cache, args);
    }

    void submitCameraDenoiseGuides(sycl::queue& queue, const GPUSceneBuffers& scene,
                                   PathTracerSettings settings, CameraGPU camera, DenoiseGuides* output,
                                   CameraGatherArguments* arguments) {
        SensorGPU sensor{};
        sensor.camera = camera;
        sensor.width = camera.width;
        sensor.height = camera.height;
        sensor.denoiseGuides = output;
        settings.computeSurfaceDiagnostics = false;
        submitCameraCoverage(queue, scene, settings, sensor, arguments);
    }

    template<bool SharedLighting, bool ProfileCounters>
    static void launchCameraRgbGatherKernel(RenderPackage &pkg, uint32_t cameraIndex) {
        const auto &sensor = pkg.sensors[cameraIndex];

        ScopedTimer gatherTimer("Forward camera: RGB gather", spdlog::level::debug);
        sycl::event event = submitCameraGather<SharedLighting, ProfileCounters, false>(
            pkg.queue, pkg.scene, pkg.settings, sensor, pkg.primalActivityStats, pkg.primaryHits, pkg.cameraArguments);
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
                localLayerNormalCosineThreshold, settings.rendererDebugLocalLayerDepth);
            if (localLayer.hitCount == 0u) { break; }

            const LocalSurfelLayerHit &anchorHit = localLayer.hits[0];
            const float anchorSurfaceDepth = dot(anchorHit.position() - sensor.camera.pos, sensor.camera.forward);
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

    // Screen-space ambient occlusion for Clay only. The diagnostic gather
    // already provides world positions and normals, including for ortho views.
    static void shadeClayCreases(sycl::queue& queue, const SensorGPU& sensor) {
        const int width = sensor.width, height = sensor.height;
        const float radius = sycl::fmax(4.f, .035f * std::min(width, height));
        queue.parallel_for(sycl::range<1>(size_t(width) * height), [=](sycl::id<1> id) {
            const int i = int(id[0]);
            const auto center = sensor.medianWorldPositionBuffer[i];
            if (center.w() == 0.f) return;
            const float3 p{center.v};
            const float3 n = mesh_surface::unit(float3{sensor.visibleNormalBuffer[i].v}, float3{0.f});
            const float range = 2.f * radius * forward_path::meshPixelFootprint(sensor.camera, p);
            if (!(range > 0.f)) return;
            const float invRange2 = 1.f / (range * range);
            const int x = i % width, y = i / width;
            // A fixed golden-angle spiral keeps the preview stable. Reject
            // background and fade out distant surfaces across silhouettes.
            constexpr int samples = 32;
            float occlusion = 0.f;
            float2 dir{1.f, 0.f};
            for (int j = 0; j < samples; ++j) {
                const float r = 1.f + (radius - 1.f) * j / (samples - 1);
                const int u = x + int(sycl::round(dir.x() * r));
                const int v = y + int(sycl::round(dir.y() * r));
                dir = float2{-.737369f * dir.x() - .67549f * dir.y(), .67549f * dir.x() - .737369f * dir.y()};
                if (u < 0 || u >= width || v < 0 || v >= height) continue;
                const auto neighbor = sensor.medianWorldPositionBuffer[v * width + u];
                if (neighbor.w() == 0.f) continue;
                const float3 d = float3{neighbor.v} - p;
                const float d2 = dot(d, d);
                if (d2 > 0.f && d2 * invRange2 < 1.f)
                    occlusion += sycl::fmax(0.f, dot(n, d) * sycl::rsqrt(d2) - .06f) * (1.f - d2 * invRange2);
            }
            const float visibility = sycl::fmax(.18f, 1.f - 2.8f * occlusion / samples);
            auto& color = sensor.framebuffer[i];
            color = float4{float3{color.v} * visibility, color.w()};
        });
    }

    void launchCameraGatherKernel(RenderPackage &pkg, uint32_t cameraIndex, bool pathCoverage) {
        const auto &settings = pkg.settings;
        const auto& sensor = pkg.sensors[cameraIndex];
        if (settings.sharedHeightEnabled) {
            if (pathCoverage)
                uploadCameraArguments(pkg.queue, pkg.cameraArguments,
                                      {pkg.scene, settings, sensor, pkg.primalActivityStats, pkg.primaryHits});
            launchSharedHeightForward(pkg, cameraIndex);
            return;
        }

        if (pathCoverage || (sensor.denoiseGuides && settings.integratorKind == IntegratorKind::pathTracing)) {
            submitCameraCoverage(pkg.queue, pkg.scene, settings, sensor, pkg.cameraArguments,
                                 pkg.primalActivityStats, pkg.primaryHits);
        } else {
            launchCameraRgbGather(pkg, cameraIndex);
            if (sensor.denoiseGuides && settings.integratorKind == IntegratorKind::hybrid)
                submitCameraDenoiseGuides(pkg.queue, pkg.scene, settings, sensor.camera, sensor.denoiseGuides,
                                           pkg.cameraArguments);
        }

        if (settings.meshDisplay == pbr::Display::Clay && settings.computeSurfaceDiagnostics)
            shadeClayCreases(pkg.queue, sensor);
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
