#pragma once
#include "PathTransport.h"

namespace Pale {
    inline float cameraLightPropagation(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                        float3 position, float3 shadowNormal, uint32_t lightIndex,
                                        const AreaLightSample& light, float eps, uint32_t* occluderHits,
                                        size_t pointCount, float* occluderScore, float receiverWeight) {
        if (settings.integratorKind != IntegratorKind::hybrid)
            return traceShadowTransmissionToPoint(scene, settings, position, shadowNormal, light.positionW,
                                                  eps, occluderHits, pointCount, occluderScore,
                                                  receiverWeight, light.surface.primitiveIndex,
                                                  scene.lights[lightIndex].transformIndex);
        Ray ray;
        if (makeEmitterShadowRay(position, shadowNormal, light.positionW, eps, ray) == 0.f)
            return 0.f;
        float prefix = 1.f;
        const auto connection = forward_path::connectLight(
            scene, settings, ray, lightIndex, light,
            [&](const PointCloudLocalLayer& layer, uint32_t, uint32_t endpoint, float weight) {
                if (occluderHits || occluderScore) {
                    for (uint32_t j = 0; j < layer.hitCount; ++j) {
                        const auto id = layer.hits[j].primitiveIndex;
                        if (j == endpoint || id >= pointCount)
                            continue;
                        if (occluderHits)
                            incrementPrimalActivityCounter(occluderHits[id]);
                        if (occluderScore)
                            accumulatePrimalActivityScore(occluderScore[id],
                                                          receiverWeight * prefix * layer.weight[j]);
                    }
                }
                prefix *= weight;
            });
        return connection.weight();
    }

    inline float3 estimateDirectAreaLights(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                           uint32_t pixel, const float3& position, const float3& normal,
                                           const float3& diffuseAlbedo, float eps = RayEpsilon,
                                           uint32_t* occluderHits = nullptr, size_t pointCount = 0,
                                           float* occluderScore = nullptr, float receiverWeight = 1.0f,
                                           const Point* surfel = nullptr,
                                           const float3& outgoing = float3{0.0f},
                                           SurfelBrdfMaterialDerivatives* material = nullptr) {
        float3 radiance{0.0f};
        if (material)
            *material = {};
        const CameraLightSamples samples(settings);
        for (uint32_t l = 0; l < scene.lightCount; ++l) {
            for (uint32_t j = 0; j < samples.count; ++j) {
                const auto sample = samples.sample(scene, settings, pixel, l, j);
                if (!sample.valid)
                    continue;
                const auto delta = sample.positionW - position;
                const float d2 = dot(delta, delta);
                if (d2 <= 1.0e-12f)
                    continue;
                const auto wi = delta / sycl::sqrt(d2);
                const float cosX = dot(normal, wi), cosY = dot(sample.normalW, -wi);
                if (cosX <= 0 || cosY <= 0)
                    continue;
                const float tau =
                    cameraLightPropagation(scene, settings, position, normal, l, sample, eps, occluderHits,
                                           pointCount, occluderScore, receiverWeight / samples.count);
                const auto incident = sample.radianceOverPdf * (tau * cosX * cosY / (d2 * samples.count));
                SurfelBrdfMaterialDerivatives derivatives{};
                const auto brdf =
                    surfel ? evaluateSurfelBrdf(settings.stableGgx, settings.surfelBrdfKind, *surfel, normal,
                                                wi, outgoing, material ? &derivatives : nullptr)
                           : diffuseAlbedo * M_1_PIf;
                radiance += incident * brdf;
                if (material) {
                    material->baseColor += derivatives.baseColor * incident;
                    material->roughness += derivatives.roughness * incident;
                    material->metalness += derivatives.metalness * incident;
                }
            }
        }
        return radiance;
    }

    inline float3 estimateDirectSurfelAreaLights(const GPUSceneBuffers& scene,
                                                 const PathTracerSettings& settings, uint32_t pixel,
                                                 const float3& position, const float3& normal,
                                                 const Point& surfel, const float3& outgoing,
                                                 float eps = RayEpsilon, uint32_t* occluderHits = nullptr,
                                                 size_t pointCount = 0, float* occluderScore = nullptr,
                                                 float receiverWeight = 1.0f,
                                                 SurfelBrdfMaterialDerivatives* material = nullptr) {
        return estimateDirectAreaLights(scene, settings, pixel, position, normal, surfel.albedo, eps,
                                        occluderHits, pointCount, occluderScore, receiverWeight, &surfel,
                                        outgoing, material);
    }

} // namespace Pale
