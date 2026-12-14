#pragma once

#include "PathTransport.h"

namespace Pale {
    // A punctual source has a single incident direction. Its contribution
    // must not enter the finite-area selection PDF or be downweighted by MIS.
    struct PunctualSample {
        float3 wi{}, irradiance{};
        float distance{};
    };

    inline PunctualSample samplePunctual(const pbr::Light& light, float3 position) {
        const float3 direction{light.direction[0], light.direction[1], light.direction[2]};
        const float3 color{light.color[0], light.color[1], light.color[2]};
        if (light.type == pbr::LightType::Directional)
            return {-direction, color * light.intensity, std::numeric_limits<float>::infinity()};
        const auto delta = float3{light.position[0], light.position[1], light.position[2]} - position;
        const float d2 = dot(delta, delta);
        if (!(d2 > 1.e-12f)) return {};
        const float distance = sycl::sqrt(d2);
        const auto wi = delta / distance;
        float scale = light.intensity / d2;
        if (light.range > 0.f) {
            const float ratio = d2 / (light.range * light.range);
            scale *= sycl::fmax(0.f, 1.f - ratio * ratio);
        }
        if (light.type == pbr::LightType::Spot) {
            const float outer = sycl::cos(light.outerConeAngle);
            const float width = sycl::fmax(1.e-7f, sycl::cos(light.innerConeAngle) - outer);
            const float falloff = sycl::clamp((dot(-wi, direction) - outer) / width, 0.f, 1.f);
            scale *= falloff * falloff;
        }
        return {wi, color * scale, distance};
    }

    // Point lights have no endpoint geometry. Stop at the lamp or escape to
    // infinity, accumulating the same surfel and alpha coverage as the camera.
    template <bool countQueries>
    [[gnu::noinline]] inline float pbrVisibility(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                                Ray ray, float distance) {
        float transmission = 1.f;
        forward_path::walkLayers<countQueries>(
            scene, settings, ray,
            [&](const PointCloudLocalLayer& layer, uint32_t) {
                if (layer.hitCount && dot(layer.hits[0].hitPositionW - ray.origin, ray.direction) >= distance)
                    return true;
                transmission *= layer.transmission;
                return transmission <= 0.f;
            },
            [&](const WorldHit& hit) {
                if (hit.t >= distance) return true;
                transmission *= 1.f - hit.alphaGeom;
                return transmission <= 0.f;
            }, nullptr, kInvalidIndex, {}, 0, false, false);
        return transmission;
    }

    template <bool countQueries = true, class EvaluateBrdf>
    inline float3 estimatePbrLights(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                    float3 position, float3 normal, float eps, EvaluateBrdf evaluateBrdf,
                                    float3 shadowNormal = {}) {
        float3 radiance{};
        if (dot(shadowNormal, shadowNormal) == 0.f) shadowNormal = normal;
        for (uint32_t i = 0; i < scene.pbrLightCount; ++i) {
            const auto& light = scene.pbrLights[i];
            const auto sample = samplePunctual(light, position);
            const float cosine = dot(normal, sample.wi);
            if (cosine * dot(shadowNormal, sample.wi) <= 0.f ||
                !(forward_path::peak(sample.irradiance) > 0.f)) continue;
            const auto brdf = evaluateBrdf(sample.wi);
            if (!(forward_path::peak(brdf) > 0.f)) continue;
            const auto origin = position + (cosine > 0.f ? eps : -eps) * shadowNormal;
            Ray ray{origin, sample.wi};
            float distance = sample.distance;
            if (light.type != pbr::LightType::Directional) {
                const auto segment = float3{light.position[0], light.position[1], light.position[2]} - origin;
                distance = length(segment);
                if (!(distance > RayEpsilon)) continue;
                ray.direction = segment / distance;
            }
            const float tau = pbrVisibility<countQueries>(scene, settings, ray, distance);
            radiance += brdf * sample.irradiance * (sycl::fabs(cosine) * tau);
        }
        return radiance;
    }

    inline float3 pbrEnvironmentRadiance(const GPUSceneBuffers& scene, float3 wi) {
        if (!(scene.pbrEnvironmentIntensity > 0.f)) return {};
        const int w = int(scene.pbrEnvironmentWidth), h = int(scene.pbrEnvironmentHeight);
        if (!scene.pbrEnvironment || !w || !h) return float3{scene.pbrEnvironmentIntensity};
        // Z-up equirectangular map. Bilinear taps repeat in longitude only.
        const float u = .5f + sycl::atan2(wi.y(), wi.x()) * (.5f * M_1_PIf);
        const float v = sycl::acos(sycl::clamp(wi.z(), -1.f, 1.f)) * M_1_PIf;
        const float x = u * float(w) - .5f, y = sycl::clamp(v * float(h) - .5f, 0.f, float(h - 1));
        const int ix = int(sycl::floor(x)), iy = int(y);
        const float tx = x - float(ix), ty = y - float(iy);
        const auto row = [&](int j) {
            const auto* p = scene.pbrEnvironment + size_t(j) * w;
            return (1.f - tx) * p[(ix + w) % w] + tx * p[(ix + 1) % w];
        };
        return ((1.f - ty) * row(iy) + ty * row(sycl::min(iy + 1, h - 1))) * scene.pbrEnvironmentIntensity;
    }

    // Direct and gathered hybrid previews need their own sample of the
    // environment. The full path tracer evaluates it when a BSDF ray escapes.
    inline float3 estimatePbrEnvironment(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                         float3 position, float eps, const forward_path::Material& material,
                                         uint32_t pixel, float3 shadowNormal = {}) {
        if (!(scene.pbrEnvironmentIntensity > 0.f) || !settings.emitterSamples || !settings.pathSamples)
            return {};
        const uint32_t samples = settings.emitterSamples;
        if (dot(shadowNormal, shadowNormal) == 0.f) shadowNormal = material.n;
        float3 radiance{};
        for (uint32_t s = 0; s < settings.pathSamples; ++s) {
            rng::Xorshift128 rng(rng::makeSeed(settings.seed, pixel, kInvalidIndex, rng::kStreamDirectLight,
                                              settings.pathSampleOffset + s));
            for (uint32_t j = 0; j < samples; ++j) {
                const auto scatter = forward_path::sample(material, rng, {});
                if (!(forward_path::peak(scatter.weight) > 0.f)) continue;
                const auto wi = normalize(scatter.wi);
                const float cosine = dot(wi, shadowNormal);
                if (cosine * dot(wi, material.n) <= 0.f) continue;
                const auto origin = position + (cosine > 0.f ? eps : -eps) * shadowNormal;
                const float tau = pbrVisibility<true>(scene, settings, {origin, wi},
                                                      std::numeric_limits<float>::infinity());
                radiance += scatter.weight * pbrEnvironmentRadiance(scene, wi) * tau;
            }
        }
        const float occlusion = material.mesh ? material.mesh->occlusion : 1.f;
        return radiance * (occlusion / (float(samples) * float(settings.pathSamples)));
    }
}
