#pragma once
#include "PathReplayScattering.h"

namespace Pale::replay {
    inline bool supportsShadowRim(const GPUSceneBuffers& scene, const PathTracerSettings& settings) {
        return settings.adjointShadowFootprintSamples && scene.pointCount && scene.tlasNodeCount;
    }

    // Sample a primitive from the instantiated BLAS. A child whose bounding
    // sphere overlaps the lamp cone is preferred. Both children keep support.
    struct LampCone {
        float3 origin, axis;
        float sine, cosine;
        float score(const BVHNode& node) const {
            const auto v = .5f * (node.aabbMin + node.aabbMax) - origin;
            const float radius = .5f * length(node.aabbMax - node.aabbMin);
            const float axial = dot(v, axis);
            const float side = length(v - axial * axis) * cosine - axial * sine;
            return (sine >= 1.f || (axial >= -radius && side <= radius)) ? 1.f : .03125f;
        }
    };

    struct ProjectedBounds {
        float3 origin;
        template <class Node> float score(const Node& node) const {
            const auto v = .5f * (node.aabbMin + node.aabbMax) - origin;
            const auto diagonal = node.aabbMax - node.aabbMin;
            const float radius2 = .25f * dot(diagonal, diagonal);
            return sycl::fmax(1.e-12f, radius2 / sycl::fmax(1.e-20f, radius2 + dot(v, v)));
        }
    };

    template <class Bounds, class Node>
    inline bool sampleLeft(const Bounds& bounds, const Node& left, const Node& right,
                           rng::Xorshift128& rng, double& inversePdf) {
        const float a = bounds.score(left), b = bounds.score(right);
        const float p = sycl::clamp(a / (a + b), .015625f, .984375f);
        const bool takeLeft = rng.nextFloat() < p;
        inversePdf /= takeLeft ? p : 1.f - p;
        return takeLeft;
    }

    template <class Bounds>
    inline uint32_t sampleShadowPrimitive(const GPUSceneBuffers& scene, uint32_t instance,
                                          const Bounds& bounds, rng::Xorshift128& rng, double& inversePdf) {
        const auto range = scene.blasRanges[scene.instances[instance].blasRangeIndex];
        const BVHNode* nodes = scene.blasNodes + range.firstNode;
        uint32_t i = 0;
        while (!nodes[i].isLeaf()) {
            const auto left = nodes[i].leftFirst;
            i = sampleLeft(bounds, nodes[left], nodes[left + 1], rng, inversePdf) ? left : left + 1;
        }
        const auto count = nodes[i].triCount;
        // Rejection removes the modulo bias for arbitrary leaf sizes.
        uint32_t draw;
        do {
            draw = rng.nextUint();
        } while (draw < (0u - count) % count);
        inversePdf *= count;
        return scene.pointPermutation[nodes[i].leftFirst + draw % count];
    }

    struct FootprintDraw {
        LocalSurfelLayerHit hit{};
        Ray ray{};
        uint32_t instance = kInvalidIndex;
        double weight = 0.; // sliding opacity derivative / PDF, including chart to solid angle
    };

    inline FootprintDraw sampleSlidingFootprint(const GPUSceneBuffers& scene, float3 start, rng::Xorshift128& rng,
                                                const GPULightRecord* lamp = nullptr) {
        FootprintDraw draw;
        double inversePdf = 1.;
        uint32_t i = 0;
        const ProjectedBounds worldBounds{start};
        while (!scene.tlasNodes[i].count) {
            const auto left = scene.tlasNodes[i].leftChild, right = scene.tlasNodes[i].rightChild;
            i = sampleLeft(worldBounds, scene.tlasNodes[left], scene.tlasNodes[right], rng, inversePdf)
                    ? left : right;
        }
        draw.instance = scene.tlasNodes[i].leftChild;
        const auto& instance = scene.instances[draw.instance];
        if (instance.geometryType != GeometryType::PointCloud || !scene.blasRanges[instance.blasRangeIndex].nodeCount)
            return draw;
        const auto& tf = scene.transforms[instance.transformIndex];
        const auto localStart = transformPoint(tf.worldToObject, start);
        const bool sameChart = lamp && lamp->lightType == LightType::Surfel && lamp->transformIndex == instance.transformIndex;
        uint32_t id;
        if (sameChart) {
            const auto& light = scene.points[lamp->primitiveIndex];
            const auto axis = light.position - localStart;
            const float d = length(axis);
            const float sine = d > 0.f ? sycl::fmin(1.f, sycl::fmax(light.scale.x(), light.scale.y()) / d) : 1.f;
            const LampCone cone{localStart, d > 0.f ? axis / d : float3{}, sine,
                                sycl::sqrt(sycl::fmax(0.f, 1.f - sine * sine))};
            id = sampleShadowPrimitive(scene, draw.instance, cone, rng, inversePdf);
            if (id == lamp->primitiveIndex)
                return draw; // its endpoint coordinates are fixed in the integral
        } else {
            id = sampleShadowPrimitive(scene, draw.instance, ProjectedBounds{localStart}, rng, inversePdf);
        }
        const auto& p = scene.points[id];
        const float k = 4.f * sycl::exp(p.beta);
        if (!(p.opacity > 0.f) || !sampleShadowRim(k))
            return draw;
        const float radial = rng.nextFloat();
        const float logTail = sycl::log(shadowRimWidth) + sycl::log1p(-radial) / k;
        const float radius = sycl::sqrt(-sycl::expm1(logTail)), angle = 2.f * M_PIf * rng.nextFloat();
        auto& hit = draw.hit;
        hit.primitiveIndex = id;
        hit.setUV({radius * sycl::cos(angle), radius * sycl::sin(angle)});
        const float rimMass = sycl::pow(shadowRimWidth, k);
        hit.alphaGeom = rimMass * (1.f - radial);
        const auto U = transformDisplacement(tf.objectToWorld, p.scale.x() * p.tanU);
        const auto V = transformDisplacement(tf.objectToWorld, p.scale.y() * p.tanV);
        hit.setPosition(transformPoint(tf.objectToWorld, p.position) + hit.uv().x() * U + hit.uv().y() * V);
        const auto edge = hit.position() - start;
        hit.tWorld = length(edge);
        if (!(hit.tWorld > RayEpsilon))
            return draw;
        draw.ray = {start, edge / hit.tWorld};
        const float projectedJacobian = dot(cross(U, V), draw.ray.direction);
        hit.emitterFrontFacing = emitterFacesRay(p, tf, draw.ray);
        draw.weight = (-2. * M_PIf * p.opacity * rimMass) * inversePdf *
                      (sycl::fabs(projectedJacobian) / (hit.tWorld * hit.tWorld));
        return draw;
    }

    inline float slidingMemberDerivative(const PointCloudLocalLayer& layer, uint32_t member, uint32_t id) {
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            if (i != member && layer.hits[i].primitiveIndex == id) {
                SlabWeightNormalization norm;
                if (member != kInvalidIndex && layer.hitCount > 1)
                    norm = computeSlabWeightNormalization(layer.alphaEff, layer.hitCount);
                return layerWeightDerivative(layer, member, i, norm);
            }
        }
        return 0.f;
    }

    // Differential of the sliding coordinates at the same fixed emitter UVs
    // as the ordinary light sample. Only the integration proposal changes.
    // Both the camera gather and the path sampler call this BVH walk. Keeping
    // one device implementation limits JIT code size for the replay kernel.
    [[gnu::noinline]] inline void shadowRimAdjoint(const GradientSink& sink, const PathTracerSettings& settings,
                                 const Material& m, float3 position, float3 shadowNormal, float eps,
                                 uint32_t lightIndex, float inverseCountPdf, const forward_path::DiffuseGuide& guide,
                                 bool useMis, float3 barValue, rng::Xorshift128& rng, float3& barPosition,
                                 float3& barShadowNormal) {
        if (barValue == float3{} || !supportsShadowRim(sink.scene, settings))
            return;
        const auto& scene = sink.scene;
        const auto& record = scene.lights[lightIndex];
        const auto& tf = scene.transforms[record.transformIndex];
        const auto* light = record.lightType == LightType::Surfel ? &scene.points[record.primitiveIndex] : nullptr;
        if (!light && !(record.totalAreaWorld > 0.f))
            return;
        const auto radiance = light ? projectEmission(settings.emitterResponse, light->emission)
                                    : record.radiance;
        if (radiance == float3{})
            return;
        float3 center{}, surfelNormal{};
        if (light) {
            center = transformPoint(tf.objectToWorld, light->position);
            const auto lampCross = (light->scale.x() * light->scale.y()) * surfelChartNormal(*light, &tf);
            const float lampJacobian = length(lampCross);
            if (!(lampJacobian > 0.f))
                return;
            surfelNormal = lampCross / lampJacobian;
        }
        // Transmission can require the offset on the back of the receiver.
        const int lastSide = useMis && m.point.alpha_t > 0.f ? -1 : 1;
        for (int side = 1; side >= lastSide; side -= 2) {
            const auto start = position + (float(side) * eps) * shadowNormal;
            for (uint32_t j = 0; j < settings.adjointShadowFootprintSamples; ++j) {
                const auto draw = sampleSlidingFootprint(scene, start, rng, &record);
                if (draw.weight == 0.)
                    continue;
                const auto& ray = draw.ray;
                AreaLightSample target{};
                if (light) {
                    const float cosine = dot(surfelNormal, -ray.direction);
                    if (cosine == 0.f)
                        continue;
                    const float t = dot(surfelNormal, start - center) / cosine;
                    if (!(t > RayEpsilon))
                        continue;
                    target.positionW = start + t * ray.direction;
                    target.normalW = surfelNormal;
                    target.minEmissionCosine = light->minEmissionCosine;
                    target.uv = phiInverse(transformPoint(tf.worldToObject, target.positionW), *light);
                    float profile;
                    if (!opacityBeta(target.uv, *light, &profile) || profile <= 0.f)
                        continue;
                }
                // dW/d(alpha_b) includes all other members and null layers.
                float dWeight = 0.f, ownWeight = 0.f;
                const auto connection = forward_path::connectLight<false>(
                    scene, settings, ray, lightIndex, target,
                    [&](const PointCloudLocalLayer& layer, uint32_t instance, uint32_t member, float w) {
                        if (instance != draw.instance)
                            return;
                        const float derivative = slidingMemberDerivative(layer, member, draw.hit.primitiveIndex);
                        if (derivative != 0.f) {
                            dWeight = derivative;
                            ownWeight = w;
                        }
                    },
                    &draw.hit, draw.instance, light ? nullptr : &target);
                if (!connection.connected || dWeight == 0.f)
                    continue;
                dWeight *= connection.excluding(ownWeight);
                const auto delta = target.positionW - (useMis ? start : position);
                const float r2 = dot(delta, delta);
                if (!(r2 > (useMis ? 0.f : 1.e-12f)))
                    continue;
                const auto wi = delta / sycl::sqrt(r2);
                const float ci = dot(m.n, wi), ce = target.cosine(-wi);
                const float lampCos = dot(target.normalW, -ray.direction);
                const float t = dot(target.positionW - start, ray.direction);
                if (side * ci <= 0.f || ce <= 0.f || lampCos == 0.f || !(t > RayEpsilon) ||
                    (useMis && settings.ggxSlabShadingNormal && side * dot(shadowNormal, target.positionW - position) <= 0.f) ||
                    (useMis && (dot(m.n, target.positionW - position) < 0.f) != (side < 0)))
                    continue;
                const auto bsdf = forward_path::evaluate(m, wi, guide);
                const auto f = useMis ? bsdf.f : evaluateSurfelBrdf(settings.stableGgx, m.kind, m.point,
                                                                     m.n, wi, m.wo);
                // Convert blocker chart to shadow solid angle, then to lamp
                // area. The hybrid gather evaluates G at the unoffset position.
                const float physical = dot(barValue, f * radiance) * sycl::fabs(ci) * ce / r2;
                const float factor = float(draw.weight * (inverseCountPdf / settings.adjointShadowFootprintSamples) *
                                           physical * (t * t / sycl::fabs(lampCos)) * dWeight);
                if (factor == 0.f)
                    continue;
                float3 barStart{}, barEnd{};
                slidingFootprintAdjoint(sink, surfelVertex(scene, draw.hit, draw.instance), factor,
                                        start, ray.direction, t, barStart, barEnd);
                barPosition += barStart;
                barShadowNormal += (float(side) * eps) * barStart;
                if (!light) // triangle meshes are fixed geometry
                    continue;
                Vertex lamp;
                lamp.position = target.positionW;
                lamp.normal = target.normalW;
                lamp.uv = target.uv;
                lamp.transform = record.transformIndex;
                lamp.primitive = record.primitiveIndex;
                GeometryAdjoint endpoint;
                endpoint.position = barEnd;
                writeVertex(sink, lamp, endpoint, true);
            }
        }
    }
}
