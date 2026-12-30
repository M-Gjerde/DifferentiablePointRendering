#pragma once
#include "PathReplayGeometry.h"
#include <array>
#include <utility>

namespace Pale::replay {
    constexpr float supportMix = .05f;

    struct Choice {
        uint32_t member;
        float probability, weight;
    };
    template <class Layer>
    inline Choice sampleLayer(const Layer& layer, rng::Xorshift128& rng, bool terminal) {
        float u = rng.nextFloat();
        if (terminal) {
            bool emits = false;
            for (uint32_t i = 0; i < layer.hitCount; ++i)
                emits |= layer.hits[i].emitterFrontFacing;
            // No scattering remains. Every interaction in this slab has zero
            // terminal radiance and zero intrinsic emission derivative. Sum
            // them out, keeping the complete physical null weight and its VJP.
            if (!emits)
                return {kInvalidIndex, 1.f, layer.transmission};
        }
        const float uniform = supportMix / float(layer.hitCount + 1u);
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            const float p = (1.f - supportMix) * layer.weight[i] + uniform;
            if (u < p)
                return {i, p, layer.weight[i]};
            u -= p;
        }
        return {kInvalidIndex, (1.f - supportMix) * layer.transmission + uniform, layer.transmission};
    }

    inline uint64_t traversalSeed(uint32_t seed, uint32_t pixel, uint32_t depth, uint32_t sample) {
        return rng::makeSeed(seed, pixel, depth, rng::kStreamTraversal, sample);
    }

    // All non-camera derivatives are resolved in the ordinary replay thread.
    // The camera vertex is finalized by its pixel's grouped layer pullback.
    struct CameraAdjointDraw {
        GeometryAdjoint bar;
        float3 barSlabSum;
        forward_path::WeightProduct segment;
        float barWeight, distance;
        uint32_t slabs, member;
    };

    constexpr uint32_t maxCameraGroupSamples = 32; // One bit per draw in the live and finished masks.

    template <uint32_t cameraGroupSamples>
    inline void groupedCameraFootprints(const GradientSink& sink, const Vertex& v, Ray ray,
                                        const float* compositing, uint32_t shaded, float3 slabChange,
                                        const CameraAdjointDraw* draws, float3* ends) {
        const auto& p = sink.scene.points[v.primitive];
        const float u = v.uv.x(), w = v.uv.y(), base = 1.f - (u * u + w * w);
        if (base <= 0.f) return;
        const float exponent = 4.f * sycl::exp(p.beta), alpha = p.opacity * v.profile;
        const float logBase = sycl::log(base);
        const auto& tf = sink.scene.transforms[v.transform];
        const auto toWorldForce = transpose(linearPart(tf.worldToObject));
        const auto toCenterForce = transpose(linearPart(tf.objectToWorld));
        const float cosine = dot(v.normal, ray.direction);
        const float depth = dot(v.position - ray.origin, ray.direction);
        // Sum all draws for this pixel and surfel before writing geometry and
        // footprint gradients. Keep the record count even when the sum cancels.
        float3 centers{}, rotations{}, signals{};
        float2 scales{};
        uint32_t count = 0;
        for (uint32_t j = 0; j < cameraGroupSamples; ++j) {
            float a = compositing[j];
            if (shaded & (1u << j))
                a += dot(slabChange, draws[j].barSlabSum);
            if (a == 0.f) continue;
            sink.opacity(v.primitive, a * v.profile, a * alpha * exponent * logBase);
            if ((u == 0.f && w == 0.f) || cosine == 0.f) continue;
            const float factor = -2.f * a * alpha * exponent / base;
            const float ru = factor * u / p.scale.x(), rv = factor * w / p.scale.y();
            const auto force = toWorldForce * (ru * p.tanU + rv * p.tanV);
            const auto free = cross(ray.direction, cross(force, v.normal)) / cosine;
            const auto center = -(toCenterForce * free);
            centers += center;
            rotations += computeLocalRotationGradientFromTangentGradients(
                p.tanU, p.tanV, (u * p.scale.x()) * center, (w * p.scale.y()) * center);
            scales += float2{-ru * u, -rv * w};
            signals -= free;
            ends[j] += (depth / draws[j].distance) * free;
            ++count;
        }
        if (count) {
            sink.geometry(v.primitive, centers, rotations, scales, count);
            sink.cameraFootprintSignal(v, signals, count);
        }
    }

    template <class Visit>
    inline void visitGroupedCameraLayers(const GradientSink& sink, const PathTracerSettings& settings,
                                         Ray ray, uint32_t cachedSlabs, Visit visit) {
        // A draw records its slab count only when the prefix sampler reached
        // its endpoint. The largest count covers all live draws, unless one
        // needed a retrace (kInvalidIndex). Decide before writing gradients.
        if (cachedSlabs != kInvalidIndex && sink.primaryHits.instances) {
            uint32_t index = sink.primaryHits.instances[sink.pixel];
            for (uint32_t i = 0; i < cachedSlabs; ++i) {
                const auto* record = sink.primaryHits.records + index;
                if (visit(readCameraSlab(record), record->payload.slab.instance)) return;
                index += 1u + record->payload.slab.count;
            }
            return;
        }
        forward_path::walkLayers<false>(sink.scene, settings, ray, visit, [](const WorldHit&) {},
                                        nullptr, kInvalidIndex, sink.primaryHits, sink.pixel);
    }

    template <uint32_t cameraGroupSamples>
    inline void groupedCameraAdjoint(const GradientSink& sink, const PathTracerSettings& settings,
                                     const CameraAdjointDraw* tape, uint32_t activePixels, Ray ray) {
        static_assert(cameraGroupSamples <= 32);
        CameraAdjointDraw draws[cameraGroupSamples];
        uint32_t live = 0, cachedSlabs = 0;
        for (uint32_t j = 0; j < settings.adjointSamplesPerPixel; ++j) {
            const auto& draw = tape[size_t(j) * activePixels];
            if (draw.distance > 0.f) {
                draws[j] = draw;
                live |= 1u << j;
                cachedSlabs = sycl::max(cachedSlabs, draw.slabs);
            }
        }
        if (!live) return;
        auto newRng = [&](uint32_t j) { return rng::Xorshift128(traversalSeed(settings.seed, sink.pixel, 0,
                                                                        settings.pathSampleOffset + j)); };
        auto rngs = [&]<size_t... I>(std::index_sequence<I...>) {
            return std::array{newRng(I)...};
        }(std::make_index_sequence<cameraGroupSamples>{});
        float3 ends[cameraGroupSamples]{};
        uint32_t visit = 0;
        visitGroupedCameraLayers(sink, settings, ray, cachedSlabs,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                uint32_t chosen[cameraGroupSamples]{};
                float factors[cameraGroupSamples]{};
                bool hitWeight = false;
                bool shading = false;
                float3 barSum{};
                uint32_t finished = 0;
                for (uint32_t j = 0; j < settings.adjointSamplesPerPixel; ++j) {
                    if (!(live & (1u << j)))
                        continue;
                    Choice c;
                    if (draws[j].slabs == kInvalidIndex) {
                        c = sampleLayer(layer, rngs[j], settings.pathBounces == 0);
                    } else {
                        c.member = visit + 1 == draws[j].slabs ? draws[j].member : kInvalidIndex;
                        c.weight = c.member == kInvalidIndex ? layer.transmission : layer.weight[c.member];
                        c.probability = (1.f - supportMix) * c.weight + supportMix / float(layer.hitCount + 1u);
                    }
                    chosen[j] = c.member;
                    factors[j] =
                        draws[j].barWeight * draws[j].segment.excluding(c.weight / c.probability) / c.probability;
                    if (c.member != kInvalidIndex) {
                        finished |= 1u << j;
                        hitWeight |= factors[j] != 0.f;
                        if (draws[j].barSlabSum != float3{}) {
                            shading = true;
                            barSum += draws[j].barSlabSum;
                        }
                    }
                }
                SlabWeightNormalization norm;
                float3 oriented[kMaxLocalSurfelHits];
                if (shading)
                    slabMemberAdjoints(sink, layer, instance, -ray.direction, barSum, oriented);
                if ((hitWeight || shading) && layer.hitCount > 1u)
                    norm = computeSlabWeightNormalization(layer.alphaEff, layer.hitCount);
                for (uint32_t i = 0; i < layer.hitCount; ++i) {
                    const float nullGradient = layerWeightDerivative(layer, kInvalidIndex, i, norm);
                    float column[kMaxLocalSurfelHits];
                    if ((hitWeight || shading) && layer.hitCount > 1u)
                        computeNormalizedSlabWeightDerivativeColumn(layer.alphaEff, layer.hitCount, i, norm, column);
                    const auto change = shading ? slabSumColumn(layer, oriented, column) : float3{};
                    float compositing[cameraGroupSamples]{};
                    bool any = shading;
                    for (uint32_t j = 0; j < settings.adjointSamplesPerPixel; ++j) {
                        if (factors[j] == 0.f) continue;
                        const float slope = chosen[j] == kInvalidIndex
                                                ? nullGradient
                                                : (layer.hitCount == 1u ? 1.f : column[chosen[j]]);
                        compositing[j] = factors[j] * slope;
                        any |= compositing[j] != 0.f;
                    }
                    if (any)
                        groupedCameraFootprints<cameraGroupSamples>(
                            sink, surfelVertex(sink.scene, layer.hits[i], instance), ray,
                            compositing, shading ? finished : 0u, change, draws, ends);
                }
                for (uint32_t j = 0; j < settings.adjointSamplesPerPixel; ++j) {
                    if (!(finished & (1u << j)))
                        continue;
                    const auto v = surfelVertex(sink.scene, layer.hits[chosen[j]], instance);
                    auto bar = draws[j].bar;
                    bar.position += ends[j];
                    intersectPlaneAdjoint(sink.scene, v, ray.direction, bar);
                    writeVertex(sink, v, bar, false);
                }
                ++visit;
                live &= ~finished;
                return !live;
            });
    }

} // namespace Pale::replay
