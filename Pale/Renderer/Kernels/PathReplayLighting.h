#pragma once
#include "PathReplayShadow.h"

namespace Pale::replay {
    struct ShadingAdjoint {
        float3 position{}, normal{}, outgoing{}, shadowNormal{};
    };

    // dT/dalpha_i = -product_{j != i}(1-alpha_j). A transmitted
    // slab has no sampled member, so its unused weight slots can hold
    // the suffixes. No division at opaque hits, even with multiple zeros.
    template <class Layer, class Visit>
    inline void shadowSlopes(Layer& layer, uint32_t selected, Visit visit) {
        if (layer.hitCount == 1u) {
            visit(0u, selected == kInvalidIndex ? -1.f : 1.f);
            return;
        }
        if (selected == kInvalidIndex) {
            float suffix = 1.f;
            for (uint32_t j = layer.hitCount; j > 0u; --j) {
                layer.weight[j - 1] = suffix;
                suffix *= 1.f - layer.alphaEff[j - 1];
            }
            float prefix = -1.f;
            for (uint32_t i = 0; i < layer.hitCount; ++i) {
                visit(i, prefix * layer.weight[i]);
                prefix *= 1.f - layer.alphaEff[i];
            }
            return;
        }
        const auto norm = computeSlabWeightNormalization(layer.alphaEff, layer.hitCount);
        for (uint32_t i = 0; i < layer.hitCount; ++i)
            visit(i, layerWeightDerivative(layer, selected, i, norm));
    }

    // Save the operands of the original per-member pullback while visibility
    // visits them. A longer segment is replayed with the ordinary callback.
    struct ShadowPullbackCache {
        static constexpr unsigned capacity = 8;
        static constexpr unsigned overflowCapacity = 64;
        ShadowOperand members[capacity];
        unsigned count = 0;
        ShadowOperand* overflow;
        uint32_t stride;
        unsigned limit() const { return overflow ? capacity + overflowCapacity : capacity; }
        ShadowOperand& at(unsigned i) { return i < capacity ? members[i] : overflow[(i - capacity) * size_t(stride)]; }

        void appendTransmission(const GPUSceneBuffers& scene, const LocalSurfelLayerHit* hits, const uint32_t* slots,
                                uint32_t size, uint32_t instance, float weight) {
            if (count + size > limit()) {
                count = limit() + 1u;
                return;
            }
            const auto factor = [&](uint32_t j) {
                const auto& h = hits[slots[j]];
                return 1.f - sycl::clamp(scene.points[h.primitiveIndex].opacity * h.alphaGeom, 0.f, 1.f);
            };
            // Differentiate the product excluding i. Reusing the prefix
            // keeps the original multiplication order even at zero opacity
            // or when one of the transmission factors vanishes.
            float prefix = -1.f;
            for (uint32_t i = 0; i < size; ++i) {
                const auto& h = hits[slots[i]];
                auto derivative = prefix;
                for (uint32_t j = i + 1; j < size; ++j) derivative *= factor(j);
                at(count++) = {instance, h.primitiveIndex, 0u, h.px, h.py, h.pz, h.u, h.v, h.alphaGeom, weight, derivative};
                prefix *= factor(i);
            }
        }

        template <class Layer>
        void append(Layer& layer, uint32_t instance, uint32_t selected, float weight) {
            if (count + layer.hitCount > limit()) {
                count = limit() + 1u;
                return;
            }
            shadowSlopes(layer, selected, [&](uint32_t i, float derivative) {
                const auto& hit = layer.hits[i];
                const auto p = hit.position();
                at(count++) = {instance,
                               hit.primitiveIndex,
                               uint32_t(i == selected),
                               p.x(),
                               p.y(),
                               p.z(),
                               hit.uv().x(),
                               hit.uv().y(),
                               hit.alphaGeom,
                               weight,
                               derivative};
            });
        }
    };

    // A shadow ray gets the reciprocal of its rounded length. Keeping this
    // operation separate prevents a fused reciprocal-square-root approximation
    // from choosing a different triangle on a shared area-light edge.
    [[gnu::noinline]] inline float inverseShadowDistance(float distance) {
        return 1.f / distance;
    }

    // Opaque reflection and its fitted derivatives vanish on the back side.
    // Keep zero-valued surfel writes when diagnostic record counts are observable.
    inline bool skipOpaqueBackside(const GradientSink& sink, const Material& m, float ci, bool surfelLight) {
        return ci < 0.f && m.point.alpha_t == 0.f &&
               (!surfelLight || !sink.gradients.gradPositionRecordCountPerPrimitivePerCamera);
    }

    // The gather evaluates the BSDF and G at the actual primary shading point.
    // Path MIS uses the normal-offset origin for its corresponding BSDF strategy.
    // Both traverse the same slab propagation to the selected endpoint member.
    template <bool shadowBatch = false>
    [[gnu::noinline]] inline float3 directConnection(const GradientSink& sink, const PathTracerSettings& settings,
                                   const Vertex& receiver, const Material& m, float3 position,
                                   float3 shadowNormal, float eps, uint32_t lightIndex,
                                   const AreaLightSample& light, float inverseCountPdf,
                                   const forward_path::DiffuseGuide& guide, bool useMis, bool differentiate, float3 barValue,
                                   ShadingAdjoint& bar) {
        if (!light.valid || !(light.pdfArea > 0.f))
            return {};
        const auto& record = sink.scene.lights[lightIndex];
        const bool pointLight = record.lightType == LightType::Surfel;
        const float side = useMis && dot(m.n, light.positionW - position) < 0.f ? -1.f : 1.f;
        if (useMis && settings.ggxSlabShadingNormal && side * dot(shadowNormal, light.positionW - position) <= 0.f)
            return {};
        const auto start = position + (side * eps) * shadowNormal;
        const auto delta = light.positionW - (useMis ? start : position);
        const float r2 = dot(delta, delta);
        if (r2 <= (useMis ? 0.f : 1.e-12f))
            return {};
        const float r = sycl::sqrt(r2);
        const auto wi = delta / r;
        const float ci = dot(m.n, wi), ce = light.cosine(-wi);
        if (ce <= 0.f || ci * side <= 0.f)
            return {};

        if (useMis && skipOpaqueBackside(sink, m, ci, pointLight))
            return {};

        const auto shadowSegment = light.positionW - start;
        const float shadowDistance = length(shadowSegment);
        if (shadowDistance <= 1.e-6f)
            return {};
        const Ray shadowRay{start, shadowSegment * inverseShadowDistance(shadowDistance)};
        ShadowPullbackCache cached;
        cached.overflow = sink.shadowOverflow;
        cached.stride = sink.shadowStride;
        forward_path::Connection connection;
        if (shadowBatch && !pointLight) {
            connection = forward_path::meshConnection<true>(
                sink.scene, settings, shadowRay, lightIndex, dot(light.positionW - shadowRay.origin, shadowRay.direction),
                light.meshTriangleIndex,
                [&](const LocalSurfelLayerHit* hits, const uint32_t* slots, uint32_t size, uint32_t instance, float w) {
                    if (differentiate) cached.appendTransmission(sink.scene, hits, slots, size, instance, w);
                });
        } else {
            connection = forward_path::connectLight<false, shadowBatch>(
                sink.scene, settings, shadowRay, lightIndex, light,
                [&](auto& layer, uint32_t instance, uint32_t member, float w) {
                    if (differentiate) cached.append(layer, instance, member, w);
                });
        }
        if (!connection.connected)
            return {};
        auto bsdf = forward_path::evaluate(m, wi, guide);
        const auto radianceOverPdf = emitterRadianceOverAreaPdf(sink.scene, settings, lightIndex, light);
        float misWeight = 1.f;
        if (useMis) {
            misWeight = forward_path::mis(settings.pathLightSamples *
                                              forward_path::selectPdf(sink.scene, lightIndex) *
                                              light.pdfArea * r2 / ce,
                                          bsdf.pdf);
        } else {
            bsdf.f = evaluateSurfelBrdf(settings.stableGgx, m.kind, m.point, m.n, wi, m.wo);
        }
        const float geometry = inverseCountPdf * misWeight * sycl::fabs(ci) * ce / r2;
        const float scale = geometry * connection.weight();
        const auto value = scale * bsdf.f * radianceOverPdf;
        if (differentiate) {
            const float barLog = dot(barValue, value);
            auto g = scatteringAdjoint(sink, receiver, m, wi, barValue * radianceOverPdf * scale,
                                       useMis || settings.stableGgx);
            bar.outgoing += g.outgoing;
            bar.normal += g.normal + (barLog / ci) * wi;
            // d log |n . (-wi)| uses the signed cosine, also on the back of a mesh.
            const auto barDelta =
                (projectTangent(g.incoming + (barLog / ci) * m.n -
                                (barLog / dot(light.normalW, -wi)) * light.normalW, wi) -
                 2.f * barLog * wi) /
                r;
            GeometryAdjoint lamp;
            lamp.normal = -(barLog / ce) * wi;
            lamp.logArea = barLog;
            float3 barStart{}, barEnd{};
            const float barWeight = dot(barValue, bsdf.f * radianceOverPdf) * geometry;
            const bool separateRim = supportsShadowRim(sink.scene, settings);
            if (barWeight != 0.f && connection.hasLayers && cached.count <= cached.limit()) {
                for (uint32_t i = 0; i < cached.count; ++i) {
                    const auto& member = cached.at(i);
                    const float factor = barWeight * connection.excluding(member.weight);
                    if (factor != 0.f)
                        footprintAdjoint(sink, surfelVertex(sink.scene, member.hit(), member.instance),
                                         factor * member.derivative, member.endpoint, shadowRay.origin,
                                         shadowRay.direction, shadowDistance, barStart, barEnd, false, separateRim);
                }
            } else if (barWeight != 0.f && connection.hasLayers) {
                forward_path::connectLight<false, shadowBatch>(
                    sink.scene, settings, shadowRay, lightIndex, light,
                    [&](auto& layer, uint32_t instance, uint32_t member, float w) {
                        const float factor = barWeight * connection.excluding(w);
                        if (factor == 0.f) return;
                        shadowSlopes(layer, member, [&](uint32_t i, float derivative) {
                            footprintAdjoint(sink, surfelVertex(sink.scene, layer.hits[i], instance),
                                             factor * derivative, i == member, shadowRay.origin,
                                             shadowRay.direction, shadowDistance, barStart, barEnd, false, separateRim);
                        });
                    });
            }
            if (useMis)
                barStart -= barDelta;
            else
                bar.position -= barDelta;
            bar.position += barStart;
            bar.shadowNormal += (side * eps) * barStart;
            lamp.position = barDelta + barEnd;
            if (pointLight) {
                Vertex y;
                y.position = light.positionW;
                y.normal = light.normalW;
                y.uv = light.uv;
                y.primitive = record.primitiveIndex;
                y.transform = record.transformIndex;
                accumulateEmissionGradient(sink.gradients.gradEmission, y.primitive, settings.emitterResponse,
                                           barValue * bsdf.f * (scale / light.pdfArea));
                writeVertex(sink, y, lamp, true);
            }
        }
        return value;
    }
} // namespace Pale::replay
