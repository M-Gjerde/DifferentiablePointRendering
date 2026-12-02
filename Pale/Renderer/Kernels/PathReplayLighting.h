#pragma once
#include "PathReplayShadow.h"

namespace Pale::replay {
    struct ShadingAdjoint {
        float3 position{}, normal{}, outgoing{}, shadowNormal{};
    };

    // The gather evaluates the BSDF and G at the actual primary shading point.
    // Path MIS uses the normal-offset origin for its corresponding BSDF strategy.
    // Both traverse the same slab propagation to the selected endpoint member.
    inline float3 directConnection(const GradientSink& sink, const PathTracerSettings& settings,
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

        const auto shadowSegment = light.positionW - start;
        const float shadowDistance = length(shadowSegment);
        if (shadowDistance <= 1.e-6f)
            return {};
        const Ray shadowRay{start, shadowSegment / shadowDistance};
        const auto connection =
            forward_path::connectLight(sink.scene, settings, shadowRay, lightIndex, light,
                                       [](const PointCloudLocalLayer&, uint32_t, uint32_t, float) {});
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
            if (barWeight != 0.f && connection.hasLayers)
                forward_path::connectLight(
                    sink.scene, settings, shadowRay, lightIndex, light,
                    [&](const PointCloudLocalLayer& layer, uint32_t instance, uint32_t member, float w) {
                        const float factor = barWeight * connection.excluding(w);
                        if (factor != 0.f)
                            layerAdjoint(sink, layer, instance, member, factor, true, shadowRay,
                                         shadowDistance, barStart, barEnd, false, separateRim);
                    });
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
