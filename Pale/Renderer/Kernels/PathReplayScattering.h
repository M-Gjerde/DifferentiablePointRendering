#pragma once
#include "PathReplayGeometry.h"

namespace Pale::replay {
    using forward_path::Material;
    struct ScatteringAdjoint {
        float3 normal{}, incoming{}, outgoing{};
    };

    inline float fresnelSlope(float c, float eta, float ct) {
        if (ct <= 0.f)
            return 0.f;
        const float dct = c / (eta * eta * ct);
        const float p = eta * c + ct, s = c + eta * ct;
        const float rp = (eta * c - ct) / p, rs = (c - eta * ct) / s;
        return 2.f * eta * (ct - c * dct) * (rp / (p * p) + rs / (s * s));
    }

    // Reverse the value of the physical BSDF. Mixture selection, visible-normal
    // sampling, guiding densities and MIS are outside this derivative.
    inline ScatteringAdjoint
    scatteringAdjoint(const GradientSink& sink, const Vertex& v, const Material& m, float3 wi, float3 barF,
                      bool stableGgx,
                      forward_path::TransmissionEvent event = forward_path::TransmissionEvent::Both) {
        ScatteringAdjoint out;
        if (v.mesh)
            return out; // fixed diffuse mesh has a constant BSDF
        const auto& p = m.point;
        const auto id = v.primitive;
        const float ci = dot(m.n, wi), co = dot(m.n, m.wo), ai = sycl::fabs(ci);
        if (ai < 1.e-7f || co < 1.e-7f)
            return out;
        float3 barColor{};
        float barRoughness = 0.f, barMetalness = 0.f;
        if (ci > 0.f) {
            SurfelBrdfMaterialDerivatives material;
            const auto opaque = evaluateSurfelBrdf(stableGgx, m.kind, p, m.n, wi, m.wo, &material);
            barColor = m.opaque * barF * material.baseColor;
            barRoughness = m.opaque * dot(barF, material.roughness);
            barMetalness = dot(barF, m.opaque * material.metalness + p.alpha_t * opaque);
            if (m.kind == SurfelBrdfKind::Ggx) {
                const auto g = differentiateSurfelGgxDirections(stableGgx, p, m.n, wi, m.wo, m.opaque * barF);
                out.normal = g.normal;
                out.incoming = g.incoming;
                // The opaque GGX BRDF is reciprocal on its two unit directions.
                out.outgoing =
                    differentiateSurfelGgxDirections(stableGgx, p, m.n, m.wo, wi, m.opaque * barF).incoming;
            }
        } else if (event != forward_path::TransmissionEvent::Refracted) {
            barColor = m.thin * M_1_PIf * barF;
            barMetalness = -p.alpha_t * p.diffuseTransmission * M_1_PIf * dot(barF, p.albedo);
        }
        if (!m.smoothGlass() && p.alpha_t * (1.f - p.diffuseTransmission) > 0.f &&
            (ci > 0.f || event != forward_path::TransmissionEvent::Thin)) {
            const bool reflection = ci > 0.f;
            const float k = reflection ? 1.f : m.eta;
            const auto half = m.wo + k * wi;
            const float halfLength = length(half);
            if (halfLength > 1.e-8f) {
                const float sign = dot(half, m.n) >= 0.f ? 1.f : -1.f;
                const auto h = sign * half / halfLength;
                const float nh = dot(m.n, h), oh = dot(m.wo, h), ih = dot(wi, h);
                const float denom = ih + oh / m.eta;
                if (oh > 0.f && (reflection ? ih > 0.f : ih < 0.f && denom * denom >= 1.e-18f)) {
                    const float alpha2 = m.alpha * m.alpha;
                    const auto sinHalf = cross(m.n, h);
                    const float dd = dot(sinHalf, sinHalf) + alpha2 * nh * nh;
                    const float ri = sycl::sqrt(alpha2 + (1.f - alpha2) * ai * ai);
                    const float ro = sycl::sqrt(alpha2 + (1.f - alpha2) * co * co);
                    float ct;
                    using forward_path::FresnelAngle;
                    const float F = forward_path::fresnel(oh, m.eta, ct, m.wo, wi,
                        reflection ? FresnelAngle::Reflection : FresnelAngle::Transmission);
                    const float Fp = fresnelSlope(oh, m.eta, ct);
                    const float base = alpha2 * M_1_PIf / (dd * dd * (ai + ri) * (co + ro));
                    const float refract =
                        reflection ? 1.f : 4.f * oh * sycl::fabs(ih) / (denom * denom * m.eta * m.eta);
                    const float value = base * refract * (reflection ? F : 1.f - F);
                    const float3 tint = reflection ? float3{1.f} : p.albedo;
                    const float barValue = m.glass * dot(barF, tint), barLog = value * barValue;
                    barMetalness -= dot(barF, tint) * value * p.alpha_t * (1.f - p.diffuseTransmission);
                    if (!reflection)
                        barColor += m.glass * value * barF;
                    if (p.roughness >= kMinimumGgxRoughness) {
                        barRoughness += 2.f * p.roughness * barLog *
                                        (2.f / m.alpha - 4.f * m.alpha * nh * nh / dd -
                                         m.alpha * (1.f - ai * ai) / (ri * (ai + ri)) -
                                         m.alpha * (1.f - co * co) / (ro * (co + ro)));
                    }
                    const float barCi =
                        -(ci > 0.f ? 1.f : -1.f) * barLog * (1.f + (1.f - alpha2) * ai / ri) / (ai + ri);
                    const float barCo = -barLog * (1.f + (1.f - alpha2) * co / ro) / (co + ro);
                    const float barNh = 4.f * barLog * (1.f - alpha2) * nh / dd;
                    float barOh = barValue * base * refract * (reflection ? Fp : -Fp), barIh = 0.f;
                    if (!reflection) {
                        barOh += barLog * (1.f / oh - 2.f / (m.eta * denom));
                        barIh = barLog * (1.f / ih - 2.f / denom);
                    }
                    const auto barHalf = sign / halfLength *
                                         (barNh * cross(h, sinHalf) + barOh * projectTangent(m.wo, h) +
                                          barIh * projectTangent(wi, h));
                    out.normal += barCi * wi + barCo * m.wo + barNh * cross(sinHalf, m.n);
                    out.incoming += barCi * m.n + barIh * h + k * barHalf;
                    out.outgoing += barCo * m.n + barOh * h + barHalf;
                }
            }
        }
        sink.albedo(id, barColor);
        atomicAddFloat(sink.gradients.gradMetalness[id], barMetalness);
        atomicAddFloat(sink.gradients.gradRoughness[id], barRoughness);
        return out;
    }

    // The discrete Fresnel mass multiplies a delta lobe. Its detached sampling
    // probability cancels in the primal value but its physical mass still varies.
    inline ScatteringAdjoint deltaWeightAdjoint(const GradientSink& sink, const Vertex& v, const Material& m,
                                                bool refracted, float3 barWeight, float glassProposal) {
        ScatteringAdjoint out;
        const float oh = dot(m.wo, m.n);
        if (m.idealConductor()) {
            // Deterministic delta mass. The ray-direction pullback is
            // accumulated separately by deltaDirectionAdjoint.
            const float x = sycl::clamp(1.f - oh, 0.f, 1.f);
            const float x4 = forward_path::square(forward_path::square(x));
            const float g = -5.f * x4 * m.point.alpha_r * dot(barWeight, float3{1.f}-m.point.albedo);
            sink.albedo(v.primitive, (m.point.alpha_r*(1.f-x*x4)) * barWeight);
            out.normal = g * m.wo;
            out.outgoing = g * m.n;
            return out;
        }
        float ct;
        const float F = forward_path::fresnel(oh, m.eta, ct, m.wo, m.n);
        const float probability = refracted ? 1.f - F : F;
        if (probability <= 0.f || glassProposal <= 0.f)
            return out;
        const float3 weight = refracted ? m.point.albedo / (m.eta * m.eta) : float3{1.f};
        const float barMass = dot(barWeight, weight) / glassProposal;
        const float barOh =
            m.glass * barMass * (refracted ? -1.f : 1.f) * fresnelSlope(oh, m.eta, ct) / probability;
        out.normal = barOh * m.wo;
        out.outgoing = barOh * m.n;
        atomicAddFloat(sink.gradients.gradMetalness[v.primitive],
                       -barMass * m.point.alpha_t * (1.f - m.point.diffuseTransmission));
        if (refracted)
            sink.albedo(v.primitive, (m.glass / glassProposal) * barWeight / (m.eta * m.eta));
        return out;
    }

    inline ScatteringAdjoint deltaDirectionAdjoint(float3 n, float3 wo, float eta, bool refracted,
                                                   float3 barWi) {
        ScatteringAdjoint out;
        const float oh = dot(wo, n);
        if (refracted) {
            float ct;
            forward_path::fresnel(oh, eta, ct, wo, n);
            if (ct <= 0.f)
                return out;
            const float barOh = dot(barWi, n) * (1.f / eta - oh / (eta * eta * ct));
            out.normal = (oh / eta - ct) * barWi + barOh * wo;
            out.outgoing = barOh * n - barWi / eta;
        } else {
            const float barOh = 2.f * dot(n, barWi);
            out.normal = 2.f * oh * barWi + barOh * wo;
            out.outgoing = barOh * n - barWi;
        }
        return out;
    }
} // namespace Pale::replay
