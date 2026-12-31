#pragma once
#include "KernelHelpers.h"
#include "MeshBsdf.h"
#include "ReflectedLightSampling.h"

namespace Pale::forward_path {
    inline float peak(float3 c) { return sycl::fmax(c.x(), sycl::fmax(c.y(), c.z())); }
    inline float square(float x) { return x * x; }

    struct Material {
        Point point;
        SurfelBrdfKind kind;
        float3 n, wo;
        float eta;  // transmitted / incident index of refraction
        float opaque, thin, glass, opaqueSpec, alpha;
        const MeshSurface* mesh; // owned by the caller for this scatter

        Material(const Point& p, SurfelBrdfKind model, float3 normal, float3 outgoing, float etaRatio,
                 const MeshSurface* meshSurface = nullptr)
            : point(p), kind(model), n(normal), wo(outgoing), eta(etaRatio), mesh(meshSurface) {
            const float transmission = p.alpha_t * (1.f - p.metalness);
            opaque = 1.f - transmission;
            thin = transmission * p.diffuseTransmission;
            glass = transmission - thin;
            float diffuseWeight = (1.f - p.metalness) * peak(p.albedo);
            float specWeight = .04f * (1.f - p.metalness) + p.metalness * peak(p.albedo);
            if (mesh) {
                diffuseWeight = diffuseWeight * (1.f - p.alpha_t) + peak(mesh->sheenColor);
                specWeight = (1.f - p.metalness) * (1.f - p.alpha_t) * mesh->specular *
                                 peak(meshDielectricF0(*mesh)) +
                             p.metalness * peak(p.albedo) + .04f * mesh->clearcoat;
            }
            opaqueSpec = model == SurfelBrdfKind::Ggx
                ? specWeight / sycl::fmax(1.e-10f, diffuseWeight + specWeight) : 0.f;
            alpha = square(sycl::fmax(p.roughness, kMinimumGgxRoughness));
        }
        bool thinSheet() const { return mesh && mesh->thickness <= 0.f; }
        bool smoothGlass() const { return point.roughness <= .001f || sycl::fabs(eta - 1.f) < 1.e-6f || thinSheet(); }
        // The exact zero-roughness, opaque metal endpoint is an atomic
        // reflector. Nonzero roughness retains the finite GGX lobe.
        bool idealConductor() const {
            return kind == SurfelBrdfKind::Ggx && point.alpha_t == 0.f &&
                   point.metalness == 1.f && point.roughness == 0.f &&
                   (!mesh || (mesh->anisotropy == 0.f && mesh->clearcoat == 0.f && peak(mesh->sheenColor) == 0.f));
        }
        RayExclusion rayExclusion(bool meshHit, float3 geometric, const PathTracerSettings& settings) const {
            // Mesh and ideal interfaces need only the intersection tolerance.
            if (meshHit || idealConductor()) return RayExclusion::fixed(2.f * RayEpsilon);
            return {geometric, rendererDebugLocalLayerDepthEpsilon(settings),
                    settings.rendererDebugLocalLayerDepth, 2.f * RayEpsilon};
        }
    };

    enum class FresnelAngle { Normal, Reflection, Transmission };

    inline double unitDot64(float3 a, float3 b) {
        auto inner = [](float3 x, float3 y) {
            return double(x.x())*y.x() + double(x.y())*y.y() + double(x.z())*y.z();
        };
        return inner(a,b) / sycl::sqrt(inner(a,a) * inner(b,b));
    }

    inline float fresnel(float cosI, float eta, float& cosT, float3 wo, float3 other,
                         FresnelAngle angle = FresnelAngle::Normal) {
        if (eta == 1.f) { cosT = cosI; return 0.f; }
        float discriminant = 1.f - sycl::fmax(0.f, 1.f - square(cosI)) / square(eta);
        // Near critical incidence, dF/dcosI contains 1/cosT. A single
        // rounded dot product can even put the ray on the wrong side of TIR.
        // Recover the half-angle from the original unit directions here only.
        if (sycl::fabs(discriminant) < .01f) {
            const double c = unitDot64(wo, other);
            const double e = eta;
            double ct2;
            if (angle == FresnelAngle::Transmission) {
                // For h = normalize(wo + eta*wi), cosT = |wi.h|.
                ct2 = (c + e)*(c + e) / ((1.-e)*(1.-e) + 2.*e*(1.+c));
            } else {
                const double ci2 = angle == FresnelAngle::Reflection ? .5*(1.+c) : c*c;
                ct2 = (e*e - 1. + ci2) / (e*e);
            }
            discriminant = float(ct2);
        }
        if (discriminant <= 0.f) { cosT = 0.f; return 1.f; }
        cosT = sycl::sqrt(discriminant);
        const float parallel = (eta*cosI - cosT) / (eta*cosI + cosT);
        const float perpendicular = (cosI - eta*cosT) / (cosI + eta*cosT);
        return .5f * (square(parallel) + square(perpendicular));
    }

    inline float g1(float cosine, float alpha) {
        return 2.f*cosine / (cosine + sycl::sqrt(square(alpha) + (1.f-square(alpha))*square(cosine)));
    }

    // Sample the projected visible GGX normal distribution (Heitz, JCGT 2018).
    inline float3 visibleNormal(const Material& m, rng::Xorshift128& rng) {
        const float3 axis = sycl::fabs(m.n.z()) < .99f ? float3{0,0,1} : float3{0,1,0};
        const float3 x = normalize(cross(axis, m.n)), y = cross(m.n,x);
        const float3 v = normalize(float3{m.alpha*dot(m.wo,x), m.alpha*dot(m.wo,y), dot(m.wo,m.n)});
        const float3 tx = v.z() < .99999f ? normalize(cross(float3{0,0,1},v)) : float3{1,0,0};
        const float r = sycl::sqrt(rng.nextFloat()), phi = 2.f*M_PIf*rng.nextFloat();
        const float a = r*sycl::cos(phi), blend = .5f*(1.f + v.z());
        const float b = (1.f-blend)*sycl::sqrt(sycl::fmax(0.f,1.f-a*a)) + blend*r*sycl::sin(phi);
        const float3 h = a*tx + b*cross(v,tx) + sycl::sqrt(sycl::fmax(0.f,1.f-a*a-b*b))*v;
        return normalize(m.alpha*h.x()*x + m.alpha*h.y()*y + sycl::fmax(0.f,h.z())*m.n);
    }

    // Thin transmission and refraction lead to different medium stacks. At a
    // continuous transmitted direction they must be integrated as separate events.
    enum class TransmissionEvent { Both, Thin, Refracted };
    struct Density { float3 f{0.f}; float pdf = 0.f, guidePdf = 0.f; };
    inline Density evaluate(const Material& m, float3 wi, const DiffuseGuide& guide,
                            TransmissionEvent event = TransmissionEvent::Both) {
        Density result;
        if (m.idealConductor()) return result;
        const float ci = dot(m.n,wi), co = dot(m.n,m.wo), absI = sycl::fabs(ci);
        if (absI < 1.e-7f || co < 1.e-7f) return result;
        const bool reflection = ci > 0.f;
        if (reflection) {
            result.f = m.mesh ? meshReflectance(*m.mesh, m.point, wi, m.wo)
                              : m.opaque * evaluateSurfelBrdf(true,m.kind,m.point,m.n,wi,m.wo);
            const float diffuse = m.opaque*(1.f-m.opaqueSpec);
            result.guidePdf = guide.count ? diffuse*guide.fraction*guide.density(wi) : 0.f;
            result.pdf = diffuse*(1.f-guide.fraction)*ci*M_1_PIf + result.guidePdf;
        } else if (event != TransmissionEvent::Refracted) {
            result.f = m.thin * m.point.albedo * M_1_PIf;
            result.pdf = m.thin * absI * M_1_PIf;
            if (event == TransmissionEvent::Thin) return result;
        }
        if ((!reflection || m.opaqueSpec == 0.f) && (m.glass == 0.f || m.smoothGlass())) return result;
        const auto halfSum = m.wo + (reflection ? 1.f : m.eta)*wi;
        if (dot(halfSum,halfSum) < 1.e-16f) return result;
        auto h = normalize(halfSum);
        if (dot(h,m.n)<0.f) h = -h;
        const float oh=dot(m.wo,h), ih=dot(wi,h), nh=dot(m.n,h);
        if (oh <= 0.f || (reflection ? ih <= 0.f : ih >= 0.f)) return result;
        const auto sine = cross(m.n,h);
        const float D = square(m.alpha)*M_1_PIf / square(dot(sine,sine) + square(m.alpha*nh));
        const float Gout = g1(co,m.alpha), normalPdf = D*Gout*oh/co;
        float cosT = 0.f;
        const float F = fresnel(oh,m.eta,cosT,m.wo,wi,
                                reflection ? FresnelAngle::Reflection : FresnelAngle::Transmission);
        const float dielectric = m.smoothGlass() ? 0.f : m.glass;
        if (reflection) {
            result.pdf += (m.opaque*m.opaqueSpec + dielectric*F)*normalPdf/(4.f*oh);
            result.f += float3{dielectric*F*D*Gout*g1(absI,m.alpha)/(4.f*co*absI)};
        } else {
            const float denom = square(ih + oh/m.eta);
            if (denom < 1.e-18f) return result;
            const float jacobian = sycl::fabs(ih)/denom;
            result.pdf += dielectric*(1.f-F)*normalPdf*jacobian;
            const auto tint = m.mesh ? meshTransmissionTint(*m.mesh) : m.point.albedo;
            result.f += tint * (dielectric*(1.f-F)*D*Gout*g1(absI,m.alpha)*
                         oh*jacobian/(co*absI*square(m.eta)));
        }
        return result;
    }

    inline float3 meshOpaqueReflection(const Material& m, float3 wi) {
        return m.glass > 0.f ? evaluate(m, wi, {}).f : meshReflectance(*m.mesh, m.point, wi, m.wo);
    }

    struct Scatter {
        float3 wi{}, weight{};
        float pdf=0.f, marginalPdf=0.f, guideShare=0.f;
        bool refracted=false, delta=false;
    };

    inline Scatter sampleConductor(const Material& m) {
        const float c = dot(m.n,m.wo);
        const float x = sycl::clamp(1.f-c,0.f,1.f);
        Scatter s;
        s.delta = true;
        s.wi = 2.f*c*m.n - m.wo;
        s.weight = m.point.alpha_r * (m.point.albedo + (float3{1.f}-m.point.albedo)*(x*square(square(x))));
        return s;
    }

    inline Scatter sampleDielectric(const Material& m, float3 h, rng::Xorshift128& rng) {
        Scatter s;
        const float oh=sycl::clamp(dot(m.wo,h),0.f,1.f);
        float cosT;
        const float F=fresnel(oh,m.eta,cosT,m.wo,h);
        s.refracted = rng.nextFloat() >= F;
        if (m.thinSheet()) {
            // The two interfaces of a zero-thickness sheet cancel refraction.
            // The outgoing path stays in its current medium.
            s.wi = s.refracted ? -m.wo : (2.f*oh*h-m.wo);
            s.weight = s.refracted ? m.point.albedo : float3{1.f};
            s.delta = true;
            return s;
        }
        s.wi = s.refracted ? (-m.wo/m.eta + (oh/m.eta-cosT)*h) : (2.f*oh*h-m.wo);
        if ((dot(s.wi,m.n)<0.f) != s.refracted) return {};
        s.delta=m.smoothGlass();
        if (s.delta) {
            const auto tint = m.mesh ? meshTransmissionTint(*m.mesh) : m.point.albedo;
            s.weight=s.refracted ? tint/square(m.eta) : float3{1.f};
        }
        return s;
    }

    inline Density eventDensity(const Material& m, float3 wi, const DiffuseGuide& guide,
                                bool refracted, const Density& marginal) {
        if (dot(wi,m.n)>=0.f) return marginal;
        return evaluate(m,wi,guide,refracted ? TransmissionEvent::Refracted : TransmissionEvent::Thin);
    }

    template <bool evaluateDensity = true>
    inline Scatter sample(const Material& m, rng::Xorshift128& rng, const DiffuseGuide& guide) {
        if (m.idealConductor()) return sampleConductor(m);
        Scatter s;
        const float choice=rng.nextFloat();
        if (choice < m.opaque) {
            if (choice < m.opaque*m.opaqueSpec) {
                const auto h=visibleNormal(m,rng);
                s.wi=2.f*dot(m.wo,h)*h-m.wo;
                if (dot(s.wi,m.n)<=0.f) return {};
            } else if (guide.count && choice < m.opaque*(m.opaqueSpec+(1.f-m.opaqueSpec)*guide.fraction)) {
                s.wi=guide.sample(rng);
                if (dot(s.wi,m.n)<=0.f) return {};
            } else sampleCosineHemisphere(rng,m.n,s.wi,s.pdf);
        } else if (choice < m.opaque+m.thin) {
            sampleCosineHemisphere(rng,-m.n,s.wi,s.pdf);
        } else {
            s=sampleDielectric(m,m.smoothGlass() ? m.n : visibleNormal(m,rng),rng);
            if (s.delta || dot(s.wi,s.wi)<.5f) return s;
        }
        // Replay evaluates the continuous event with its support mixture
        // after picking a direction. Delta events retain their own weights.
        if constexpr (!evaluateDensity) return s;
        const auto marginal=evaluate(m,s.wi,guide);
        const auto bsdf=eventDensity(m,s.wi,guide,s.refracted,marginal);
        s.marginalPdf=marginal.pdf;
        s.pdf=bsdf.pdf;
        if (s.pdf>0.f) {
            s.weight=bsdf.f*(sycl::fabs(dot(m.n,s.wi))/s.pdf);
            s.guideShare=bsdf.guidePdf/s.pdf;
        }
        return s;
    }
}
