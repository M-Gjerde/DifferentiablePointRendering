#pragma once

#include "KernelHelpers.h"
#include "MeshSurface.h"

namespace Pale::forward_path {
    // Both the camera gather and the path tracer use this footprint on the first
    // hit, so switching integrators doesn't change the texture filtering.
    inline float meshPixelFootprint(const CameraGPU& camera, float3 position) {
        if (camera.orthographic)
            return 2.f * sycl::fabs(camera.invProj.row[1][1]) / float(camera.height);
        const float inverseFocal = camera.hasPinholeIntrinsics && camera.fy > 0.f
            ? 1.f / camera.fy : 2.f * sycl::tan(.5f * glm::radians(camera.fovy)) / float(camera.height);
        return sycl::fmax(0.f, dot(position - camera.pos, camera.forward)) * inverseFocal;
    }

    inline void orientMeshSurface(MeshSurface& surface, float3 geometricNormal, float3 wo) {
        if (dot(geometricNormal, wo) < 0.f) {
            geometricNormal = -geometricNormal;
            surface.normal = -surface.normal;
            surface.clearcoatNormal = -surface.clearcoatNormal;
        }
        // A smooth normal can face away at the silhouette. Use the actual face
        // normal there rather than passing a negative outgoing cosine to GGX.
        if (dot(surface.normal, wo) <= 0.f) surface.normal = geometricNormal;
        if (dot(surface.clearcoatNormal, wo) <= 0.f) surface.clearcoatNormal = geometricNormal;
    }

    inline Point meshBsdfPoint(const MeshSurface& surface) {
        Point p;
        p.albedo = surface.baseColor;
        p.metalness = surface.metallic;
        p.roughness = surface.roughness;
        p.alpha_r = 1.f;
        p.alpha_t = surface.transmission;
        // KHR_materials_ior uses zero as a sentinel for total reflection.
        // Keep the original value for F0 but use a finite ratio for Snell's law.
        p.ior = surface.ior > 0.f ? surface.ior : 1.e6f;
        return p;
    }

    inline float3 meshDielectricF0(const MeshSurface& surface) {
        const float eta = (surface.ior - 1.f) / (surface.ior + 1.f);
        return min(surface.specularColor * (eta * eta), 1.f);
    }

    // Anisotropic Trowbridge-Reitz distribution with separable Smith masking.
    // The path sampler still uses the isotropic proposal and its matching PDF.
    inline float anisotropicMeshSpecular(const MeshSurface& surface, const SurfelGgxTerms& terms,
                                         float3 wi, float3 wo) {
        const auto n = surface.normal;
        const auto t = surface.anisotropyDirection;
        const auto b = cross(n, t);
        const auto roughness = sycl::fmax(surface.roughness, kMinimumGgxRoughness);
        const float ay = roughness * roughness;
        const float ax = ay + (1.f - ay) * surface.anisotropy * surface.anisotropy;
        const float hx = dot(t, terms.halfVector) / ax, hy = dot(b, terms.halfVector) / ay;
        const float norm2 = hx * hx + hy * hy + terms.nDotH * terms.nDotH;
        const auto denominator = [&](float3 v) {
            const float x = ax * dot(t, v), y = ay * dot(b, v), z = dot(n, v);
            return z + sycl::sqrt(x*x + y*y + z*z);
        };
        return M_1_PIf / (ax * ay * norm2 * norm2 * denominator(wi) * denominator(wo));
    }

    // Opaque part of the metallic-roughness mixture. Energy left by the
    // dielectric Fresnel term feeds the diffuse base. The metallic part has
    // colored F0 and no diffuse lobe. The remaining dielectric fraction uses
    // the existing transmissive path sampler.
    inline float3 meshReflectance(const MeshSurface& surface, const Point& point, float3 wi, float3 wo) {
        SurfelGgxTerms terms{};
        if (!computeSurfelGgxTerms(true, point, surface.normal, wi, wo, terms)) return {};
        const auto f0 = meshDielectricF0(surface);
        const auto fd = surface.specular * (f0 + (float3{1.f} - f0) * terms.schlickWeight);
        const auto fm = point.albedo + (float3{1.f} - point.albedo) * terms.schlickWeight;
        const float dielectric = (1.f - point.metalness) * (1.f - point.alpha_t);
        const float specular = surface.anisotropy > 0.f
            ? anisotropicMeshSpecular(surface, terms, wi, wo) : terms.specularWithoutFresnel;
        auto value = dielectric * (float3{1.f} - fd) * point.albedo * M_1_PIf
                   + (dielectric * fd + point.metalness * fm) * specular;

        if (dot(surface.sheenColor, surface.sheenColor) > 0.f) {
            // Charlie distribution and Neubelt visibility for the fabric layer.
            const float ci = dot(surface.normal, wi), co = dot(surface.normal, wo);
            const float invAlpha = 1.f / sycl::fmax(1.e-3f, surface.sheenRoughness * surface.sheenRoughness);
            const float sin2 = sycl::fmax(0.f, 1.f - terms.nDotH * terms.nDotH);
            const float d = (.5f * M_1_PIf) * (2.f + invAlpha) * sycl::pow(sin2, .5f * invAlpha);
            value += surface.sheenColor * (d / (4.f * (ci + co - ci * co)));
        }
        if (surface.clearcoat > 0.f) {
            SurfelGgxTerms coat{};
            Point top;
            top.roughness = surface.clearcoatRoughness;
            top.metalness = 0.f;
            if (computeSurfelGgxTerms(true, top, surface.clearcoatNormal, wi, wo, coat)) {
                const float weight = surface.clearcoat * (.04f + .96f * coat.schlickWeight);
                value = (1.f - weight) * value + float3{weight * coat.specularWithoutFresnel};
            }
        }
        return value;
    }

    inline float3 meshTransmissionTint(const MeshSurface& surface) {
        if (surface.thickness <= 0.f || surface.attenuationDistance <= 0.f)
            return surface.baseColor;
        const float distance = surface.thickness / surface.attenuationDistance;
        const auto tint = surface.attenuationColor;
        return surface.baseColor * float3{sycl::pow(tint.x(), distance), sycl::pow(tint.y(), distance),
                                           sycl::pow(tint.z(), distance)};
    }
}
