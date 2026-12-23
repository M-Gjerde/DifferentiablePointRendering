#pragma once

#include "MeshTexture.h"

namespace Pale {
    // Evaluated in scene-linear RGB. Normals are world-space and front-facing
    // according to the asset's winding. The integrator orients them to the ray.
    struct MeshSurface {
        float3 normal{}, baseColor{}, emission{}, specularColor{1.f};
        float roughness{}, metallic{}, specular{1.f}, ior{1.5f}, opacity{1.f}, occlusion{1.f};
        float2 uv{};
        bool unlit{};
        float3 clearcoatNormal{}, sheenColor{}, anisotropyDirection{}, attenuationColor{1.f};
        float clearcoat{}, clearcoatRoughness{}, sheenRoughness{}, anisotropy{};
        float transmission{}, thickness{}, attenuationDistance{};
    };

    namespace mesh_surface {
        inline float3 rgb(const float* c) { return {c[0], c[1], c[2]}; }
        inline float3 rgb(const float4& c) { return float3{c.v}; }
        inline float2 texcoord(const pbr::Vertex& v, uint32_t set) {
            return set == 1 ? float2{v.uv1[0], v.uv1[1]} : float2{v.uv[0], v.uv[1]};
        }
        inline float3 unit(float3 v, float3 fallback) {
            const float length2 = dot(v, v);
            return length2 > 1.e-20f && sycl::isfinite(length2) ? v * sycl::rsqrt(length2) : fallback;
        }

        struct Attributes {
            const pbr::Vertex &a, &b, &c;
            float w, u, v;

            Attributes(const GPUSceneBuffers& scene, const Triangle& tri, float2 bary)
                : a(scene.pbrVertices[tri.v0]), b(scene.pbrVertices[tri.v1]), c(scene.pbrVertices[tri.v2]),
                  w(1.f-bary.x()-bary.y()), u(bary.x()), v(bary.y()) {}

            mesh_texture::Coordinates coordinates(float pixelAreaRatio = 0.f) const {
                mesh_texture::Coordinates result;
                for (uint32_t set = 0; set < 2; ++set) {
                    const auto origin = texcoord(a, set);
                    const auto dU = texcoord(b, set) - origin, dV = texcoord(c, set) - origin;
                    result.uv[set] = origin + dU*u + dV*v;
                    if (pixelAreaRatio > 0.f)
                        result.diameter[set] = sycl::sqrt(pixelAreaRatio *
                            sycl::fabs(dU.x()*dV.y() - dU.y()*dV.x()));
                }
                return result;
            }

            float alpha() const { return w*a.color[3] + u*b.color[3] + v*c.color[3]; }
        };

        inline float opacity(const pbr::Material& mat, float alpha) {
            if (mat.alphaMode == pbr::Alpha::Opaque) return 1.f;
            if (mat.alphaMode == pbr::Alpha::Mask) return alpha >= mat.alphaCutoff ? 1.f : 0.f;
            return sycl::clamp(alpha, 0.f, 1.f);
        }

        inline float3 emission(const GPUSceneBuffers& scene, const pbr::Material& mat,
                               const mesh_texture::Coordinates& coords) {
            const auto base = rgb(mat.emissive) * mat.emissiveStrength;
            if (mat.texturesEnabled && mat.emissiveTex.texture != UINT32_MAX)
                return base * rgb(mesh_texture::sample(scene, mat.emissiveTex, coords, true));
            return base;
        }

        struct TangentFrame {
            float3 t, b;
        };

        // Use the provided glTF tangent and its handedness when available.
        // Otherwise derive the frame from world-space triangle edges and the
        // actual UV set used by this texture, including mirrored UV charts.
        inline TangentFrame frame(const Attributes& attr, const pbr::Slot& slot,
                                  const float3x3& linear, float3 e1, float3 e2, float3 n) {
            const auto tangent = rgb(attr.a.tangent)*attr.w + rgb(attr.b.tangent)*attr.u + rgb(attr.c.tangent)*attr.v;
            float3 t = linear * tangent;
            float handedness = attr.a.tangent[3] * (det(linear) < 0.f ? -1.f : 1.f);
            if (handedness == 0.f || dot(t,t) < 1.e-20f) {
                const auto uv0 = mesh_texture::transformUV(slot, texcoord(attr.a, slot.texCoord));
                const auto uv1 = mesh_texture::transformUV(slot, texcoord(attr.b, slot.texCoord)) - uv0;
                const auto uv2 = mesh_texture::transformUV(slot, texcoord(attr.c, slot.texCoord)) - uv0;
                const float determinant = uv1.x()*uv2.y() - uv1.y()*uv2.x();
                if (determinant != 0.f) {
                    t = (e1*uv2.y() - e2*uv1.y()) / determinant;
                    const auto b = (e2*uv1.x() - e1*uv2.x()) / determinant;
                    handedness = dot(cross(n,t), b);
                }
            }
            const float3 axis = sycl::fabs(n.z()) < .99f ? float3{0.f,0.f,1.f} : float3{0.f,1.f,0.f};
            t = unit(t - n*dot(t,n), normalize(cross(axis,n)));
            return {t, cross(n,t)*(handedness < 0.f ? -1.f : 1.f)};
        }

        inline float3 mappedNormal(float3 n, const TangentFrame& frame, float4 texel, float scale) {
            const auto local = rgb(texel)*2.f - float3{1.f};
            return unit((frame.t*local.x() + frame.b*local.y())*scale + n*local.z(), n);
        }
    }

    // Lightweight queries for alpha-tested traversal and emissive triangle
    // sampling. Emission is unassociated, so its caller applies coverage once.
    inline float meshOpacity(const GPUSceneBuffers& scene, uint32_t pbrIndex,
                             uint32_t triangleIndex, float2 barycentric) {
        const auto& mat = scene.pbrMaterials[pbrIndex];
        if (mat.alphaMode == pbr::Alpha::Opaque) return 1.f;
        const mesh_surface::Attributes attr(scene, scene.triangles[triangleIndex], barycentric);
        float alpha = mat.baseColor[3] * attr.alpha();
        if (mat.texturesEnabled && mat.baseColorTex.texture != UINT32_MAX)
            alpha *= mesh_texture::sample(scene, mat.baseColorTex, attr.coordinates()).w();
        return mesh_surface::opacity(mat, alpha);
    }

    inline float3 meshEmission(const GPUSceneBuffers& scene, uint32_t pbrIndex,
                               uint32_t triangleIndex, float2 barycentric) {
        const auto& mat = scene.pbrMaterials[pbrIndex];
        if (!mat.texturesEnabled || mat.emissiveTex.texture == UINT32_MAX)
            return mesh_surface::rgb(mat.emissive) * mat.emissiveStrength;
        const mesh_surface::Attributes attr(scene, scene.triangles[triangleIndex], barycentric);
        return mesh_surface::emission(scene, mat, attr.coordinates());
    }

    inline float3 meshVertexNormal(const GPUSceneBuffers& scene, const InstanceRecord& instance,
                                   const Triangle& tri, float2 bary, float3 geometricNormalW) {
        const auto n = scene.vertices[tri.v0].norm * (1.f - bary.x() - bary.y()) +
                       scene.vertices[tri.v1].norm * bary.x() + scene.vertices[tri.v2].norm * bary.y();
        const auto& transform = scene.transforms[instance.transformIndex];
        const auto world = mesh_surface::unit(transpose(linearPart(transform.worldToObject)) * n, geometricNormalW);
        return dot(world, geometricNormalW) < 0.f ? -world : world;
    }

    inline MeshSurface evaluateMeshSurface(const GPUSceneBuffers& scene, const InstanceRecord& instance,
                                          uint32_t triangleIndex, float2 barycentric,
                                          float3 geometricNormalW, float footprint = 0.f) {
        using namespace mesh_surface;
        const auto& mat = scene.pbrMaterials[scene.materials[instance.materialIndex].pbrIndex];
        const auto& tri = scene.triangles[triangleIndex];
        const auto &a = scene.vertices[tri.v0], &b = scene.vertices[tri.v1], &c = scene.vertices[tri.v2];
        const auto& transform = scene.transforms[instance.transformIndex];
        const auto linear = linearPart(transform.objectToWorld);
        const float3 e1 = linear * (b.pos - a.pos), e2 = linear * (c.pos - a.pos);
        const Attributes attr(scene, tri, barycentric);
        // Estimate the UV footprint using the area ratio of this triangle in
        // texture space and world space. An exact camera ray has footprint 0.
        const float ratio = footprint > 0.f ?
            footprint*footprint / sycl::fmax(length(cross(e1,e2)), 1.e-20f) : 0.f;
        const auto coord = attr.coordinates(ratio);
        const auto n = meshVertexNormal(scene, instance, tri, barycentric, geometricNormalW);

        MeshSurface s;
        s.uv = coord.uv[0];
        s.unlit = mat.unlit;
        const auto color = rgb(attr.a.color)*attr.w + rgb(attr.b.color)*attr.u + rgb(attr.c.color)*attr.v;
        s.baseColor = rgb(mat.baseColor) * color;
        float alpha = mat.baseColor[3] * attr.alpha();
        s.roughness = mat.roughness;
        s.metallic = mat.metallic;
        s.ior = mat.ior;
        s.specular = mat.specular;
        s.specularColor = rgb(mat.specularColor);
        s.emission = rgb(mat.emissive) * mat.emissiveStrength;
        s.normal = s.clearcoatNormal = n;
        s.clearcoat = mat.clearcoat;
        s.clearcoatRoughness = mat.clearcoatRoughness;
        s.transmission = mat.transmission;
        s.thickness = mat.thickness;
        s.attenuationColor = rgb(mat.attenuationColor);
        s.attenuationDistance = mat.attenuationDistance;
        s.sheenColor = rgb(mat.sheenColor);
        s.sheenRoughness = mat.sheenRoughness;
        s.anisotropy = mat.anisotropy;
        float2 direction{1.f,0.f};

        // AdaptiveCpp inlines the texture sampler into each call site. Use one
        // dynamic call site and apply each texel as we go, avoiding a private
        // array of slot descriptors or temporary samples per ray.
        enum Channel : uint32_t {
            Base, MetallicRoughness, Normal, Occlusion, Emissive, Specular, SpecularColor,
            Coat, CoatRoughness, CoatNormal, Transmission, Thickness, Sheen, SheenRoughness,
            Anisotropy, Count
        };
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
        for (uint32_t channel = 0; mat.texturesEnabled && channel < Count; ++channel) {
            const pbr::Slot* slot;
            switch (channel) {
                case Base: slot = &mat.baseColorTex; break;
                case MetallicRoughness: slot = &mat.metallicRoughnessTex; break;
                case Normal: slot = &mat.normalTex; break;
                case Occlusion: slot = &mat.occlusionTex; break;
                case Emissive: slot = &mat.emissiveTex; break;
                case Specular: slot = &mat.specularTex; break;
                case SpecularColor: slot = &mat.specularColorTex; break;
                case Coat: slot = &mat.clearcoatTex; break;
                case CoatRoughness: slot = &mat.clearcoatRoughnessTex; break;
                case CoatNormal: slot = &mat.clearcoatNormalTex; break;
                case Transmission: slot = &mat.transmissionTex; break;
                case Thickness: slot = &mat.thicknessTex; break;
                case Sheen: slot = &mat.sheenColorTex; break;
                case SheenRoughness: slot = &mat.sheenRoughnessTex; break;
                case Anisotropy: slot = &mat.anisotropyTex; break;
                default: continue;
            }
            if (slot->texture == UINT32_MAX) continue;
            const bool srgb = channel == Base || channel == Emissive || channel == SpecularColor || channel == Sheen;
            const auto texel = mesh_texture::sample(scene, *slot, coord, srgb);
            switch (channel) {
                case Base: s.baseColor *= rgb(texel); alpha *= texel.w(); break;
                case MetallicRoughness: s.roughness *= texel.y(); s.metallic *= texel.z(); break;
                case Normal:
                case CoatNormal: {
                    const auto basis = frame(attr, *slot, linear, e1, e2, n);
                    const auto scale = channel == Normal ? mat.normalScale : mat.clearcoatNormalScale;
                    const auto mapped = mappedNormal(n, basis, texel, scale);
                    if (channel == Normal) s.normal = mapped;
                    else s.clearcoatNormal = mapped;
                    break;
                }
                case Occlusion: s.occlusion = 1.f + mat.occlusionStrength * (texel.x() - 1.f); break;
                case Emissive: s.emission *= rgb(texel); break;
                case Specular: s.specular *= texel.w(); break;
                case SpecularColor: s.specularColor *= rgb(texel); break;
                case Coat: s.clearcoat *= texel.x(); break;
                case CoatRoughness: s.clearcoatRoughness *= texel.y(); break;
                case Transmission: s.transmission *= texel.x(); break;
                case Thickness: s.thickness *= texel.y(); break;
                case Sheen: s.sheenColor *= rgb(texel); break;
                case SheenRoughness: s.sheenRoughness *= texel.w(); break;
                case Anisotropy:
                    s.anisotropy *= texel.z();
                    direction = {2.f*texel.x()-1.f, 2.f*texel.y()-1.f};
                    break;
            }
        }
        s.opacity = opacity(mat, alpha);
        if (s.anisotropy > 0.f) {
            const float x = direction.x(), y = direction.y();
            const float cs = sycl::cos(mat.anisotropyRotation), sn = sycl::sin(mat.anisotropyRotation);
            const auto basis = frame(attr, mat.anisotropyTex, linear, e1, e2, s.normal);
            s.anisotropyDirection = unit(basis.t*(x*cs-y*sn) + basis.b*(x*sn+y*cs), basis.t);
        }
        return s;
    }

    // Neutral studio lights rotate with the viewport. Only mesh geometry
    // contributes, so the shape stays readable even in an unlit reconstruction.
    inline float3 solidMeshShading(float3 n) {
        const float key = sycl::fmax(0.f, dot(n, float3{-.48f, .68f, .55f}));
        const float fill = sycl::fmax(0.f, dot(n, float3{.82f, .06f, .57f}));
        const float rim = sycl::fmax(0.f, dot(n, float3{.36f, .83f, -.42f}));
        const float gloss = sycl::fmax(0.f, dot(n, float3{-.27f, .39f, .88f}));
        const float value = .075f + .045f * n.y() + .43f * key + .15f * fill +
                            .32f * rim * rim + .19f * sycl::pown(gloss, 32);
        return float3{value, value, value * 1.025f};
    }

    // Warm matte clay. A broad overhead key and soft fill reveal changes in
    // orientation without highlights from the reconstructed material.
    inline float3 clayMeshShading(float3 n) {
        const float key = sycl::fmax(0.f, .14f + .86f * dot(n, float3{.36f, .8f, .48f}));
        const float fill = sycl::fmax(0.f, dot(n, float3{-.8f, .15f, .58f}));
        const float light = .23f + .085f * n.y() + .62f * key + .12f * fill;
        return float3{.87f, .415f, .235f} * light;
    }

    inline float3 meshDiagnostic(const MeshSurface& s, float3 geometricNormal, float2 bary, pbr::Display mode,
                                 const CameraGPU& camera = {}) {
        using enum pbr::Display;
        switch (mode) {
            case Solid: return solidMeshShading(linearPart(camera.view) * s.normal);
            case Clay: return clayMeshShading(linearPart(camera.view) * s.normal);
            case BaseColor: return s.baseColor;
            case Roughness: return float3{s.roughness};
            case Metallic: return float3{s.metallic};
            case Normal: return s.normal*.5f + float3{.5f};
            case GeometricNormal: return geometricNormal*.5f + float3{.5f};
            case UV: return {s.uv.x()-sycl::floor(s.uv.x()), s.uv.y()-sycl::floor(s.uv.y()), 0.f};
            case Emission: return s.emission;
            case Occlusion: return float3{s.occlusion};
            case Wireframe: {
                const float edge = min(1.f-bary.x()-bary.y(), min(bary.x(),bary.y()));
                return edge < .035f ? float3{.015f} : s.baseColor*.65f + float3{.15f};
            }
            case Rendered: return s.baseColor;
        }
        return {};
    }
}
