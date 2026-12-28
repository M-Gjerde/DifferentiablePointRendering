#pragma once

#include <cstdint>

// Plain, device-copyable glTF data shared by the importer and SYCL kernels.
// All texture indices are local to the source texture library until scene build.
namespace Pale::pbr {
    enum class Alpha : uint32_t { Opaque, Mask, Blend };
    enum class Display : uint32_t { Rendered, BaseColor, Roughness, Metallic, Normal, GeometricNormal, UV, Emission, Occlusion, Wireframe, Solid, Clay };

    constexpr bool usesStudioShading(Display mode) {
        return mode == Display::Solid || mode == Display::Clay;
    }

    constexpr bool requiresMesh(Display mode) {
        return mode == Display::UV || mode == Display::Occlusion || mode == Display::Wireframe;
    }

    struct Vertex {
        float uv[2]{};
        float uv1[2]{};
        float tangent[4]{};
        float color[4]{1.f,1.f,1.f,1.f};
    };

    struct Slot {
        uint32_t texture = UINT32_MAX;
        uint32_t texCoord = 0;
        float offset[2]{};
        float scale[2]{1.f,1.f};
        float rotation = 0.f;
    };

    struct Texture {
        uint32_t offset{}, width{}, height{}, levels{1};
        // glTF sampler constants
        uint32_t wrapS{10497}, wrapT{10497}, magFilter{9729}, minFilter{9987};
    };

    struct Material {
        float baseColor[4]{1.f,1.f,1.f,1.f};
        float metallic{1.f}, roughness{1.f}, ior{1.5f}, specular{1.f};
        float specularColor[3]{1.f,1.f,1.f};
        float emissive[3]{}, emissiveStrength{1.f};
        float normalScale{1.f}, occlusionStrength{1.f};
        Alpha alphaMode{Alpha::Opaque};
        float alphaCutoff{.5f};
        bool doubleSided{}, unlit{}, texturesEnabled{true};
        Slot baseColorTex, metallicRoughnessTex, normalTex, occlusionTex, emissiveTex;
        Slot specularTex, specularColorTex;
        float clearcoat{}, clearcoatRoughness{}, transmission{}, thickness{};
        float attenuationDistance{3.402823466e+38f}, attenuationColor[3]{1.f,1.f,1.f};
        float sheenColor[3]{}, sheenRoughness{}, anisotropy{}, anisotropyRotation{};
        Slot clearcoatTex, clearcoatRoughnessTex, clearcoatNormalTex, transmissionTex, thicknessTex;
        Slot sheenColorTex, sheenRoughnessTex, anisotropyTex;
        float clearcoatNormalScale{1.f};
    };

    enum class LightType : uint32_t { Point, Spot, Directional };
    struct Light {
        LightType type{LightType::Point};
        float position[3]{}, direction[3]{0.f,0.f,-1.f};
        float color[3]{1.f,1.f,1.f}, intensity{1.f}, range{};
        float innerConeAngle{}, outerConeAngle{.785398163f};
    };
}
