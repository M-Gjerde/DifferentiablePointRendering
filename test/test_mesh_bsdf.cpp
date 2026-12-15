// acpp -std=c++20 -IPale -Ivendor/glm -Ivendor/entt/src test/test_mesh_bsdf.cpp -o /tmp/pbr_bsdf && /tmp/pbr_bsdf
#include "Renderer/Kernels/PathScattering.h"
#include <cmath>
#include <stdexcept>
#include <iostream>

namespace {
    using namespace Pale;
    using namespace Pale::forward_path;

    void expect(float3 actual, float3 expected, float tolerance = 2.e-5f) {
        if (!(length(actual - expected) < tolerance))
            throw std::runtime_error("Mesh BSDF disagrees with reference");
    }

    Material material(const MeshSurface& s, float3 wo) {
        auto p = meshBsdfPoint(s);
        return Material(p, SurfelBrdfKind::Ggx, s.normal, wo, p.ior, &s);
    }

    void testReflection() {
        MeshSurface s;
        const auto n = float3{0.f, 0.f, 1.f};
        const auto wo = normalize(float3{.25f, -.3f, .9f});
        const auto wi = normalize(float3{-.21f, .27f, .95f});
        s.normal = n;
        s.clearcoatNormal = n;
        s.baseColor = {.6f,.2f,.15f};
        s.roughness = .4f;

        // PALE and glTF agree on dielectric and metallic endpoints.
        for (const float metallic : {0.f,1.f}) {
            s.metallic = metallic;
            const auto m = material(s, wo);
            const auto expected = evaluateSurfelBrdf(true, SurfelBrdfKind::Ggx, m.point, n, wi, wo);
            expect(meshOpaqueReflection(m, wi), expected);
            expect(evaluate(m, wi, {}).f, expected);
        }

        // Diffuse exports must stay Lambertian, including grazing angles.
        s.metallic = 0.f;
        s.specular = 0.f;
        const auto diffuse = material(s, wo);
        expect(meshOpaqueReflection(diffuse, wi), s.baseColor * M_1_PIf);
        rng::Xorshift128 rng(42);
        for (int i = 0; i < 100; ++i)
            expect(sample(diffuse, rng, {}).weight, s.baseColor);

        s.specular = .5f;
        s.ior = 2.f;
        s.specularColor = {1.f,.9f,.2f};
        s.roughness = 1.f;
        const auto f0 = s.specularColor * (.5f / 9.f);
        expect(meshOpaqueReflection(material(s,n), n),
               ((float3{1.f} - f0) * s.baseColor + .25f*f0) * M_1_PIf);

        // A zero IOR represents a perfectly reflective dielectric.
        s.ior = 0.f;
        s.specular = 1.f;
        s.specularColor = float3{1.f};
        expect(meshOpaqueReflection(material(s,n), n), float3{.25f*M_1_PIf});
        s.clearcoat = 1.f;
        s.clearcoatRoughness = .8f;
        s.anisotropy = .75f;
        s.anisotropyDirection = {1.f,0.f,0.f};
        s.sheenColor = {.2f,.1f,.1f};
        s.sheenRoughness = .3f;
        const auto enhanced = material(s, wo);
        expect(evaluate(enhanced, wi, {}).f, evaluate(material(s,wi), wo, {}).f, 1.e-4f);
    }

    void testTransmission() {
        MeshSurface s;
        s.normal = {0,0,1};
        s.transmission = 1.f;
        s.ior = 1.f;
        s.baseColor = {.2f,.6f,.9f};
        const auto wo = normalize(float3{.2f, .3f, .8f});
        rng::Xorshift128 rng(103);
        auto scatter = sample(material(s,wo), rng, {});
        expect(scatter.wi, -wo);
        expect(scatter.weight, s.baseColor);

        s.thickness = 2.f;
        s.attenuationDistance = 1.f;
        s.attenuationColor = {.8f, .4f, .3f};
        scatter = sample(material(s,wo), rng, {});
        expect(scatter.weight, s.baseColor * s.attenuationColor * s.attenuationColor);
    }
}

int main() {
    testReflection();
    testTransmission();
    std::cout << "PBR scattering tests passed\n";
}
