#include "Asset/PbrEnvironment.h"
#include "Renderer/Kernels/CameraDirectLighting.h"

#include <cassert>
#include <cmath>
#include <iostream>

namespace {
    using namespace Pale;

    void punctualAttenuation() {
        pbr::Light light;
        light.position[2] = 2.f;
        light.intensity = 4.f;
        const auto sample = samplePunctual(light, {});
        assert(sample.wi == float3(0, 0, 1));
        assert(sample.irradiance == float3(1));
        assert(sample.distance == 2.f);
        light.range = 2.f;
        assert(samplePunctual(light, {}).irradiance == float3{});
        light.range = 0.f;
        light.type = pbr::LightType::Spot;
        assert(samplePunctual(light, {}).irradiance == float3(1));
        assert(samplePunctual(light, {5, 0, 0}).irradiance == float3{});
        light.type = pbr::LightType::Directional;
        assert(samplePunctual(light, {}).irradiance == float3(4));
        assert(samplePunctual(light, {5, 0, 0}).irradiance == float3(4));
        for (auto& lamp : pbr::studioLights())
            assert(std::fabs(length(samplePunctual(lamp, {}).wi) - 1.f) < 1.e-6f);
    }

    void shadowTransmission() {
        GPUSceneBuffers scene;
        PathTracerSettings settings;
        pbr::Light light;
        light.type = pbr::LightType::Directional;
        light.intensity = 4.f;
        scene.pbrLights = &light;
        scene.pbrLightCount = 1;
        const auto illuminate = [&] {
            return estimatePbrLights(scene, settings, {}, {0, 0, 1}, RayEpsilon,
                                     [](float3) { return float3{1.f}; });
        };
        assert(illuminate() == float3(4));

        // Put a triangle one unit above the origin. First check a legacy
        // opaque mesh, then switch to an imported material with vertex alpha.
        Vertex vertices[3] = {{{-1, -1, 1}}, {{0, 1, 1}}, {{1, -1, 1}}};
        Triangle triangle{0, 1, 2};
        BLASRange range{0, 1};
        BVHNode node{{-1, -1, .9f}, {1, 1, 1.1f}, 0, 1};
        TLASNode tlas{node.aabbMin, node.aabbMax, 0, 1};
        Transform transform{};
        for (int i = 0; i < 4; ++i)
            transform.worldToObject.row[i][i] = transform.objectToWorld.row[i][i] = 1.f;
        InstanceRecord instance{};
        instance.geometryType = GeometryType::Mesh;
        GPUMaterial mat{};
        scene.vertices = vertices;
        scene.triangles = &triangle;
        scene.triangleCount = 1;
        scene.blasRanges = &range;
        scene.blasNodes = &node;
        scene.tlasNodes = &tlas;
        scene.tlasNodeCount = 1;
        scene.transforms = &transform;
        scene.instances = &instance;
        scene.materials = &mat;
        assert(illuminate() == float3{});

        pbr::Material pmat;
        pbr::Vertex verts[3];
        for (auto& v : verts) v.color[3] = .5f;
        scene.pbrMaterials = &pmat;
        mat.pbrIndex = 0;
        scene.pbrVertices = verts;
        pmat.alphaMode = pbr::Alpha::Blend;
        pmat.baseColor[3] = .5f;
        scene.hasBlend = true;
        assert(illuminate() == float3(3));
        pmat.alphaMode = pbr::Alpha::Mask;
        assert(illuminate() == float3(4));

        // The triangle behind the point lamp must no longer contribute.
        pmat.alphaMode = pbr::Alpha::Opaque;
        light.type = pbr::LightType::Point;
        light.position[2] = .5f;
        assert(illuminate() == float3(16));
    }

    void environmentSampling() {
        GPUSceneBuffers scene;
        assert(pbrEnvironmentRadiance(scene, {}) == float3{});
        scene.pbrEnvironmentIntensity = .25f;
        assert(pbrEnvironmentRadiance(scene, {}) == float3(.25f));
        float3 pixels[] = {{1, 1, 1}, {3, 3, 3}, {5, 5, 5}, {7, 7, 7}};
        scene.pbrEnvironmentWidth = scene.pbrEnvironmentHeight = 2;
        scene.pbrEnvironment = pixels;
        assert(pbrEnvironmentRadiance(scene, {1, 0, 0}) == float3(1));
        assert(pbrEnvironmentRadiance(scene, {-1, 0, 0}) == float3(1));
        assert(pbrEnvironmentRadiance(scene, {0, 0, 1}) == float3(.5f));
        assert(pbrEnvironmentRadiance(scene, {0, 0, -1}) == float3(1.5f));
    }

    void matchedLighting() {
        GPUSceneBuffers scene;
        pbr::Light lamp;
        lamp.type = pbr::LightType::Directional;
        lamp.intensity = M_PIf;
        scene.pbrLights = &lamp;
        scene.pbrLightCount = 1;
        scene.pbrEnvironmentIntensity = .25f;
        PathTracerSettings settings;
        settings.surfelBrdfKind = SurfelBrdfKind::Lambertian;

        // A zero-specular PALE export is Lambertian under both the lamp and
        // the constant environment. The two representations must agree.
        MeshSurface surface{};
        surface.baseColor = float3{.1f, .4f, .8f};
        surface.specular = 0.f;
        surface.roughness = 1.f;
        const auto n = surface.normal = float3{0.f, 0.f, 1.f};
        const auto point = forward_path::meshBsdfPoint(surface);
        const forward_path::Material material(point, SurfelBrdfKind::Ggx, n, n, point.ior, &surface);
        const auto surfel = cameraPbrLighting(scene, settings, 0, {}, n, point.albedo, RayEpsilon, &point, n);
        const auto mesh = estimatePbrLights(scene, settings, {}, n, RayEpsilon, [&](float3 wi) {
            return forward_path::meshOpaqueReflection(material, wi);
        }) + estimatePbrEnvironment(scene, settings, {}, RayEpsilon, material, 0);
        assert(length(surfel - point.albedo * 1.25f) < 1.e-5f);
        assert(length(mesh - surfel) < 1.e-5f);
    }
}

int main() {
    punctualAttenuation();
    shadowTransmission();
    environmentSampling();
    matchedLighting();
    std::cout << "PBR lighting tests passed\n";
}
