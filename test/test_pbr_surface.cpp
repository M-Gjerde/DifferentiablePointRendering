// acpp -std=c++20 -IPale -Ivendor/glm -Ivendor/entt/src test/test_pbr_surface.cpp -o /tmp/pbr_surface && /tmp/pbr_surface
#include "Renderer/Kernels/MeshSurface.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
    using namespace Pale;

    void expect(float value, float expected, float tolerance = 1.e-5f) {
        if (!(std::abs(value - expected) <= tolerance))
            throw std::runtime_error("Expected " + std::to_string(expected) + ", got " + std::to_string(value));
    }

    void testSampling() {
        // Two pixels followed by their one-pixel mip. RGBA data is packed R first.
        uint32_t pixels[] = {0x00000000, 0xffffffff, 0x80808080};
        pbr::Texture texture{0,2,1,2};
        GPUSceneBuffers scene{};
        scene.pbrTexels = pixels;
        scene.pbrTextures = &texture;
        pbr::Slot slot{0};
        const auto read = [&](float u, float diameter = 0.f) {
            mesh_texture::Coordinates coords{};
            coords.uv[0] = {u, 0.f};
            coords.diameter[0] = diameter;
            return mesh_texture::sample(scene, slot, coords, true);
        };
        expect(read(.5f).x(), .5f); // linear interpolation of decoded values
        expect(read(0.f).x(), .5f); // repeat seam
        expect(read(-.25f).x(), 1.f);
        texture.wrapS = 33648;
        expect(read(-.25f).x(), 0.f);
        expect(read(1.75f).x(), 0.f);
        expect(read(1.f).x(), 1.f);
        texture.wrapS = 33071;
        expect(read(1.75f).x(), 1.f);
        expect(read(-.25f).x(), 0.f);
        texture.magFilter = 9728;
        expect(read(.49f).x(), 0.f);
        expect(read(.51f).x(), 1.f);
        expect(read(.25f,1.f).x(), .2158605f);
        expect(read(.25f,1.f).w(), 128.f/255.f);
        expect(read(.25f,std::sqrt(.5f)).x(), .2158605f/2.f);
        texture.minFilter = 9984;
        expect(read(.49f,.65f).x(), 0.f);
        expect(read(.49f,.75f).x(), .2158605f);
        slot.offset[0] = .5f;
        expect(read(.25f).x(), 1.f);
        slot.rotation = 3.14159265f;
        expect(read(.25f).x(), 0.f);
    }

    void testSurface() {
        Vertex vertices[3]{};
        vertices[1].pos = {1,0,0};
        vertices[2].pos = {0,1,0};
        for (auto& vertex : vertices) vertex.norm = {0,0,1};
        pbr::Vertex attributes[3]{};
        attributes[1].uv[0] = attributes[2].uv[1] = 1.f;
        attributes[2].color[3] = 0.f;
        attributes[1].color[0] = 0.f;
        Triangle triangle{0,1,2};
        Transform transform{identity4x4(), identity4x4()};
        GPUMaterial binding{};
        binding.pbrIndex = 0;
        InstanceRecord instance{};
        pbr::Material mat{};
        mat.baseColorTex.texture = mat.metallicRoughnessTex.texture = 0;
        mat.emissiveTex.texture = 0;
        mat.emissive[0] = .25f;
        mat.emissiveStrength = 12.f;
        mat.alphaMode = pbr::Alpha::Blend;
        mat.specular = 0.f;
        mat.roughness = .5f;
        mat.metallic = .25f;
        uint32_t pixels[] = {0x80ff4080, 0xff80ff80, 0x80ff4080, 0xff80ff80};
        pbr::Texture texture{0,2,2,1};
        GPUSceneBuffers scene{};
        scene.vertices = vertices;
        scene.triangles = &triangle;
        scene.transforms = &transform;
        scene.materials = &binding;
        scene.pbrVertices = attributes;
        scene.pbrMaterials = &mat;
        scene.pbrTextures = &texture;
        scene.pbrTexels = pixels;
        const float2 bary{.25f,.25f};
        const auto sample = [&] { return evaluateMeshSurface(scene, instance, 0, bary, {0,0,1}); };
        auto s = sample();
        expect(s.baseColor.x(), .75f*.2158605f);
        expect(s.roughness, .5f*64.f/255.f);
        expect(s.metallic, .25f);
        expect(s.occlusion, 1.f);
        expect(s.specular, 0.f);
        expect(s.opacity, .75f*128.f/255.f);
        expect(meshOpacity(scene,0,0,bary), s.opacity);
        expect(s.emission.x(), 3.f*.2158605f);
        expect(meshEmission(scene,0,0,bary).x(), s.emission.x());
        expect(meshDiagnostic(s, {0,0,1}, bary, pbr::Display::UV).y(), .25f);
        CameraGPU camera{};
        camera.view = identity4x4();
        const auto lit = meshDiagnostic(s, {0,0,1}, bary, pbr::Display::Solid, camera);
        expect(lit.x(), solidMeshShading({0,0,1}).x());
        expect(lit.x(), lit.y());
        const auto clay = meshDiagnostic(s, {0,0,1}, bary, pbr::Display::Clay, camera);
        if (!(clay.x() > clay.y() && clay.y() > clay.z() && clay.z() > 0.f &&
              clayMeshShading({0,1,0}).x() > clay.x() && clay.x() > clayMeshShading({0,-1,0}).x()))
            throw std::runtime_error("Expected warm clay with a soft overhead key");
        MeshSurface plain;
        plain.normal = s.normal;
        if (!(meshDiagnostic(plain, {0,0,1}, bary, pbr::Display::Clay, camera) == clay))
            throw std::runtime_error("Clay should ignore material and emission");
        expect(meshVertexNormal(scene, instance, triangle, bary, {0,0,-1}).z(), -1.f);
        if (!(solidMeshShading({0,1,0}).x() > lit.x() && lit.x() > solidMeshShading({0,-1,0}).x()))
            throw std::runtime_error("Expected directional studio lighting");
        mat.alphaMode = pbr::Alpha::Mask;
        expect(meshOpacity(scene,0,0,bary), 0.f);
        mat.alphaCutoff = .25f;
        expect(meshOpacity(scene,0,0,bary), 1.f);

        for (auto& attr : attributes) attr.uv1[0] = .75f;
        mat.normalTex.texture = 0;
        mat.normalTex.texCoord = 1;
        mat.transmissionTex.texture = mat.clearcoatRoughnessTex.texture = mat.sheenRoughnessTex.texture = 0;
        mat.transmission = mat.clearcoatRoughness = mat.sheenRoughness = 1.f;
        s = sample();
        expect(s.normal.y(), 1.f, .001f);
        expect(s.transmission, 128.f/255.f);
        expect(s.clearcoatRoughness, 64.f/255.f);
        expect(s.sheenRoughness, 128.f/255.f);
        // Exercise all fifteen slots in one pass, including the distinction
        // between sRGB and linear lookups into the same underlying image.
        mat.occlusionTex.texture = mat.clearcoatTex.texture = mat.clearcoatNormalTex.texture = 0;
        mat.specularTex.texture = mat.specularColorTex.texture = mat.thicknessTex.texture = 0;
        mat.sheenColorTex.texture = mat.anisotropyTex.texture = 0;
        mat.specular = mat.clearcoat = mat.thickness = mat.sheenColor[0] = mat.anisotropy = 1.f;
        mat.occlusionStrength = .5f;
        s = sample();
        expect(s.specular, 128.f/255.f);
        expect(s.specularColor.x(), .2158605f);
        expect(s.occlusion, .5f + .5f*128.f/255.f);
        expect(s.clearcoat, 128.f/255.f);
        expect(s.clearcoatNormal.z(), 255.f / std::sqrt(1.f + 127.f*127.f + 255.f*255.f));
        expect(s.thickness, 64.f/255.f);
        expect(s.sheenColor.x(), .2158605f);
        expect(s.anisotropy, 1.f);
        expect(length(s.anisotropyDirection), 1.f);
        expect(dot(s.anisotropyDirection, s.normal), 0.f);
        for (auto& attr : attributes) {
            attr.tangent[0] = 1.f;
            attr.tangent[3] = -1.f;
        }
        expect(sample().normal.y(), -1.f, .001f);
        mat.texturesEnabled = false;
        expect(sample().roughness, mat.roughness);
        expect(sample().normal.z(), 1.f);
        expect(meshOpacity(scene,0,0,bary), 1.f);
        for (auto& vertex : vertices) vertex.norm = {1,0,1};
        transform.objectToWorld.row[0][0] = 2.f;
        transform.worldToObject.row[0][0] = .5f;
        expect(sample().normal.x(), 1.f/std::sqrt(5.f));
    }
}

int main() {
    testSampling();
    testSurface();
    std::cout << "PBR surface tests passed\n";
}
