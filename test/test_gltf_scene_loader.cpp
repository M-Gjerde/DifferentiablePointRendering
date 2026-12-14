#include "Asset/GltfSceneLoader.h"
#include <stb_image_write.h>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>

namespace {
    using namespace Pale::pbr;
    namespace fs = std::filesystem;

    struct Scratch {
        fs::path path = fs::temp_directory_path() / ("pale-gltf-" + std::to_string(std::random_device{}()));
        Scratch() {
            if (!fs::create_directory(path)) throw std::runtime_error("Cannot create glTF test directory");
        }
        ~Scratch() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    // Interleaved position, normalized UV and normalized RGBA with a non-indexed
    // triangle. Red/green on row zero and blue/purple on row one detect UV flips.
    struct VertexData { float position[3]; uint16_t uv[2]; uint8_t rgba[4]; };
    constexpr VertexData triangle[] = {
        {{0, 0, 0}, {0, 0},     {255, 0, 0, 255}},
        {{2, 0, 0}, {65535, 0}, {0, 255, 0, 128}},
        {{0, 2, 0}, {0, 65535}, {0, 0, 255, 0}}
    };
    static_assert(sizeof(triangle) == 60);

    const std::string fixture = R"({
      "asset":{"version":"2.0","generator":"PALE reconstruction exporter","extras":{"meters_per_unit":2}},
      "scene":1, "scenes":[{"nodes":[]},{"nodes":[0]}],
      "nodes":[
        {"translation":[2,4,6],"children":[1,2,3,4]},
        {"mesh":0,"name":"Beta emitter","extras":{"pale_surfel_index":0}},
        {"mesh":0,"translation":[2,0,0],"scale":[2,1,1]},
        {"camera":0,"extensions":{"KHR_lights_punctual":{"light":0}}},
        {"camera":1,"extensions":{"KHR_lights_punctual":{"light":1}}}
      ],
      "cameras":[
        {"type":"perspective","perspective":{"yfov":0.65,"znear":0.2},
         "extras":{"width":500,"height":500,"fx":751,"fy":751,"cx":249.5,"cy":249.5}},
        {"type":"orthographic","orthographic":{"xmag":4,"ymag":2,"znear":0,"zfar":100}}
      ],
      "extensionsRequired":["KHR_lights_punctual","KHR_materials_specular"],
      "extensions":{"KHR_lights_punctual":{"lights":[
          {"type":"spot","intensity":2732,"range":10,"spot":{"innerConeAngle":0.1,"outerConeAngle":0.4}},
          {"type":"directional","intensity":1366,"color":[1,0.5,0.1]}]}},
      "buffers":[{"uri":"data%20file.bin","byteLength":60}],
      "bufferViews":[{"buffer":0,"byteLength":60,"byteStride":20}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"type":"VEC3","count":3},
        {"bufferView":0,"byteOffset":12,"componentType":5123,"normalized":true,"type":"VEC2","count":3},
        {"bufferView":0,"byteOffset":16,"componentType":5121,"normalized":true,"type":"VEC4","count":3}
      ],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"COLOR_0":2},"material":0}]}],
      "materials":[{
        "alphaMode":"BLEND","emissiveFactor":[1,1,1],
        "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}},
        "extensions":{"KHR_materials_specular":{"specularFactor":0},
                      "KHR_materials_emissive_strength":{"emissiveStrength":23}}
      }],
      "textures":[{"source":0},{"source":0,"sampler":0}],"samplers":[{"wrapT":33071}],
      "images":[{"uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFUlEQVR4nGP4z8DwHwyB9H+Hhv+CAERhB8vkoxc5AAAAAElFTkSuQmCC"}]
    })";

    void checkScene(const Scene& scene) {
        assert(scene.paleExport && scene.metersPerUnit == 2);
        assert(scene.instances.size() == 2 && scene.cameras.size() == 2 && scene.lights.size() == 2);
        const auto& a = scene.instances.front();
        const auto& b = scene.instances.back();
        assert(a.primitive == b.primitive && a.betaEmitter && !b.betaEmitter);
        const auto& p = *a.primitive;
        assert(glm::vec3(a.transform[3]) == glm::vec3(1,-3,2));
        assert(glm::vec3(b.transform * glm::vec4(p.positions.at(1),1)) == glm::vec3(4,-3,2));
        assert(p.indices.size() == 3 && p.normals.at(0) == glm::vec3(0,0,1));
        assert(p.vertices.at(2).uv[1] == 1 && p.vertices[0].tangent[0] == 1);
        assert(p.vertices[1].color[3] == 128.f / 255.f);
        const auto& m = p.material->data;
        assert(m.specular == 0 && m.emissiveStrength == 23 && m.alphaMode == Alpha::Blend);
        const auto& textures = *p.material->textures;
        assert(textures.size() == 2 && textures[1].image == textures[0].image);
        assert(textures[1].sampler.wrapT == 33071 && textures[0].sampler.wrapT == 10497);
        assert(textures[0].image->pixels == std::vector<uint32_t>({0xff0000ff, 0xff00ff00, 0xffff0000, 0x11ff8040}));
        const auto& camera = scene.cameras[0];
        assert(camera.transform[3] == a.transform[3] && camera.znear == .1f && camera.yfov == .65f);
        assert(camera.width == 500 && camera.fx == 751 && camera.cx == 249.5f);
        assert(scene.cameras[1].orthographic && scene.cameras[1].xmag == 2 && scene.cameras[1].zfar == 50);
        const auto& light = scene.lights[0];
        assert(light.type == LightType::Spot && light.direction[1] == 1 && light.position[2] == 2);
        assert(light.intensity == 1 && light.range == 5 && light.outerConeAngle == .4f);
        assert(scene.lights[1].type == LightType::Directional && scene.lights[1].intensity == 2);
    }

    void writeGlb(const fs::path& glb, std::string json) {
        const std::string uri = R"("uri":"data%20file.bin",)";
        json.erase(json.find(uri), uri.size());
        while (json.size() % 4) json += ' ';
        const auto jsonSize = static_cast<uint32_t>(json.size());
        const uint32_t header[] = {0x46546c67, 2, 28 + jsonSize + 60, jsonSize, 0x4e4f534a};
        const uint32_t bin[] = {60, 0x004e4942};
        std::ofstream(glb, std::ios::binary)
            .write(reinterpret_cast<const char*>(header), sizeof(header))
            .write(json.data(), json.size())
            .write(reinterpret_cast<const char*>(bin), sizeof(bin))
            .write(reinterpret_cast<const char*>(triangle), sizeof(triangle));
    }

    void checkResources(const fs::path& root) {
        const auto mesh = root / "mesh";
        const auto glb = mesh / "reconstruction.glb";
        const auto image = [](const fs::path& file, uint32_t pixel) {
            fs::create_directories(file.parent_path());
            assert(stbi_write_png(file.c_str(), 1, 1, 4, &pixel, 4));
        };
        const auto checkMaps = [&](uint32_t base, uint32_t roughness) {
            const auto scene = loadScene(glb);
            const auto& material = *scene.instances.back().primitive->material;
            const auto& maps = *material.textures;
            assert(maps.at(material.data.baseColorTex.texture).image->pixels.at(0) == base);
            assert(maps.at(material.data.metallicRoughnessTex.texture).image->pixels.at(0) == roughness);
        };
        image(mesh / "reconstruction_albedo.png", 0xff123456);
        image(root / "images/reconstruction_metallic_roughness.png", 0xff889900);
        writeGlb(glb, fixture);
        checkScene(loadScene(glb)); // Embedded data wins over loose PNGs.

        auto unbound = fixture;
        const std::string bindings = R"("baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1})";
        unbound.erase(unbound.find(bindings), bindings.size());
        writeGlb(glb, unbound);
        checkMaps(0xff123456, 0xff889900);

        auto external = fixture;
        const auto start = external.find("data:image/png");
        external.replace(start, external.find('"', start) - start, "atlases/base%20color.png");
        writeGlb(glb, external);
        image(mesh / "textures/base color.png", 0xff102030);
        checkMaps(0xff102030, 0xff102030);
        image(mesh / "atlases/base color.png", 0xffabcdef);
        checkMaps(0xffabcdef, 0xffabcdef);

        fs::create_directories(mesh / "buffers");
        fs::copy_file(root / "data file.bin", mesh / "buffers/data file.bin");
        std::ofstream(mesh / "buffer.gltf") << fixture;
        checkScene(loadScene(mesh / "buffer.gltf"));
    }

    void checkHorse(const fs::path& path) {
        const auto scene = loadScene(path);
        assert(scene.paleExport && scene.instances.size() == 1 && scene.cameras.empty() && scene.lights.empty());
        const auto& i = scene.instances.front();
        const auto& p = *i.primitive;
        assert(p.positions.size() == 454505 && p.indices.size() == 717020 * 3);
        const auto& m = p.material->data;
        assert(m.doubleSided && m.baseColorTex.texture != m.metallicRoughnessTex.texture);
        const auto& maps = *p.material->textures;
        assert(maps.size() == 2 && maps.at(m.baseColorTex.texture).image->width == 1024);
        const auto& mr = maps.at(m.metallicRoughnessTex.texture);
        assert(mr.image->width == 1024 && mr.sampler.minFilter == 9729);
        float high = 0.f;
        for (auto v : p.positions) high = std::max(high, (i.transform * glm::vec4(v, 1)).z);
        assert(std::abs(high - 1.131805f) < 1.e-5f);
        std::cout << "Horse GLB: " << p.indices.size() / 3 << " triangles, " << maps.size() << " embedded maps\n";
    }
}

int main(int argc, char** argv) {
    Scratch scratch;
    const auto file = scratch.path / "test.gltf";
    std::ofstream(scratch.path / "data file.bin", std::ios::binary).write(
        reinterpret_cast<const char*>(triangle), sizeof(triangle));
    std::ofstream(file) << fixture;
    checkScene(loadScene(file));

    // The same content as GLB. The binary chunk is entirely self-contained.
    const auto glb = scratch.path / "test.glb";
    writeGlb(glb, fixture);
    checkScene(loadScene(glb));
    checkResources(scratch.path);

    auto reject = [&](std::string from, const std::string& to) {
        auto malformed = fixture;
        malformed.replace(malformed.find(from), from.size(), to);
        std::ofstream(file) << malformed;
        try { loadScene(file); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("Failed to reject malformed glTF: " + to);
    };
    reject("KHR_materials_specular", "UNSUPPORTED_required_extension");
    reject(R"("byteOffset":16)", R"("byteOffset":19)");
    reject("[1,2,3,4]", "[0]");
    reject(R"("material":0)", R"("material":1)");
    reject("data%20file.bin", "missing.bin");
    reject("data%20file.bin", "https://invalid.example/data%20file.bin");
    if (argc > 1) checkHorse(argv[1]);
    std::cout << "glTF import checks passed\n";
}
