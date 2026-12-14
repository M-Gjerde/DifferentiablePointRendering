#pragma once

#include "PbrTypes.h"
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <vector>

namespace Pale::pbr {
    struct Image {
        std::string name;
        uint32_t width{}, height{};
        std::vector<uint32_t> pixels; // RGBA8, R in the low byte, top left origin
    };

    struct Environment {
        uint32_t width{}, height{};
        std::vector<glm::vec3> pixels; // linear RGB, latitude-longitude, north at top
    };

    struct TextureAsset {
        std::shared_ptr<Image> image;
        Texture sampler;
    };

    struct MaterialAsset {
        std::string name;
        Material data;
        std::shared_ptr<std::vector<TextureAsset>> textures;
    };

    struct Primitive {
        std::vector<glm::vec3> positions, normals;
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        std::shared_ptr<MaterialAsset> material;
    };

    struct Instance {
        std::string name;
        glm::mat4 transform{1.f};
        std::shared_ptr<Primitive> primitive;
        bool betaEmitter{};
    };

    struct Camera {
        std::string name;
        glm::mat4 transform{1.f}; // camera to PALE world, looking down local -Z
        bool orthographic{};
        float yfov{}, aspect{}, znear{}, zfar{}, xmag{}, ymag{};
        uint32_t width{}, height{};
        float fx{}, fy{}, cx{}, cy{};
    };

    struct Scene {
        std::vector<Instance> instances;
        std::vector<Camera> cameras;
        std::vector<Light> lights;
        std::vector<std::string> warnings;
        bool paleExport{};
        float metersPerUnit{1.f};
    };
}
