#pragma once

#include "PbrScene.h"
#include <stb_image.h>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace Pale::pbr {
    // Keep the map in linear floating point. The RGBA8 cache for material
    // textures would clip the radiance of bright windows and small lights.
    inline std::shared_ptr<Environment> loadEnvironment(const std::filesystem::path& path) {
        const auto name = path.string();
        int width = 0, height = 0, channels = 0;
        if (!stbi_is_hdr(name.c_str()))
            throw std::runtime_error("Expected a Radiance HDR environment map: " + name);
        std::unique_ptr<float, decltype(&stbi_image_free)> rgb(
            stbi_loadf(name.c_str(), &width, &height, &channels, 3), &stbi_image_free);
        if (!rgb || width <= 0 || height <= 0)
            throw std::runtime_error("Could not decode HDR environment map: " + name);
        auto result = std::make_shared<Environment>();
        result->width = width;
        result->height = height;
        const size_t count = size_t(width) * height;
        result->pixels.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto* p = rgb.get() + i * 3;
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                throw std::runtime_error("Non-finite HDR environment texel: " + name);
            result->pixels.emplace_back(p[0], p[1], p[2]);
        }
        return result;
    }

    inline std::vector<Light> studioLights() {
        const auto directional = [](glm::vec3 direction, float intensity) {
            Light light;
            light.type = LightType::Directional;
            direction = glm::normalize(direction);
            for (int i = 0; i < 3; ++i) light.direction[i] = direction[i];
            light.intensity = intensity;
            return light;
        };
        // Fixed in PALE world space, independent of the selected camera and
        // object scale. A neutral key, fill and rim keep albedo comparisons useful.
        return {
            directional({-.6f, .8f, -1.2f}, 2.4f),
            directional({ 1.f, .2f, -.3f}, 1.0f),
            directional({-.3f, -1.f, -.5f}, 1.6f)
        };
    }
}
