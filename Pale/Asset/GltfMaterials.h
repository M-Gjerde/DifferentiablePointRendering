#pragma once

#include "GltfDocument.h"
#include "PbrScene.h"

#include <stb_image.h>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace Pale::gltf {
    inline bool materialExtension(std::string_view name) {
        return name == "KHR_texture_transform" || name == "KHR_materials_specular" ||
               name == "KHR_materials_ior" || name == "KHR_materials_unlit" ||
               name == "KHR_materials_emissive_strength" || name == "KHR_materials_clearcoat" ||
               name == "KHR_materials_transmission" || name == "KHR_materials_volume" ||
               name == "KHR_materials_sheen" || name == "KHR_materials_anisotropy";
    }

    inline std::shared_ptr<pbr::Image> decodeImage(Bytes encoded, const std::string& name) {
        auto out = std::make_shared<pbr::Image>();
        out->name = name;
        require(!encoded.empty() && encoded.size() <= std::numeric_limits<int>::max(),
                "invalid encoded image size for " + out->name);

        // Keep glTF's top-left origin and original transfer function. Color space
        // belongs to the material slot, so a single image can serve several roles.
        int width = 0, height = 0;
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
            stbi_load_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width, &height,
                                  nullptr, STBI_rgb_alpha), &stbi_image_free);
        if (!rgba) {
            const auto* error = stbi_failure_reason();
            throw std::runtime_error("glTF: failed to decode " + out->name + (error ? ": " + std::string(error) : ""));
        }
        out->width = width;
        out->height = height;
        out->pixels.resize(size_t(width) * height);
        for (size_t i = 0; i < out->pixels.size(); ++i) {
            const auto* pixel = rgba.get() + 4 * i;
            out->pixels[i] = uint32_t(pixel[0]) | (uint32_t(pixel[1]) << 8) |
                             (uint32_t(pixel[2]) << 16) | (uint32_t(pixel[3]) << 24);
        }
        return out;
    }

    inline std::shared_ptr<pbr::Image> loadImage(const Document& doc, uint32_t source) {
        const auto& image = at(array(doc.json, "images"), source);
        const auto& bufferView = field(image, "bufferView");
        const auto& uri = field(image, "uri");
        require(bufferView.IsNull() != uri.IsNull(), "image must have exactly one URI or buffer view");
        const auto mime = string(image, "mimeType");
        require((mime.empty() && bufferView.IsNull()) || mime == "image/png" || mime == "image/jpeg",
                "expected PNG or JPEG for image " + std::to_string(source));
        auto name = string(image, "name");
        std::vector<uint8_t> resource;
        std::span<const uint8_t> encoded;
        if (bufferView.IsNull()) {
            const auto url = string(image, "uri");
            if (name.empty() && !url.starts_with("data:")) name = url;
            resource = doc.uri(url, Resource::Image);
            encoded = resource;
        } else {
            encoded = doc.view(index(bufferView));
        }
        if (name.empty()) name = "Image " + std::to_string(source);
        return decodeImage(encoded, name);
    }

    inline void loadSampler(const Json& sampler, pbr::Texture& out) {
        require(sampler.IsObject(), "invalid texture sampler");
        out.wrapS = integer(sampler, "wrapS", out.wrapS);
        out.wrapT = integer(sampler, "wrapT", out.wrapT);
        out.magFilter = integer(sampler, "magFilter", out.magFilter);
        out.minFilter = integer(sampler, "minFilter", out.minFilter);
        auto wrap = [](uint32_t w) { return w == 10497 || w == 33071 || w == 33648; };
        auto filter = [](uint32_t f) { return f == 9728 || f == 9729; };
        require(wrap(out.wrapS) && wrap(out.wrapT), "invalid texture wrap mode");
        require(filter(out.magFilter) && (filter(out.minFilter) ||
                (out.minFilter >= 9984 && out.minFilter <= 9987)), "invalid texture filter");
    }

    template <size_t N>
    inline void loadFactors(const Json& obj, const char* key, float (&values)[N], bool unitRange = true) {
        const auto& a = field(obj, key);
        if (a.IsNull()) return;
        require(a.IsArray() && a.Size() == N, std::string("invalid ") + key);
        for (uint32_t i = 0; i < N; ++i) {
            values[i] = scalar(a[i]);
            if (unitRange)
                require(values[i] >= 0.f && values[i] <= 1.f, std::string(key) + " must be in [0,1]");
        }
    }

    inline float unitFactor(const Json& obj, const char* key, float fallback) {
        const float value = number(obj, key, fallback);
        require(value >= 0.f && value <= 1.f, std::string(key) + " must be in [0,1]");
        return value;
    }

    inline std::vector<std::shared_ptr<pbr::MaterialAsset>> loadMaterials(const Document& doc, float metersPerUnit) {
        const auto& textures = array(doc.json, "textures");
        const auto& samplers = array(doc.json, "samplers");
        auto library = std::make_shared<std::vector<pbr::TextureAsset>>();
        std::vector<std::shared_ptr<pbr::Image>> images(array(doc.json, "images").Size());
        std::vector<uint32_t> textureIds(textures.Size(), UINT32_MAX);

        // Decode only referenced textures. Distinct samplers may share one image,
        // and each use of a texture can have a different UV set and transform.
        auto slot = [&](const Json& obj, const char* key) {
            pbr::Slot out;
            const auto& info = field(obj, key);
            if (info.IsNull()) return out;
            const uint32_t id = index(field(info, "index"));
            const auto& texture = at(textures, id);
            if (textureIds[id] == UINT32_MAX) {
                const uint32_t source = index(field(texture, "source"));
                require(source < images.size(), "invalid texture image index");
                if (!images[source]) images[source] = loadImage(doc, source);
                pbr::TextureAsset asset{images[source], {}};
                asset.sampler.width = asset.image->width;
                asset.sampler.height = asset.image->height;
                const auto& sampler = field(texture, "sampler");
                if (!sampler.IsNull()) loadSampler(at(samplers, index(sampler)), asset.sampler);
                textureIds[id] = static_cast<uint32_t>(library->size());
                library->push_back(std::move(asset));
            }
            out.texture = textureIds[id];
            const auto& transform = field(field(info, "extensions"), "KHR_texture_transform");
            out.texCoord = integer(transform, "texCoord", integer(info, "texCoord", 0));
            require(out.texCoord < 2, "only TEXCOORD_0 and TEXCOORD_1 are supported");
            loadFactors(transform, "offset", out.offset, false);
            loadFactors(transform, "scale", out.scale, false);
            out.rotation = number(transform, "rotation", 0.f);
            return out;
        };

        std::vector<std::shared_ptr<pbr::MaterialAsset>> result;
        for (const auto& obj : array(doc.json, "materials").GetArray()) {
            require(obj.IsObject(), "expected a material object");
            auto asset = std::make_shared<pbr::MaterialAsset>();
            asset->name = string(obj, "name", "Material " + std::to_string(result.size()));
            asset->textures = library;
            auto& m = asset->data;
            const auto& surface = field(obj, "pbrMetallicRoughness");
            loadFactors(surface, "baseColorFactor", m.baseColor);
            m.baseColorTex = slot(surface, "baseColorTexture");
            m.metallicRoughnessTex = slot(surface, "metallicRoughnessTexture");
            m.metallic = unitFactor(surface, "metallicFactor", 1.f);
            m.roughness = unitFactor(surface, "roughnessFactor", 1.f);
            m.normalTex = slot(obj, "normalTexture");
            m.normalScale = number(field(obj, "normalTexture"), "scale", 1.f);
            m.occlusionTex = slot(obj, "occlusionTexture");
            m.occlusionStrength = unitFactor(field(obj, "occlusionTexture"), "strength", 1.f);
            loadFactors(obj, "emissiveFactor", m.emissive);
            m.emissiveTex = slot(obj, "emissiveTexture");
            m.doubleSided = boolean(obj, "doubleSided");
            const auto alpha = string(obj, "alphaMode", "OPAQUE");
            if (alpha == "BLEND") m.alphaMode = pbr::Alpha::Blend;
            else if (alpha == "MASK") m.alphaMode = pbr::Alpha::Mask;
            else require(alpha == "OPAQUE", "unknown alphaMode " + alpha);
            m.alphaCutoff = number(obj, "alphaCutoff", .5f);
            require(m.alphaCutoff >= 0.f, "negative alphaCutoff");

            const auto& extensions = field(obj, "extensions");
            m.unlit = field(extensions, "KHR_materials_unlit").IsObject();
            m.emissiveStrength = number(field(extensions, "KHR_materials_emissive_strength"), "emissiveStrength", 1.f);
            require(m.emissiveStrength >= 0.f, "negative emissiveStrength");
            m.ior = number(field(extensions, "KHR_materials_ior"), "ior", 1.5f);
            require(m.ior >= 1.f || m.ior == 0.f, "invalid index of refraction");
            const auto& specular = field(extensions, "KHR_materials_specular");
            m.specular = unitFactor(specular, "specularFactor", 1.f);
            loadFactors(specular, "specularColorFactor", m.specularColor);
            m.specularTex = slot(specular, "specularTexture");
            m.specularColorTex = slot(specular, "specularColorTexture");

            const auto& coat = field(extensions, "KHR_materials_clearcoat");
            m.clearcoat = unitFactor(coat, "clearcoatFactor", 0.f);
            m.clearcoatRoughness = unitFactor(coat, "clearcoatRoughnessFactor", 0.f);
            m.clearcoatTex = slot(coat, "clearcoatTexture");
            m.clearcoatRoughnessTex = slot(coat, "clearcoatRoughnessTexture");
            m.clearcoatNormalTex = slot(coat, "clearcoatNormalTexture");
            m.clearcoatNormalScale = number(field(coat, "clearcoatNormalTexture"), "scale", 1.f);
            const auto& transmission = field(extensions, "KHR_materials_transmission");
            m.transmission = unitFactor(transmission, "transmissionFactor", 0.f);
            m.transmissionTex = slot(transmission, "transmissionTexture");
            const auto& volume = field(extensions, "KHR_materials_volume");
            m.thickness = number(volume, "thicknessFactor", 0.f) / metersPerUnit;
            require(m.thickness >= 0.f && std::isfinite(m.thickness), "invalid thicknessFactor");
            m.thicknessTex = slot(volume, "thicknessTexture");
            loadFactors(volume, "attenuationColor", m.attenuationColor);
            if (!field(volume, "attenuationDistance").IsNull()) {
                m.attenuationDistance = number(volume, "attenuationDistance", 0.f) / metersPerUnit;
                require(m.attenuationDistance > 0.f && std::isfinite(m.attenuationDistance), "invalid attenuationDistance");
            }
            const auto& sheen = field(extensions, "KHR_materials_sheen");
            loadFactors(sheen, "sheenColorFactor", m.sheenColor);
            m.sheenRoughness = unitFactor(sheen, "sheenRoughnessFactor", 0.f);
            m.sheenColorTex = slot(sheen, "sheenColorTexture");
            m.sheenRoughnessTex = slot(sheen, "sheenRoughnessTexture");
            const auto& anisotropy = field(extensions, "KHR_materials_anisotropy");
            m.anisotropy = unitFactor(anisotropy, "anisotropyStrength", 0.f);
            m.anisotropyRotation = number(anisotropy, "anisotropyRotation", 0.f);
            m.anisotropyTex = slot(anisotropy, "anisotropyTexture");
            result.push_back(std::move(asset));
        }
        return result;
    }
}
