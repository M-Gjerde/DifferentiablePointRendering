#include "GltfSceneLoader.h"
#include "GltfDocument.h"
#include "GltfMaterials.h"

#include <assimp/Base64.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <rapidjson/error/en.h>
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <unordered_map>

namespace Pale::gltf {
    namespace fs = std::filesystem;
    using namespace pbr;

    static std::vector<uint8_t> readFile(const fs::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in || in.tellg() <= 0 || in.tellg() > UINT32_MAX)
            throw std::runtime_error("glTF: Cannot read file or invalid size: " + path.string());
        std::vector<uint8_t> data(static_cast<size_t>(in.tellg()));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(data.data()), data.size()))
            throw std::runtime_error("glTF: Incomplete read: " + path.string());
        return data;
    }

    template<class T> static T read(const uint8_t* src) {
        static_assert(std::endian::native == std::endian::little);
        T v;
        std::memcpy(&v, src, sizeof v);
        return v;
    }

    static std::string unescape(std::string_view text) {
        std::string result;
        result.reserve(text.size());
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] != '%') {
                result += text[i];
                continue;
            }
            require(i + 2 < text.size(), "Truncated URI escape");
            const auto* start = text.data() + i + 1;
            unsigned n;
            const auto parsed = std::from_chars(start, start + 2, n, 16);
            require(parsed.ec == std::errc{} && parsed.ptr == start + 2, "Invalid URI escape");
            result += static_cast<char>(n);
            i += 2;
        }
        return result;
    }

    fs::path Document::resourcePath(const fs::path& relative, Resource kind) const {
        const auto directory = sourcePath.parent_path();
        const auto name = relative.filename();
        std::error_code ec;
        // A declared relative URI always wins. Exports copied between machines
        // sometimes retain a subdirectory prefix after the files have moved.
        if (fs::is_regular_file(directory / relative, ec)) return directory / relative;
        if (name.empty() || name == "." || name == "..") return {};
        const auto search = [&](const fs::path& base) -> fs::path {
            if (fs::is_regular_file(base / name, ec)) return base / name;
            if (kind == Resource::Image) {
                for (const auto* folder : {"textures", "images"})
                    if (fs::is_regular_file(base / folder / name, ec)) return base / folder / name;
            } else if (fs::is_regular_file(base / "buffers" / name, ec)) return base / "buffers" / name;
            return {};
        };
        if (auto local = search(directory); !local.empty()) return local;
        if (directory.filename() == "mesh") return search(directory.parent_path());
        if (directory.parent_path().filename() == "mesh_checkpoints")
            return search(directory.parent_path().parent_path());
        return search(directory / "mesh");
    }

    std::vector<uint8_t> Document::uri(const std::string& url, Resource kind) const {
        if (url.starts_with("data:")) {
            const size_t comma = url.find(',');
            require(comma != std::string::npos, "Malformed data URI");
            auto data = unescape(std::string_view(url).substr(comma + 1));
            if (std::string_view(url).substr(0, comma).ends_with(";base64")) {
                constexpr std::string_view alphabet =
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                const auto n = data.find_first_not_of(alphabet);
                require(data.size() % 4 == 0 &&
                        (n == std::string::npos || (data.size() - n <= 2 &&
                                                    data.find_first_not_of('=', n) == std::string::npos)),
                        "Invalid base64 data URI");
                return Assimp::Base64::Decode(data);
            }
            return {data.begin(), data.end()};
        }
        const auto relative = unescape(url);
        require(!relative.empty() && relative.find('\0') == std::string::npos &&
                relative.find(':') == std::string::npos && !fs::path(relative).is_absolute(),
                "Expected a local relative path or data URI");
        const auto file = resourcePath(relative, kind);
        require(!file.empty(), "Missing external resource " + relative + " for " + sourcePath.string());
        return readFile(file);
    }

    Document::Document(const fs::path& path) : sourcePath(path) {
        const auto file = readFile(path);
        Bytes text = file, bin;
        if (file.size() >= 4 && read<uint32_t>(file.data()) == 0x46546c67u) {
            require(file.size() >= 20 && read<uint32_t>(&file[4]) == 2 &&
                    read<uint32_t>(&file[8]) == file.size(), "Invalid GLB 2.0 header");
            auto chunks = Bytes(file).subspan(12);
            for (unsigned i = 0; !chunks.empty(); ++i) {
                require(chunks.size() >= 8, "Truncated GLB chunk");
                const uint32_t length = read<uint32_t>(chunks.data());
                const uint32_t type = read<uint32_t>(chunks.data() + 4);
                require(length % 4 == 0 && length <= chunks.size() - 8, "Invalid GLB chunk length");
                if (i == 0) {
                    require(type == 0x4e4f534au, "Expected GLB JSON chunk");
                    text = chunks.subspan(8, length);
                } else if (type == 0x004e4942u) {
                    require(bin.empty(), "Duplicate GLB BIN chunk");
                    bin = chunks.subspan(8, length);
                }
                chunks = chunks.subspan(8 + size_t(length));
            }
        }
        json.Parse<rapidjson::kParseIterativeFlag | rapidjson::kParseValidateEncodingFlag>(
            reinterpret_cast<const char*>(text.data()), text.size());
        if (json.HasParseError())
            throw std::runtime_error("glTF JSON at byte " + std::to_string(json.GetErrorOffset()) + ": " +
                                     rapidjson::GetParseError_En(json.GetParseError()));
        require(string(field(json, "asset"), "version") == "2.0", "Expected glTF 2.0");
        for (const auto& extension : array(json, "extensionsRequired").GetArray()) {
            require(extension.IsString(), "Invalid required extension");
            const std::string_view name(extension.GetString(), extension.GetStringLength());
            if (!materialExtension(name) && name != "KHR_lights_punctual" && name != "KHR_mesh_quantization")
                throw std::runtime_error("glTF: Unsupported required extension " + std::string(name));
        }
        for (const auto& buffer : array(json, "buffers").GetArray()) {
            const uint32_t length = index(field(buffer, "byteLength"));
            if (field(buffer, "uri").IsNull()) {
                require(buffers.empty() && !bin.empty(), "Missing GLB binary buffer");
                buffers.emplace_back(bin.begin(), bin.end());
            } else {
                buffers.push_back(uri(string(buffer, "uri"), Resource::Buffer));
            }
            require(buffers.back().size() >= length, "Truncated binary buffer");
            buffers.back().resize(length);
        }
    }

    Bytes Document::view(uint32_t viewIndex) const {
        const auto& v = at(array(json, "bufferViews"), viewIndex);
        const uint32_t i = index(field(v, "buffer"));
        require(i < buffers.size(), "Invalid buffer index");
        const size_t offset = integer(v, "byteOffset", 0), length = index(field(v, "byteLength"));
        require(offset <= buffers[i].size() && length <= buffers[i].size() - offset,
                "Buffer view exceeds binary buffer");
        return Bytes(buffers[i]).subspan(offset, length);
    }

    static uint32_t componentSize(uint32_t type) {
        switch (type) {
            case 5120: case 5121: return 1;
            case 5122: case 5123: return 2;
            case 5125: case 5126: return 4;
            default: throw std::runtime_error("glTF: Invalid accessor component type");
        }
    }

    static uint32_t unsignedValue(const uint8_t* p, uint32_t type) {
        switch (type) {
            case 5121: return *p;
            case 5123: return read<uint16_t>(p);
            case 5125: return read<uint32_t>(p);
            default: throw std::runtime_error("glTF: Invalid index component type");
        }
    }

    // One checked strided view for the common path. Only sparse accessors need
    // a temporary packed copy to apply their patches.
    struct Accessor {
        uint32_t type, count, channels, width, stride;
        bool normalized;
        Bytes data;
        std::vector<uint8_t> packed;

        static Bytes elements(const Document& doc, const Json& a, uint32_t count,
                              uint32_t stride, uint32_t size) {
            const auto view = doc.view(index(field(a, "bufferView")));
            const size_t offset = integer(a, "byteOffset", 0);
            require(count && stride >= size && offset + size + size_t(count - 1) * stride <= view.size(),
                    "Accessor exceeds buffer view");
            return view.subspan(offset);
        }

        Accessor(const Document& doc, const Json& id, uint32_t expected, bool color = false) {
            const auto& a = at(array(doc.json, "accessors"), index(id));
            count = index(field(a, "count"));
            type = index(field(a, "componentType"));
            width = componentSize(type);
            normalized = boolean(a, "normalized");
            const auto format = string(a, "type");
            channels = color && format == "VEC3" ? 3 : expected;
            require(format == (channels == 1 ? "SCALAR" : "VEC" + std::to_string(channels)),
                    "Accessor attribute shape mismatch");
            require(count > 0, "Empty accessor");
            const auto size = width * channels;
            stride = size;
            if (!field(a, "bufferView").IsNull()) {
                const auto& view = at(array(doc.json, "bufferViews"), index(field(a, "bufferView")));
                stride = integer(view, "byteStride", size);
                data = elements(doc, a, count, stride, size);
            }
            const auto& sparse = field(a, "sparse");
            if (sparse.IsNull()) {
                require(!data.empty(), "Accessor lacks buffer view");
                return;
            }
            const uint32_t n = index(field(sparse, "count"));
            const auto& indices = field(sparse, "indices");
            const auto itype = index(field(indices, "componentType")), step = componentSize(itype);
            require(n <= count && size_t(count) * size <= UINT32_MAX, "Invalid sparse accessor length");
            const auto keys = elements(doc, indices, n, step, step);
            const auto values = elements(doc, field(sparse, "values"), n, size, size);
            packed.resize(size_t(count) * size);
            if (!data.empty())
                for (size_t i = 0; i < count; ++i)
                    std::memcpy(packed.data() + i * size, data.data() + i * stride, size);
            for (size_t i = 0; i < n; ++i) {
                const auto k = unsignedValue(keys.data() + i * step, itype);
                require(k < count, "Sparse accessor index out of bounds");
                std::memcpy(packed.data() + size_t(k) * size, values.data() + i * size, size);
            }
            stride = size;
            data = packed;
        }

        float get(size_t i, uint32_t c) const {
            const auto* p = data.data() + i * stride + c * width;
            switch (type) {
                case 5120: return normalized ? std::max(-1.f, read<int8_t>(p) / 127.f) : read<int8_t>(p);
                case 5121: return *p / (normalized ? 255.f : 1.f);
                case 5122: return normalized ? std::max(-1.f, read<int16_t>(p) / 32767.f) : read<int16_t>(p);
                case 5123: return read<uint16_t>(p) / (normalized ? 65535.f : 1.f);
                case 5126: {
                    const float v = read<float>(p);
                    require(std::isfinite(v), "Non-finite vertex attribute");
                    return v;
                }
                default: throw std::runtime_error("glTF: Unsupported vertex component type");
            }
        }
    };

    static glm::vec3 normalized(glm::vec3 v, glm::vec3 fallback = {0, 0, 1}) {
        const float len = glm::dot(v, v);
        return (len > 0 && std::isfinite(len)) ? v / std::sqrt(len) : fallback;
    }

    // glTF primitives without a NORMAL attribute use flat shading. Split
    // corners so a shared original vertex can have one normal per incident face.
    static void flatNormals(Primitive& p) {
        const auto positions = std::move(p.positions);
        const auto vertices = std::move(p.vertices);
        p.positions.resize(p.indices.size());
        p.normals.resize(p.indices.size());
        p.vertices.resize(p.indices.size());
        for (size_t i = 0; i < p.indices.size(); ++i) {
            p.positions[i] = positions[p.indices[i]];
            p.vertices[i] = vertices[p.indices[i]];
            p.indices[i] = static_cast<uint32_t>(i);
            if (i % 3 == 2) {
                const auto a = p.positions[i-2];
                const auto n = normalized(glm::cross(p.positions[i-1] - a, p.positions[i] - a));
                p.normals[i-2] = p.normals[i-1] = p.normals[i] = n;
            }
        }
    }

    static void generateTangents(Primitive& p) {
        const auto& m = p.material->data;
        const auto& slot = m.normalTex.texture != UINT32_MAX ? m.normalTex :
                           m.clearcoatNormalTex.texture != UINT32_MAX ? m.clearcoatNormalTex : m.anisotropyTex;
        const auto uv = [&](uint32_t i) {
            const auto& v = p.vertices[i];
            const float* t = slot.texCoord == 1 ? v.uv1 : v.uv;
            return glm::vec2(t[0], t[1]);
        };
        std::vector<glm::vec3> tangent(p.vertices.size(), glm::vec3(0)), bitangent(tangent);
        for (size_t i = 0; i < p.indices.size(); i += 3) {
            const auto a = p.indices[i], b = p.indices[i+1], c = p.indices[i+2];
            const auto v = p.positions[b] - p.positions[a], w = p.positions[c] - p.positions[a];
            const auto st = uv(b) - uv(a), pq = uv(c) - uv(a);
            const float det = st.x * pq.y - st.y * pq.x;
            if (std::abs(det) < 1e-20f) continue;
            const auto t = (v * pq.y - w * st.y) / det;
            const auto bvec = (w * st.x - v * pq.x) / det;
            for (const auto j : {a, b, c}) {
                tangent[j] += t;
                bitangent[j] += bvec;
            }
        }
        for (size_t i = 0; i < p.vertices.size(); ++i) {
            const auto n = p.normals[i];
            const auto axis = std::abs(n.z) < .99f ? glm::vec3(0,0,1) : glm::vec3(0,1,0);
            const auto t = normalized(tangent[i] - glm::dot(n, tangent[i]) * n, normalized(glm::cross(axis, n)));
            auto& out = p.vertices[i].tangent;
            for (int j = 0; j < 3; ++j) out[j] = t[j];
            out[3] = glm::dot(glm::cross(n, t), bitangent[i]) < 0.f ? -1.f : 1.f;
        }
    }

    static std::vector<uint32_t> triangles(const Document& doc, const Json& primitive, uint32_t count) {
        std::vector<uint32_t> indices;
        const auto& binding = field(primitive, "indices");
        if (binding.IsNull()) {
            indices.resize(count);
            std::iota(indices.begin(), indices.end(), 0u);
        } else {
            const Accessor a(doc, binding, 1);
            require(!a.normalized, "Vertex indices cannot be normalized");
            indices.resize(a.count);
            for (size_t i = 0; i < a.count; ++i) {
                indices[i] = unsignedValue(a.data.data() + i * a.stride, a.type);
                require(indices[i] < count, "Triangle index out of bounds");
            }
        }
        const auto mode = integer(primitive, "mode", 4);
        require(indices.size() >= 3, "Incomplete triangle");
        if (mode == 4) {
            require(indices.size() % 3 == 0, "Invalid triangle index count");
            return indices;
        }
        require(mode == 5 || mode == 6, "Expected triangle, strip or fan primitive");
        std::vector<uint32_t> result;
        result.reserve((indices.size() - 2) * 3);
        for (size_t i = 2; i < indices.size(); ++i) {
            auto a = mode == 6 ? indices[0] : indices[i-2], b = indices[i-1];
            if (mode == 5 && i % 2) std::swap(a, b);
            result.insert(result.end(), {a, b, indices[i]});
        }
        return result;
    }

    static std::shared_ptr<Primitive> loadPrimitive(const Document& doc, const Json& primitive,
                                                    const std::shared_ptr<MaterialAsset>& material) {
        auto p = std::make_shared<Primitive>();
        p->material = material;
        const auto& attributes = field(primitive, "attributes");
        const Accessor pos(doc, field(attributes, "POSITION"), 3);
        p->positions.resize(pos.count);
        p->vertices.resize(pos.count);
        for (size_t i = 0; i < pos.count; ++i)
            p->positions[i] = glm::vec3(pos.get(i, 0), pos.get(i, 1), pos.get(i, 2));
        p->indices = triangles(doc, primitive, pos.count);
        auto load = [&](const char* key, auto member) {
            const auto& value = field(attributes, key);
            if (value.IsNull()) return;
            const Accessor src(doc, value, std::size(p->vertices.front().*member),
                               std::string_view(key) == "COLOR_0");
            require(src.count == pos.count, "Unequal vertex attribute counts");
            for (size_t i = 0; i < pos.count; ++i)
                for (uint32_t c = 0; c < src.channels; ++c)
                    (p->vertices[i].*member)[c] = src.get(i, c);
        };
        load("COLOR_0", &Vertex::color);
        load("TEXCOORD_0", &Vertex::uv);
        load("TEXCOORD_1", &Vertex::uv1);
        const auto& normals = field(attributes, "NORMAL");
        if (normals.IsNull()) {
            flatNormals(*p);
        } else {
            const Accessor n(doc, normals, 3);
            require(n.count == pos.count, "Unequal vertex normal count");
            p->normals.resize(pos.count);
            for (size_t i = 0; i < pos.count; ++i)
                p->normals[i] = normalized({n.get(i, 0), n.get(i, 1), n.get(i, 2)});
        }
        if (!normals.IsNull() && !field(attributes, "TANGENT").IsNull())
            load("TANGENT", &Vertex::tangent);
        else
            generateTangents(*p);
        return p;
    }

    static glm::mat4 nodeTransform(const Json& node) {
        glm::mat4 m(1.f);
        const auto& matrix = field(node, "matrix");
        if (!matrix.IsNull()) {
            require(matrix.IsArray() && matrix.Size() == 16, "Invalid node transform");
            for (uint32_t i = 0; i < 16; ++i) m[i / 4][i % 4] = scalar(matrix[i]);
            require(m[0][3] == 0.f && m[1][3] == 0.f && m[2][3] == 0.f && m[3][3] == 1.f,
                    "Expected an affine node matrix");
            return m;
        }
        float t[3]{}, r[4]{0, 0, 0, 1}, s[3]{1, 1, 1};
        loadFactors(node, "translation", t, false);
        loadFactors(node, "rotation", r, false);
        loadFactors(node, "scale", s, false);
        const glm::quat rotation(r[3], r[0], r[1], r[2]);
        require(glm::length(rotation) > 0.f, "Zero node quaternion");
        m = glm::translate(m, glm::vec3(t[0], t[1], t[2])) * glm::mat4_cast(glm::normalize(rotation));
        return glm::scale(m, glm::vec3(s[0], s[1], s[2]));
    }

    static Camera loadCamera(const Json& desc, const std::string& name, const glm::mat4& world, float units) {
        Camera c;
        c.name = string(desc, "name", name);
        c.transform = world;
        const auto type = string(desc, "type");
        c.orthographic = type == "orthographic";
        require(c.orthographic || type == "perspective", "Invalid camera type");
        const auto& optics = field(desc, type.c_str());
        c.znear = scalar(field(optics, "znear")) / units;
        c.zfar = number(optics, "zfar", 1.e5f) / units;
        require(c.znear >= 0.f && c.zfar > c.znear, "Invalid camera clipping range");
        if (c.orthographic) {
            c.xmag = scalar(field(optics, "xmag")) / units;
            c.ymag = scalar(field(optics, "ymag")) / units;
            require(c.xmag > 0.f && c.ymag > 0.f, "Invalid orthographic camera size");
        } else {
            c.yfov = scalar(field(optics, "yfov"));
            c.aspect = number(optics, "aspectRatio", 0.f);
            require(c.znear > 0.f && c.yfov > 0.f && c.yfov < glm::pi<float>() && c.aspect >= 0.f,
                    "Invalid perspective camera");
        }
        const auto& extra = field(desc, "extras");
        if (extra.IsObject()) {
            c.width = integer(extra, "width", 0);
            c.height = integer(extra, "height", 0);
            c.fx = number(extra, "fx", 0.f);
            c.fy = number(extra, "fy", 0.f);
            c.cx = number(extra, "cx", .5f * c.width);
            c.cy = number(extra, "cy", .5f * c.height);
        }
        return c;
    }

    static Light loadLight(const Json& desc, const glm::mat4& world, float units) {
        Light l;
        const auto type = string(desc, "type");
        if (type == "directional") l.type = LightType::Directional;
        else if (type == "spot") {
            l.type = LightType::Spot;
            const auto& spot = field(desc, "spot");
            l.innerConeAngle = number(spot, "innerConeAngle", 0.f);
            l.outerConeAngle = number(spot, "outerConeAngle", glm::quarter_pi<float>());
            require(l.innerConeAngle >= 0 && l.outerConeAngle > l.innerConeAngle &&
                    l.outerConeAngle <= glm::half_pi<float>(), "Invalid spot light cone");
        } else require(type == "point", "Invalid punctual light type");
        const auto direction = normalized(-glm::vec3(world[2]));
        for (int i = 0; i < 3; ++i) {
            l.position[i] = world[3][i];
            l.direction[i] = direction[i];
        }
        loadFactors(desc, "color", l.color);
        // Invert the PALE/Blender photometric convention. Point and spot
        // intensities also compensate for inverse-square falloff in scene units.
        l.intensity = number(desc, "intensity", 1.f) / 683.f;
        if (l.type != LightType::Directional) l.intensity /= units * units;
        l.range = number(desc, "range", 0.f) / units;
        require(l.intensity >= 0.f && std::isfinite(l.intensity) && l.range >= 0.f, "Invalid light intensity or range");
        return l;
    }

    // The PALE exporter writes these maps alongside the GLB. A UV mesh can
    // still use them if a conversion omitted the material's texture bindings.
    static void loadCompanionMaps(const Document& doc, MaterialAsset& material, Scene& scene) {
        const auto load = [&](Slot& slot, const char* suffix) {
            if (slot.texture != UINT32_MAX) return;
            const auto file = doc.resourcePath(doc.sourcePath.stem().string() + suffix, Resource::Image);
            if (file.empty()) return;
            try {
                TextureAsset texture{decodeImage(readFile(file), file.filename().string()), {}};
                texture.sampler.width = texture.image->width;
                texture.sampler.height = texture.image->height;
                texture.sampler.wrapS = texture.sampler.wrapT = 33071; // CLAMP_TO_EDGE
                texture.sampler.minFilter = 9729; // LINEAR, as in the exported atlas
                slot.texture = static_cast<uint32_t>(material.textures->size());
                material.textures->push_back(std::move(texture));
            } catch (const std::runtime_error& error) {
                scene.warnings.push_back("Ignoring optional map " + file.string() + ": " + error.what());
            }
        };
        load(material.data.baseColorTex, "_albedo.png");
        load(material.data.metallicRoughnessTex, "_metallic_roughness.png");
    }

    static Scene importScene(const Document& doc) {
        Scene scene;
        const auto& asset = field(doc.json, "asset");
        scene.paleExport = string(asset, "generator").starts_with("PALE");
        const auto& extra = field(asset, "extras");
        if (extra.IsObject())
            scene.metersPerUnit = number(extra, "meters_per_unit", 1.f);
        const float units = scene.metersPerUnit;
        require(units > 0 && std::isfinite(1.f / units), "Invalid meters_per_unit");
        // A single basis change at the root keeps geometry, lights and
        // cameras aligned. Original positions and UVs remain in asset space.
        const glm::mat4 basis = glm::scale(glm::mat4(
            {1, 0, 0, 0}, {0, 0, 1, 0}, {0, -1, 0, 0}, {0, 0, 0, 1}), glm::vec3(1.f / units));

        const auto materials = loadMaterials(doc, units);
        auto defaultMaterial = std::make_shared<MaterialAsset>();
        defaultMaterial->name = "Default material";
        defaultMaterial->textures = std::make_shared<std::vector<TextureAsset>>();
        const auto& meshes = array(doc.json, "meshes");
        std::unordered_map<uint32_t, std::vector<std::shared_ptr<Primitive>>> geometry;
        bool checkedMaps = false;
        auto addMesh = [&](uint32_t id, const glm::mat4& world, const std::string& nodeName, bool beta) {
            const auto& mesh = at(meshes, id);
            auto [it, fresh] = geometry.try_emplace(id);
            if (fresh) {
                for (const auto& primitive : array(mesh, "primitives").GetArray()) {
                    if (integer(primitive, "mode", 4) < 4) {
                        scene.warnings.push_back("Skipped a point or line primitive");
                        continue;
                    }
                    const auto& binding = field(primitive, "material");
                    auto material = defaultMaterial;
                    if (!binding.IsNull()) {
                        const auto i = index(binding);
                        require(i < materials.size(), "Invalid material index");
                        material = materials[i];
                    }
                    // Never guess which of several materials a loose PNG belongs to.
                    if (!checkedMaps && materials.size() <= 1 &&
                        (materials.empty() || !binding.IsNull()) &&
                        !field(field(primitive, "attributes"), "TEXCOORD_0").IsNull()) {
                        loadCompanionMaps(doc, *material, scene);
                        checkedMaps = true;
                    }
                    it->second.push_back(loadPrimitive(doc, primitive, material));
                }
            }
            const auto name = nodeName.empty() ? string(mesh, "name", "Mesh " + std::to_string(id)) : nodeName;
            for (const auto& primitive : it->second)
                scene.instances.push_back({name, world, primitive, beta});
        };

        const auto& nodes = array(doc.json, "nodes");
        const auto& scenes = array(doc.json, "scenes");
        const auto& lights = array(field(field(doc.json, "extensions"), "KHR_lights_punctual"), "lights");
        std::vector<bool> visited(nodes.Size());
        struct Pending { uint32_t node; glm::mat4 parent; };
        std::vector<Pending> stack;
        const auto enqueue = [&](const Json& list, const glm::mat4& parent) {
            for (auto i = list.Size(); i > 0; --i) stack.push_back({index(list[i - 1]), parent});
        };
        if (!scenes.Empty()) {
            const auto& selected = at(scenes, integer(doc.json, "scene", 0));
            enqueue(array(selected, "nodes"), basis);
        } else if (!nodes.Empty()) {
            std::vector<bool> isChild(nodes.Size());
            for (const auto& node : nodes.GetArray())
                for (const auto& child : array(node, "children").GetArray()) {
                    require(index(child) < nodes.Size(), "Invalid child node index");
                    isChild[index(child)] = true;
                }
            for (auto i = nodes.Size(); i > 0; --i)
                if (!isChild[i-1]) stack.push_back({i-1, basis});
        } else {
            // A glTF library may supply meshes without a scene graph.
            for (uint32_t i = 0; i < meshes.Size(); ++i) addMesh(i, basis, {}, false);
        }
        if (!array(doc.json, "animations").Empty() || !array(doc.json, "skins").Empty())
            scene.warnings.push_back("Showing the static pose without animation or skinning");
        while (!stack.empty()) {
            const auto [id, parent] = stack.back();
            stack.pop_back();
            const auto& node = at(nodes, id);
            require(!visited[id], "Cycle or repeated node in scene tree");
            visited[id] = true;
            const auto world = parent * nodeTransform(node);
            const float determinant = glm::determinant(glm::mat3(world));
            require(std::isfinite(determinant) && std::isfinite(world[3].x) &&
                    std::isfinite(world[3].y) && std::isfinite(world[3].z), "Non-finite world transform");
            if (determinant == 0.f) {
                scene.warnings.push_back("Skipped a node with singular transform");
                continue;
            }
            const auto name = string(node, "name");
            const auto& mesh = field(node, "mesh");
            if (!mesh.IsNull()) {
                const auto& extras = field(node, "extras");
                const bool beta = extras.IsObject() && field(extras, "pale_surfel_index").IsUint();
                addMesh(index(mesh), world, name, beta);
            }
            const auto& camera = field(node, "camera");
            if (!camera.IsNull())
                scene.cameras.push_back(loadCamera(at(array(doc.json, "cameras"), index(camera)), name, world, units));
            const auto& light = field(field(field(node, "extensions"), "KHR_lights_punctual"), "light");
            if (!light.IsNull())
                scene.lights.push_back(loadLight(at(lights, index(light)), world, units));
            enqueue(array(node, "children"), world);
        }
        require(!scene.instances.empty(), "Selected scene contains no triangles");
        return scene;
    }
}

namespace Pale::pbr {
    Scene loadScene(const std::filesystem::path& path) {
        return gltf::importScene(gltf::Document(path));
    }
}
