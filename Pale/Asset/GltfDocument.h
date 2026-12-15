#pragma once

#include <rapidjson/document.h>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Private, checked access to the glTF document. Missing optional properties
// have glTF defaults. Invalid types and dangling indices are load errors.
namespace Pale::gltf {
    using Json = rapidjson::Value;
    using Bytes = std::span<const uint8_t>;

    inline void require(bool test, std::string_view reason) {
        if (!test) throw std::runtime_error("glTF: " + std::string(reason));
    }

    inline const Json& field(const Json& o, const char* key) {
        static const Json absent;
        if (o.IsNull()) return absent;
        require(o.IsObject(), "Expected an object");
        const auto it = o.FindMember(key);
        return it == o.MemberEnd() ? absent : it->value;
    }

    inline const Json& array(const Json& o, const char* key) {
        static const Json empty(rapidjson::kArrayType);
        const auto& v = field(o, key);
        if (v.IsNull()) return empty;
        require(v.IsArray(), "Expected an array");
        return v;
    }

    inline const Json& at(const Json& arr, uint32_t i) {
        require(arr.IsArray() && i < arr.Size(), "Index out of bounds");
        return arr[i];
    }

    inline uint32_t index(const Json& v) {
        require(v.IsUint(), "Expected a non-negative integer");
        return v.GetUint();
    }

    inline uint32_t integer(const Json& o, const char* key, uint32_t fallback) {
        const auto& v = field(o, key);
        return v.IsNull() ? fallback : index(v);
    }

    inline float scalar(const Json& v) {
        require(v.IsNumber() && std::isfinite(v.GetFloat()), "Expected a finite number");
        return v.GetFloat();
    }

    inline float number(const Json& o, const char* key, float fallback) {
        const auto& v = field(o, key);
        return v.IsNull() ? fallback : scalar(v);
    }

    inline bool boolean(const Json& o, const char* key, bool fallback = false) {
        const auto& v = field(o, key);
        if (v.IsNull()) return fallback;
        require(v.IsBool(), "Expected a boolean");
        return v.GetBool();
    }

    inline std::string string(const Json& o, const char* key, const std::string& fallback = {}) {
        const auto& v = field(o, key);
        if (v.IsNull()) return fallback;
        require(v.IsString(), "Expected a string");
        return {v.GetString(), v.GetStringLength()};
    }

    enum class Resource { Buffer, Image };

    struct Document {
        rapidjson::Document json;
        std::filesystem::path sourcePath;
        std::vector<std::vector<uint8_t>> buffers;

        explicit Document(const std::filesystem::path& path);
        std::filesystem::path resourcePath(const std::filesystem::path& relative, Resource kind) const;
        std::vector<uint8_t> uri(const std::string& url, Resource kind) const;
        Bytes view(uint32_t viewIndex) const;
    };
}
