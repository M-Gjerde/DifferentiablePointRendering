#pragma once

#include "Asset/PbrTypes.h"
#include "Renderer/GPUDataStructures.h"

namespace Pale::mesh_texture {
    // Both UV sets and their approximate isotropic pixel diameters, measured
    // in UV space. A footprint of zero samples the original image.
    struct Coordinates {
        float2 uv[2]{};
        float diameter[2]{};
    };

    inline float2 transformUV(const pbr::Slot& slot, float2 uv) {
        const float u = uv.x() * slot.scale[0], v = uv.y() * slot.scale[1];
        if (slot.rotation == 0.f) return {u + slot.offset[0], v + slot.offset[1]};
        const float c = sycl::cos(slot.rotation), s = sycl::sin(slot.rotation);
        return {u*c - v*s + slot.offset[0], u*s + v*c + slot.offset[1]};
    }

    // Reduce before converting to an integer, including for large tiled UVs.
    // Repeat blends across the seam. Mirrored repeat has the same border
    // texel on both sides of each integral coordinate and can clamp there.
    inline float address(float u, uint32_t wrap) {
        if (!sycl::isfinite(u)) return 0.f;
        if (wrap == 33071) return sycl::clamp(u, 0.f, 1.f);
        if (wrap == 33648) {
            const float m = u - 2.f * sycl::floor(u * .5f);
            return m <= 1.f ? m : 2.f - m;
        }
        return u - sycl::floor(u);
    }

    inline uint32_t index(int i, uint32_t size, uint32_t wrap) {
        if (i < 0) return wrap == 10497 ? size - 1 : 0;
        if (uint32_t(i) >= size) return wrap == 10497 ? 0 : size - 1;
        return uint32_t(i);
    }

    inline float linear(float value) {
        return value <= .04045f ? value / 12.92f : sycl::pow((value + .055f) / 1.055f, 2.4f);
    }

    inline float4 decode(uint32_t rgba, bool srgb) {
        const float inv = 1.f / 255.f;
        const float r = float(rgba & 255) * inv, g = float((rgba >> 8) & 255) * inv;
        const float b = float((rgba >> 16) & 255) * inv, a = float(rgba >> 24) * inv;
        // Convert RGB *before* filtering. Alpha and all data maps are linear.
        return srgb ? float4{linear(r), linear(g), linear(b), a} : float4{r, g, b, a};
    }

    inline float4 sampleLevel(const uint32_t* pixels, const pbr::Texture& t, float2 uv,
                              uint32_t level, bool bilinear, bool srgb) {
        uint32_t w = t.width, h = t.height, start = t.offset;
        for (uint32_t l = 0; l < level; ++l) {
            start += w*h;
            w = sycl::max(1u, w/2);
            h = sycl::max(1u, h/2);
        }
        const float x = address(uv.x(), t.wrapS) * float(w);
        const float y = address(uv.y(), t.wrapT) * float(h);
        if (!bilinear)
            return decode(pixels[start + index(int(y), h, t.wrapT)*w + index(int(x), w, t.wrapS)], srgb);

        const int i = int(sycl::floor(x - .5f)), j = int(sycl::floor(y - .5f));
        const float a = x - .5f - float(i), b = y - .5f - float(j);
        const uint32_t x0 = index(i, w, t.wrapS), x1 = index(i+1, w, t.wrapS);
        const uint32_t y0 = start + index(j, h, t.wrapT)*w, y1 = start + index(j+1, h, t.wrapT)*w;
        const float4 upper = decode(pixels[y0+x0], srgb)*(1.f-a) + decode(pixels[y0+x1], srgb)*a;
        const float4 lower = decode(pixels[y1+x0], srgb)*(1.f-a) + decode(pixels[y1+x1], srgb)*a;
        return upper*(1.f-b) + lower*b;
    }

    inline float4 sample(const GPUSceneBuffers& scene, const pbr::Slot& slot,
                         const Coordinates& coord, bool srgb = false) {
        const auto& t = scene.pbrTextures[slot.texture];
        const uint32_t set = slot.texCoord == 1;
        const auto uv = transformUV(slot, coord.uv[set]);
        const float size = coord.diameter[set] * sycl::fmax(sycl::fabs(slot.scale[0])*t.width,
                                                            sycl::fabs(slot.scale[1])*t.height);
        const auto filter = size > 1.f ? t.minFilter : t.magFilter;
        const bool bilinear = filter != 9728 && filter != 9984 && filter != 9986;
        uint32_t level = 0;
        float fraction = 0.f;
        if (t.levels > 1 && filter >= 9984) {
            const float lod = sycl::fmin(sycl::log2(size), float(t.levels-1));
            if (filter == 9984 || filter == 9985) level = uint32_t(lod+.5f);
            else {
                level = uint32_t(lod);
                fraction = lod - float(level);
            }
        }
        // Keep one copy of the texel filtering code in the JIT kernel.
        float4 first{};
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0; i < 2; ++i) {
            const auto result = sampleLevel(scene.pbrTexels, t, uv, level+i, bilinear, srgb);
            if (fraction == 0.f) return result;
            if (i == 1) return first*(1.f-fraction) + result*fraction;
            first = result;
        }
        return first;
    }
}
