#pragma once
#include "KernelHelpers.h"

namespace Pale {
    // Replace counts with exclusive bucket starts on the in-order renderer queue.
    inline void prefixRayBins(sycl::queue& queue, uint32_t* bins, uint32_t binCount) {
        constexpr size_t threads = 128, width = 8, tile = threads * width;
        const auto scan = [&]<bool tiled>(size_t count, size_t stride) {
            const size_t groups = tiled ? (count + tile - 1) / tile : 1;
            queue.parallel_for(sycl::nd_range<1>{{groups * threads}, {threads}}, [=](sycl::nd_item<1> it) {
                uint32_t carry = 0;
                for (size_t base = it.get_group_linear_id() * tile; base < count; base += groups * tile) {
                    const size_t first = base + it.get_local_linear_id() * width;
                    uint32_t local[width], total = 0;
                    for (size_t j = 0; j < width; ++j) {
                        local[j] = total;
                        if (first + j < count) total += bins[(first + j) * stride];
                    }
                    const auto group = it.get_group();
                    const auto start = carry + sycl::exclusive_scan_over_group(group, total, sycl::plus<uint32_t>{});
                    carry = sycl::group_broadcast(group, start + total, threads - 1);
                    // The first exclusive offset of an independent tile is zero.
                    // Borrow its slot for the sum until the next scan replaces it.
                    for (size_t j = 0; j < width; ++j)
                        if (first + j < count)
                            bins[(first + j) * stride] = tiled && first + j == base ? carry : start + local[j];
                }
            });
        };
        if (binCount < 16 * tile)
            return scan.template operator()<false>(binCount, 1);
        scan.template operator()<true>(binCount, 1);
        scan.template operator()<false>((binCount + tile - 1) / tile, tile);
        queue.parallel_for(sycl::range<1>{binCount}, [=](sycl::id<1> id) {
            const size_t i = id[0], base = i / tile * tile;
            if (i != base) bins[i] += bins[base];
        });
    }

    // A shadow ray keeps its original path and random draw. Schedule nearby
    // receivers together to reduce divergence when a lamp has many blockers.
    inline constexpr uint32_t cellsPerShadowGroup = 32768;
    inline float3 cloudCoordinates(const GPUSceneBuffers& scene, const float3& p) {
        const auto& instance = scene.instances[scene.soleCloudInstance];
        const auto& root = scene.blasNodes[scene.blasRanges[instance.blasRangeIndex].firstNode];
        const auto o = transformPoint(scene.transforms[instance.transformIndex].worldToObject, p);
        return (o - root.aabbMin) / (root.aabbMax - root.aabbMin);
    }
    inline uint32_t shadowCell(const GPUSceneBuffers& scene, const float3& p) {
        if (scene.soleCloudInstance == kInvalidIndex || !scene.blasNodes) return 0u;
        const auto v = cloudCoordinates(scene, p);
        // A few isolated surfels can stretch the cloud bounds. Reserve
        // finer cells for the center and group the tails at each end.
        // Morton order keeps neighboring, sparsely populated cells together.
        auto quantize = [](float t) {
            return uint32_t(sycl::fmin(31.f, sycl::fmax(0.f, 16.f + 76.f * (t - .5f))));
        };
        auto spread = [](uint32_t x) {
            x = (x | (x << 8u)) & 0x100fu;
            x = (x | (x << 4u)) & 0x10c3u;
            return (x | (x << 2u)) & 0x1249u;
        };
        return spread(quantize(v.x())) | (spread(quantize(v.y())) << 1) | (spread(quantize(v.z())) << 2);
    }

    inline uint32_t shadowKey(const GPUSceneBuffers& scene, uint32_t lightIndex, const float3& origin) {
        return scene.lights[lightIndex].shadowGroup * cellsPerShadowGroup + shadowCell(scene, origin);
    }
} // namespace Pale
