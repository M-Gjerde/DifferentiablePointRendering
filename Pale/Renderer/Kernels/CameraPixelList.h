#pragma once
#include "Renderer/RenderPackage.h"

namespace Pale {
    // Trace an 8x4 neighborhood together so adjacent threads visit similar
    // BVH nodes and slabs. Keep the raster index for all buffers and RNG keys.
    inline uint32_t cameraPixelIndex(uint32_t lane, uint32_t width, uint32_t height) {
        const uint32_t row = (lane / width) & ~3u;
        if (row + 3u >= height) return lane;
        const uint32_t offset = lane - row * width;
        const uint32_t full = width & ~7u;
        // Put the partial right tile at the end of each four-row strip.
        if (full < width && offset >= full * 4u) {
            const uint32_t tail = offset - full * 4u;
            const uint32_t columns = width - full;
            return (row + tail / columns) * width + full + tail % columns;
        }
        return (row + (offset / 8u) % 4u) * width + (offset / 32u) * 8u + offset % 8u;
    }

    // The primary record offsets and pixel scan share a device allocation.
    struct CameraPixelList {
        static constexpr uint32_t groupSize = 128;
        uint32_t* count;
        uint32_t* pixels;
        uint32_t* localRanks;
        uint32_t* offsets;

        static size_t groups(size_t n) { return (n + groupSize - 1) / groupSize; }
        static size_t storage(size_t n) { return 3 * n + 1 + groups(n); }
        CameraPixelList(PrimaryHitCache cache, uint32_t n)
            : count(cache.instances + n), pixels(count + 1), localRanks(pixels + n),
              offsets(localRanks + n) {}
    };
}
