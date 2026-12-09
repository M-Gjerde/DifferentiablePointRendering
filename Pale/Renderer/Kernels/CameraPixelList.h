#pragma once
#include "Renderer/RenderPackage.h"

namespace Pale {
    // The primary record offsets, record allocator, and pixel scan share a device allocation.
    struct CameraPixelList {
        static constexpr uint32_t groupSize = 128;
        uint32_t* count;
        uint32_t* pixels;
        uint32_t* localRanks;
        uint32_t* offsets;

        static size_t groups(size_t n) { return (n + groupSize - 1) / groupSize; }
        static size_t storage(size_t n) { return 3 * n + 2 + groups(n); }
        CameraPixelList(PrimaryHitCache cache, uint32_t n)
            : count(cache.instances + n + 1), pixels(count + 1), localRanks(pixels + n),
              offsets(localRanks + n) {}
    };
}
