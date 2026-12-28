#pragma once
#include <cstdint>

namespace Pale {
    // Center rays store mesh instance indices or tagged GPU point indices.
    // Mesh-only views compact the points to emitters. UINT32_MAX is a miss.
    inline constexpr uint32_t viewportSurfelBit = 1u << 31;
}
