#pragma once
#include <cstdint>

namespace Pale {
    // Mesh View shares one center-ray ID buffer between mesh instances and
    // the compacted light surfels. UINT32_MAX is reserved for a miss.
    inline constexpr uint32_t viewportSurfelBit = 1u << 31;
}
