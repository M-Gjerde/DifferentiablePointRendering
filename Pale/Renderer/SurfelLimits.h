#pragma once

#include <cstdint>

namespace Pale {
    // Keep saved runs and default settings independent of kernel buffer sizes.
    inline constexpr std::uint32_t kDefaultSplatEventsPerRay = 16;
    inline constexpr std::uint32_t kDefaultLocalSurfelHits = 20;
    inline constexpr std::uint32_t kMaxSplatEventsPerRay = 64;
    inline constexpr std::uint32_t kMaxLocalSurfelHits = 32;
}
