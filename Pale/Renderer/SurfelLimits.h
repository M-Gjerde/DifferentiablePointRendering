#pragma once

#include <cstdint>

namespace Pale {
    // Keep saved runs and default settings independent of kernel buffer sizes.
    inline constexpr std::uint32_t kDefaultSplatEventsPerRay = 16;
    inline constexpr std::uint32_t kDefaultLocalSurfelHits = 20;
#ifdef PALE_DEFAULT_SURFEL_BUFFERS_ONLY
    inline constexpr std::uint32_t kMaxSplatEventsPerRay = kDefaultSplatEventsPerRay;
    inline constexpr std::uint32_t kMaxLocalSurfelHits = kDefaultLocalSurfelHits;
#else
    inline constexpr std::uint32_t kMaxSplatEventsPerRay = 64;
    inline constexpr std::uint32_t kMaxLocalSurfelHits = 32;
#endif
}
