#pragma once

#include <array>
#include <string_view>

namespace viewer {
    // All presets differentiate the full forward scattering depth.
    struct AdjointQuality {
        std::string_view key;
        const char* label;
        int samples;
    };

    inline constexpr std::array<AdjointQuality, 4> kAdjointQualityPresets{{
        {"draft", "Draft (1 SPP)", 1},
        {"preview", "Preview (2 SPP)", 2},
        {"balanced", "Balanced (4 SPP)", 4},
        {"final", "Final (8 SPP)", 8},
    }};

    constexpr const AdjointQuality* adjointQuality(int samples, bool fullDepth) {
        for (const auto& preset : kAdjointQualityPresets)
            if (fullDepth && samples == preset.samples) return &preset;
        return nullptr;
    }
}
