#pragma once

#include <algorithm>
#include <limits>
#include <glm/glm.hpp>

namespace viewer {
    inline float emissionBrightness(glm::vec3 amplitudes) {
        return std::max({amplitudes.r, amplitudes.g, amplitudes.b});
    }

    inline glm::vec3 areaNormalizedAmplitudes(glm::vec3 amplitudes, glm::vec2 previous, glm::vec2 next) {
        // At fixed beta and opacity, the integral of each lobe scales with su * sv.
        const double ratio = (double(previous.x)*previous.y) / (double(next.x)*next.y);
        for (int c = 0; c < 3; ++c)
            amplitudes[c] = static_cast<float>(std::min(amplitudes[c]*ratio, double(std::numeric_limits<float>::max())));
        return amplitudes;
    }
}
