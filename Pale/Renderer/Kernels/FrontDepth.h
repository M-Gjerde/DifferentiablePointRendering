#pragma once

namespace Pale {
    // Independent of the training median, its last-hit fallback and slab refinement.
    // Reuse the camera gather's actual accumulated opacity, including transparent hits.
    struct FrontDepth {
        float first = 0.0f;

        void observe(float accumulatedOpacity, float depth) {
            if (first == 0.0f && accumulatedOpacity >= 0.35f && depth > 0.0f)
                first = depth;
        }

        [[nodiscard]] float resolve(float accumulatedOpacity) const {
            return accumulatedOpacity >= 0.65f ? first : 0.0f;
        }
    };
}
