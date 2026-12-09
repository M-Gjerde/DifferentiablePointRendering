#pragma once

namespace Pale {
// The lower bound applies to optimization only. Fixed lights can use flatter profiles.
inline constexpr float kBetaMin = -2.0f;
inline constexpr float kBetaMax = -0.5f;

inline constexpr float capSurfelBeta(float beta) {
    return beta < kBetaMax ? beta : kBetaMax;
}

// Material defaults for surfels from legacy point clouds.
inline constexpr float kDefaultSurfelRoughness = 0.5f;
inline constexpr float kDefaultSurfelMetalness = 0.0f;
inline constexpr float kMinimumGgxRoughness = 0.01f;
}
