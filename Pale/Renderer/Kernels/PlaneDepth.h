#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {

// For oriented normal n_i, hit depth z_i and a common ray r, the plane
// distance is proportional to c_i z_i, c_i = -dot(n_i, r). The common
// camera-forward scale cancels in the ratio, so r can be a unit ray.
struct PlaneDepth {
    float numerator = 0.f;
    float denominator = 0.f;

    void add(float weight, float cosine, float depth) {
        const float projectedWeight = weight * cosine;
        numerator += projectedWeight * depth;
        denominator += projectedWeight;
    }

    bool valid() const { return denominator > 1.e-8f; }
    float depth() const { return valid() ? numerator / denominator : 0.f; }

    // d z = sum_i [w_i c_i d z_i + (z_i-z) d(w_i c_i)] / sum_j w_j c_j.
    // The existing ray-plane and compositing adjoints handle d z_i and d w_i.
    void backward(float weight, float cosine, float hitDepth, const float3& ray,
                  float seed, float& barDepth, float& barWeight, float3& barNormal) const {
        if (!valid()) return;
        const float factor = seed / denominator;
        const float offset = (hitDepth - depth()) * factor;
        barDepth += weight * cosine * factor;
        barWeight += cosine * offset;
        barNormal -= ray * (weight * offset);
    }
};

} // namespace Pale
