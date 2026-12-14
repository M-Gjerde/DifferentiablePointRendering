// clang++ -std=c++20 -I Pale test/test_adjoint_sampling.cpp -o /tmp/test_adjoint_sampling
#include "Renderer/AdjointSampling.h"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    using Pale::opacitySlabSampling;
    const Pale::AdjointSlabSampling fixed{0.5f, 0.5f};
    for (float opacity : {0.0f, 1.0e-8f, 0.1f, 0.5f, 0.9f, 1.0f}) {
        const auto uniform = opacitySlabSampling(opacity, 1.0f - opacity, 1.0f);
        for (float draw : {0.0f, 0.1f, 0.499f, 0.5f, 0.9f, 0.999f}) {
            assert(uniform.takeNull(draw) == fixed.takeNull(draw));
        }
        const auto mixed = opacitySlabSampling(opacity, 1.0f - opacity, 0.2f);
        assert(mixed.qNull >= 0.0999999f && mixed.qReflect >= 0.0999999f);
        assert(std::abs(mixed.qNull + mixed.qReflect - 1.0f) < 1.0e-7f);
        assert(std::abs(mixed.qReflect - (0.8f * opacity + 0.1f)) < 1.0e-7f);

        // Integrate the actual branch selector and inverse-PDF estimator on a
        // stratified grid. Reflection and null terms must both remain supported,
        // even when the physical opacity is zero or one (as derivatives can be).
        double estimate = 0.0;
        constexpr int samples = 100000;
        for (int i = 0; i < samples; ++i) {
            const float draw = (i + 0.5f) / samples;
            estimate += mixed.takeNull(draw) ? -0.3 / mixed.qNull : 0.7 / mixed.qReflect;
        }
        assert(std::abs(estimate / samples - 0.4) < 1.0e-4);
    }
    // Neither complementary subtraction nor selection may erase a tiny branch.
    const auto transparent = opacitySlabSampling(1.0e-8f, 1.0f, 0.0f);
    assert(transparent.qReflect == 1.0e-8f);
    assert(!transparent.takeNull(0.0f));
    const auto opaque = opacitySlabSampling(1.0f, 1.0e-8f, 0.0f);
    assert(opaque.qNull == 1.0e-8f);
    assert(opaque.takeNull(0.0f));
    for (float draw : {0.0f, 0.5f, 0.999f}) {
        assert(opacitySlabSampling(0.0f, 1.0f, 0.0f).takeNull(draw));
        assert(!opacitySlabSampling(1.0f, 0.0f, 0.0f).takeNull(draw));
    }
    std::cout << "Adjoint sampling probabilities, support, and inverse-PDF estimates passed.\n";
}
