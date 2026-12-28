// Standalone regression: compile with acpp -std=c++20 -I Pale
// -I vendor/entt/src -I vendor/glm test/test_densification_kernels.cpp.
#include "Renderer/Kernels/DensificationKernels.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void near(float actual, float expected) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1.0e-5f) {
        throw std::runtime_error("Expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
    }
}

int main() {
    using namespace Pale;
    sycl::queue queue{sycl::cpu_selector_v, sycl::property::queue::in_order{}};
    constexpr std::size_t n = 6, cameras = 3;
    auto *points = sycl::malloc_shared<Point>(n, queue);
    auto *signals = sycl::malloc_shared<float3>(n * cameras, queue);
    auto *counts = sycl::malloc_shared<uint32_t>(n * cameras, queue);
    auto *image = sycl::malloc_shared<float3>(n * cameras, queue);
    auto *mask = sycl::malloc_shared<uint8_t>(n, queue);
    for (std::size_t i = 0; i < n; ++i) {
        points[i] = {};
        points[i].tanU = float3{2.0f, 0.0f, 0.0f};
        points[i].tanV = float3{0.0f, 3.0f, 0.0f};
        mask[i] = true;
    }
    for (std::size_t i = 0; i < n * cameras; ++i) {
        signals[i] = float3{0.0f};
        counts[i] = 0;
        image[i] = float3{0.0f};
    }
    signals[0] = float3{3.0f, 4.0f, 12.0f}; counts[0] = 2; image[0] = float3{6, 8, 0};
    signals[1] = float3{0.0f, -4.0f, 3.0f}; counts[1] = 4; image[1] = float3{2, 0, 0};
    signals[2] = float3{1000.0f}; // Invisible cameras must not contribute.
    signals[3] = float3{0.0f, 0.0f, 2.0f}; counts[3] = 1; // Normal only.
    signals[6] = float3{1.0f, 0.0f, 0.0f}; counts[6] = 1;
    signals[7] = float3{-1.0f, 0.0f, 0.0f}; counts[7] = 1; // Cancellation.
    signals[12] = float3{5.0f, 0.0f, 0.0f}; counts[12] = 1; mask[4] = false;
    signals[15] = float3{5.0f, 0.0f, 0.0f}; counts[15] = 1; points[5].emitter = true; mask[5] = false;

    PointGradients gradients{};
    gradients.numPoints = n;
    gradients.cameraSlotCount = cameras;
    gradients.cloneSignalPerPrimitivePerCamera = signals;
    gradients.cloneSignalRecordCountPerPrimitivePerCamera = counts;
    gradients.cloneImageSignalPerPrimitivePerCamera = image;
    DensificationAccumulator state{};
    ensureDensificationAccumulator(queue, state, n);
    std::vector<float> position(n), count(n);
    std::vector<float3> direction(n);
    auto read = [&] {
        queue.memcpy(position.data(), state.positionSum, n * sizeof(float));
        queue.memcpy(count.data(), state.positionCount, n * sizeof(float));
        queue.memcpy(direction.data(), state.directionSum, n * sizeof(float3));
        queue.wait_and_throw();
    };
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, false);
    read();
    near(position[0], 4.5f); near(count[0], 1);
    near(direction[0].x(), 1.5f); near(direction[0].y(), 0); near(direction[0].z(), 7.5f);
    near(position[1], 0); near(count[1], 0); near(direction[1].z(), 2);
    near(position[2], 1); near(count[2], 1); near(Pale::length(direction[2]), 0);
    for (std::size_t i = 3; i < n; ++i) {
        near(position[i], 0); near(count[i], 0);
        near(Pale::length(direction[i]), 0);
    }
    ensureDensificationAccumulator(queue, state, n); // Same size preserves history.
    launchAccumulateDensificationStatistics(queue, state, points, gradients, nullptr, false);
    read();
    near(position[0], 9); near(count[0], 2);
    near(position[4], 5); near(position[5], 0); // Without a mask, exclude only emitters.
    near(direction[0].z(), 15);
    // A trainable emitter fit includes emissive rows in the same window.
    launchAccumulateDensificationStatistics(queue, state, points, gradients, nullptr,
                                            false, false, false, false, /*densifyEmitters=*/true);
    read();
    near(position[5], 5); near(count[5], 1);
    resetDensificationAccumulator(queue, state);
    read();
    near(position[0], 0); near(count[0], 0);
    near(Pale::length(direction[0]), 0);
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, true);
    read();
    near(position[0], (25.0f / 13.0f + 16.0f / 5.0f) / 2.0f);
    near(direction[0].x(), 15.0f / 26.0f);
    near(direction[0].y(), (20.0f / 13.0f - 16.0f / 5.0f) / 2.0f);
    near(direction[0].z(), (60.0f / 13.0f + 12.0f / 5.0f) / 2.0f);
    near(count[0], 1); near(Pale::length(direction[1]), 0);

    // Image-space scoring still uses the world-space signal for normal downweighting.
    resetDensificationAccumulator(queue, state);
    ensureDensificationCameraSums(queue, state, cameras);
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, true, true, true);
    float attributed[cameras];
    queue.memcpy(attributed, state.cameraSum, sizeof(attributed));
    read();
    near(attributed[0], 10.0f * (5.0f / 13.0f) / 2.0f);
    near(attributed[1], 2.0f * (4.0f / 5.0f) / 2.0f);
    near(attributed[2], 0);
    near(position[0], attributed[0] + attributed[1]);
    near(direction[0].x(), 15.0f / 26.0f);

    // A densification ratio of 1/2 produces four times the score and direction, with
    // unchanged positive observation counts and per-camera attribution ratios.
    resetDensificationAccumulator(queue, state);
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, true, true, true,
                                           false, false, /*gradientScale=*/4.0f);
    queue.memcpy(attributed, state.cameraSum, sizeof(attributed));
    read();
    near(attributed[0], 4.0f * 10.0f * (5.0f / 13.0f) / 2.0f);
    near(attributed[1], 4.0f * 2.0f * (4.0f / 5.0f) / 2.0f);
    near(attributed[2], 0);
    near(position[0], attributed[0] + attributed[1]);
    near(direction[0].x(), 4.0f * 15.0f / 26.0f);
    near(count[0], 1); near(count[1], 0);
    ensureDensificationAccumulator(queue, state, 0);
    if (state.pointCount || state.positionSum || state.positionCount || state.cameraSum || state.directionSum)
        throw std::runtime_error("Resize to zero did not free the accumulator");
    resetDensificationAccumulator(queue, state);
    ensureDensificationAccumulator(queue, state, n);
    read();
    near(position[0], 0); near(count[0], 0);
    freeDensificationAccumulator(queue, state);
    freeDensificationAccumulator(queue, state); // Cleanup is idempotent.
    sycl::free(points, queue); sycl::free(signals, queue); sycl::free(counts, queue);
    sycl::free(image, queue); sycl::free(mask, queue);
    std::cout << "Densification kernel regressions passed\n";
}
