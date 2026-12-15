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
    auto *radiance = sycl::malloc_shared<float>(n * cameras, queue);
    auto *mask = sycl::malloc_shared<bool>(n, queue);
    for (std::size_t i = 0; i < n; ++i) {
        points[i] = {};
        points[i].tanU = float3{2.0f, 0.0f, 0.0f};
        points[i].tanV = float3{0.0f, 3.0f, 0.0f};
        mask[i] = true;
    }
    for (std::size_t i = 0; i < n * cameras; ++i) {
        signals[i] = float3{0.0f};
        counts[i] = 0;
        radiance[i] = 0.0f;
    }
    signals[0] = float3{3.0f, 4.0f, 12.0f}; counts[0] = 2; radiance[0] = 6;
    signals[1] = float3{0.0f, -4.0f, 3.0f}; counts[1] = 4; radiance[1] = 20;
    signals[2] = float3{1000.0f}; // Invisible cameras must not contribute.
    signals[3] = float3{0.0f, 0.0f, 2.0f}; counts[3] = 1; // Normal only.
    signals[6] = float3{1.0f, 0.0f, 0.0f}; counts[6] = 1;
    signals[7] = float3{-1.0f, 0.0f, 0.0f}; counts[7] = 1; // Cancellation.
    signals[12] = float3{5.0f, 0.0f, 0.0f}; counts[12] = 1; mask[4] = false;
    signals[15] = float3{5.0f, 0.0f, 0.0f}; counts[15] = 1; points[5].flux = 1;

    PointGradients gradients{};
    gradients.numPoints = n;
    gradients.cameraSlotCount = cameras;
    gradients.cloneSignalPerPrimitivePerCamera = signals;
    gradients.cloneSignalRecordCountPerPrimitivePerCamera = counts;
    gradients.cloneRadianceRmsSumPerPrimitivePerCamera = radiance;
    DensificationAccumulator state{};
    ensureDensificationAccumulator(queue, state, n);
    std::vector<float> position(n), count(n), light(n);
    std::vector<float3> direction(n);
    auto read = [&] {
        queue.memcpy(position.data(), state.positionSum, n * sizeof(float));
        queue.memcpy(count.data(), state.positionCount, n * sizeof(float));
        queue.memcpy(light.data(), state.radianceSum, n * sizeof(float));
        queue.memcpy(direction.data(), state.directionSum, n * sizeof(float3));
        queue.wait_and_throw();
    };
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, false, true);
    read();
    near(position[0], 4.5f); near(count[0], 1); near(light[0], 4);
    near(direction[0].x(), 1.5f); near(direction[0].y(), 0); near(direction[0].z(), 7.5f);
    near(position[1], 0); near(count[1], 0); near(direction[1].z(), 2);
    near(position[2], 1); near(count[2], 1); near(Pale::length(direction[2]), 0);
    for (std::size_t i = 3; i < n; ++i) {
        near(position[i], 0); near(count[i], 0); near(light[i], 0);
        near(Pale::length(direction[i]), 0);
    }
    ensureDensificationAccumulator(queue, state, n); // Same size preserves history.
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, false, false);
    read();
    near(position[0], 9); near(count[0], 2); near(light[0], 4);
    near(direction[0].z(), 15);
    resetDensificationAccumulator(queue, state);
    read();
    near(position[0], 0); near(count[0], 0); near(light[0], 0);
    near(Pale::length(direction[0]), 0);
    launchAccumulateDensificationStatistics(queue, state, points, gradients, mask, true, true);
    read();
    near(position[0], (25.0f / 13.0f + 16.0f / 5.0f) / 2.0f);
    near(direction[0].x(), 15.0f / 26.0f);
    near(direction[0].y(), (20.0f / 13.0f - 16.0f / 5.0f) / 2.0f);
    near(direction[0].z(), (60.0f / 13.0f + 12.0f / 5.0f) / 2.0f);
    near(light[0], 4); near(count[0], 1); near(Pale::length(direction[1]), 0);
    ensureDensificationAccumulator(queue, state, 0);
    if (state.numPoints || state.positionSum || state.positionCount || state.radianceSum || state.directionSum)
        throw std::runtime_error("Resize to zero did not free the accumulator");
    launchAccumulateDensificationStatistics(queue, state, nullptr, {}, nullptr, false, false);
    ensureDensificationAccumulator(queue, state, n);
    read();
    near(position[0], 0); near(count[0], 0);
    freeDensificationAccumulator(queue, state);
    freeDensificationAccumulator(queue, state); // Cleanup is idempotent.
    sycl::free(points, queue); sycl::free(signals, queue); sycl::free(counts, queue);
    sycl::free(radiance, queue); sycl::free(mask, queue);
    std::cout << "Densification kernel regressions passed\n";
}
