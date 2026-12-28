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
    auto *visibility = sycl::malloc_shared<uint32_t>(cameras, queue);
    visibility[0] = 0b110111; // All except surfel 3.
    visibility[1] = 0b000111; // Surfel 1 has no replay record in this camera.
    visibility[2] = 0;
    counts[2] = 1; // Even a nonzero signal outside the forward mask is excluded.
    auto accumulate = [&](const uint8_t *trainable, bool downweight, bool imageSpace = false,
                          bool absolute = false, float gain = 1.f, bool emitters = false) {
        for (uint32_t c = 0; c < cameras; ++c) {
            SensorGPU sensor{};
            sensor.cameraSlotIndex = c;
            sensor.visibleSurfels.words = visibility + c;
            sensor.densifyEmitters = emitters;
            sensor.densificationImageSpace = imageSpace;
            sensor.densificationAbsGradient = absolute;
            launchAccumulateDensificationStatistics(queue, state, points, gradients, sensor, trainable,
                                                   downweight, state.cameraSum != nullptr, gain);
        }
    };
    accumulate(mask, false);
    read();
    near(position[0], 9); near(count[0], 2);
    near(direction[0].x(), 3); near(direction[0].y(), 0); near(direction[0].z(), 15);
    near(position[1], 0); near(count[1], 2); near(direction[1].z(), 2);
    near(position[2], 2); near(count[2], 2); near(Pale::length(direction[2]), 0);
    for (std::size_t i = 3; i < n; ++i) {
        near(position[i], 0); near(count[i], 0);
        near(Pale::length(direction[i]), 0);
    }
    ensureDensificationAccumulator(queue, state, n); // Same size preserves history.
    accumulate(nullptr, false);
    read();
    near(position[0], 18); near(count[0], 4);
    near(position[4], 5); near(position[5], 0); near(count[5], 0);
    near(direction[0].z(), 30);
    // A trainable emitter fit includes emissive rows in the same window.
    accumulate(nullptr, false, false, false, 1.f, /*emitters=*/true);
    read();
    near(position[5], 5); near(count[5], 1);
    resetDensificationAccumulator(queue, state);
    read();
    near(position[0], 0); near(count[0], 0);
    near(Pale::length(direction[0]), 0);
    accumulate(mask, true);
    read();
    near(position[0], 25.0f / 13.0f + 16.0f / 5.0f);
    near(direction[0].x(), 15.0f / 13.0f);
    near(direction[0].y(), 20.0f / 13.0f - 16.0f / 5.0f);
    near(direction[0].z(), 60.0f / 13.0f + 12.0f / 5.0f);
    near(count[0], 2); near(Pale::length(direction[1]), 0);

    // Signed scoring still honors the configured tangent ratio and scene gain.
    ensureDensificationCameraSums(queue, state, cameras);
    float attributed[cameras];
    for (float gain : {1.f, 4.f}) {
        resetDensificationAccumulator(queue, state);
        accumulate(mask, true, true, false, gain);
        queue.memcpy(attributed, state.cameraSum, sizeof(attributed));
        read();
        near(attributed[0], gain * 10.0f * (5.0f / 13.0f));
        near(attributed[1], gain * 2.0f * (4.0f / 5.0f));
        near(attributed[2], 0);
        near(position[0], attributed[0] + attributed[1]);
        near(direction[0].x(), gain * 15.0f / 13.0f);
        near(count[0], 2); near(count[1], 2);
    }

    // AbsGrad retains the entire image score for tilted, normal-only and
    // cancelled world gradients. Multiple pixels still give one observation.
    resetDensificationAccumulator(queue, state);
    constexpr size_t cancelledSlot = 3 * cameras;
    visibility[0] |= 1u << 3;
    counts[cancelledSlot] = 2;
    image[cancelledSlot] = float3{3, 4, 0};
    image[cameras] = float3{3, 4, 0};
    accumulate(mask, true, true, true);
    queue.memcpy(attributed, state.cameraSum, sizeof(attributed));
    read();
    near(attributed[0], 10); near(attributed[1], 2); near(attributed[2], 0);
    near(position[0], 12); near(count[0], 2);
    near(position[1], 5); near(count[1], 2); near(direction[1].z(), 2);
    near(position[3], 5); near(count[3], 1); near(Pale::length(direction[3]), 0);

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
    sycl::free(visibility, queue); sycl::free(image, queue); sycl::free(mask, queue);
    std::cout << "Densification kernel regressions passed\n";
}
