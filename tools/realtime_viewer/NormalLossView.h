#pragma once

#include "Renderer/Kernels/NormalConsistency.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace viewer {
    struct NormalLossView {
        std::vector<float> pixels;
        std::size_t count = 0;
        double mean = 0;
        float peak = 0;
    };

    inline NormalLossView evaluateNormalLoss(sycl::queue& queue, const Pale::SensorGPU& sensor,
                                             Pale::NormalConsistencyMode mode) {
        NormalLossView result;
        const auto size = std::size_t(sensor.width) * sensor.height;
        if (!size) return result;
        result.pixels.resize(size);
        const auto rotation = Pale::cameraNormalRotation(sensor);
        const auto* visible = sensor.visibleNormalBuffer;
        const auto* depth = sensor.normalFromDepthBuffer;
        // Only transfer one scalar per pixel. NaN distinguishes an excluded
        // 2DGS pixel from a valid zero in both the mean and the tooltip.
        const auto release = [&](float* p) { sycl::free(p, queue); };
        std::unique_ptr<float, decltype(release)> output(sycl::malloc_device<float>(size, queue), release);
        if (!output) throw std::bad_alloc();
        queue.parallel_for(sycl::range<1>(size), [=, values = output.get()](sycl::id<1> id) {
            const auto sample = Pale::normalConsistencySample(mode, rotation, visible[id[0]], depth[id[0]]);
            values[id[0]] = sample.included ? sample.loss : std::numeric_limits<float>::quiet_NaN();
        }).wait_and_throw();
        queue.memcpy(result.pixels.data(), output.get(), size * sizeof(float)).wait_and_throw();
        for (const float loss : result.pixels) {
            if (!std::isfinite(loss)) continue;
            result.mean += loss;
            result.peak = std::max(result.peak, loss);
            ++result.count;
        }
        if (result.count) result.mean /= result.count;
        return result;
    }
}
