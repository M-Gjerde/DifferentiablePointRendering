#pragma once

#include "Renderer/RenderPackage.h"
#include <stdexcept>

namespace Pale {

// Scores use the frame that produced the RGB gradient. World-space direction
// sums are retained for diagnostics; beta-footprint splitting only uses scores.
struct DensificationAccumulator {
    size_t pointCount = 0;
    size_t cameraCount = 0;
    float *cameraSum = nullptr;
    float *positionSum = nullptr;
    float *positionCount = nullptr;
    float3 *directionSum = nullptr;
};

inline void freeDensificationAccumulator(sycl::queue &queue, DensificationAccumulator &acc) {
    if (acc.positionSum || acc.positionCount || acc.directionSum) {
        queue.wait_and_throw();
        sycl::free(acc.cameraSum, queue);
        sycl::free(acc.positionSum, queue);
        sycl::free(acc.positionCount, queue);
        sycl::free(acc.directionSum, queue);
    }
    acc = {};
}

inline void resetDensificationAccumulator(sycl::queue &queue, const DensificationAccumulator &acc) {
    if (!acc.pointCount) return;
    if (acc.cameraSum) queue.fill(acc.cameraSum, 0.0f, acc.pointCount * acc.cameraCount);
    queue.fill(acc.positionSum, 0.0f, acc.pointCount);
    queue.fill(acc.positionCount, 0.0f, acc.pointCount);
    queue.fill(acc.directionSum, float3{0.0f}, acc.pointCount);
}

inline void ensureDensificationAccumulator(sycl::queue &queue, DensificationAccumulator &acc,
                                            size_t pointCount) {
    if (acc.pointCount == pointCount && (pointCount == 0 ||
        (acc.positionSum && acc.positionCount && acc.directionSum))) return;
    freeDensificationAccumulator(queue, acc);
    if (!pointCount) return;
    acc.pointCount = pointCount;
    acc.positionSum = sycl::malloc_device<float>(pointCount, queue);
    acc.positionCount = sycl::malloc_device<float>(pointCount, queue);
    acc.directionSum = sycl::malloc_device<float3>(pointCount, queue);
    if (!acc.positionSum || !acc.positionCount || !acc.directionSum) {
        freeDensificationAccumulator(queue, acc);
        throw std::runtime_error("Could not allocate densification window statistics");
    }
    resetDensificationAccumulator(queue, acc);
}

// The gradient slots are indexed by scene camera, including in one-camera steps.
inline void ensureDensificationCameraSums(sycl::queue &queue, DensificationAccumulator &acc,
                                          size_t cameraCount) {
    if (!acc.pointCount || !cameraCount) return;
    if (acc.cameraSum) {
        if (acc.cameraCount != cameraCount)
            throw std::runtime_error("Camera slots changed within a densification window");
        return;
    }
    const size_t size = acc.pointCount * cameraCount;
    acc.cameraSum = sycl::malloc_device<float>(size, queue);
    if (!acc.cameraSum) throw std::runtime_error("Could not allocate per-camera densification scores");
    acc.cameraCount = cameraCount;
    queue.fill(acc.cameraSum, 0.0f, size);
}

// Submit once per selected film on the in-order training queue. The window
// stores sums and visible-view counts so averaging is independent of batching.
inline sycl::event launchAccumulateDensificationStatistics(
    sycl::queue &queue, const DensificationAccumulator &acc, const Point *points,
    const PointGradients &gradients, const SensorGPU &sensor, const uint8_t *trainableMask,
    bool downweightNormal, bool trackCameraScores = false, float gradientScale = 1.0f) {
    const auto visible = sensor.visibleSurfels;
    const auto camera = sensor.cameraSlotIndex;
    const bool densifyEmitters = sensor.densifyEmitters;
    const bool imageSpace = sensor.densificationImageSpace;
    const bool applyNormalWeight = downweightNormal && !sensor.densificationAbsGradient;
    if (!points || acc.pointCount != gradients.numPoints || !acc.positionSum ||
        !visible.words || camera >= gradients.cameraSlotCount ||
        (trackCameraScores && (!acc.cameraSum || acc.cameraCount != gradients.cameraSlotCount)) ||
        !gradients.cloneSignalPerPrimitivePerCamera ||
        (imageSpace && !gradients.cloneImageSignalPerPrimitivePerCamera) ||
        !gradients.cloneSignalRecordCountPerPrimitivePerCamera) {
        throw std::runtime_error("Incompatible densification statistics buffers");
    }
    return queue.parallel_for<class AccumulateDensificationWindowKernel>(
        sycl::range<1>(acc.pointCount), [=](sycl::id<1> id) {
            const size_t i = id[0];
            if (!visible.contains(i)) return;
            if (trainableMask ? trainableMask[i] == 0u : (!densifyEmitters && points[i].isEmissive())) return;

            // A visible view with no replay record contributes a zero score.
            acc.positionCount[i] += 1.0f;
            const size_t slot = i * gradients.cameraSlotCount + camera;
            if (!gradients.cloneSignalRecordCountPerPrimitivePerCamera[slot]) return;

            auto dot3 = [](const float3 &a, const float3 &b) {
                return a.x()*b.x() + a.y()*b.y() + a.z()*b.z();
            };
            auto finite = [](float v) { return sycl::isfinite(v) ? v : 0.0f; };
            const float3 g = gradients.cloneSignalPerPrimitivePerCamera[slot];
            float weight = 1.0f;
            float scoreNorm = 0.0f;
            if (!imageSpace || applyNormalWeight) {
                const float3 u = points[i].tanU;
                const float3 v = points[i].tanV;
                const float3 tu = u / sycl::fmax(sycl::sqrt(dot3(u,u)), 1.0e-8f);
                const float3 tv = v / sycl::fmax(sycl::sqrt(dot3(v,v)), 1.0e-8f);
                const float gu = dot3(g,tu), gv = dot3(g,tv);
                scoreNorm = finite(sycl::sqrt(gu*gu + gv*gv));
                if (applyNormalWeight) {
                    const float3 n = cross(u, v);
                    const float gn = dot3(g, n / sycl::fmax(sycl::sqrt(dot3(n,n)), 1.0e-8f));
                    const float totalNorm = sycl::sqrt(scoreNorm*scoreNorm + gn*gn);
                    weight = finite(scoreNorm / sycl::fmax(totalNorm, 1.0e-12f));
                }
            }
            if (imageSpace) {
                const float3 xy = gradients.cloneImageSignalPerPrimitivePerCamera[slot];
                scoreNorm = sycl::sqrt(xy.x()*xy.x() + xy.y()*xy.y());
            }
            const float score = finite(scoreNorm * weight * gradientScale);
            acc.positionSum[i] += score;
            if (trackCameraScores) acc.cameraSum[slot] += score;
            const float3 direction = g * weight * gradientScale;
            if (sycl::isfinite(dot3(direction, direction))) acc.directionSum[i] += direction;
        });
}

} // namespace Pale
