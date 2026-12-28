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

inline sycl::event launchAccumulateDensificationStatistics(
    sycl::queue &queue, const DensificationAccumulator &acc, const Point *points,
    const PointGradients &gradients, const uint8_t *trainableMask,
    bool downweightNormal, bool imageSpace = false, bool trackCameraScores = false,
    bool fullGradientNorm = false, bool densifyEmitters = false, float gradientScale = 1.0f) {
    if (!points || acc.pointCount != gradients.numPoints || !acc.positionSum ||
        !gradients.cloneSignalPerPrimitivePerCamera ||
        (imageSpace && !gradients.cloneImageSignalPerPrimitivePerCamera) ||
        !gradients.cloneSignalRecordCountPerPrimitivePerCamera) {
        throw std::runtime_error("Incompatible densification statistics buffers");
    }
    return queue.parallel_for<class AccumulateDensificationWindowKernel>(
        sycl::range<1>(acc.pointCount), [=](sycl::id<1> id) {
            const size_t i = id[0];
            if (trainableMask ? trainableMask[i] == 0u : (!densifyEmitters && points[i].isEmissive())) return;
            auto dot3 = [](const float3 &a, const float3 &b) {
                return a.x()*b.x() + a.y()*b.y() + a.z()*b.z();
            };
            auto finite = [](float v) { return sycl::isfinite(v) ? v : 0.0f; };
            const float3 u = points[i].tanU;
            const float3 v = points[i].tanV;
            const float3 n{u.y()*v.z()-u.z()*v.y(), u.z()*v.x()-u.x()*v.z(),
                           u.x()*v.y()-u.y()*v.x()};
            const float3 tu = u / sycl::fmax(sycl::sqrt(dot3(u,u)), 1.0e-8f);
            const float3 tv = v / sycl::fmax(sycl::sqrt(dot3(v,v)), 1.0e-8f);
            const float3 normal = n / sycl::fmax(sycl::sqrt(dot3(n,n)), 1.0e-8f);
            float score = 0.0f;
            float3 direction{0.0f};
            uint32_t visibleCameras = 0u;
            for (size_t c = 0; c < gradients.cameraSlotCount; ++c)
                visibleCameras += gradients.cloneSignalRecordCountPerPrimitivePerCamera[i * gradients.cameraSlotCount + c] > 0u;
            if (!visibleCameras) return;
            // Apply the scene-wide gain once to the camera average. Keep the
            // raw gradients for the tangent ratio and the optimizer.
            const float scaledInverseCount = gradientScale / static_cast<float>(visibleCameras);
            for (size_t c = 0; c < gradients.cameraSlotCount; ++c) {
                const size_t slot = i * gradients.cameraSlotCount + c;
                const uint32_t count = gradients.cloneSignalRecordCountPerPrimitivePerCamera[slot];
                if (!count) continue;
                const float3 g = gradients.cloneSignalPerPrimitivePerCamera[slot];
                const float gu = dot3(g,tu), gv = dot3(g,tv), gn = dot3(g,normal);
                const float tangentNorm = finite(sycl::sqrt(gu*gu + gv*gv));
                const float totalNorm = sycl::sqrt(tangentNorm*tangentNorm + gn*gn);
                const float weight = downweightNormal
                    ? finite(tangentNorm / sycl::fmax(totalNorm, 1.0e-12f)) : 1.0f;
                const float3 imageGradient = imageSpace ? gradients.cloneImageSignalPerPrimitivePerCamera[slot] : float3{0.0f};
                float scoreNorm = tangentNorm;
                if (imageSpace)
                    scoreNorm = finite(sycl::sqrt(imageGradient.x()*imageGradient.x() + imageGradient.y()*imageGradient.y()));
                else if (fullGradientNorm)
                    scoreNorm = finite(sycl::sqrt(dot3(g,g)));
                const float contribution = scoreNorm * weight;
                score += contribution;
                if (trackCameraScores) acc.cameraSum[slot] += contribution * scaledInverseCount;
                direction += g * weight;
            }
            score = finite(score * scaledInverseCount);
            direction = float3{finite(direction.x()*scaledInverseCount), finite(direction.y()*scaledInverseCount),
                               finite(direction.z()*scaledInverseCount)};
            // Preserve the established positive-score observation convention.
            if (score > 0.0f) {
                acc.positionSum[i] += score;
                acc.positionCount[i] += 1.0f;
            }
            const float directionNormSquared = dot3(direction, direction);
            if (sycl::isfinite(directionNormSquared) && directionNormSquared > 0.0f)
                acc.directionSum[i] += direction;
        });
}

} // namespace Pale
