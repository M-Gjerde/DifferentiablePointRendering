#pragma once

#include "MultiViewGeometry.h"
#include "MultiViewPlane.h"
#include "NormalConsistency.h"
#include <stdexcept>

namespace Pale {

inline MultiViewPair multiViewPair(const SensorGPU& source, const SensorGPU& neighbor)
{
    const auto intrinsics = [](const CameraGPU& c) {
        if (c.orthographic)
            throw std::invalid_argument("Multi-view geometry requires perspective cameras");
        if (c.hasPinholeIntrinsics && c.fx > 0.f && c.fy > 0.f)
            return MultiViewIntrinsics{c.fx, c.fy, c.cx, c.cy};
        const float f = .5f * c.height / sycl::tan(.5f * glm::radians(c.fovy));
        return MultiViewIntrinsics{f, f, .5f * c.width, .5f * c.height};
    };
    const auto rotation = [](const SensorGPU& s) {
        auto r = cameraNormalRotation(s);
        // Convert the view matrix from OpenGL to right/down/forward.
        r.row[1] = -r.row[1];
        r.row[2] = -r.row[2];
        return r;
    };
    const auto b = rotation(neighbor);
    return {intrinsics(source.camera), intrinsics(neighbor.camera),
            b * transpose(rotation(source)), b * (source.camera.pos - neighbor.camera.pos)};
}

struct MultiViewTotals {
    float loss;
    uint32_t count;
};

// Only the extra plane depth, its adjoint, and two scalars persist. The
// primary adjoint shares storage with the single-view normal term.
struct MultiViewWorkspace {
    float* pixels = nullptr;
    size_t capacity = 0;
    MultiViewTotals* totals = nullptr;

    void release(sycl::queue queue)
    {
        if (pixels) sycl::free(pixels, queue);
        if (totals) sycl::free(totals, queue);
        *this = {};
    }

    void prepare(sycl::queue queue, SensorGPU& neighbor)
    {
        const size_t n = size_t(neighbor.width) * neighbor.height;
        if (!totals) totals = sycl::malloc_device<MultiViewTotals>(1, queue);
        if (!totals) throw std::bad_alloc();
        if (n > capacity) {
            auto* next = sycl::malloc_device<float>(2 * n, queue);
            if (!next) throw std::bad_alloc();
            if (pixels) sycl::free(pixels, queue);
            pixels = next;
            capacity = n;
        }
        neighbor.planeDepthBuffer = pixels;
        neighbor.medianDepthAdjointBuffer = pixels + n;
        neighbor.hasPlaneDepthSeed = neighbor.planeDepthOnly = true;
    }
};

inline void enqueueMultiViewLoss(sycl::queue queue, const MultiViewPair& pair,
                                 const SensorGPU& source, const SensorGPU& neighbor,
                                 float threshold, float weight, MultiViewTotals* totals)
{
    const auto w = source.width, nw = neighbor.width, nh = neighbor.height;
    const size_t ns = size_t(w) * source.height, nn = size_t(nw) * nh;
    const float *z = source.planeDepthBuffer, *other = neighbor.planeDepthBuffer;
    float *grad = source.medianDepthAdjointBuffer, *otherGrad = neighbor.medianDepthAdjointBuffer;
    queue.memset(totals, 0, sizeof(*totals));
    queue.fill(otherGrad, 0.f, nn);
    queue.parallel_for(sycl::range<1>(ns), [=](sycl::id<1> tid) {
        using Atomic = sycl::atomic_ref<float, sycl::memory_order::relaxed,
            sycl::memory_scope::device, sycl::access::address_space::global_space>;
        const uint32_t i = tid[0];
        const auto sample = multiViewGeometry(pair, i % w, i / w, z[i], other, nw, nh, threshold);
        grad[i] = sample.sourceGrad;
        if (!sample.valid) return;
        for (int j = 0; j < 4; ++j)
            Atomic(otherGrad[sample.neighborIndex[j]]).fetch_add(sample.neighborGrad[j]);
        Atomic(totals->loss).fetch_add(sample.loss);
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(totals->count).fetch_add(1u);
    });
    queue.parallel_for(sycl::range<1>(std::max(ns, nn)), [=](sycl::id<1> tid) {
        const size_t i = tid[0];
        const float scale = totals->count ? weight / totals->count : 0.f;
        if (i < ns) grad[i] *= scale;
        if (i < nn) otherGrad[i] *= scale;
    });
}

} // namespace Pale
