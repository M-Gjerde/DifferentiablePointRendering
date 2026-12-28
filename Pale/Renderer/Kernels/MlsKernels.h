#pragma once

#include "AdjointGradientKernels.h"
#include "MlsNeighbors.h"
#include "Core/ScopedTimer.h"
#include <new>

namespace Pale::Mls {

// Only this small record is copied back, with the regular camera loss readback.
struct Stats {
    unsigned rebuilt;
    unsigned counts[StatusCount];
    unsigned radius[32]; // floor(log2(h)) + 20, saturated at both ends
    unsigned support[maxCandidates + 1]; // floor(effective support)
    float loss;
    unsigned active;
    float rgbPosition2, rgbRotation2, mlsPosition2, mlsRotation2;
};

struct Buffers {
    unsigned* candidates = nullptr;
    float3* centers = nullptr;
    SearchCenter* leafCenters = nullptr;
    Frame* frames = nullptr;
    Patch* patches = nullptr;
    float3* position = nullptr;
    float3* rotation = nullptr;
    Stats* stats = nullptr;
};

struct Workspace {
    Buffers buffers;
    unsigned count = 0, k = 0, age = 0;
    bool includeEmitters = false;

    void invalidate() { age = 0; }

    void release(sycl::queue& q) {
        if (!count) return;
        q.wait();
        auto freeIfAllocated = [&](auto* p) { if (p) sycl::free(p, q); };
        freeIfAllocated(buffers.candidates);
        freeIfAllocated(buffers.centers);
        freeIfAllocated(buffers.leafCenters);
        freeIfAllocated(buffers.frames);
        freeIfAllocated(buffers.patches);
        freeIfAllocated(buffers.position);
        freeIfAllocated(buffers.rotation);
        freeIfAllocated(buffers.stats);
        *this = {};
    }

    void ensure(sycl::queue& q, unsigned n, unsigned candidates) {
        if (count == n && k == candidates) return;
        release(q);
        count = n;
        k = candidates;
        try {
            auto allocate = [&]<class T>(T*& p, size_t size) {
                p = sycl::malloc_device<T>(size, q);
                if (!p) throw std::bad_alloc();
            };
            allocate(buffers.candidates, size_t(n) * k);
            allocate(buffers.centers, n);
            allocate(buffers.leafCenters, n);
            allocate(buffers.frames, n);
            allocate(buffers.patches, n);
            allocate(buffers.position, n);
            allocate(buffers.rotation, n);
            allocate(buffers.stats, 1);
        } catch (...) {
            release(q);
            throw;
        }
    }
};

inline void scatter(unsigned i, Buffers b, Options options) {
    const auto& patch = b.patches[i];
    if (patch.status != Valid) return;
    const auto& a = b.frames[i];
    const unsigned* ids = b.candidates + size_t(i)*options.candidates;
    const float invCount = 1.f / b.stats->counts[Valid];
    float energy = 0.f;
    float3 anchorGradient{0.f};
    for (unsigned k = 0; k < options.candidates && ids[k] != UINT32_MAX; ++k) {
        const unsigned j = ids[k];
        const auto& other = b.frames[j];
        Member s;
        if (!sample(a, other, options.alignSigns, s)) continue;
        float3 gx, gm;
        const float w = s.weight * patch.invWeight;
        energy += w * residuals(patch.theta, s, options.eta, gx, gm);
        // Keep these buffers unweighted for calibration. Adam applies lambda once.
        const float factor = 2.f * w * invCount;
        if (i != j) {
            const float3 gp = a.world(gx) * (factor / a.radius);
            atomicAddFloat3(b.position[j], gp);
            anchorGradient -= gp;
        }
        // PALE right-multiplies the member's original frame. Self still rotates.
        const float3 gn = a.world(gm) * (s.sign * factor);
        atomicAddFloat(b.rotation[j].x(), -dot(other.v, gn));
        atomicAddFloat(b.rotation[j].y(),  dot(other.u, gn));
    }
    atomicAddFloat3(b.position[i], anchorGradient);
    atomicAddFloat(b.stats->loss, energy * invCount);
}

// DeviceSelector's in-order queue orders all passes, including the valid count
// before scatter and scatter before Adam. Profiling alone inserts extra waits.
inline void enqueue(sycl::queue& q, Workspace& state, const GPUSceneBuffers& scene,
                    const PointGradients& rgb, float cameraScale, Options options) {
    state.ensure(q, scene.pointCount, options.candidates);
    const auto b = state.buffers;
    const auto* points = scene.points;
    const bool refresh = !state.age || state.age >= options.interval || state.includeEmitters != options.includeEmitters;
    state.includeEmitters = options.includeEmitters;
    const bool profile = ScopedTimerDetail::isProfilingEnabled();
    const sycl::range<1> rows(scene.pointCount);
    {
        ScopedTimer timer("MLS: prepare");
        q.memset(b.stats, 0, sizeof(Stats));
        q.parallel_for<class Prepare>(rows, [=](sycl::id<1> id) {
            const unsigned i = id[0];
            const Frame f = frame(points[i], options.radiusScale, options.includeEmitters);
            b.frames[i] = f;
            b.position[i] = b.rotation[i] = float3{0.f};
            if (refresh) {
                if (i == 0) b.stats->rebuilt = 1;
            } else if (f.radius > 0.f) {
                const auto motion = f.p - b.centers[i];
                if (dot(motion, motion) > 0.01f * f.radius * f.radius)
                    sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device,
                        sycl::access::address_space::global_space>(b.stats->rebuilt).store(1);
            }
        });
        if (profile) q.wait_and_throw();
    }
    {
        ScopedTimer timer("MLS: search");
        const auto* permutation = scene.pointPermutation;
        const auto* nodes = scene.blasNodes;
        const auto* ranges = scene.blasRanges;
        const auto* instance = scene.instances + scene.soleCloudInstance;
        q.parallel_for<class GatherCenters>(rows, [=](sycl::id<1> id) {
            if (!b.stats->rebuilt) return;
            const unsigned i = permutation[id[0]];
            b.centers[i] = points[i].position;
            b.leafCenters[id[0]] = searchCenter(points, i, options.includeEmitters);
        });
        q.parallel_for<class Search>(rows, [=](sycl::id<1> id) {
            if (!b.stats->rebuilt) return;
            // Nearby queries usually take the same branches. Launch in BLAS
            // leaf order, keeping candidate lists and ties in optimizer rows.
            const unsigned i = permutation[id[0]];
            gather(nodes + ranges[instance->blasRangeIndex].firstNode, b.leafCenters, points, i,
                   options.candidates, b.candidates + size_t(i)*options.candidates, options.includeEmitters);
        });
        if (profile) q.wait_and_throw();
    }
    {
        ScopedTimer timer("MLS: fit");
        q.parallel_for<class Fit>(rows, [=](sycl::id<1> id) {
            const unsigned i = id[0];
            Patch patch;
            if (!options.includeEmitters && points[i].isEmissive()) patch.status = Emitter;
            else patch = fit(b.frames, b.candidates + size_t(i)*options.candidates, options);
            b.patches[i] = patch;
        });
        if (profile) q.wait_and_throw();
    }
    {
        ScopedTimer timer("MLS: reduce");
        q.parallel_for<class Count>(rows, [=](sycl::id<1> id) {
            const unsigned i = id[0];
            const Patch& patch = b.patches[i];
            atomicAddUint32(b.stats->counts[patch.status], 1u);
            if (patch.status != Valid) return;
            const int bin = int(sycl::floor(sycl::log2(b.frames[i].radius))) + 20;
            atomicAddUint32(b.stats->radius[sycl::clamp(bin, 0, 31)], 1u);
            atomicAddUint32(b.stats->support[sycl::min(unsigned(patch.support), maxCandidates)], 1u);
        });
        if (profile) q.wait_and_throw();
    }
    {
        ScopedTimer timer("MLS: residuals and gradients");
        q.parallel_for<class Backward>(rows, [=](sycl::id<1> id) { scatter(id[0], b, options); });
        if (profile) q.wait_and_throw();
    }
    if (options.diagnostics) {
        ScopedTimer timer("MLS: calibration");
        const auto* position = rgb.gradPosition;
        const auto* rotation = rgb.gradRotation;
        q.parallel_for<class Calibration>(rows, [=](sycl::id<1> id) {
            const unsigned i = id[0];
            if (!options.includeEmitters && points[i].isEmissive()) return;
            const float3 gp = position[i] * cameraScale, gr = rotation[i] * cameraScale;
            const float p2 = dot(gp,gp), r2 = dot(gr,gr);
            if (!(p2 + r2 > 0.f) || !sycl::isfinite(p2 + r2)) return;
            atomicAddUint32(b.stats->active, 1u);
            atomicAddFloat(b.stats->rgbPosition2, p2);
            atomicAddFloat(b.stats->rgbRotation2, r2);
            atomicAddFloat(b.stats->mlsPosition2, dot(b.position[i], b.position[i]));
            atomicAddFloat(b.stats->mlsRotation2, dot(b.rotation[i], b.rotation[i]));
        });
        if (profile) q.wait_and_throw();
    }
}

} // namespace Pale::Mls
