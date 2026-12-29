#pragma once

#include <array>
#include <cstdint>
#include "Renderer/GPUDataTypes.h"

namespace Pale {

// Pixel centers are integers. Camera coordinates are right, down, forward.
struct MultiViewIntrinsics {
    float fx, fy, cx, cy;
};

struct MultiViewPair {
    MultiViewIntrinsics source, neighbor;
    float3x3 rotation;
    float3 translation; // point_neighbor = rotation * point_source + translation
};

struct MultiViewSample {
    bool valid{};
    float error{}, loss{}, sourceGrad{};
    uint32_t neighborIndex[4]{};
    float neighborGrad[4]{};
};

// PGSR round-trip pixel error. The caller multiplies loss and gradients by
// the external coefficient divided by the number of valid source pixels.
inline MultiViewSample multiViewGeometry(const MultiViewPair& pair, uint32_t x, uint32_t y,
                                        float sourceDepth, const float* neighborDepth,
                                        uint32_t neighborWidth, uint32_t neighborHeight,
                                        float threshold) {
    const float z = sourceDepth;
    if (!(z > 0.f) || !sycl::isfinite(z)) return {};
    const auto& s = pair.source;
    const auto& n = pair.neighbor;
    const float3 r{(float(x) - s.cx) / s.fx, (float(y) - s.cy) / s.fy, 1.f};
    const float3 a = pair.rotation * r;
    const float3 t = pair.translation;
    const float D = z * a.z() + t.z();
    if (!(D > .1f)) return {};
    const float u = (z * a.x() + t.x()) * n.fx / D + n.cx;
    const float v = (z * a.y() + t.y()) * n.fy / D + n.cy;
    if (!(u > 0.f && u < float(neighborWidth) && v > 0.f && v < float(neighborHeight)))
        return {};

    // Bilinear sampling in pixel coordinates with border padding. A repeated
    // border index gives a constant sample and zero derivative on that axis.
    const uint32_t x0 = uint32_t(u), y0 = uint32_t(v);
    const uint32_t x1 = sycl::min(x0 + 1u, neighborWidth - 1u);
    const uint32_t y1 = sycl::min(y0 + 1u, neighborHeight - 1u);
    const float dx = x1 == x0 ? 0.f : u - float(x0);
    const float dy = y1 == y0 ? 0.f : v - float(y0);
    const uint32_t i00 = y0 * neighborWidth + x0, i10 = y0 * neighborWidth + x1;
    const uint32_t i01 = y1 * neighborWidth + x0, i11 = y1 * neighborWidth + x1;
    const float d00 = neighborDepth[i00], d10 = neighborDepth[i10];
    const float d01 = neighborDepth[i01], d11 = neighborDepth[i11];
    const float top = d00 + dx * (d10 - d00);
    const float bottom = d01 + dx * (d11 - d01);
    const float d = top + dy * (bottom - top);
    if (!(d > 0.f) || !sycl::isfinite(d)) return {};

    // Reconstructing the sampled point in the source camera gives
    // (d*z*r + (d-D)*b) / D, b = transpose(rotation)*t. Cancel the
    // original pixel analytically to avoid subtracting two large pixels.
    const float3 b = transpose(pair.rotation) * t;
    const float delta = d - D;
    const float W = d * z + delta * b.z();
    if (!(W > 0.f)) return {};
    const float kx = s.fx * (b.x() - r.x() * b.z());
    const float ky = s.fy * (b.y() - r.y() * b.z());
    const float k = sycl::sqrt(kx * kx + ky * ky);
    const float error = k * sycl::fabs(delta) / W;
    if (!(error < threshold)) return {};
    const float weight = sycl::exp(-error);

    // The visibility test and weight are detached. For delta/W the partial
    // derivatives are D*z/W^2 w.r.t. d and -d*(d-t.z)/W^2 w.r.t. z.
    const float scale = weight * sycl::sign(delta) * k / (W * W);
    const float barD = scale * D * z;
    const float ddDu = (1.f - dy) * (d10 - d00) + dy * (d11 - d01);
    const float ddDv = bottom - top;
    const float duDz = n.fx * (a.x() * t.z() - a.z() * t.x()) / (D * D);
    const float dvDz = n.fy * (a.y() * t.z() - a.z() * t.y()) / (D * D);
    const float barZ = -scale * d * (d - t.z()) + barD * (ddDu * duDz + ddDv * dvDz);
    return {true, error, weight * error, barZ,
            {i00, i10, i01, i11},
            {barD * (1.f - dx) * (1.f - dy), barD * dx * (1.f - dy),
             barD * (1.f - dx) * dy, barD * dx * dy}};
}

} // namespace Pale
