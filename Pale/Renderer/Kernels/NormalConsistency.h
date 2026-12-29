#pragma once

#include "../RenderPackage.h"

namespace Pale {

enum class NormalConsistencyMode { Pgsr, TwoDgs, PgsrPlane };

// The historical 2DGS-style loss uses only pixels with both normals and treats
// the visible normal's accumulated opacity as a detached multiplier.
inline float twoDgsNormalTargetOpacity(const float4& visible, const float4& depth)
{
    const auto valid = [](const float4& normal) {
        return normal.w() > 0.0f && sycl::isfinite(normal.w()) &&
               sycl::isfinite(normal.x()) && sycl::isfinite(normal.y()) && sycl::isfinite(normal.z());
    };
    return valid(visible) && valid(depth) ? visible.w() : 0.0f;
}

inline float3x3 cameraNormalRotation(const SensorGPU& sensor)
{
    auto rotation = linearPart(sensor.camera.view);
    for (auto& row : rotation.row)
        row = sycl::normalize(row);
    return rotation;
}

// Camera-space PGSR residual with a detached opacity on the depth target.
// The renderer supplies zero for a missing stencil, including image borders.
inline float3 cameraNormalResidual(const float3x3& rotation, const float4& visible,
                                   const float4& depth, float& targetOpacity)
{
    targetOpacity = 0.0f;
    const float3 normal{visible.x(), visible.y(), visible.z()};
    if (!(visible.w() > 0.0f) || !sycl::isfinite(visible.w()) ||
        !sycl::isfinite(normal.x()) || !sycl::isfinite(normal.y()) || !sycl::isfinite(normal.z()))
        return float3{0.0f};
    const float3 depthNormal{depth.x(), depth.y(), depth.z()};
    if (depth.w() > 0.0f && sycl::isfinite(depthNormal.x()) &&
        sycl::isfinite(depthNormal.y()) && sycl::isfinite(depthNormal.z()))
        targetOpacity = visible.w();
    const float3 target = targetOpacity > 0.0f ? depthNormal * targetOpacity : float3{0.0f};
    return rotation * (normal - target);
}

// The raw per-pixel term and its membership in the camera mean. A perfect
// match counts in either mode, even though its contribution is zero.
struct NormalConsistencySample {
    float loss;
    bool included;
};

inline NormalConsistencySample normalConsistencySample(NormalConsistencyMode mode, const float3x3& rotation,
                                                       const float4& visible, const float4& depth)
{
    if (mode == NormalConsistencyMode::TwoDgs) {
        const float opacity = twoDgsNormalTargetOpacity(visible, depth);
        if (opacity == 0.0f) return {0.f, false};
        return {1.0f - opacity * dot(float3{visible.x(), visible.y(), visible.z()},
                                     float3{depth.x(), depth.y(), depth.z()}), true};
    }
    float targetOpacity;
    const auto residual = cameraNormalResidual(rotation, visible, depth, targetOpacity);
    return {sum(sycl::fabs(residual.v)), true};
}

inline void normalConsistencyAdjoints(const float3x3& rotation, const float4& visible,
                                     const float4& depth, float scale, float4& visibleSeed, float4& depthSeed)
{
    float targetOpacity;
    const auto residual = cameraNormalResidual(rotation, visible, depth, targetOpacity);
    const float3 cameraSeed = sycl::sign(residual.v) * scale;
    const float3 worldSeed = transpose(rotation) * cameraSeed;
    visibleSeed = float4{worldSeed, 0.0f};
    depthSeed = visibleSeed * -targetOpacity;
}

inline void fillNormalConsistencyAdjoints(sycl::queue& queue, const SensorGPU& sensor, float weight)
{
    const size_t count = static_cast<size_t>(sensor.width) * sensor.height;
    if (count == 0) return;
    const float scale = weight / static_cast<float>(count);
    const auto rotation = cameraNormalRotation(sensor);
    queue.parallel_for(sycl::range<1>(count), [rotation, scale, visible = sensor.visibleNormalBuffer,
        depth = sensor.normalFromDepthBuffer, visibleSeed = sensor.visibleNormalAdjointBuffer,
        depthSeed = sensor.normalFromDepthAdjointBuffer](sycl::id<1> id) {
        const auto i = id[0];
        normalConsistencyAdjoints(rotation, visible[i], depth[i], scale, visibleSeed[i], depthSeed[i]);
    }).wait();
}

} // namespace Pale
