#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    // Sum signed, linear RGB residuals before applying L1. A fixed per-view
    // denominator gives bright patches proportionally more influence.
    struct HdrPatchInputs {
        const float4* raw;
        const float* denoised;
        const float4* reference;
        const float* weights;
        const float* emitterMask;
        float4* gradient;
        std::uint32_t width, height;
        bool denoiseForward, denoiseSource;
        float scale; // weight / (number of patch sizes * unmasked reference energy)

        float pixelWeight(std::uint32_t i) const {
            if (emitterMask && emitterMask[i] > 0.f) return 0.f;
            return weights ? weights[i] : 1.f;
        }

        float patch(std::uint32_t x0, std::uint32_t y0, std::uint32_t side, bool first) const {
            const auto x1 = x0 + sycl::min(width - x0, side);
            const auto y1 = y0 + sycl::min(height - y0, side);
            float3 forward{}, source{};
            for (auto y = y0; y < y1; ++y) {
                for (auto x = x0; x < x1; ++x) {
                    const auto i = y * width + x;
                    const float w = pixelWeight(i);
                    if (w == 0.f) continue;
                    const auto estimate = denoised
                        ? float3{denoised[3*i], denoised[3*i+1], denoised[3*i+2]} : float3{};
                    const auto target = float3(reference[i]);
                    forward += w * ((denoiseForward ? estimate : float3(raw[i])) - target);
                    if (gradient && denoiseForward != denoiseSource)
                        source += w * ((denoiseSource ? estimate : float3(raw[i])) - target);
                }
            }
            if (gradient) {
                if (denoiseForward == denoiseSource) source = forward;
                auto sign = [](float v) { return float(v > 0.f) - float(v < 0.f); };
                const float4 bar = float4{sign(source.x()), sign(source.y()), sign(source.z()), 0.f} * scale;
                for (auto y = y0; y < y1; ++y) {
                    for (auto x = x0; x < x1; ++x) {
                        const auto i = y * width + x;
                        const auto g = bar * pixelWeight(i);
                        gradient[i] = first ? g : gradient[i] + g;
                    }
                }
            }
            return scale * (sycl::fabs(forward.x()) + sycl::fabs(forward.y()) + sycl::fabs(forward.z()));
        }
    };

    // One writer per pixel per scale. The in-order training queue serializes
    // scales and consumes their combined source before reusing the scratch.
    inline void enqueueHdrScale(sycl::queue& queue, HdrPatchInputs inputs,
                                std::uint32_t side, bool first, float* loss) {
        const std::uint32_t nx = 1u + (inputs.width - 1u) / side;
        const std::uint32_t ny = 1u + (inputs.height - 1u) / side;
        constexpr size_t threads = 128;
        const size_t count = size_t(nx) * ny;
        const size_t padded = (count + threads - 1) / threads * threads;
        queue.parallel_for<class MultiscaleHdrLossKernel>(
            sycl::nd_range<1>{{padded}, {threads}}, [=](sycl::nd_item<1> item) {
                const auto p = item.get_global_linear_id();
                const float value = p < count ? inputs.patch((p % nx) * side, (p / nx) * side, side, first) : 0.f;
                const auto group = item.get_sub_group();
                const float sum = sycl::reduce_over_group(group, value, sycl::plus<float>());
                if (group.leader() && sum != 0.f)
                    sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                        sycl::access::address_space::global_space>(*loss).fetch_add(sum);
            });
    }
}
