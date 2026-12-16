#pragma once
#include "IntersectionKernels.h"
#include "KernelHelpers.h"
#include "Renderer/GPUDataTypes.h"


namespace Pale {
    using AtomicFloat = sycl::atomic_ref<
        float,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>;

    SYCL_EXTERNAL inline void atomicAddUint32(uint32_t &destination, uint32_t value) {
        auto atomicDestination = sycl::atomic_ref<
            uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>(destination);
        atomicDestination.fetch_add(value);
    }

    inline void atomicAddFloat(float &destination, float valueToAdd) {
        AtomicFloat(destination).fetch_add(valueToAdd);
    }

    inline void atomicAddFloat3(float3 &destination, const float3 &valueToAdd) {
        atomicAddFloat(destination.x(), valueToAdd.x());
        atomicAddFloat(destination.y(), valueToAdd.y());
        atomicAddFloat(destination.z(), valueToAdd.z());
    }

    inline void accumulateEmissionGradient(float3* gradients, uint32_t primitive, const spectrum::Response& response,
                                           const float3& rgbAdjoint) {
        if (primitive == kInvalidIndex || !gradients) return;
        float3 v;
        for (int k = 0; k < 3; ++k)
            v[k] = response[0][k]*rgbAdjoint[0] + response[1][k]*rgbAdjoint[1] + response[2][k]*rgbAdjoint[2];
        atomicAddFloat3(gradients[primitive], v);
    }

    inline void atomicAddFloat2(float2 &destination, const float2 &valueToAdd) {
        atomicAddFloat(destination.x(), valueToAdd.x());
        atomicAddFloat(destination.y(), valueToAdd.y());
    }

    struct SurfelGradientRecord {
        uint32_t primitiveIndex = kInvalidIndex;
        float gradPositionX{}, gradPositionY{}, gradPositionZ{};
        float gradRotationX{}, gradRotationY{}, gradRotationZ{};
        float gradScaleU{}, gradScaleV{}, gradEta{}, gradBeta{};
    };

    // Filter contributions by the differentiated primitive, never by the
    // primitive visible in the source pixel. This preserves indirect effects.
    inline constexpr bool debugGradientSelects(uint32_t first, uint32_t last, uint32_t id) {
        return id != kInvalidIndex && first != kInvalidIndex &&
               (first == kDebugGradientAllSurfels || id == first || (id > first && id <= last));
    }

    SYCL_EXTERNAL inline void accumulateDebugGradientIfSelected(
        const DebugImages& debugImage,
        const PathTracerSettings& settings,
        uint32_t pathId,
        const SurfelGradientRecord &gradientRecord) {
        if (!settings.renderDebugGradientImages ||
            !debugGradientSelects(settings.surfelIndexForDebugImages, settings.lastSurfelIndexForDebugImages,
                                  gradientRecord.primitiveIndex)) {
            return;
        }

        const auto isValidGradientComponent = [](float value) -> bool {
            return sycl::isfinite(value);
        };

        const bool validGradientRecord =
                isValidGradientComponent(gradientRecord.gradPositionX) &&
                isValidGradientComponent(gradientRecord.gradPositionY) &&
                isValidGradientComponent(gradientRecord.gradPositionZ) &&
                isValidGradientComponent(gradientRecord.gradScaleU) &&
                isValidGradientComponent(gradientRecord.gradScaleV) &&
                isValidGradientComponent(gradientRecord.gradRotationX) &&
                isValidGradientComponent(gradientRecord.gradRotationY) &&
                isValidGradientComponent(gradientRecord.gradRotationZ) &&
                isValidGradientComponent(gradientRecord.gradEta) &&
                isValidGradientComponent(gradientRecord.gradBeta);

        if (!validGradientRecord) {
            return;
        }

        if (pathId >= debugImage.numPixels) {
            return;
        }

        atomicAddFloat(debugImage.framebufferPosX[pathId], gradientRecord.gradPositionX);
        atomicAddFloat(debugImage.framebufferPosY[pathId], gradientRecord.gradPositionY);
        atomicAddFloat(debugImage.framebufferPosZ[pathId], gradientRecord.gradPositionZ);

        // Signed local SO(3) components.
        atomicAddFloat(debugImage.framebufferRotX[pathId], gradientRecord.gradRotationX);
        atomicAddFloat(debugImage.framebufferRotY[pathId], gradientRecord.gradRotationY);
        atomicAddFloat(debugImage.framebufferRotZ[pathId], gradientRecord.gradRotationZ);

        atomicAddFloat(debugImage.framebufferScaleU[pathId], gradientRecord.gradScaleU);
        atomicAddFloat(debugImage.framebufferScaleV[pathId], gradientRecord.gradScaleV);

        atomicAddFloat(debugImage.framebufferOpacity[pathId], gradientRecord.gradEta);
        atomicAddFloat(debugImage.framebufferBeta[pathId], gradientRecord.gradBeta);
    }


    struct SlabWeightNormalization {
        float rawWeights[kMaxLocalSurfelHits];
        float weightedProducts[kMaxSlabQuadratureCount];
        float rawWeightSum = 0.0f;
        float layerOpacity = 0.0f;
        float normalization = 1.0f;
    };

    // Keep the per-node products. A full table of inverse factors would add
    // 2 KiB to every conditional normalization in the replay kernels.
    [[gnu::noinline]] SYCL_EXTERNAL inline SlabWeightNormalization computeSlabWeightNormalization(
        const float *alpha, uint32_t count) {
        SlabWeightNormalization result;
        if (count == 1u) {
            result.rawWeights[0] = alpha[0];
            result.rawWeightSum = alpha[0];
            result.layerOpacity = alpha[0];
            return result;
        }
        for (uint32_t i = 0; i < count; ++i) result.rawWeights[i] = 0.f;
        for (uint32_t node = 0u; node < slabQuadratureCount(count); ++node) {
            float inverseFactors[kMaxLocalSurfelHits];
            result.weightedProducts[node] = evaluateSlabQuadratureProduct(alpha, count, node, inverseFactors);
            for (uint32_t i = 0u; i < count; ++i) {
                result.rawWeights[i] += alpha[i] * result.weightedProducts[node] *
                                        inverseFactors[i];
            }
        }
        for (uint32_t i = 0u; i < count; ++i) {
            result.rawWeightSum += result.rawWeights[i];
        }
        result.layerOpacity = computeSlabOpacity(alpha, count);
        if (result.rawWeightSum > 0.0f) {
            result.normalization = result.layerOpacity / result.rawWeightSum;
        }
        return result;
    }

    // Reuse the slab's quadrature products for every derivative column.
    // Computing all columns costs O(n^2), without rebuilding polynomials or
    // dividing by a vanishing transmittance when alpha is exactly one.
    [[gnu::noinline]] SYCL_EXTERNAL inline void computeNormalizedSlabWeightDerivativeColumn(
        const float *alpha, uint32_t count, uint32_t parameterIndex,
        const SlabWeightNormalization &normalization, float *derivatives) {
        if (count == 1u) {
            derivatives[0] = 1.0f;
            return;
        }
        for (uint32_t i = 0u; i < count; ++i) derivatives[i] = 0.0f;
        for (uint32_t node = 0u; node < slabQuadratureCount(count); ++node) {
            const float product = normalization.weightedProducts[node];
            const float z = slabQuadraturePoint(count, node).z;
            const float inverseParameterFactor = 1.f / (1.f - z * alpha[parameterIndex]);
            const float crossDerivative = -z * inverseParameterFactor;
            for (uint32_t i = 0u; i < count; ++i) {
                const float inverseFactor = 1.f / (1.f - z * alpha[i]);
                derivatives[i] += product * inverseFactor *
                    (i == parameterIndex ? 1.0f : alpha[i] * crossDerivative);
            }
        }
        // At the all-transparent limit the Jacobian is the identity. There
        // is no normalization quotient to evaluate, and no zero-gradient dead zone.
        if (normalization.rawWeightSum == 0.0f) return;
        float dRawWeightSumDAlphaK = 0.0f;
        for (uint32_t i = 0u; i < count; ++i) {
            dRawWeightSumDAlphaK += derivatives[i];
        }
        float dLayerOpacityDAlphaK = 1.0f;
        for (uint32_t j = 0u; j < count; ++j) {
            if (j != parameterIndex) dLayerOpacityDAlphaK *= sycl::fmax(0.0f, 1.0f - alpha[j]);
        }
        const float normalizationDerivativeNumerator =
            dLayerOpacityDAlphaK - normalization.normalization * dRawWeightSumDAlphaK;
        for (uint32_t i = 0u; i < count; ++i) {
            derivatives[i] = normalization.normalization * derivatives[i] +
                (normalization.rawWeights[i] / normalization.rawWeightSum) *
                normalizationDerivativeNumerator;
        }
    }


    // Shift the projected footprint in normalized image coordinates [-1,1]
    // with its shape fixed. Pixel derivatives are scaled by (width/2,height/2).
    // At a ray/plane hit, dL/d(pixel shift) = -dL/dpixel. The existing footprint
    // translation gradient annihilates the ray direction, so the chain rule
    // reduces to hit camera-depth / focal length along camera right/down.
    // Use HIT depth, not center depth: tilted surfels have projective footprints.
    SYCL_EXTERNAL inline float2 footprintTranslationGradientNdc(
        const float3 &worldGradient, const float3 &hitPosition, const CameraGPU &camera) {
        const float3 right = transformDirection(camera.invView, float3{1, 0, 0});
        const float3 down = transformDirection(camera.invView, float3{0, -1, 0});
        if (camera.orthographic) {
            return float2{camera.invProj.row[0][0] * dot(worldGradient, right),
                          camera.invProj.row[1][1] * dot(worldGradient, down)};
        }
        const float depth = -transformPoint(camera.view, hitPosition).z();
        const bool intrinsics = camera.hasPinholeIntrinsics != 0u && camera.fx > 0 && camera.fy > 0;
        const float fallbackFocal = 0.5f * static_cast<float>(camera.height) /
                                   sycl::tan(0.5f * glm::radians(camera.fovy));
        const float fx = intrinsics ? camera.fx : fallbackFocal;
        const float fy = intrinsics ? camera.fy : fallbackFocal;
        if (!(depth > 0 && fx > 0 && fy > 0 && camera.width > 0 && camera.height > 0) ||
            !sycl::isfinite(depth)) return float2{0.0f};
        return float2{0.5f * static_cast<float>(camera.width) * depth / fx * dot(worldGradient, right),
                      0.5f * static_cast<float>(camera.height) * depth / fy * dot(worldGradient, down)};
    }

    SYCL_EXTERNAL inline float3 computeLocalRotationGradientFromTangentGradients(
        const float3 &tangentU,
        const float3 &tangentV,
        const float3 &gradientTangentU,
        const float3 &gradientTangentV) {
        const float3 tangentW = normalize(cross(tangentU, tangentV));

        return float3{
            dot(gradientTangentV, tangentW),
            -dot(gradientTangentU, tangentW),
            dot(gradientTangentU, tangentV) - dot(gradientTangentV, tangentU)
        };
    }
}
