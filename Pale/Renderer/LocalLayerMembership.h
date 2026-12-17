#pragma once

#include <cmath>
#include <cstdint>

namespace Pale {
    enum class LocalLayerDepthMode : uint32_t {
        NormalDistance = 0u,
        SymmetricRayDepth = 1u
    };

    struct LocalLayerDepth {
        LocalLayerDepthMode mode = LocalLayerDepthMode::SymmetricRayDepth;
        float minViewCosine = 0.05f; // Cap the normal-distance search at 20h by default.

        bool valid() const {
            return minViewCosine >= 1.e-6f && minViewCosine <= 1.f;
        }
    };

    // Shared scalar predicates for renderer slab assembly and uncapped overlap
    // diagnostics. Keep capacity/opacity/visibility decisions at the call site.
    inline float localLayerRayHalfWidth(float referenceViewCosine, float depthEpsilon,
                                        LocalLayerDepth depth) {
        // Use the geometric anchor before computing any shading-normal blend.
        return depth.mode == LocalLayerDepthMode::SymmetricRayDepth
            ? depthEpsilon : depthEpsilon / std::fmax(std::fabs(referenceViewCosine), depth.minViewCosine);
    }

    inline float localLayerFacingNormalAgreement(float normalDot, float referenceDotRay,
                                                 float candidateDotRay) {
        // Face both normals toward the ray origin; this is not abs(normalDot).
        return (referenceDotRay > 0.0f) != (candidateDotRay > 0.0f) ? -normalDot : normalDot;
    }

    inline bool localLayerDepthRangeContains(float anchorT, float candidateT, float rayHalfWidth,
                                             LocalLayerDepthMode mode, float rayEpsilon) {
        const float minimum = mode == LocalLayerDepthMode::SymmetricRayDepth
            ? anchorT - rayHalfWidth : anchorT;
        return !(candidateT + rayEpsilon < minimum || candidateT > anchorT + rayHalfWidth);
    }

    inline bool localLayerSurfaceMatches(float normalAgreement, float normalDistance,
                                         float normalCosineThreshold, float depthEpsilon,
                                         LocalLayerDepthMode mode) {
        if (normalAgreement < normalCosineThreshold) return false;
        return !(mode == LocalLayerDepthMode::NormalDistance && normalDistance > depthEpsilon);
    }
}
