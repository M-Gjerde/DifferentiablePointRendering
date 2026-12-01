#pragma once

#include "IntersectionKernels.h"

namespace Pale {
    // Surface depth is a weighted least-squares fit to the planes in the native
    // slab that contains the hard median. This is a local plane fit, not a
    // free-flight distribution along the entire ray. The discrete selection
    // and slab boundaries have no derivative.
    struct SelectedLayerFit {
        float depth;
        float offset;
        float weight;
    };

    inline float3 selectedDepthNormal(const Point &point, const Transform &transform) {
        const float3 n = normalize(cross(point.tanU, point.tanV));
        return transpose(linearPart(transform.worldToObject)) * n;
    }

    template<class Visit>
    inline bool visitSelectedDepthLayer(
        const GPUSceneBuffers &scene, const PathTracerSettings &settings, const CameraGPU &camera,
        Ray ray, uint32_t owner, float ownerDepth, Visit visit) {
        if (owner == kInvalidIndex || ownerDepth <= 0.0f) return false;
        // Use the canonical physical traversal for this diagnostic even when
        // lighting and ordered compositing use the faster batched intersection.
        const float tolerance = 8.0f * std::numeric_limits<float>::epsilon() * sycl::fmax(1.0f, ownerDepth);
        for (uint32_t event = 0; event < rendererDebugMaxSplatEventsPerRay(settings); ++event) {
            WorldHit first{};
            intersectScene(ray, &first, scene, SurfelIntersectMode::FirstHit);
            if (!first.hit || dot(first.hitPositionW - camera.pos, camera.forward) > ownerDepth + tolerance) return false;
            const auto &instance = scene.instances[first.instanceIndex];
            if (instance.geometryType != GeometryType::PointCloud) return false;
            buildIntersectionNormal(scene, first);
            const auto layer = collectPointCloudLocalLayer(ray, first, instance, scene,
                rendererDebugLocalLayerDepthEpsilon(settings), rendererDebugMaxLocalSurfelHits(settings),
                rendererDebugLocalLayerNormalCosineThreshold(settings), settings.rendererDebugLocalLayerDepthMode);
            if (layer.hitCount == 0u) return false;
            bool containsOwner = false;
            for (uint32_t i = 0; i < layer.hitCount; ++i) {
                const auto &member = layer.hits[i];
                if (member.primitiveIndex == owner &&
                    sycl::fabs(dot(member.hitPositionW - camera.pos, camera.forward) - ownerDepth) <= tolerance) {
                    containsOwner = true;
                    break;
                }
            }
            if (containsOwner) {
                if (layer.hitCount < 2u) return false;
                const auto &transform = scene.transforms[instance.transformIndex];
                float totalWeight = 0.0f;
                float centeredNumerator = 0.0f;
                uint32_t contributors = 0u;
                for (uint32_t i = 0; i < layer.hitCount; ++i) {
                    const auto &member = layer.hits[i];
                    const float cosine = dot(normalize(selectedDepthNormal(scene.points[member.primitiveIndex], transform)), ray.direction);
                    const float weight = layer.alphaEff[i] * cosine * cosine;
                    if (weight <= 0.0f) continue;
                    ++contributors;
                    const float depth = dot(member.hitPositionW - camera.pos, camera.forward);
                    centeredNumerator += weight * (depth - ownerDepth);
                    totalWeight += weight;
                }
                if (contributors < 2u || !(totalWeight > IntraSlabConsensusDenominatorEpsilon)) return false;
                const float offset = centeredNumerator / totalWeight;
                if (!sycl::isfinite(offset)) return false;
                visit(layer, transform, SelectedLayerFit{ownerDepth + offset, offset, totalWeight});
                return true;
            }
            advanceRayPast(ray, layer.furthestT, RayEpsilon);
        }
        return false;
    }

    inline void refineSelectedSurfaceDepth(
        const GPUSceneBuffers &scene, const PathTracerSettings &settings, const CameraGPU &camera,
        const Ray &ray, uint32_t owner, float &depth, float3 &position) {
        if (!settings.surfaceDepthUseSlabConsensus) return;
        visitSelectedDepthLayer(scene, settings, camera, ray, owner, depth,
            [&](const PointCloudLocalLayer &, const Transform &, const SelectedLayerFit &fit) {
                position += ray.direction * (fit.offset / dot(ray.direction, camera.forward));
                depth = fit.depth;
            });
    }
}
