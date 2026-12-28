#pragma once

#include "IntersectionKernels.h"

namespace Pale {
    inline constexpr float kSurfaceAlphaEpsilon = 1.0e-8f;

    // The host can select the same traversal as replay without dereferencing
    // the device TLAS. A single leaf must hold the sole point cloud.
    inline bool useBatchedCameraTraversal(const GPUSceneBuffers &scene, const PathTracerSettings &settings) {
        return rendererDebugPointHitBatchSize(settings) > 1u && scene.triangleCount == 0u &&
               scene.tlasNodeCount == 1u && scene.soleCloudInstance != kInvalidIndex;
    }

    // Lighting uses the accepted slab members. Batched surface diagnostics use
    // every ordered hit passed by the cursor, including lookahead and any hits
    // inside the consumed interval that failed the slab's normal test.
    struct CameraSurfaceLayer {
        const PointCloudLocalLayer &slab;
        uint32_t instance;
        float anchor;
        const LocalSurfelLayerHit *hits;
        uint32_t count;

        // The surface budget counts candidates, even when a footprint has zero
        // opacity. It is independent of the number of slabs visited by the ray.
        template<class Visit>
        void visitHits(uint32_t limit, uint32_t &examined, bool &active, Visit visit) const {
            for (uint32_t i = 0; active && i < count && examined < limit; ++i) {
                ++examined;
                active = visit(hits[i]);
            }
        }
    };

    // Forward gather and regularizer replay must finish the same slab before
    // advancing the ray. Return true only if the traversal proved a miss.
    template<bool Batched, bool ComputeWeights, class Query, class VisitLayer, class VisitMesh>
    inline bool traceCameraSurfaces(Ray ray, const GPUSceneBuffers &scene, const PathTracerSettings &settings,
                                    Query query, VisitLayer visitLayer, VisitMesh visitMesh) {
        const auto limit = rendererDebugMaxSplatEventsPerRay(settings);
        const auto members = rendererDebugMaxLocalSurfelHits(settings);
        const auto epsilon = rendererDebugLocalLayerDepthEpsilon(settings);
        const auto cosine = rendererDebugLocalLayerNormalCosineThreshold(settings);
        const auto depth = settings.rendererDebugLocalLayerDepth;
        if constexpr (Batched) {
            const auto batch = rendererDebugPointHitBatchSize(settings);
            const auto capacity = rendererDebugPointHitBatchLookaheadCapacity(settings);
            for (uint32_t event = 0; event < limit;) {
                LocalSurfelLayerHit hits[kMaxPointHitBatchWithLookahead];
                uint32_t instance = kInvalidIndex;
                const auto count = collectScenePointHitsDirect(ray, scene, RayEpsilon,
                    std::numeric_limits<float>::infinity(), hits, capacity, instance);
                query(event == 0 && count != 0, count);
                if (!count) return true;

                const auto *transform = &scene.transforms[scene.instances[instance].transformIndex];
                uint32_t cursor = 0;
                float furthest = 0.f;
                bool active = true;
                while (cursor < sycl::min(count, batch) && event < limit && active) {
                    const auto first = cursor;
                    const auto slab = buildPointCloudLocalLayerFromHits(ray, hits[first],
                        hits + first, count - first, scene, epsilon, members, cosine, depth,
                        transform, false, ComputeWeights);
                    ++event;
                    furthest = sycl::fmax(furthest, slab.furthestT);
                    do {
                        ++cursor;
                    } while (cursor < count && hits[cursor].tWorld <= slab.furthestT + RayEpsilon);
                    active = visitLayer(ray, CameraSurfaceLayer{
                        slab, instance, hits[first].tWorld, hits + first, cursor - first});
                }
                if (cursor == count && count < capacity) return true;
                if (!active || furthest <= 0.f) return false;
                advanceRayPast(ray, furthest, RayEpsilon);
            }
        } else {
            for (uint32_t event = 0; event < limit; ++event) {
                WorldHit hit{};
                intersectScene(ray, &hit, scene);
                if (!hit.hit) {
                    query(false, 0u);
                    return true;
                }
                buildIntersectionNormal(scene, hit);
                const auto &instance = scene.instances[hit.instanceIndex];
                if (instance.geometryType == GeometryType::PointCloud) {
                    const auto slab = collectPointCloudLocalLayer(ray, hit, instance, scene,
                        epsilon, members, cosine, depth, true, nullptr, ComputeWeights);
                    query(event == 0, slab.hitCount);
                    if (!visitLayer(ray, CameraSurfaceLayer{
                            slab, hit.instanceIndex, hit.t, slab.hits, slab.hitCount})) return false;
                    advanceRayPast(ray, slab.furthestT, RayEpsilon);
                } else if (instance.geometryType == GeometryType::Mesh) {
                    query(event == 0, 0u);
                    if (!visitMesh(hit, instance)) return false;
                    advanceRayPast(ray, hit.t, RayEpsilon);
                } else {
                    return false;
                }
            }
        }
        return false;
    }
}
