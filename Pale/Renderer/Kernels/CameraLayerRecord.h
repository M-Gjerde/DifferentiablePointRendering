#pragma once
#include "Renderer/RenderPackage.h"
#include "IntersectionKernels.h"
namespace Pale {
    // Each slab header is followed by its actual member count. Shared initial fields
    // distinguish opaque meshes from slabs without padding every entry to a full layer.
    struct PrimaryHitRecord {
        struct Slab {
            uint32_t instance, count;
            float anchor, furthest, transmission, opacity;
            float nx, ny, nz;
            // Only the first slab can have a nonzero span. It points to the
            // terminal miss record when the gather proved the ray exhausted.
            uint32_t completeSpan;
        };
        struct Mesh {
            uint32_t instance, count;
            uint32_t primitive;
            // Only opaque hits terminate a cached prefix. For BLEND surfaces
            // the consumer resumes traversal, including stochastic coverage.
            float t, u, v, px, py, pz, nx, ny, nz;
        };
        struct Member {
            uint32_t primitive, facing;
            float t, alphaGeom, px, py, pz, u, v, alphaEff, weight, epsilon;
        };
        union {
            Slab slab;
            Mesh mesh;
            Member member;
        } payload;
        static constexpr uint32_t meshTag = kInvalidIndex;
        static constexpr uint32_t resumeTraversal = kInvalidIndex - 1u;
        // Includes the resume marker when a complete slab no longer fits.
        static constexpr uint32_t recordsPerPixel = 16u;
        static constexpr uint32_t recordsPerActiveRay = 48u;
    };
    static_assert(sizeof(PrimaryHitRecord) == 48);
    static_assert(std::is_trivially_copyable_v<PrimaryHitRecord>);

    inline LocalSurfelLayerHit unpackCameraMember(const PrimaryHitRecord::Member& m) {
        return {m.t, m.primitive, m.alphaGeom, float3{m.px, m.py, m.pz}, float2{m.u, m.v}, m.facing != 0u};
    }

    inline PointCloudLocalLayer readCameraSlab(const PrimaryHitRecord* records) {
        const auto& header = records->payload.slab;
        PointCloudLocalLayer layer;
        layer.hitCount = header.count;
        layer.furthestT = header.furthest;
        layer.transmission = header.transmission;
        layer.opacity = header.opacity;
        layer.referenceNormalW = float3{header.nx, header.ny, header.nz};
        for (uint32_t j = 0; j < header.count; ++j) {
            const auto& m = records[1u + j].payload.member;
            layer.hits[j] = {m.t, m.primitive, m.alphaGeom, float3{m.px, m.py, m.pz}, float2{m.u, m.v}, m.facing != 0u};
            layer.alphaEff[j] = m.alphaEff;
            layer.weight[j] = m.weight;
            layer.directLightEpsilon[j] = m.epsilon;
        }
        return layer;
    }

    inline void writeCameraSlab(PrimaryHitRecord* records, uint32_t instance, float anchor,
                                const PointCloudLocalLayer& layer) {
        const auto n = layer.referenceNormalW;
        records->payload.slab = {instance, layer.hitCount, anchor, layer.furthestT, layer.transmission, layer.opacity,
                                 n.x(),    n.y(),          n.z(),              0u};
        for (uint32_t j = 0; j < layer.hitCount; ++j) {
            const auto& hit = layer.hits[j];
            const auto p = hit.position();
            records[1u + j].payload.member = {hit.primitiveIndex,
                                              uint32_t(hit.emitterFrontFacing),
                                              hit.tWorld,
                                              hit.alphaGeom,
                                              p.x(),
                                              p.y(),
                                              p.z(),
                                              hit.uv().x(),
                                              hit.uv().y(),
                                              layer.alphaEff[j],
                                              layer.weight[j],
                                              layer.directLightEpsilon[j]};
        }
    }

} // namespace Pale
