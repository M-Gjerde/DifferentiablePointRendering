#pragma once

#include "CameraLayerRecord.h"
#include <stdexcept>

namespace Pale {
    inline void requireCameraCoverageSupport(const PathTracerSettings &settings) {
        if (settings.sharedHeightEnabled)
            throw std::invalid_argument("Alpha adjoints require the standard camera coverage gather without shared height");
    }

    struct CameraCoverageResult {
        bool interacted = false;
        bool complete = false;
        bool opaqueMesh = false;
        float transmission = 1.0f;
    };

    // Replay the camera gather's exact slab membership and batching. The
    // callback receives every geometric member, including zero-opacity members.
    // No lighting, shadow, or secondary path is part of camera coverage.
    template<class Visit>
    inline CameraCoverageResult traceCameraCoverage(
        Ray ray, const GPUSceneBuffers &scene, const PathTracerSettings &settings, Visit visit,
        PrimaryHitCache primary = {}, uint32_t pixel = 0) {
        CameraCoverageResult result;
        // For path rendering, coverage from a closed layer has a one-sided
        // derivative proportional to the transmission of every later layer.
        const auto maxEvents = rendererDebugMaxSplatEventsPerRay(settings);
        const auto batchSize = rendererDebugPointHitBatchSize(settings);
        const auto apply = [&](const PointCloudLocalLayer &layer, uint32_t instanceIndex) {
            result.interacted |= layer.hitCount != 0u;
            visit(layer, instanceIndex);
            result.transmission *= layer.transmission;
        };
        uint32_t singleInstance = kInvalidIndex;
        if (batchSize > 1u && tryGetSinglePointCloudInstance(scene, singleInstance)) {
            if (primary.instances) {
                const uint32_t first = primary.instances[pixel];
                if (first == kInvalidIndex) { result.complete = true; return result; }
                if (first != PrimaryHitRecord::resumeTraversal) {
                    // Preflight before invoking any callback. For a truncated
                    // batch we must restart with the original lookahead, even
                    // after an opaque hit whose derivative depends on the tail.
                    const auto end = first + primary.records[first].payload.slab.completeSpan;
                    if (end != first) {
                        // The loss-only caller needs just these flags. Its
                        // empty visitor and unused transmission can be elided.
                        result.interacted = result.complete = true;
                        for (auto index = first; index < end;) {
                            const auto* record = primary.records + index;
                            apply(readCameraSlab(record), record->payload.slab.instance);
                            index += 1u + record->payload.slab.count;
                        }
                        return result;
                    }
                }
            }
            const auto capacity = rendererDebugPointHitBatchLookaheadCapacity(settings);
            for (uint32_t event = 0u; event < maxEvents;) {
                LocalSurfelLayerHit hits[kMaxPointHitBatchWithLookahead];
                uint32_t instanceIndex = kInvalidIndex;
                const auto count = collectScenePointHitsDirect(ray, scene, RayEpsilon,
                    std::numeric_limits<float>::infinity(), hits, capacity, instanceIndex);
                if (count == 0u) { result.complete = true; return result; }
                const auto coreCount = sycl::min(count, batchSize);
                uint32_t cursor = 0u;
                float consumed = 0.0f;
                while (cursor < coreCount && event < maxEvents) {
                    const auto previous = cursor;
                    const auto layer = buildPointCloudLocalLayerFromHits(ray, hits[cursor],
                        hits + cursor, count - cursor, scene,
                        rendererDebugLocalLayerDepthEpsilon(settings), rendererDebugMaxLocalSurfelHits(settings),
                        rendererDebugLocalLayerNormalCosineThreshold(settings), settings.rendererDebugLocalLayerDepth,
                        &scene.transforms[scene.instances[instanceIndex].transformIndex]);
                    apply(layer, instanceIndex);
                    ++event;
                    consumed = sycl::fmax(consumed, layer.furthestT);
                    while (cursor < count && hits[cursor].tWorld <= layer.furthestT + RayEpsilon) ++cursor;
                    if (cursor == previous) ++cursor;
                }
                if (consumed <= 0.0f) return result;
                advanceRayPast(ray, consumed, RayEpsilon);
                if (cursor >= count && count < capacity) { result.complete = true; return result; }
            }
        } else {
            // A paired forward pass already traced this exact camera prefix.
            // In particular, resume after a zero-transmission slab: later hits
            // still affect the derivative of an opaque member.
            uint32_t event = 0;
            if (primary.instances) {
                uint32_t index = primary.instances[pixel];
                if (index == kInvalidIndex) { result.complete = true; return result; }
                while (index != PrimaryHitRecord::resumeTraversal && event < maxEvents) {
                    const auto* record = primary.records + index;
                    const auto& header = record->payload.slab;
                    if (header.instance == kInvalidIndex) { result.complete = true; return result; }
                    if (header.instance == PrimaryHitRecord::resumeTraversal) break;
                    if (header.count == PrimaryHitRecord::meshTag) {
                        result.opaqueMesh = result.complete = true;
                        result.transmission = 0.f;
                        return result;
                    }
                    apply(readCameraSlab(record), header.instance);
                    advanceRayPast(ray, header.furthest, RayEpsilon);
                    index += 1u + header.count;
                    ++event;
                }
            }
            for (; event < maxEvents; ++event) {
                WorldHit hit{};
                intersectScene(ray, &hit, scene);
                if (!hit.hit) { result.complete = true; return result; }
                const auto &instance = scene.instances[hit.instanceIndex];
                if (instance.geometryType == GeometryType::Mesh) {
                    result.opaqueMesh = result.complete = true;
                    result.transmission = 0.0f;
                    return result;
                }
                if (instance.geometryType != GeometryType::PointCloud) return result;
                buildIntersectionNormal(scene, hit);
                const auto layer = collectPointCloudLocalLayer(ray, hit, instance, scene,
                    rendererDebugLocalLayerDepthEpsilon(settings), rendererDebugMaxLocalSurfelHits(settings),
                    rendererDebugLocalLayerNormalCosineThreshold(settings), settings.rendererDebugLocalLayerDepth,
                    true);
                if (layer.hitCount == 0u) return result;
                apply(layer, hit.instanceIndex);
                advanceRayPast(ray, layer.furthestT, RayEpsilon);
            }
        }
        // Reaching the iteration limit is not evidence of scene escape. A final
        // query distinguishes a genuinely exhausted ray from an incomplete one.
        WorldHit remaining{};
        intersectScene(ray, &remaining, scene);
        result.complete = !remaining.hit;
        return result;
    }
}
