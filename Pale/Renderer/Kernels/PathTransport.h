#pragma once
#include <type_traits>
#include "IntersectionKernels.h"
#include "PathScattering.h"

#include "CameraLayerRecord.h"

namespace Pale {
    struct ForwardPathRay {
        Ray ray{};
        float3 throughput{1.f};
        float previousPdf = 0.f, rouletteEtaScale = 1.f, nextScatterWeight = 1.f;
        uint32_t sampleSlot = 0, mediumCount = 0;
        bool includeHitEmission = true;
        float environmentOcclusion = 1.f;
        float mediumIor[12]{}; // nested, oriented dielectric interfaces
    };
} // namespace Pale

namespace Pale::forward_path {
    struct Hit {
        float3 position{}, normal{};
        uint32_t primitive = kInvalidIndex, instance = kInvalidIndex;
        float profile = 1.f;
        bool mesh = false;
        float2 barycentric{};
    };

    inline Hit surfelHit(const GPUSceneBuffers& scene, const LocalSurfelLayerHit& member, uint32_t instance) {
        const auto& point = scene.points[member.primitiveIndex];
        const auto& transform = scene.transforms[scene.instances[instance].transformIndex];
        return {member.position(), normalize(surfelChartNormal(point, &transform)),
                member.primitiveIndex, instance, member.alphaGeom, false};
    }

    inline Hit meshHit(const WorldHit& world) {
        return {world.hitPositionW, world.geometricNormalW, world.primitiveIndex, world.instanceIndex,
                1.f, true, world.barycentric};
    }

    // Two-sided disks may have opposite winding. Face each normal toward the
    // incoming ray's origin before averaging. Prefix transmittance cancels.
    inline float3 slabMemberNormal(const GPUSceneBuffers& scene, const Transform& transform,
                                   uint32_t primitive, float3 wo) {
        const auto& point = scene.points[primitive];
        if (point.isEmissive()) return {};
        const auto n = normalize(surfelChartNormal(point, &transform));
        return dot(n, wo) >= 0.f ? n : -n;
    }

    // Queued secondary and shadow rays read a contiguous subrange of the
    // sorted slots. The visitor must consume it before the next batch.
    template <class Record>
    struct BatchedLayer {
        struct Members {
            const Record* data;
            const uint32_t* slots;
            const Record& operator[](uint32_t i) const { return data[slots[i]]; }
        } hits;
        uint32_t hitCount = 0;
        float alphaEff[kMaxLocalSurfelHits], weight[kMaxLocalSurfelHits];
        float transmission = 1.f, opacity = 0.f, furthestT = 0.f;
    };

    // Keep the length for the normalization pullback. Zero selects the ordinary
    // geometric normal (and its ordinary derivative) in both passes.
    template <class Layer>
    inline float3 slabNormalSum(const GPUSceneBuffers& scene, const Layer& layer,
                                uint32_t instance, uint32_t primitive, float3 wo) {
        if (layer.hitCount < 2 || scene.points[primitive].isEmissive()) return {};
        const auto& transform = scene.transforms[scene.instances[instance].transformIndex];
        float3 sum{0.f};
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            if (layer.weight[i] > 0.f)
                sum += layer.weight[i] * slabMemberNormal(scene, transform, layer.hits[i].primitiveIndex, wo);
        }
        return dot(sum, sum) > 1.e-16f ? sum : float3{};
    }

    template <class Layer>
    inline float3 slabShadingNormal(const GPUSceneBuffers& scene, const Layer& layer,
                                    const Hit& hit, float3 wo) {
        const auto sum = slabNormalSum(scene, layer, hit.instance, hit.primitive, wo);
        if (sum != float3{}) return normalize(sum);
        return dot(hit.normal, wo) >= 0.f ? hit.normal : -hit.normal;
    }

    template <class Layer>
    inline bool selectMember(const GPUSceneBuffers& scene, Layer& layer,
                             uint32_t instanceId, rng::Xorshift128& rng, Hit& hit) {
        float u = rng.nextFloat();
        if (u >= layer.opacity || !layer.hitCount)
            return false;
        // The forward draw only needs member weights on a non-null event.
        if constexpr (std::is_same_v<Layer, BatchedLayer<LocalSurfelLayerHit>>)
            computeSlabWeights(layer.alphaEff, layer.hitCount, layer.opacity, layer.weight);
        uint32_t member = 0;
        while (member + 1 < layer.hitCount && u >= layer.weight[member]) {
            u -= layer.weight[member];
            ++member;
        }
        hit = surfelHit(scene, layer.hits[member], instanceId);
        return true;
    }

    // Queued secondary rays have no forced endpoints. Normal-distance
    // membership still uses the geometric anchor and world-space positions.
    inline bool canBatchTransport(const GPUSceneBuffers& scene, const PathTracerSettings& settings) {
        return scene.soleCloudInstance != kInvalidIndex && !scene.hasBlend &&
               rendererDebugPointHitBatchSize(settings) > 1 &&
               rendererDebugLocalLayerNormalCosineThreshold(settings) <= -1.f;
    }

    // Each cached camera slab retains all members and weights, including
    // zero-weight derivatives. Resume at the original depth and visit count.
    template <bool countQueries = true, bool shadowBatch = false, bool secondaryBatch = false,
              bool deferWeights = false, class Record = LocalSurfelLayerHit, class VisitLayer, class VisitMesh>
    inline bool walkLayers(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                           VisitLayer visitLayer, VisitMesh visitMesh, const LocalSurfelLayerHit* known = nullptr,
                           uint32_t knownInstance = kInvalidIndex, PrimaryHitCache primary = {}, uint32_t pixel = 0,
                           bool onlyEmission = false, bool computeWeights = true, uint32_t targetTriangle = kInvalidIndex) {
        const auto layers = rendererDebugMaxSplatEventsPerRay(settings);
        const auto members = rendererDebugMaxLocalSurfelHits(settings);
        const auto eps = rendererDebugLocalLayerDepthEpsilon(settings);
        const auto cosine = rendererDebugLocalLayerNormalCosineThreshold(settings);
        const auto depth = settings.rendererDebugLocalLayerDepth;
        const uint32_t instanceId = scene.soleCloudInstance;
        // The primary sampler must match camera gather and its coverage/guide
        // traversal, including tie breaking at slab boundaries.
        const bool mixedCamera = scene.triangleCount && ray.cameraRay;
        // Specialized queued kernels guarantee one cloud, no BLEND and a non-camera ray.
        if (shadowBatch || secondaryBatch || (rendererDebugPointHitBatchSize(settings) > 1 && instanceId != kInvalidIndex &&
            !mixedCamera && !scene.hasBlend)) {
            // The ray line stays fixed through null events. Find its nearest
            // opaque triangle once, then batch only the surfels in front of it.
            WorldHit mesh{};
            if (scene.triangleCount)
                intersectTransportMeshes<countQueries>(ray, &mesh, scene);
            // For a fixed mesh endpoint in an opaque scene the first triangle
            // already determines whether the connection can contribute.
            if constexpr (shadowBatch)
                if (targetTriangle != kInvalidIndex && (!mesh.hit || mesh.primitiveIndex != targetTriangle))
                    return false;
            const float end = mesh.hit ? mesh.t : std::numeric_limits<float>::infinity();
            const auto& instance = scene.instances[instanceId];
            // On a terminal ray with no possible emission there is no radiance or
            // emission derivative. A designated black emitter still has a light record.
            if (onlyEmission && !mesh.hit && instance.lightCount == 0 && scene.pbrEnvironmentIntensity == 0.f)
                return false;
            const auto& transform = scene.transforms[instance.transformIndex];
            const auto batch = rendererDebugPointHitBatchSize(settings);
            const auto capacity = rendererDebugPointHitBatchLookaheadCapacity(settings);
            constexpr bool queued = shadowBatch || secondaryBatch;
            const bool symmetric = depth.mode == LocalLayerDepthMode::SymmetricRayDepth;
            const bool symmetricLookahead = (queued || !known) && symmetric && capacity > batch;
            // Camera replay must see exactly the gather's candidates. A rounded
            // core-depth cutoff can drop a member on the last slab's far edge
            // and invalidate the member index saved by the primary sampler.
            // Deferring a surfel lamp's weights must not switch to the mesh
            // lookahead policy or change the candidates in the endpoint slab.
            const bool bounded = symmetricLookahead && computeWeights && !ray.cameraRay;
            const bool reuse = symmetricLookahead && !computeWeights;
            const bool useSlots = queued || (!known && symmetric && cosine <= -1.f && !ray.cameraRay);
            uint32_t visits = 0;
            while (visits < layers) {
                uint32_t slots[kMaxPointHitBatchWithLookahead];
                Record hits[kMaxPointHitBatchWithLookahead];
                if constexpr (countQueries)
                    if (!scene.triangleCount)
                        flushTlasProfile(scene, 1u, 0u, 0u, 0u);
                // Terminal secondary rays still need facing to recognize emitter hits.
                auto count = collectBLASPointCloudLocalLayer<countQueries, !shadowBatch>(
                    ray, toObjectSpace(ray, transform), instance.blasRangeIndex, transform, RayEpsilon, end, hits,
                    capacity, scene, bounded ? batch : 0u, eps + RayEpsilon, useSlots ? slots : nullptr);
                const auto at = [&](uint32_t n) -> const Record& {
                    return hits[useSlots ? slots[n] : n];
                };
                // Replacing a rounded geometric hit with a known sampled endpoint can
                // move its depth past a neighbor. Keep the original visit order in that case.
                const bool hasKnownEndpoint = !queued && known && knownInstance == instanceId && known->tWorld < end;
                if constexpr (!queued)
                    if (hasKnownEndpoint) includeMaterialHit(hits, count, capacity, *known, ray);
                if (!count)
                    break;
                uint32_t i = 0;
                float last = 0.f;
                while (i < count && visits < layers) {
                    // For a mesh shadow the lookahead can supply more complete slabs.
                    // A full buffer can hide ties at the farthest returned depth.
                    if (i >= batch && (!reuse || (count == capacity &&
                        at(i).tWorld + eps >= at(count - 1).tWorld)))
                        break;
                    std::conditional_t<queued, BatchedLayer<Record>, PointCloudLocalLayer> layer;
                    if (useSlots) {
                        if constexpr (queued) layer.hits = {hits, slots + i};
                        const auto& anchor = at(i);
                        float endT = anchor.tWorld + eps;
                        float3 normal{};
                        if (!symmetric && i + 1 < count && members > 1) {
                            normal = normalize(surfelChartNormal(scene.points[anchor.primitiveIndex], &transform));
                            if (dot(normal, -ray.direction) < 0.f) normal = -normal;
                            endT = anchor.tWorld + pointCloudLocalLayerRayHalfWidth(normal, ray.direction, eps, depth);
                        }
                        for (auto k = i; k < count && layer.hitCount < members && at(k).tWorld <= endT; ++k) {
                            const auto& hit = at(k);
                            // The projected interval is only a search bound. Roundoff can
                            // reject an interior hit while a later candidate still qualifies.
                            // Compact accepted slots in the consumed prefix, leaving all
                            // hits after the last accepted depth intact for the next slab.
                            if (!symmetric && k != i) {
                                if (!matchesLayerSurface(scene, &transform, anchor, hit, normal, ray.direction,
                                                         cosine, eps, depth.mode)) continue;
                                slots[i + layer.hitCount] = slots[k];
                            }
                            const auto a = sycl::clamp(scene.points[hit.primitiveIndex].opacity * hit.alphaGeom, 0.f, 1.f);
                            if constexpr (!queued) layer.hits[layer.hitCount] = hit;
                            layer.alphaEff[layer.hitCount] = a;
                            if constexpr (!deferWeights || secondaryBatch)
                                layer.opacity += layer.transmission * a;
                            layer.transmission *= 1.f - a;
                            layer.furthestT = hit.tWorld;
                            ++layer.hitCount;
                        }
                        if (!deferWeights && computeWeights)
                            computeSlabWeights(layer.alphaEff, layer.hitCount, layer.opacity, layer.weight);
                    } else if constexpr (!queued) {
                        layer = buildPointCloudLocalLayerFromHits(
                            ray, hits[i], hits + i, count - i, scene, eps, members, cosine, depth, &transform,
                            !hasKnownEndpoint, computeWeights && !deferWeights);
                    }
                    if (visitLayer(layer, instanceId))
                        return true;
                    ++visits;
                    last = sycl::fmax(at(i).tWorld, layer.furthestT);
                    do {
                        ++i;
                    } while (i < count && at(i).tWorld <= last + RayEpsilon);
                }
                if (i == count && count < (bounded ? batch : capacity))
                    break;
                advanceRayPast(ray, last, RayEpsilon);
            }
            if (visits < layers && mesh.hit) {
                if constexpr (!shadowBatch) buildIntersectionNormal(scene, mesh);
                visitMesh(mesh);
                return true;
            }
        } else {
            uint32_t firstVisit = 0;
            if (primary.instances && !known && layers) {
                uint32_t index = primary.instances[pixel];
                if (index == kInvalidIndex) return false;
                while (index != PrimaryHitRecord::resumeTraversal && firstVisit < layers) {
                    const auto* record = primary.records + index;
                    const auto& header = record->payload.slab;
                    if (header.instance == kInvalidIndex) return false;
                    if (header.instance == PrimaryHitRecord::resumeTraversal) break;
                    if (header.count == PrimaryHitRecord::meshTag) {
                        const auto& m = record->payload.mesh;
                        WorldHit world{};
                        world.hit = true;
                        world.type = GeometryType::Mesh;
                        world.instanceIndex = m.instance;
                        world.primitiveIndex = m.primitive;
                        world.t = m.t;
                        world.alphaGeom = 1.f;
                        world.barycentric = {m.u, m.v};
                        world.hitPositionW = {m.px, m.py, m.pz};
                        world.geometricNormalW = {m.nx, m.ny, m.nz};
                        visitMesh(world);
                        return true;
                    }
                    auto layer = readCameraSlab(record);
                    if (visitLayer(layer, header.instance)) return true;
                    ++firstVisit;
                    advanceRayPast(ray, sycl::fmax(header.anchor, header.furthest), RayEpsilon);
                    index += 1u + header.count;
                }
            }
            for (uint32_t visits = firstVisit; visits < layers; ++visits) {
                WorldHit world{};
                intersectScene<false, countQueries>(ray, &world, scene);
                if (known && known->tWorld > sycl::fmax(ray.minimumT, RayEpsilon) &&
                    (!world.hit || known->tWorld < world.t ||
                     (world.instanceIndex == knownInstance && world.primitiveIndex == known->primitiveIndex))) {
                    world.hit = true;
                    world.instanceIndex = knownInstance;
                    world.primitiveIndex = known->primitiveIndex;
                    world.t = known->tWorld;
                    world.hitPositionW = known->position();
                    world.alphaGeom = known->alphaGeom;
                }
                if (!world.hit)
                    return false;
                const auto& instance = scene.instances[world.instanceIndex];
                if (instance.geometryType == GeometryType::Mesh) {
                    buildIntersectionNormal(scene, world);
                    // Fixed opaque replay visitors terminate here. Forward
                    // visitors can transmit through a BLEND surface instead.
                    if constexpr (std::is_void_v<decltype(visitMesh(world))>) {
                        visitMesh(world);
                        return true;
                    } else {
                        if (visitMesh(world)) return true;
                        advanceRayPast(ray, world.t, RayEpsilon);
                        continue;
                    }
                }
                auto layer = collectPointCloudLocalLayer<countQueries>(
                    ray, world, instance, scene, eps, members, cosine, depth, true,
                    world.instanceIndex == knownInstance ? known : nullptr, !deferWeights);
                if (visitLayer(layer, world.instanceIndex))
                    return true;
                advanceRayPast(ray, sycl::fmax(world.t, layer.furthestT), RayEpsilon);
            }
        }
        return false;
    }

    // Visit exactly the null layers a BSDF ray must traverse to hit the
    // requested emitter member. Both MIS strategies now integrate the same
    // propagation operator, including partially overlapping emitter footprints.
    struct WeightProduct {
        float nonzeroProduct = 1.f;
        unsigned zeros = 0;
        void multiply(float weight) {
            if (weight == 0.f)
                ++zeros;
            else
                nonzeroProduct *= weight;
        }
        float value() const { return zeros ? 0.f : nonzeroProduct; }
        float excluding(float weight) const {
            if (weight == 0.f)
                return zeros == 1u ? nonzeroProduct : 0.f;
            return zeros ? 0.f : nonzeroProduct / weight;
        }
    };

    struct Connection : WeightProduct {
        bool connected = false;
        bool hasLayers = false;
        float weight() const { return connected ? value() : 0.f; }
    };

    // The queued, unrestricted symmetric walk to an opaque mesh lamp
    // needs transmission only. Read the sorted permutation directly. Replay
    // receives the same members and layer weight for its visibility pullback.
    template <bool record, class Visit>
    inline Connection meshConnection(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                                     uint32_t light, float distance, uint32_t target, Visit visit) {
        Connection result;
        WorldHit mesh{};
        intersectTransportMeshes<false>(ray, &mesh, scene);
        if (!mesh.hit || mesh.primitiveIndex != target || !scene.instances[mesh.instanceIndex].lightCount ||
            scene.instances[mesh.instanceIndex].firstLight != light)
            return result;
        const auto id = scene.soleCloudInstance;
        const auto& instance = scene.instances[id];
        const auto& transform = scene.transforms[instance.transformIndex];
        const auto batch = rendererDebugPointHitBatchSize(settings);
        const auto capacity = rendererDebugPointHitBatchLookaheadCapacity(settings);
        const auto eps = rendererDebugLocalLayerDepthEpsilon(settings);
        const auto members = rendererDebugMaxLocalSurfelHits(settings);
        const auto limit = rendererDebugMaxSplatEventsPerRay(settings);
        uint32_t visits = 0;
        while (visits < limit) {
            uint32_t slots[kMaxPointHitBatchWithLookahead];
            using Record = std::conditional_t<record, LocalSurfelLayerHit, TransmissionHit>;
            Record hits[kMaxPointHitBatchWithLookahead];
            const auto count = collectBLASPointCloudLocalLayer<false, false>(
                ray, toObjectSpace(ray, transform), instance.blasRangeIndex, transform, RayEpsilon,
                mesh.t, hits, capacity, scene, 0u, 0.f, slots);
            const auto at = [&](uint32_t j) -> const Record& { return hits[slots[j]]; };
            uint32_t i = 0;
            float last = 0.f;
            while (i < count && visits < limit) {
                // Members beyond the batch can start another complete slab
                // unless the far edge can hide more hits at the same depth.
                if (i >= batch &&
                    (capacity <= batch || (count == capacity && at(i).tWorld + eps >= at(count - 1).tWorld)))
                    break;
                const auto t = at(i).tWorld;
                if (t > distance + RayEpsilon) return result;
                const auto stop = sycl::min(count, i + members);
                float weight = 1.f;
                const auto begin = i;
                do {
                    const auto& h = at(i++);
                    if constexpr (record)
                        weight *= 1.f - sycl::clamp(scene.points[h.primitiveIndex].opacity * h.alphaGeom, 0.f, 1.f);
                    else
                        weight *= 1.f - h.alpha;
                    last = h.tWorld;
                } while (i < stop && at(i).tWorld <= t + eps);
                result.hasLayers = true;
                result.multiply(weight);
                if constexpr (record) visit(hits, slots + begin, i - begin, id, weight);
                ++visits;
                while (i < count && at(i).tWorld <= last + RayEpsilon) ++i;
            }
            if (i == count && count < capacity) break;
            advanceRayPast(ray, last, RayEpsilon);
        }
        result.connected = visits < limit;
        return result;
    }

    template <bool countQueries = true, bool shadowBatch = false, bool scoreOccluders = false,
              class Record = LocalSurfelLayerHit, class Visit>
    inline Connection connectLight(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                                   uint32_t index, const AreaLightSample& light, Visit visit,
                                   const LocalSurfelLayerHit* materialHit = nullptr,
                                   uint32_t materialInstance = kInvalidIndex, AreaLightSample* meshTarget = nullptr) {
        Connection result;
        const auto& record = scene.lights[index];
        const float distance = meshTarget ? std::numeric_limits<float>::infinity()
                                          : dot(light.positionW - ray.origin, ray.direction);
        // A shadow consumes only transmission before reaching the sampled
        // surfel. The direct camera pass also uses individual occluder weights
        // for its activity scores, so retain its eager evaluation.
        walkLayers<countQueries, shadowBatch, false, !scoreOccluders, Record>(
            scene, settings, ray,
            [&](auto& layer, uint32_t instance) {
                uint32_t member = kInvalidIndex;
                if (record.lightType == LightType::Surfel &&
                    scene.instances[instance].transformIndex == record.transformIndex)
                    for (uint32_t j = 0; j < layer.hitCount; ++j)
                        if (layer.hits[j].primitiveIndex == record.primitiveIndex)
                            member = j;
                if (member == kInvalidIndex && layer.hitCount) {
                    // The batched walk never moves the origin. Its tWorld is
                    // already the projection onto this exact shadow ray.
                    float first;
                    if constexpr (shadowBatch) first = layer.hits[0].tWorld;
                    else first = dot(layer.hits[0].position() - ray.origin, ray.direction);
                    if (first > distance + RayEpsilon) return true;
                }
                if constexpr (!scoreOccluders) {
                    if (member != kInvalidIndex) {
                        // Keep the entire slab, including members beyond the
                        // sampled depth. Use the same normalization as BSDF hits.
                        layer.opacity = computeSlabOpacity(layer.alphaEff, layer.hitCount);
                        computeSlabWeights(layer.alphaEff, layer.hitCount, layer.opacity, layer.weight);
                    }
                }
                const float w = member == kInvalidIndex ? layer.transmission : layer.weight[member];
                result.hasLayers = true;
                result.multiply(w);
                visit(layer, instance, member, w);
                result.connected = member != kInvalidIndex;
                return result.connected;
            },
            [&](const WorldHit& hit) {
                result.connected = record.lightType == LightType::Mesh &&
                                   scene.instances[hit.instanceIndex].lightCount != 0 &&
                                   scene.instances[hit.instanceIndex].firstLight == index &&
                                   (meshTarget || hit.primitiveIndex == light.meshTriangleIndex);
                if (result.connected && meshTarget) {
                    meshTarget->positionW = hit.hitPositionW;
                    meshTarget->normalW = hit.geometricNormalW;
                    meshTarget->twoSided = record.twoSided;
                    meshTarget->meshTriangleIndex = hit.primitiveIndex;
                }
                // Endpoint coverage is already in the sampled radiance.
                // Other BLEND surfaces attenuate the connection like slabs.
                if (result.connected || hit.alphaGeom >= 1.f || hit.t >= distance) return true;
                result.multiply(1.f - hit.alphaGeom);
                return false;
            },
            materialHit, materialInstance, {}, 0, false, record.lightType != LightType::Mesh,
            record.lightType == LightType::Mesh ? light.meshTriangleIndex : kInvalidIndex);
        return result;
    }

    template <bool countQueries = true, bool secondaryBatch = false>
    inline bool intersect(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                          rng::Xorshift128& rng, Hit& hit, PrimaryHitCache primary = {}, uint32_t pixel = 0,
                          bool onlyEmission = false, float3* slabNormal = nullptr) {
        if (!secondaryBatch && primary.instances && ray.cameraRay && !onlyEmission) {
            uint32_t index = primary.instances[pixel];
            if (index == kInvalidIndex) return false;
            auto sample = rng;
            const uint32_t limit = rendererDebugMaxSplatEventsPerRay(settings);
            for (uint32_t visits = 0; index != PrimaryHitRecord::resumeTraversal && visits < limit; ++visits) {
                const auto* record = primary.records + index;
                const auto& header = record->payload.slab;
                if (header.instance == kInvalidIndex) return false;
                if (header.instance == PrimaryHitRecord::resumeTraversal) break;
                if (header.count == PrimaryHitRecord::meshTag) {
                    const auto& mesh = record->payload.mesh;
                    hit = {float3{mesh.px, mesh.py, mesh.pz}, float3{mesh.nx, mesh.ny, mesh.nz},
                           mesh.primitive, mesh.instance, 1.f, true, float2{mesh.u, mesh.v}};
                    rng = sample;
                    return true;
                }
                float u = sample.nextFloat();
                if (u < header.opacity && header.count) {
                    uint32_t j = 0;
                    while (j + 1 < header.count && u >= record[j + 1].payload.member.weight) {
                        u -= record[j + 1].payload.member.weight;
                        ++j;
                    }
                    hit = surfelHit(scene, unpackCameraMember(record[j + 1].payload.member), header.instance);
                    if (slabNormal) *slabNormal = slabShadingNormal(scene, readCameraSlab(record), hit, -ray.direction);
                    rng = sample;
                    return true;
                }
                if (visits + 1 == limit) return false;
                index += 1 + header.count;
            }
        }
        return walkLayers<countQueries, false, secondaryBatch, secondaryBatch>(
            scene, settings, ray,
            [&](auto& layer, uint32_t instance) {
                if (!selectMember(scene, layer, instance, rng, hit)) return false;
                if (slabNormal) *slabNormal = slabShadingNormal(scene, layer, hit, -ray.direction);
                return true;
            },
            [&](const WorldHit& world) {
                if (world.alphaGeom < 1.f && rng.nextFloat() >= world.alphaGeom) return false;
                hit = meshHit(world);
                return true;
            }, nullptr, kInvalidIndex, primary, pixel, onlyEmission);
    }

    inline float selectPdf(const GPUSceneBuffers& scene, uint32_t index) {
        return float(scene.lights[index].selectionCdf - (index ? scene.lights[index - 1].selectionCdf : 0.0));
    }
    inline uint32_t chooseLight(const GPUSceneBuffers& scene, float u) {
        uint32_t lo = 0, hi = scene.lightCount - 1;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (u < scene.lights[mid].selectionCdf)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
    inline float mis(float a, float b) {
        if (a <= 0.f)
            return 0.f;
        const float ratio = b / a;
        return 1.f / (1.f + ratio * ratio);
    }

    inline uint32_t surfelLightIndex(const GPUSceneBuffers& scene, const Hit& hit) {
        const auto& instance = scene.instances[hit.instance];
        uint32_t lo = instance.firstLight, hi = lo + instance.lightCount;
        const uint32_t end = hi;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (scene.lights[mid].primitiveIndex < hit.primitive)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo < end && scene.lights[lo].primitiveIndex == hit.primitive ? lo : kInvalidIndex;
    }

    inline float emissionMisWeight(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                   const Hit& hit, const ForwardPathRay& path, bool continuous = false) {
        const auto& instance = scene.instances[hit.instance];
        const float facing = dot(hit.normal, -path.ray.direction);
        const float cosine = instance.twoSided ? sycl::fabs(facing) : facing;
        if (cosine <= 0.f)
            return 0.f;
        const auto& point = hit.mesh ? Point{} : scene.points[hit.primitive];
        if (hit.mesh ? !scene.materials[instance.materialIndex].isEmissive() : !point.isEmissive())
            return 0.f;
        if (!hit.mesh && !emissionConeContains(facing, point.minEmissionCosine))
            return 0.f;
        if ((!continuous && path.previousPdf == 0.f) || settings.pathLightSamples == 0)
            return 1.f;
        const auto displacement = hit.position - path.ray.origin;
        if (!instance.lightCount)
            return 1.f;
        uint32_t index = instance.firstLight;
        float areaPdf;
        if (hit.mesh) {
            areaPdf = 1.f / scene.lights[index].totalAreaWorld;
        } else {
            // Each instance's emitter records are contiguous and sorted by original surfel ID.
            index = surfelLightIndex(scene, hit);
            if (index == kInvalidIndex)
                return 1.f;
            const auto& tf = scene.transforms[instance.transformIndex].objectToWorld;
            const auto u = transformDisplacement(tf, point.scale.x() * point.tanU);
            const auto v = transformDisplacement(tf, point.scale.y() * point.tanV);
            areaPdf = hit.profile * (1.f + 4.f * sycl::exp(point.beta)) / (M_PIf * length(cross(u, v)));
        }
        const float lightPdf = selectPdf(scene, index) * areaPdf * dot(displacement, displacement) / cosine;
        return mis(path.previousPdf, settings.pathLightSamples * lightPdf);
    }

    inline float3 emitted(const GPUSceneBuffers& scene, const PathTracerSettings& settings, const Hit& hit,
                          const ForwardPathRay& path) {
        const float weight = emissionMisWeight(scene, settings, hit, path);
        if (weight == 0.f)
            return {};
        const auto& instance = scene.instances[hit.instance];
        if (hit.mesh) {
            const auto material = meshPbrIndex(scene, instance.materialIndex);
            if (material != kInvalidIndex)
                return weight * meshEmission(scene, material, hit.primitive, hit.barycentric);
        }
        const auto radiance =
            hit.mesh ? meshEmitterRadiance(scene, instance)
                     : projectEmission(settings.emitterResponse, scene.points[hit.primitive].emission);
        return weight * radiance;
    }
} // namespace Pale::forward_path
