#pragma once
#include "IntersectionKernels.h"
#include "PathScattering.h"

namespace Pale {
    // Each slab header is followed by its actual member count. Shared initial fields
    // distinguish opaque meshes from slabs without padding every entry to a full layer.
    struct PrimaryHitRecord {
        struct Slab {
            uint32_t instance, count;
            float anchor, furthest, transmission, opacity;
            float nx, ny, nz;
        };
        struct Mesh {
            uint32_t instance, count;
            uint32_t primitive;
            float t, alpha, px, py, pz, nx, ny, nz;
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
        static constexpr uint32_t recordsPerRay = 32u;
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
        layer.referenceNormalW = {header.nx, header.ny, header.nz};
        for (uint32_t j = 0; j < header.count; ++j) {
            const auto& m = records[1u + j].payload.member;
            layer.hits[j] = {m.t, m.primitive, m.alphaGeom, float3{m.px, m.py, m.pz},
                             float2{m.u, m.v}, m.facing != 0u};
            layer.alphaEff[j] = m.alphaEff;
            layer.weight[j] = m.weight;
            layer.directLightEpsilon[j] = m.epsilon;
        }
        return layer;
    }

    inline void writeCameraSlab(PrimaryHitRecord* records, uint32_t instance, float anchor,
                                const PointCloudLocalLayer& layer) {
        const auto n = layer.referenceNormalW;
        records->payload.slab = {instance, layer.hitCount, anchor, layer.furthestT, layer.transmission,
                                 layer.opacity, n.x(), n.y(), n.z()};
        for (uint32_t j = 0; j < layer.hitCount; ++j) {
            const auto& hit = layer.hits[j];
            const auto p = hit.hitPositionW;
            records[1u + j].payload.member = {hit.primitiveIndex, uint32_t(hit.emitterFrontFacing),
                hit.tWorld, hit.alphaGeom, p.x(), p.y(), p.z(), hit.uv.x(), hit.uv.y(),
                layer.alphaEff[j], layer.weight[j], layer.directLightEpsilon[j]};
        }
    }

    struct ForwardPathRay {
        Ray ray{};
        float3 throughput{1.f}, previousVertex{0.f};
        float previousPdf = 0.f, rouletteEtaScale = 1.f, nextScatterWeight = 1.f;
        uint32_t sampleSlot = 0, mediumCount = 0;
        bool includeHitEmission = true;
        float mediumIor[12]{}; // nested, oriented dielectric interfaces
    };
} // namespace Pale

namespace Pale::forward_path {
    struct Hit {
        float3 position{}, normal{};
        uint32_t primitive = kInvalidIndex, instance = kInvalidIndex;
        float profile = 1.f;
        bool mesh = false;
    };

    inline Hit surfelHit(const GPUSceneBuffers& scene, const LocalSurfelLayerHit& member, uint32_t instance) {
        const auto& point = scene.points[member.primitiveIndex];
        const auto& transform = scene.transforms[scene.instances[instance].transformIndex];
        return {member.hitPositionW, normalize(surfelChartNormal(point, &transform)),
                member.primitiveIndex, instance, member.alphaGeom, false};
    }

    inline Hit meshHit(const WorldHit& world) {
        return {world.hitPositionW, world.geometricNormalW, world.primitiveIndex, world.instanceIndex, 1.f, true};
    }

    inline bool selectMember(const GPUSceneBuffers& scene, const PointCloudLocalLayer& layer,
                             uint32_t instanceId, rng::Xorshift128& rng, Hit& hit) {
        float u = rng.nextFloat();
        if (u >= layer.opacity || !layer.hitCount)
            return false;
        uint32_t member = 0;
        while (member + 1 < layer.hitCount && u >= layer.weight[member]) {
            u -= layer.weight[member];
            ++member;
        }
        hit = surfelHit(scene, layer.hits[member], instanceId);
        return true;
    }

    // Each cached camera slab retains all members and weights, including
    // zero-weight derivatives. Resume at the original depth and visit count.
    template <class VisitLayer, class VisitMesh>
    inline bool walkLayers(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                           VisitLayer visitLayer, VisitMesh visitMesh, const LocalSurfelLayerHit* known = nullptr,
                           uint32_t knownInstance = kInvalidIndex, PrimaryHitCache primary = {}, uint32_t pixel = 0,
                           bool onlyEmission = false) {
        const auto layers = rendererDebugMaxSplatEventsPerRay(settings);
        const auto members = rendererDebugMaxLocalSurfelHits(settings);
        const auto eps = rendererDebugLocalLayerDepthEpsilon(settings);
        const auto cosine = rendererDebugLocalLayerNormalCosineThreshold(settings);
        const auto mode = settings.rendererDebugLocalLayerDepthMode;
        const uint32_t instanceId = scene.soleCloudInstance;
        // The primary sampler must match camera gather and its coverage/guide
        // traversal, including tie breaking at slab boundaries.
        const bool mixedCamera = scene.triangleCount && ray.cameraRay;
        if (rendererDebugPointHitBatchSize(settings) > 1 && instanceId != kInvalidIndex && !mixedCamera) {
            // The ray line stays fixed through null events. Find its nearest
            // opaque triangle once, then batch only the surfels in front of it.
            WorldHit mesh{};
            if (scene.triangleCount) intersectTransportMeshes(ray, &mesh, scene);
            const float end = mesh.hit ? mesh.t : std::numeric_limits<float>::infinity();
            const auto& instance = scene.instances[instanceId];
            // On a terminal ray with no possible emission there is no radiance or
            // emission derivative. A designated black emitter still has a light record.
            if (onlyEmission && !mesh.hit && instance.lightCount == 0) return false;
            const auto& transform = scene.transforms[instance.transformIndex];
            const auto batch = rendererDebugPointHitBatchSize(settings);
            const auto capacity = rendererDebugPointHitBatchLookaheadCapacity(settings);
            uint32_t visits = 0;
            while (visits < layers) {
                LocalSurfelLayerHit hits[kMaxPointHitBatchWithLookahead];
                if (!scene.triangleCount) flushTlasProfile(scene, 1u, 0u, 0u, 0u);
                auto count = collectBLASPointCloudLocalLayer(
                    ray, toObjectSpace(ray, transform), instance.blasRangeIndex, transform,
                    RayEpsilon, end, hits, capacity, scene);
                if (known && knownInstance == instanceId && known->tWorld < end)
                    includeMaterialHit(hits, count, capacity, *known, ray);
                if (!count)
                    break;
                uint32_t i = 0;
                float last = 0.f;
                while (i < sycl::min(count, batch) && visits < layers) {
                    const auto layer = buildPointCloudLocalLayerFromHits(
                        ray, hits[i], hits + i, count - i, scene, eps, members, cosine, mode,
                        &transform);
                    if (visitLayer(layer, instanceId))
                        return true;
                    ++visits;
                    last = sycl::fmax(hits[i].tWorld, layer.furthestT);
                    do {
                        ++i;
                    } while (i < count && hits[i].tWorld <= last + RayEpsilon);
                }
                if (i == count && count < capacity)
                    break;
                advanceRayPast(ray, last, RayEpsilon);
            }
            if (visits < layers && mesh.hit) {
                buildIntersectionNormal(scene, mesh);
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
                        world.alphaGeom = m.alpha;
                        world.hitPositionW = {m.px, m.py, m.pz};
                        world.geometricNormalW = {m.nx, m.ny, m.nz};
                        visitMesh(world);
                        return true;
                    }
                    const auto layer = readCameraSlab(record);
                    if (visitLayer(layer, header.instance)) return true;
                    ++firstVisit;
                    advanceRayPast(ray, sycl::fmax(header.anchor, header.furthest), RayEpsilon);
                    index += 1u + header.count;
                }
            }
            for (uint32_t visits = firstVisit; visits < layers; ++visits) {
                WorldHit world{};
                intersectScene(ray, &world, scene);
                if (known && known->tWorld > sycl::fmax(ray.minimumT, RayEpsilon) &&
                    (!world.hit || known->tWorld < world.t ||
                     (world.instanceIndex == knownInstance && world.primitiveIndex == known->primitiveIndex))) {
                    world.hit = true;
                    world.instanceIndex = knownInstance;
                    world.primitiveIndex = known->primitiveIndex;
                    world.t = known->tWorld;
                    world.hitPositionW = known->hitPositionW;
                    world.alphaGeom = known->alphaGeom;
                }
                if (!world.hit)
                    return false;
                const auto& instance = scene.instances[world.instanceIndex];
                if (instance.geometryType == GeometryType::Mesh) {
                    buildIntersectionNormal(scene, world);
                    visitMesh(world);
                    return true;
                }
                const auto layer = collectPointCloudLocalLayer(ray, world, instance, scene, eps, members,
                                                               cosine, mode, true,
                                                               world.instanceIndex == knownInstance ? known : nullptr);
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

    template <class Visit>
    inline Connection connectLight(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                                   uint32_t index, const AreaLightSample& light, Visit visit,
                                   const LocalSurfelLayerHit* materialHit = nullptr,
                                   uint32_t materialInstance = kInvalidIndex, AreaLightSample* meshTarget = nullptr) {
        Connection result;
        const auto& record = scene.lights[index];
        const float distance = meshTarget ? std::numeric_limits<float>::infinity()
                                          : dot(light.positionW - ray.origin, ray.direction);
        walkLayers(
            scene, settings, ray,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                uint32_t member = kInvalidIndex;
                if (record.lightType == LightType::Surfel &&
                    scene.instances[instance].transformIndex == record.transformIndex)
                    for (uint32_t j = 0; j < layer.hitCount; ++j)
                        if (layer.hits[j].primitiveIndex == record.primitiveIndex)
                            member = j;
                if (member == kInvalidIndex && layer.hitCount &&
                    dot(layer.hits[0].hitPositionW - ray.origin, ray.direction) > distance + RayEpsilon)
                    return true;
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
            }, materialHit, materialInstance);
        return result;
    }

    inline bool intersect(const GPUSceneBuffers& scene, const PathTracerSettings& settings, Ray ray,
                          rng::Xorshift128& rng, Hit& hit, PrimaryHitCache primary = {}, uint32_t pixel = 0, bool onlyEmission = false) {
        if (primary.instances && ray.cameraRay && !onlyEmission) {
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
                           mesh.primitive, mesh.instance, 1.f, true};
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
                    rng = sample;
                    return true;
                }
                if (visits + 1 == limit) return false;
                index += 1 + header.count;
            }
        }
        return walkLayers(
            scene, settings, ray,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                return selectMember(scene, layer, instance, rng, hit);
            },
            [&](const WorldHit& world) { hit = meshHit(world); }, nullptr, kInvalidIndex, primary, pixel, onlyEmission);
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
        const auto displacement = hit.position - path.previousVertex;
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
        const auto radiance =
            hit.mesh ? meshEmitterRadiance(scene, instance)
                     : projectEmission(settings.emitterResponse, scene.points[hit.primitive].emission);
        return weight * radiance;
    }
} // namespace Pale::forward_path
