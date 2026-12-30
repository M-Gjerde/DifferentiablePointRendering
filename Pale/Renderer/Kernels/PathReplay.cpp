#include "RayOrder.h"
#include <cstddef>
#include <array>
#include <bit>
#include "PathReplayLighting.h"
#include "PathReplayCamera.h"
#include "Renderer/AdjointKernelProgress.h"
#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>

namespace Pale::replay {
    using forward_path::Scatter;
    namespace fp = forward_path;
    constexpr uint32_t maxScatters = 12;

    // Only the geometry pullback needs the neighboring interactions in reverse.
    // Long paths retain only these records and replay the radiance.
    struct Reconnection {
        Vertex hit;
        Ray ray;
        GeometryAdjoint bar;
        float3 barRayDirection{};
        float3 slabSum{}, barShading{};
        float eta = 1.f, normalSign = 1.f, offset = 0.f, barLogArea = 0.f;
        bool delta = false, refracted = false;
        bool fixedDirection = false;

        float3 geometric() const { return normalSign * hit.normal; }
        float3 shading() const { return slabSum == float3{} ? geometric() : normalize(slabSum); }
        void addShading(float3 seed) {
            if (slabSum != float3{}) barShading += seed;
            else bar.normal += normalSign * seed;
        }
    };

    struct StoredVector {
        float x, y, z;
        StoredVector(float3 v) : x(v.x()), y(v.y()), z(v.z()) {}
        float3 value() const { return {x, y, z}; }
    };
    struct VertexPull {
        StoredVector position, normal, rayScatter, nextDirection, parentStart, barShading;
        float logArea;
    };

    // A staged secondary pull owns its slot from hit selection through differentiation.
    // Store null hits first, then the unselected neighbors of a sampled member.
    // The sampled member itself is already on the path tape.
    struct SegmentHit {
        uint32_t primitive;
        float px, py, pz, u, v, profile, probability, ratio;
        LocalSurfelLayerHit hit() const { return {0.f, primitive, profile, float3{px, py, pz}, float2{u, v}, false}; }
    };
    union VertexSlot {
        static constexpr uint32_t capacity = 2;
        SegmentHit hits[capacity];
        VertexPull pull;
    };
    static_assert(sizeof(VertexSlot) == 76 && std::is_trivially_copyable_v<VertexSlot>);

    // All secondary vertices on a path share a small overflow stack. The
    // recording lane appends in path order, and the sorted reverse jobs only
    // read their own slices. No global allocator or capacity races.
    struct SegmentSpill {
        static constexpr uint32_t capacity = 6;
        SegmentHit hits[capacity];
    };
    constexpr uint32_t maxSegmentHits = VertexSlot::capacity + SegmentSpill::capacity;

    struct Step : Reconnection {
        fp::WeightProduct segment;
        uint32_t cameraSlabs = kInvalidIndex, cameraMember = kInvalidIndex;
        // Secondary segments: a nonnegative value denotes a cached chain of
        // layers ending at a mesh (zero) or a selected surfel (positive).
        float selectedProbability = 0.f, selectedRatio = 1.f;
        VertexSlot* slot = nullptr;
        SegmentSpill* spill = nullptr;
        uint32_t spillOffset = 0, nullEnds = 0;
        uint32_t nullCount = 0, selectedCount = 1, selectedMember = 0;

        SegmentHit& segmentHit(uint32_t i) const {
            return i < VertexSlot::capacity ? slot->hits[i] : spill->hits[spillOffset + i - VertexSlot::capacity];
        }
        uint32_t nextSpillOffset() const {
            if (selectedProbability < 0.f) return spillOffset;
            const uint32_t count = nullCount + selectedCount - 1u;
            return spillOffset + (count > VertexSlot::capacity ? count - VertexSlot::capacity : 0u);
        }
        float3 source{}, directLighting{}, continuation{};
        uint32_t incomingMediumCount = 0;
        float roulette = 1.f, emissionWeight = 0.f;
        bool hasScatter = false, terminal = false, retryCamera = false;
        bool gatherVisible = false, cameraEmission = false;
        float3 gatherPosition{}, gatherShadowNormal{};
        ShadingAdjoint gatherBar;
        Scatter scatter;
    };

    struct SampledFootprint {
        const LocalSurfelLayerHit& hit;
        uint32_t instance;
        float weightOverPdf = 0.f, derivativeOverPdf = 0.f;
    };

    inline bool fixedIncidentDirection(const GradientSink& sink, const PathTracerSettings& settings,
                                       const Vertex& endpoint, const Reconnection* parent) {
        return parent && !parent->delta && !endpoint.mesh && !sink.scene.points[endpoint.primitive].isEmissive()
               && settings.adjointShadowFootprintSamples == 0u;
    }

    inline Point surfacePoint(const GPUSceneBuffers& scene, const Vertex& v) {
        if (!v.mesh)
            return scene.points[v.primitive];
        Point p;
        p.alpha_r = 1.f;
        p.albedo = scene.materials[scene.instances[v.instance].materialIndex].baseColor;
        return p;
    }
    inline Material materialAt(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                               const Step& s) {
        return Material(surfacePoint(scene, s.hit),
                        s.hit.mesh ? SurfelBrdfKind::Lambertian : settings.surfelBrdfKind,
                        s.shading(), -s.ray.direction, s.eta);
    }
    inline fp::DiffuseGuide guideAt(const PathTracerSettings& settings, const PlanarLightGuide& lights,
                                    const Step& s, const Material& m, uint32_t depth) {
        if (settings.surfelBrdfKind == SurfelBrdfKind::Ggx && settings.pathLightSamples &&
            depth + 1 < settings.pathBounces && m.opaque * (1.f - m.opaqueSpec) > 0.f)
            return fp::reflectedLightDirections(lights, s.hit.position, m.n);
        return {};
    }

    template <bool withRims>
    inline float3 pathDirect(const GradientSink& sink, const PathTracerSettings& settings, const Step& s,
                             const Material& m, const fp::DiffuseGuide& guide, rng::Xorshift128& rng,
                             bool differentiate, float3 barValue, ShadingAdjoint& bar) {
        float3 sum{};
        if (!sink.scene.lightCount)
            return sum;
        for (uint32_t k = 0; k < settings.pathLightSamples; ++k) {
            const uint32_t index = fp::chooseLight(sink.scene, rng.nextFloat());
            const auto light = sampleAreaLightByIndex(sink.scene, settings, index, rng);
            const float inv = 1.f / (settings.pathLightSamples * fp::selectPdf(sink.scene, index));
            sum += directConnection(sink, settings, s.hit, m, s.hit.position, s.geometric(), s.offset,
                                    index, light, inv, guide, true, differentiate, barValue, bar);
            if (withRims && differentiate && sink.sampleRims) {
                rng::Xorshift128 shadowRng(rng::hashCombine64(
                    (uint64_t(rng.stateX) << 32) | rng.stateY, (uint64_t(rng.stateZ) << 32) | rng.stateW));
                shadowRimAdjoint(sink, settings, m, s.hit.position, s.geometric(), s.offset, index, inv, guide,
                                 true, barValue, shadowRng, bar.position, bar.shadowNormal);
            }
        }
        return sum;
    }

    enum class CameraResult { Hit, Miss, Continue };

    inline CameraResult selectCameraPrefix(const GradientSink& sink, const PathTracerSettings& settings,
                                           rng::Xorshift128& rng, Step& s) {
        uint32_t index = sink.primaryHits.instances[sink.pixel];
        if (index == kInvalidIndex) return CameraResult::Miss;
        if (index == PrimaryHitRecord::resumeTraversal) return CameraResult::Continue;
        // Commit only a completed prefix. A truncated cache restarts ordinary traversal with
        // the original RNG and weight product, preserving the exact continuation state.
        auto sample = rng;
        auto segment = s.segment;
        const uint32_t limit = rendererDebugMaxSplatEventsPerRay(settings);
        for (uint32_t visits = 0; visits < limit; ++visits) {
            const auto* record = sink.primaryHits.records + index;
            const auto& header = record->payload.slab;
            if (header.instance == kInvalidIndex) return CameraResult::Miss;
            if (header.instance == PrimaryHitRecord::resumeTraversal) return CameraResult::Continue;
            if (header.count == PrimaryHitRecord::meshTag) {
                const auto& mesh = record->payload.mesh;
                s.hit.mesh = true;
                s.hit.instance = mesh.instance;
                s.hit.primitive = mesh.primitive;
                s.hit.position = {mesh.px, mesh.py, mesh.pz};
                s.hit.normal = {mesh.nx, mesh.ny, mesh.nz};
                s.segment = segment;
                s.cameraSlabs = visits;
                s.cameraMember = kInvalidIndex;
                rng = sample;
                return CameraResult::Hit;
            }
            float u = sample.nextFloat();
            const float uniform = supportMix / float(header.count + 1u);
            for (uint32_t j = 0; j < header.count; ++j) {
                const auto& member = record[j + 1].payload.member;
                const float probability = (1.f - supportMix) * member.weight + uniform;
                if (u < probability) {
                    segment.multiply(member.weight / probability);
                    s.hit = surfelVertex(sink.scene, unpackCameraMember(member), header.instance);
                    if (settings.ggxSlabShadingNormal && header.count > 1)
                        s.slabSum = fp::slabNormalSum(sink.scene, readCameraSlab(record), header.instance,
                                                     s.hit.primitive, -s.ray.direction);
                    s.segment = segment;
                    s.cameraSlabs = visits + 1;
                    s.cameraMember = j;
                    rng = sample;
                    return CameraResult::Hit;
                }
                u -= probability;
            }
            segment.multiply(header.transmission / ((1.f - supportMix) * header.transmission + uniform));
            index += 1 + header.count;
        }
        return CameraResult::Miss;
    }

    template <bool staged = false, bool cachedCamera = false>
    inline bool selectHit(const GradientSink& sink, const PathTracerSettings& settings, rng::Xorshift128& rng, Step& s,
                          bool primaryGather, SampledFootprint* footprint = nullptr) {
        static_assert(!cachedCamera || staged);
        if (s.ray.cameraRay && (cachedCamera || (sink.primaryHits.instances && !primaryGather && !footprint && !s.terminal))) {
            const auto result = selectCameraPrefix(sink, settings, rng, s);
            if constexpr (cachedCamera) {
                s.retryCamera = result == CameraResult::Continue;
                return result == CameraResult::Hit;
            }
            if (result != CameraResult::Continue) return result == CameraResult::Hit;
        }
        const auto layerVisit = [&]<class Layer>(const Layer& layer, uint32_t instance) {
            const auto c = sampleLayer(layer, rng, s.terminal);
            const float ratio = c.weight / c.probability;
            if (s.selectedProbability >= 0.f) {
                if (layer.hitCount == 1u && c.member == 0u) {
                    s.selectedProbability = c.probability;
                    s.selectedRatio = ratio;
                } else if (staged && s.slot && layer.hitCount &&
                           s.spillOffset + s.nullCount + layer.hitCount <= maxSegmentHits + (c.member != kInvalidIndex)) {
                    uint32_t write = s.nullCount;
                    for (uint32_t j = 0; j < layer.hitCount; ++j) {
                        if (j == c.member) continue;
                        const auto& h = layer.hits[j];
                        const auto x = h.position();
                        s.segmentHit(write++) = {h.primitiveIndex, x.x(), x.y(), x.z(), h.uv().x(),
                                                h.uv().y(), h.alphaGeom, c.probability, ratio};
                    }
                    if (c.member != kInvalidIndex) {
                        s.selectedCount = layer.hitCount;
                        s.selectedMember = c.member;
                        s.selectedProbability = c.probability;
                        s.selectedRatio = ratio;
                    } else {
                        // Null derivatives include only neighbors in this slab.
                        s.nullEnds |= 1u << (write - 1u);
                        s.nullCount = write;
                    }
                } else {
                    // An incomplete cache always replays the entire segment.
                    s.selectedProbability = -1.f;
                }
            }
            s.segment.multiply(ratio);
            if constexpr (std::is_same_v<Layer, PointCloudLocalLayer>) {
                if (footprint && footprint->instance == instance) {
                    const float slope = slidingMemberDerivative(layer, c.member, footprint->hit.primitiveIndex);
                    if (slope != 0.f) {
                        footprint->weightOverPdf = c.weight / c.probability;
                        footprint->derivativeOverPdf = slope / c.probability;
                    }
                }
            }
            if (c.member == kInvalidIndex) return false;
            s.hit = surfelVertex(sink.scene, layer.hits[c.member], instance);
            if (settings.ggxSlabShadingNormal && !s.terminal)
                s.slabSum = fp::slabNormalSum(sink.scene, layer, instance, s.hit.primitive, -s.ray.direction);
            if constexpr (std::is_same_v<Layer, PointCloudLocalLayer>) {
                // A zero null-event weight still has an opacity derivative. The
                // light behind it is the suffix multiplying that derivative.
                s.gatherVisible = primaryGather;
                if (s.gatherVisible) {
                    s.cameraEmission = layer.hits[c.member].emitterFrontFacing;
                    s.gatherPosition = s.hit.position;
                    if (settings.rendererDebugShareLocalLayerDirectLighting) {
                        const auto consensus = computePointCloudLocalLayerConsensus(
                            layer, s.ray, sink.scene, &sink.scene.transforms[s.hit.transform]);
                        s.gatherPosition = consensus.valid ? consensus.pointW : layer.hits[0].position();
                        s.gatherShadowNormal = layer.referenceNormalW;
                    }
                }
            }
            return true;
        };
        const auto meshVisit = [&](const WorldHit& world) {
            s.gatherVisible = primaryGather;
            s.gatherPosition = world.hitPositionW;
            s.cameraEmission = s.gatherVisible && (sink.scene.instances[world.instanceIndex].twoSided ||
                                                   dot(world.geometricNormalW, -s.ray.direction) > 0.f);
            s.hit.mesh = true;
            s.hit.position = world.hitPositionW;
            s.hit.normal = world.geometricNormalW;
            s.hit.primitive = world.primitiveIndex;
            s.hit.instance = world.instanceIndex;
        };
        if constexpr (staged) {
            if (cachedCamera || (!s.ray.cameraRay && !footprint && fp::canBatchTransport(sink.scene, settings)))
                return fp::walkLayers<false, false, true>(sink.scene, settings, s.ray, layerVisit, meshVisit, nullptr,
                                                          kInvalidIndex, {}, sink.pixel, s.terminal);
        }
        return fp::walkLayers<false>(
            sink.scene, settings, s.ray, layerVisit, meshVisit, footprint ? &footprint->hit : nullptr,
            footprint ? footprint->instance : kInvalidIndex, s.ray.cameraRay ? sink.primaryHits : PrimaryHitCache{},
            sink.pixel, s.terminal && !footprint);
    }

    // A selected member in a multi-member slab uses the same canonical quadrature
    // and normalization column; only the contiguous alpha vector needs unpacking.
    [[gnu::noinline]] inline void compactSelectedLayerAdjoint(const GradientSink& sink,
                const PrimaryHitRecord* record, uint32_t chosen, float factor, const Ray& ray,
                float distance, float3& start, float3& end) {
        const auto& header = record->payload.slab;
        float alpha[kMaxLocalSurfelHits], column[kMaxLocalSurfelHits];
        for (uint32_t i = 0; i < header.count; ++i) alpha[i] = record[i + 1].payload.member.alphaEff;
        const auto norm = computeSlabWeightNormalization(alpha, header.count);
        for (uint32_t i = 0; i < header.count; ++i) {
            computeNormalizedSlabWeightDerivativeColumn(alpha, header.count, i, norm, column);
            const float bar = factor * column[chosen];
            if (bar == 0.f) continue;
            const auto hit = unpackCameraMember(record[i + 1].payload.member);
            footprintAdjoint(sink, surfelVertex(sink.scene, hit, header.instance), bar, false,
                             ray.origin, ray.direction, distance, start, end, true, false);
        }
    }

    inline void compactSegmentAdjoint(const GradientSink& sink, const Step& s, float barWeight,
                                      float distance, float3& start, float3& end) {
        uint32_t index = sink.primaryHits.instances[sink.pixel];
        for (uint32_t visit = 0; visit < s.cameraSlabs; ++visit) {
            const auto* record = sink.primaryHits.records + index;
            const auto& header = record->payload.slab;
            // Every earlier choice was a null event. The last choice, including the
            // null preceding an opaque mesh, was saved by the original sampled hit.
            const uint32_t chosen = visit + 1 == s.cameraSlabs ? s.cameraMember : kInvalidIndex;
            const float weight = chosen == kInvalidIndex ? header.transmission : record[chosen + 1].payload.member.weight;
            const float probability = (1.f - supportMix) * weight + supportMix / float(header.count + 1u);
            const float factor = barWeight * s.segment.excluding(weight / probability) / probability;
            if (factor != 0.f) {
                if (chosen != kInvalidIndex && header.count > 1) {
                    compactSelectedLayerAdjoint(sink, record, chosen, factor, s.ray, distance, start, end);
                } else {
                    for (uint32_t i = 0; i < header.count; ++i) {
                        float slope = 1.f;
                        if (chosen == kInvalidIndex) {
                            slope = -1.f;
                            for (uint32_t j = 0; j < header.count; ++j)
                                if (i != j) slope *= 1.f - record[j + 1].payload.member.alphaEff;
                        }
                        const float bar = factor * slope;
                        if (bar == 0.f) continue;
                        const auto hit = unpackCameraMember(record[i + 1].payload.member);
                        footprintAdjoint(sink, surfelVertex(sink.scene, hit, header.instance), bar, false,
                                         s.ray.origin, s.ray.direction, distance, start, end, true, false);
                    }
                }
            }
            index += 1 + header.count;
        }
    }

    // Rebuild just the alpha vector in original slab order, using the exact
    // profile returned by intersection. Keep the native quadrature and VJP.
    [[gnu::noinline]] inline void cachedSelectedAdjoint(const GradientSink& sink, const Step& s,
                                                        float factor, bool fixedUV, float distance,
                                                        float3& start, float3& end, bool separateRim) {
        constexpr uint32_t maxMembers = maxSegmentHits + 1;
        float alpha[maxMembers], column[maxMembers];
        const auto neighbor = [&](uint32_t j) -> const SegmentHit& {
            return s.segmentHit(s.nullCount + j - (j > s.selectedMember));
        };
        for (uint32_t j = 0; j < s.selectedCount; ++j) {
            const bool endpoint = j == s.selectedMember;
            const auto primitive = endpoint ? s.hit.primitive : neighbor(j).primitive;
            const float profile = endpoint ? s.hit.profile : neighbor(j).profile;
            alpha[j] = sycl::clamp(sink.scene.points[primitive].opacity * profile, 0.f, 1.f);
        }
        const auto norm = computeSlabWeightNormalization(alpha, s.selectedCount);
        for (uint32_t j = 0; j < s.selectedCount; ++j) {
            computeNormalizedSlabWeightDerivativeColumn(alpha, s.selectedCount, j, norm, column);
            const bool endpoint = j == s.selectedMember;
            const auto vertex = endpoint ? s.hit : surfelVertex(sink.scene, neighbor(j).hit(), s.hit.instance);
            footprintAdjoint(sink, vertex, factor * column[s.selectedMember], fixedUV && endpoint,
                             s.ray.origin, s.ray.direction, distance, start, end, false, separateRim);
        }
    }

    inline void segmentAdjoint(const GradientSink& sink, const PathTracerSettings& settings, const Step& s,
                               bool fixedUV, uint64_t seed, float barWeight, float3& barOrigin,
                               float3& barEnd, bool cameraSegment, bool separateRim) {
        const bool shared =
            s.gatherVisible && !s.hit.mesh && settings.rendererDebugShareLocalLayerDirectLighting;
        if (!shared && barWeight == 0.f)
            return;
        if (!cameraSegment && s.selectedProbability >= 0.f) {
            const float distance = length(s.hit.position - s.ray.origin);
            // Only a selected endpoint can have fixed UVs. Keep traversal
            // order and the full zero-factor rule.
            for (uint32_t first = 0; first < s.nullCount;) {
                const uint32_t end = first + 1u + sycl::ctz(s.nullEnds >> first);
                const auto& head = s.segmentHit(first);
                const float factor = barWeight * s.segment.excluding(head.ratio) / head.probability;
                if (factor != 0.f) {
                    for (uint32_t j = first; j < end; ++j) {
                        float slope = -1.f;
                        for (uint32_t k = first; k < end; ++k) {
                            if (k == j) continue;
                            const auto& other = s.segmentHit(k);
                            slope *= 1.f - sycl::clamp(sink.scene.points[other.primitive].opacity * other.profile,
                                                       0.f, 1.f);
                        }
                        const auto& h = s.segmentHit(j);
                        footprintAdjoint(sink, surfelVertex(sink.scene, h.hit(), sink.scene.soleCloudInstance),
                                         factor * slope, false, s.ray.origin, s.ray.direction, distance,
                                         barOrigin, barEnd, false, separateRim);
                    }
                }
                first = end;
            }
            if (s.selectedProbability > 0.f) {
                const float others = s.nullCount ? s.segment.excluding(s.selectedRatio) : 1.f;
                const float factor = barWeight * others / s.selectedProbability;
                if (s.selectedCount == 1)
                    footprintAdjoint(sink, s.hit, factor, fixedUV, s.ray.origin, s.ray.direction, distance,
                                     barOrigin, barEnd, false, separateRim);
                else if (factor != 0.f)
                    cachedSelectedAdjoint(sink, s, factor, fixedUV, distance, barOrigin, barEnd, separateRim);
            }
            return;
        }
        const float distance = length(s.hit.position - s.ray.origin);
        if (cameraSegment && s.cameraSlabs != kInvalidIndex && !fixedUV && !separateRim && !shared) {
            compactSegmentAdjoint(sink, s, barWeight, distance, barOrigin, barEnd);
            return;
        }
        rng::Xorshift128 rng(seed);
        fp::walkLayers<false>(
            sink.scene, settings, s.ray,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                const auto c = sampleLayer(layer, rng, s.terminal);
                const float factor = barWeight * s.segment.excluding(c.weight / c.probability) / c.probability;
                if (factor != 0.f) {
                    layerAdjoint(sink, layer, instance, c.member, factor, fixedUV, s.ray, distance, barOrigin,
                                 barEnd, cameraSegment, separateRim);
                }
                if (shared && c.member != kInvalidIndex)
                    sharedGatherAdjoint(sink, s.ray, layer, instance, s.gatherBar.position,
                                        s.gatherBar.shadowNormal);
                return c.member != kInvalidIndex;
            },
            [](const WorldHit&) {}, nullptr, kInvalidIndex,
            cameraSegment && s.ray.cameraRay ? sink.primaryHits : PrimaryHitCache{}, sink.pixel);
    }

    inline float deltaFallbackShare(const Material& m) {
        return m.smoothGlass() && m.point.alpha_t * (1.f - m.point.diffuseTransmission) > 0.f ? .5f : 0.f;
    }

    // Detach the proposal on direction AND medium transition. Half of the
    // auxiliary mass on a smooth dielectric is reserved for its atomic events.
    // The original marginal directional PDF still sets the two primal MIS weights.
    inline Scatter sampleContinuation(const Material& m, rng::Xorshift128& rng,
                                      const fp::DiffuseGuide& guide) {
        if (m.idealConductor()) return fp::sampleConductor(m);
        const float deltaShare = deltaFallbackShare(m);
        const bool twoMedia = !m.smoothGlass() && m.point.alpha_t * (1.f - m.point.diffuseTransmission) > 0.f;
        Scatter s;
        if (rng.nextFloat() < supportMix) {
            if (deltaShare > 0.f && rng.nextFloat() < deltaShare) {
                s = fp::sampleDielectric(m, m.n, rng);
            } else {
                const float z = 2.f * rng.nextFloat() - 1.f, phi = 2.f * M_PIf * rng.nextFloat();
                const float r = sycl::sqrt(sycl::fmax(0.f, 1.f - z * z));
                s.wi = float3{r * sycl::cos(phi), r * sycl::sin(phi), z};
                s.refracted = twoMedia && dot(s.wi, m.n) < 0.f && rng.nextFloat() < .5f;
            }
        } else {
            s = fp::sample<false>(m, rng, guide);
        }
        if (dot(s.wi, s.wi) < .5f)
            return {};
        if (s.delta) {
            const float proposal = (1.f - supportMix) * m.glass + supportMix * deltaShare;
            s.weight *= m.glass / proposal;
            return s;
        }
        const float cosine = dot(s.wi, m.n);
        const auto marginal = fp::evaluate(m, s.wi, guide);
        const auto bsdf = fp::eventDensity(m, s.wi, guide, s.refracted, marginal);
        const float labelProbability = twoMedia && cosine < 0.f ? .5f : 1.f;
        s.pdf = (1.f - supportMix) * bsdf.pdf +
                supportMix * (1.f - deltaShare) * labelProbability / (4.f * M_PIf);
        s.weight = bsdf.f * (sycl::fabs(cosine) / s.pdf);
        s.marginalPdf = marginal.pdf;
        s.guideShare = (1.f - supportMix) * bsdf.guidePdf / s.pdf;
        return s;
    }

    // The hybrid primal composites all camera layers. Sampling one member with
    // w/q gives the same expectation and lets its suffix be replayed as one path.
    template <bool withRims>
    inline float3 gatheredLighting(const GradientSink& sink, const PathTracerSettings& settings, Step& s,
                                   uint32_t sample, bool differentiate, float3 barValue) {
        auto point = surfacePoint(sink.scene, s.hit);
        const auto kind = s.hit.mesh ? SurfelBrdfKind::Lambertian : settings.surfelBrdfKind;
        if ((settings.integratorKind == IntegratorKind::hybrid && !s.hit.mesh && traceHybridPrimaryLighting(settings, point, kind)) ||
            (s.hit.mesh &&
             sink.scene.materials[sink.scene.instances[s.hit.instance].materialIndex].isEmissive()))
            return {};
        // Primary gather evaluates the opaque BSDF of each eligible member.
        point.alpha_t = 0.f;
        const auto n = s.normalSign * s.hit.normal;
        const Material m(point, kind, n, -s.ray.direction, 1.f);
        const auto shadowNormal =
            !s.hit.mesh && settings.rendererDebugShareLocalLayerDirectLighting ? s.gatherShadowNormal : n;
        const float eps = rendererDebugLocalLayerDepthEpsilon(settings);
        float3 sum{};
        for (uint32_t l = 0; l < sink.scene.lightCount; ++l) {
            rng::Xorshift128 shadowRng(rng::makeSeed(settings.seed, sink.pixel, l, rng::kStreamShadowRim,
                                                     sample));
            for (uint32_t j = 0; j < settings.emitterSamples; ++j) {
                const auto light = sampleDirectEmitterPass(sink.scene, settings, sink.pixel, l, j,
                                                           sample);
                sum += directConnection(
                    sink, settings, s.hit, m, s.gatherPosition, shadowNormal, eps, l, light,
                    1.f / settings.emitterSamples, {}, false, differentiate, barValue, s.gatherBar);
                if (withRims && differentiate && sink.sampleRims)
                    shadowRimAdjoint(sink, settings, m, s.gatherPosition, shadowNormal, eps, l,
                                     1.f / settings.emitterSamples, {}, false, barValue, shadowRng,
                                     s.gatherBar.position, s.gatherBar.shadowNormal);
            }
        }
        return sum;
    }

    // These are the zero-support tests of a sampled MIS light connection.
    inline bool contributesDirect(const GradientSink& sink, const Material& m, const Step& s, uint32_t index,
                                  const AreaLightSample& light) {
        if (!light.valid || !(light.pdfArea > 0.f))
            return false;
        const float side = dot(m.n, light.positionW - s.hit.position) < 0.f ? -1.f : 1.f;
        if (s.slabSum != float3{} && side * dot(s.geometric(), light.positionW - s.hit.position) <= 0.f)
            return false;
        const auto start = s.hit.position + (side * s.offset) * s.geometric();
        const auto delta = light.positionW - start;
        const float r2 = dot(delta, delta);
        if (r2 <= 0.f)
            return false;
        const auto wi = delta / sycl::sqrt(r2);
        const auto ci = dot(m.n, wi);
        return light.cosine(-wi) > 0.f && ci * side > 0.f &&
               !skipOpaqueBackside(sink, m, ci, sink.scene.lights[index].lightType == LightType::Surfel);
    }

    struct ShadowDraw {
        AreaLightSample light;
        float3 barValue;
        uint32_t index = kInvalidIndex;
        float inversePdf;
    };
    struct ShadowResult {
        float3 source, position, normal, outgoing, shadowNormal;
    };
    // One deterministic replay step. A hit can end at an emitter, roulette
    // termination, or the prescribed forward depth without scattering again.
    // A material-chart suffix estimates radiance only. Keep its GPU call stack
    // free of the shadow adjoint and its traversal workspaces.
    template <bool allowAdjoint = true, bool skipPrimaryGather = false, bool deferShadow = false,
              bool directOnly = false, bool withRims = allowAdjoint && !skipPrimaryGather, bool cachedCamera = false>
    [[gnu::noinline]] inline bool advanceReplay(const GradientSink& sink, const PathTracerSettings& settings,
                                                const PlanarLightGuide& lights, uint32_t sample, uint32_t depth,
                                                bool previousDelta, ForwardPathRay& path, Step& s, bool differentiate,
                                                float3 prefix = {}, SampledFootprint* footprint = nullptr,
                                                ShadowDraw* ticket = nullptr) {
        s.ray = path.ray;
        s.incomingMediumCount = path.mediumCount;
        s.terminal = depth == settings.pathBounces;
        rng::Xorshift128 rng(traversalSeed(settings.seed, sink.pixel, depth, sample));
        const bool primaryGather = directOnly ||
            (!skipPrimaryGather && depth == 0 && settings.integratorKind != IntegratorKind::pathTracing);
        if (!selectHit<deferShadow, cachedCamera>(sink, settings, rng, s, primaryGather, footprint))
            return false;
        s.normalSign = dot(s.hit.normal, -s.ray.direction) >= 0.f ? 1.f : -1.f;
        if (settings.includesScatteringOrder(depth) && (path.includeHitEmission || (s.gatherVisible && s.cameraEmission))) {
            s.emissionWeight =
                fp::emissionMisWeight(sink.scene, settings, s.hit, path, depth && !previousDelta);
            if (s.emissionWeight > 0.f)
                s.source = s.emissionWeight *
                           (s.hit.mesh ? meshEmitterRadiance(sink.scene, sink.scene.instances[s.hit.instance])
                                       : projectEmission(settings.emitterResponse,
                                                         sink.scene.points[s.hit.primitive].emission));
        }
        const bool localGradient = allowAdjoint && differentiate && depth < settings.maxAdjointBounces;
        const auto barOutput = prefix * s.segment.value();
        if (!skipPrimaryGather && s.gatherVisible && settings.includesScatteringOrder(1u)) {
            s.directLighting = gatheredLighting<withRims>(sink, settings, s, sample, localGradient, barOutput);
            s.source += s.directLighting;
            if (localGradient) {
                s.bar.normal += s.normalSign * s.gatherBar.normal;
                if (!settings.rendererDebugShareLocalLayerDirectLighting || s.hit.mesh) {
                    s.bar.position += s.gatherBar.position;
                    s.bar.normal += s.normalSign * s.gatherBar.shadowNormal;
                }
            }
        }
        s.roulette = path.nextScatterWeight;
        if constexpr (directOnly)
            return true;
        if (settings.integratorKind == IntegratorKind::direct || s.terminal || s.roulette == 0.f ||
            (s.hit.mesh &&
             sink.scene.materials[sink.scene.instances[s.hit.instance].materialIndex].isEmissive()))
            return true;
        const auto point = surfacePoint(sink.scene, s.hit);
        const bool front = s.normalSign > 0.f;
        const float current =
            path.mediumCount ? path.mediumIor[path.mediumCount - 1] : (front ? 1.f : point.ior);
        const float next =
            front ? point.ior : (path.mediumCount > 1 ? path.mediumIor[path.mediumCount - 2] : 1.f);
        s.eta = next / current;
        const auto m = materialAt(sink.scene, settings, s);
        const auto guide = guideAt(settings, lights, s, m, depth);
        const bool gathered = primaryGather && !traceHybridPrimaryLighting(settings, point, m.kind);
        if (gathered && settings.pathBounces == 1u)
            return true;
        s.offset = m.rayOffset(s.hit.mesh, rendererDebugLocalLayerDepthEpsilon(settings));
        if (!gathered && !m.idealConductor()) {
            if constexpr (deferShadow) {
                if (sink.scene.lightCount) {
                    const uint32_t index = fp::chooseLight(sink.scene, rng.nextFloat());
                    const auto light = sampleAreaLightByIndex(sink.scene, settings, index, rng);
                    if (settings.includesScatteringOrder(depth + 1u) &&
                        contributesDirect(sink, m, s, index, light)) {
                        ticket->light = light;
                        ticket->index = index;
                        ticket->inversePdf = 1.f / (settings.pathLightSamples * fp::selectPdf(sink.scene, index));
                        ticket->barValue = barOutput * s.roulette;
                    }
                }
            } else {
                ShadingAdjoint direct;
                const bool retain = settings.includesScatteringOrder(depth + 1u);
                const auto light =
                    s.roulette * pathDirect<withRims>(sink, settings, s, m, guide, rng, localGradient && retain,
                                                     barOutput * s.roulette, direct);
                if (retain) {
                    s.source += light;
                    s.directLighting += light;
                }
                if (localGradient && retain) {
                    s.bar.position += direct.position;
                    s.addShading(direct.normal);
                    s.bar.normal += s.normalSign * direct.shadowNormal;
                    s.barRayDirection -= direct.outgoing;
                }
            }
        }
        s.scatter = sampleContinuation(m, rng, guide);
        if (dot(s.scatter.wi, s.scatter.wi) < .5f ||
            (s.slabSum != float3{} && dot(s.scatter.wi, s.geometric()) * dot(s.scatter.wi, m.n) <= 0.f))
            return true;
        s.hasScatter = true;
        s.continuation = s.roulette * s.scatter.weight;
        const float segment = s.segment.value();
        path.throughput *= segment * s.continuation;
        if (s.scatter.refracted) {
            if (front)
                path.mediumIor[path.mediumCount++] = next;
            else if (path.mediumCount)
                --path.mediumCount;
            path.rouletteEtaScale *= s.eta * s.eta;
        }
        path.nextScatterWeight = 1.f;
        if (depth + 1 >= settings.pathRouletteStart && depth + 1 < settings.pathBounces) {
            const float survival =
                s.scatter.guideShare +
                (1.f - s.scatter.guideShare) *
                    sycl::clamp(fp::peak(path.throughput) * path.rouletteEtaScale, .05f, .98f);
            path.nextScatterWeight = rng.nextFloat() < survival ? 1.f / survival : 0.f;
        }
        path.includeHitEmission = !gathered;
        path.previousPdf = s.scatter.marginalPdf;
        path.ray = {s.hit.position + (dot(s.geometric(), s.scatter.wi) > 0.f ? s.offset : -s.offset) * s.geometric(),
                    normalize(s.scatter.wi)};
        path.previousVertex = path.ray.origin;
        return true;
    }

    struct RadianceReplay {
        double value[3]{}, error[3]{}, throughput[3]{1., 1., 1.};
        uint32_t lastSource[3]{}, endDepth = 0;

        // Accumulate with unit local throughput; the actual camera throughput
        // stays in ForwardPathRay for roulette, even after a black factor.
        void accumulate(const Step& s, uint32_t depth) {
            endDepth = depth + 1;
            for (int c = 0; c < 3; ++c) {
                if (s.source[c] != 0.f)
                    lastSource[c] = depth;
                throughput[c] *= s.segment.value();
                const double contribution = throughput[c] * s.source[c];
                value[c] += contribution;
                error[c] += sycl::fabs(contribution);
                throughput[c] *= s.continuation[c];
            }
        }

        void finish() {
            for (auto& bound : error)
                bound *= 128. * std::numeric_limits<double>::epsilon();
        }

        // L_before = segment * (source + continuation * L_incident).
        // A singular factor or inaccurate subtraction requests a suffix retrace.
        bool recoverIncident(const Step& s, uint32_t depth) {
            const double segment = s.segment.value();
            for (int c = 0; c < 3; ++c) {
                if (lastSource[c] <= depth) {
                    value[c] = error[c] = 0.;
                    continue;
                }
                const double continuation = s.continuation[c];
                if (segment == 0. || continuation == 0.)
                    return false;
                const double outgoing = value[c] / segment;
                const double indirect = outgoing - s.source[c];
                const double bound = error[c] / segment + 4. * std::numeric_limits<double>::epsilon() *
                                                              (sycl::fabs(outgoing) + sycl::fabs(s.source[c]));
                if (!(bound <= 1.e-7 * sycl::fabs(indirect)) || !sycl::isfinite(indirect))
                    return false;
                value[c] = indirect / continuation;
                error[c] = bound / sycl::fabs(continuation);
            }
            return true;
        }
        float3 rgb() const { return {float(value[0]), float(value[1]), float(value[2])}; }
    };

    inline void addRayOriginAdjoint(Reconnection& parent, float3 direction, float3 barOrigin) {
        parent.bar.position += barOrigin;
        const float side = dot(parent.hit.normal, direction) > 0.f ? 1.f : -1.f;
        parent.bar.normal += (side * parent.offset) * barOrigin;
    }

    // Sample the continuous direction on the differentiated blocker's chart.
    // The usual replay supplies outgoing radiance at the sampled material
    // endpoint, including light that needs additional scattering vertices.
    [[gnu::noinline]] inline void continuationRimAdjoint(
        const GradientSink& sink, const PathTracerSettings& settings, const PlanarLightGuide& lights,
        Step& parent, const ForwardPathRay& afterParent, uint32_t sample, uint32_t depth, float3 prefix) {
        if (!sink.sampleRims || parent.offset == 0.f || prefix == float3{})
            return;
        const auto m = materialAt(sink.scene, settings, parent);
        if (m.idealConductor()) return;
        const bool roughGlass = m.glass > 0.f && !m.smoothGlass();
        if (m.opaque == 0.f && m.thin == 0.f && !roughGlass)
            return;
        const auto guide = guideAt(settings, lights, parent, m, depth);
        const bool gathered = depth == 0 && settings.integratorKind == IntegratorKind::hybrid &&
                              !traceHybridPrimaryLighting(settings, m.point, m.kind);
        const int lastSide = m.thin > 0.f || roughGlass ? -1 : 1;
        rng::Xorshift128 rng(rng::makeSeed(settings.seed, sink.pixel, depth, rng::kStreamContinuationRim, sample));
        for (int side = 1; side >= lastSide; side -= 2) {
            const auto start = parent.hit.position + (float(side) * parent.offset) * parent.geometric();
            for (uint32_t j = 0; j < settings.adjointShadowFootprintSamples; ++j) {
                const auto draw = sampleSlidingFootprint(sink.scene, start, rng);
                if (draw.weight == 0.)
                    continue;
                const float cosine = dot(m.n, draw.ray.direction);
                if (side * cosine <= 0.f || side * dot(parent.geometric(), draw.ray.direction) <= 0.f)
                    continue;
                const bool twoLabels = side < 0 && roughGlass && m.thin > 0.f;
                const bool refracted = side < 0 && roughGlass && (!twoLabels || rng.nextFloat() < .5f);
                const auto marginal = fp::evaluate(m, draw.ray.direction, guide);
                const auto event = fp::eventDensity(m, draw.ray.direction, guide, refracted, marginal);
                const auto barRadiance = prefix * event.f * (sycl::fabs(cosine) * (twoLabels ? 2.f : 1.f));
                if (barRadiance == float3{})
                    continue;

                // Restart the conditional suffix in the actual medium. Its
                // roulette can use unit local throughput; its expectation is unchanged.
                auto path = afterParent;
                path.ray = draw.ray;
                path.mediumCount = parent.incomingMediumCount;
                if (refracted) {
                    if (parent.normalSign > 0.f)
                        path.mediumIor[path.mediumCount++] = m.point.ior;
                    else if (path.mediumCount)
                        --path.mediumCount;
                }
                path.previousVertex = start;
                path.previousPdf = marginal.pdf;
                path.includeHitEmission = !gathered;
                path.throughput = float3{1.f};
                path.rouletteEtaScale = refracted ? parent.eta * parent.eta : 1.f;
                path.nextScatterWeight = 1.f;
                SampledFootprint footprint{draw.hit, draw.instance};
                Step first;
                const uint32_t suffixSample = rng.nextUint();
                // Both suffix calls begin after the camera vertex. Excluding
                // the primary light gather here avoids two inlined BVH walks.
                if (!advanceReplay<false, true>(sink, settings, lights, suffixSample, depth + 1u, false, path,
                                          first, false, {}, &footprint) || footprint.derivativeOverPdf == 0.f)
                    continue;
                const float dWeight = first.segment.excluding(footprint.weightOverPdf) * footprint.derivativeOverPdf;
                if (dWeight == 0.f)
                    continue;
                auto outgoing = first.source;
                if (first.emissionWeight > 0.f && settings.pathLightSamples && !gathered) {
                    const auto light = first.hit.mesh ? sink.scene.instances[first.hit.instance].firstLight
                                                      : fp::surfelLightIndex(sink.scene, first.hit);
                    if (light != kInvalidIndex && fp::selectPdf(sink.scene, light) > 0.f)
                        outgoing = first.directLighting; // direct emitter hit is integrated with NEE already
                }
                double radiance[3] = {outgoing.x(), outgoing.y(), outgoing.z()};
                double throughput[3] = {first.continuation.x(), first.continuation.y(), first.continuation.z()};
                bool delta = first.scatter.delta;
                for (uint32_t d = depth + 2; d <= settings.pathBounces && first.hasScatter; ++d) {
                    Step next;
                    if (!advanceReplay<false, true>(sink, settings, lights, suffixSample, d, delta, path, next, false))
                        break;
                    for (int c = 0; c < 3; ++c) {
                        throughput[c] *= next.segment.value();
                        radiance[c] += throughput[c] * next.source[c];
                        throughput[c] *= next.continuation[c];
                    }
                    if (!next.hasScatter || (throughput[0] == 0. && throughput[1] == 0. && throughput[2] == 0.))
                        break;
                    delta = next.scatter.delta;
                }
                const double contraction = barRadiance.x()*radiance[0] + barRadiance.y()*radiance[1] +
                                           barRadiance.z()*radiance[2];
                const float factor = float(draw.weight * (contraction * dWeight / settings.adjointShadowFootprintSamples));
                if (factor == 0.f)
                    continue;
                float3 barStart{}, barEnd{};
                slidingFootprintAdjoint(sink, surfelVertex(sink.scene, draw.hit, draw.instance), factor,
                                        start, draw.ray.direction, length(first.hit.position - start), barStart, barEnd);
                addRayOriginAdjoint(parent, draw.ray.direction, barStart);
                GeometryAdjoint endpoint;
                endpoint.position = barEnd;
                writeVertex(sink, first.hit, endpoint, true);
            }
        }
    }

    template <bool guaranteedDeferredCamera = false>
    inline void differentiateStep(const GradientSink& sink, const PathTracerSettings& settings, uint32_t sample,
                                  uint32_t d, Step& s, Reconnection* parent, float3 prefix, float3 incident,
                                  float3& nextDirectionBar) {
        nextDirectionBar = {};
        const auto barOutput = prefix * s.segment.value();
        const auto outgoing = s.source + s.continuation * incident;
        if (s.emissionWeight > 0.f && !s.hit.mesh)
            accumulateEmissionGradient(sink.gradients.gradEmission, s.hit.primitive,
                                       settings.emitterResponse, s.emissionWeight * barOutput);
        if (d < settings.maxAdjointBounces && s.hasScatter && incident != float3{}) {
            const auto m = materialAt(sink.scene, settings, s);
            const auto barWeight = barOutput * s.roulette * incident;
            ScatteringAdjoint g;
            if (s.scatter.delta) {
                const float proposal = (1.f - supportMix) * m.glass + supportMix * deltaFallbackShare(m);
                g = deltaWeightAdjoint(sink, s.hit, m, s.scatter.refracted, barWeight, proposal);
            } else if (s.scatter.pdf > 0.f) {
                const float cosine = dot(m.n, s.scatter.wi);
                const auto event =
                    s.scatter.refracted ? fp::TransmissionEvent::Refracted : fp::TransmissionEvent::Thin;
                g = scatteringAdjoint(sink, s.hit, m, s.scatter.wi,
                                      barWeight * (sycl::fabs(cosine) / s.scatter.pdf), true, event);
                if (cosine != 0.f) {
                    const float barCos = dot(barWeight, s.scatter.weight) / cosine;
                    g.normal += barCos * s.scatter.wi;
                    g.incoming += barCos * m.n;
                }
                nextDirectionBar = g.incoming;
            }
            s.addShading(g.normal);
            s.barRayDirection -= g.outgoing;
        }
        float3 start{}, end{};
        s.fixedDirection = fixedIncidentDirection(sink, settings, s.hit, parent);
        const bool fixedUV = parent && !parent->delta && !s.fixedDirection;
        const bool separateRim = fixedUV && supportsShadowRim(sink.scene, settings);
        if (guaranteedDeferredCamera || (d == 0 && sink.deferredCamera)) {
            auto& draw = *sink.deferredCamera;
            draw.segment = s.segment;
            draw.distance = length(s.hit.position - s.ray.origin);
            draw.barWeight = dot(prefix, outgoing);
            draw.slabs = s.cameraSlabs;
            draw.member = s.cameraMember;
        } else {
            segmentAdjoint(sink, settings, s, fixedUV,
                           traversalSeed(settings.seed, sink.pixel, d, sample), dot(prefix, outgoing),
                           start, end, d == 0, separateRim);
        }
        if (s.fixedDirection)
            start += end;
        else
            s.bar.position += end;
        if (parent)
            addRayOriginAdjoint(*parent, s.ray.direction, start);
        s.barLogArea = dot(barOutput, outgoing);
        s.delta = s.scatter.delta;
        s.refracted = s.scatter.refracted;
    }

    // Delta rays return an additional normal seed from their child. Wait until
    // reconnection to differentiate the blend, then replay just the chosen slab.
    // This also handles long paths and truncated camera/secondary caches.
    [[gnu::noinline]] inline void reconnectSlab(const GradientSink& sink, const PathTracerSettings& settings,
                                               Reconnection& s, Reconnection* parent, float3 barSum) {
        float3 start{}, end{};
        const bool fixedUV = parent && !parent->delta && !s.fixedDirection;
        const float distance = length(s.hit.position - s.ray.origin);
        fp::walkLayers<false>(sink.scene, settings, s.ray,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                if (instance != s.hit.instance) return false;
                for (uint32_t j = 0; j < layer.hitCount; ++j) {
                    if (layer.hits[j].primitiveIndex != s.hit.primitive) continue;
                    slabSumAdjoint(sink, layer, instance, fixedUV ? j : kInvalidIndex, barSum,
                                   s.ray, distance, start, end);
                    return true;
                }
                return false;
            }, [](const WorldHit&) {}, nullptr, kInvalidIndex,
            s.ray.cameraRay ? sink.primaryHits : PrimaryHitCache{}, sink.pixel);
        if (s.fixedDirection) start += end;
        else s.bar.position += end;
        if (parent) addRayOriginAdjoint(*parent, s.ray.direction, start);
    }

    template <class V>
    inline void reconnect(const GradientSink& sink, const PathTracerSettings& settings, V* vertices, uint32_t limit) {
        // Reconnect adjacent vertices at fixed material coordinates. The angular
        // density at the detached direction is converted to the material chart by
        // |n_y . (-w)| |U_y x V_y| / r^2 exactly once for each continuous edge.
        for (uint32_t i = limit; i > 0; --i) {
            auto& s = vertices[i - 1];
            const auto barSum = slabSumSeed(s.slabSum, s.barShading);
            if (i == 1 && sink.deferredCamera) {
                // Finish this selected vertex after applying its camera footprint pullback.
                sink.deferredCamera->bar = s.bar;
                sink.deferredCamera->barSlabSum = barSum;
                return;
            }
            if (barSum != float3{})
                reconnectSlab(sink, settings, s, i > 1 ? &vertices[i - 2] : nullptr, barSum);
            const auto wi = s.ray.direction;
            const float r = length(s.hit.position - s.ray.origin);
            if (s.fixedDirection) {
                const auto free = intersectPlaneAdjoint(sink.scene, s.hit, wi, s.bar);
                writeVertex(sink, s.hit, s.bar, false);
                addRayOriginAdjoint(vertices[i - 2], wi, free);
            } else if (i > 1 && !vertices[i - 2].delta) {
                const float cosine = dot(s.hit.normal, -wi);
                if (cosine != 0.f && r > 0.f) {
                    const float barLog = s.barLogArea;
                    s.bar.logArea += barLog;
                    s.bar.normal -= (barLog / cosine) * wi;
                    const auto barDir = s.barRayDirection - (barLog / cosine) * s.hit.normal;
                    const auto barDelta = (projectTangent(barDir, wi) - 2.f * barLog * wi) / r;
                    s.bar.position += barDelta;
                    addRayOriginAdjoint(vertices[i - 2], wi, -barDelta);
                }
                writeVertex(sink, s.hit, s.bar, true);
            } else {
                const auto free = intersectPlaneAdjoint(sink.scene, s.hit, wi, s.bar);
                writeVertex(sink, s.hit, s.bar, false);
                if (i > 1) {
                    auto& prev = vertices[i - 2];
                    addRayOriginAdjoint(prev, wi, free);
                    const auto g = deltaDirectionAdjoint(prev.shading(),
                                                         -prev.ray.direction, prev.eta, prev.refracted,
                                                         projectTangent(s.barRayDirection + r * free, wi));
                    prev.addShading(g.normal);
                    prev.barRayDirection -= g.outgoing;
                }
            }
        }
    }

    constexpr uint32_t cachedScatters = 3;

#include "PathReplayPhases.inl"

    template <bool withRims>
    inline void differentiateDirect(const GradientSink& sink, const PathTracerSettings& settings,
                                    Ray cameraRay, float3 adjoint, uint32_t sample) {
        ForwardPathRay path;
        path.ray = cameraRay;
        path.includeHitEmission = false;
        Step step;
        // Direct lighting has one vertex. Keep continuation transport out of
        // its kernel so the device compiler can discard the unused replay work.
        if (!advanceReplay<true, false, false, true, withRims>(
                sink, settings, {}, sample, 0, false, path, step, true, adjoint))
            return;
        float3 nextDirectionBar{};
        differentiateStep(sink, settings, sample, 0, step, nullptr, adjoint, {}, nextDirectionBar);
        reconnect(sink, settings, &step, 1);
    }

    // At short depths four complete steps fit in less private storage than
    // the long-path reconnections. Evaluate local light derivatives on the
    // first visit, while the prefix and medium stack are available.
    template <bool skipPrimaryGather, bool withRims>
    inline void differentiateShortPath(const GradientSink& sink, const PathTracerSettings& settings,
                                       const PlanarLightGuide& lights, Ray cameraRay, float3 adjoint,
                                       uint32_t sample) {
        Step steps[cachedScatters + 1];
        ForwardPathRay path;
        path.ray = cameraRay;
        path.includeHitEmission = settings.integratorKind == IntegratorKind::pathTracing;
        float3 prefix = adjoint;
        uint32_t count = 0;
        for (uint32_t d = 0; d <= settings.pathBounces; ++d) {
            auto& s = steps[d];
            const bool delta = d && steps[d - 1].scatter.delta;
            if (!advanceReplay<true, skipPrimaryGather, false, false, withRims>(
                    sink, settings, lights, sample, d, delta, path, s, true, prefix))
                break;
            ++count;
            if (withRims && d < settings.maxAdjointBounces)
                continuationRimAdjoint(sink, settings, lights, s, path, sample, d,
                                       prefix * s.segment.value() * s.roulette);
            if (!s.hasScatter) break;
            prefix *= s.segment.value() * s.continuation;
        }

        // Build suffixes even behind zero segment or BSDF weights. Their
        // derivatives can be nonzero. No subtraction or division is needed.
        float3 incident[cachedScatters + 1];
        double tail[3]{};
        for (uint32_t i = count; i > 0; --i) {
            const auto& s = steps[i - 1];
            for (int c = 0; c < 3; ++c) {
                incident[i - 1][c] = float(tail[c]);
                tail[c] = s.segment.value() * (s.source[c] + s.continuation[c] * tail[c]);
            }
        }
        prefix = adjoint;
        float3 nextDirectionBar{};
        const uint32_t limit = sycl::min(count, settings.maxAdjointBounces + 1u);
        for (uint32_t d = 0; d < limit; ++d) {
            auto& s = steps[d];
            s.barRayDirection += nextDirectionBar;
            differentiateStep(sink, settings, sample, d, s, d ? &steps[d - 1] : nullptr,
                              prefix, incident[d], nextDirectionBar);
            prefix *= s.segment.value() * s.continuation;
        }
        reconnect(sink, settings, steps, limit);
    }

    template <bool skipPrimaryGather, bool withRims>
    inline void differentiatePath(const GradientSink& sink, const PathTracerSettings& settings,
                                  const PlanarLightGuide& lights, Ray cameraRay, float3 adjoint,
                                  uint32_t sample) {
        enum class Pass { Measure, Differentiate, RecoverSuffix };
        auto pass = Pass::Measure;
        ForwardPathRay cameraPath;
        cameraPath.ray = cameraRay;
        cameraPath.includeHitEmission = settings.integratorKind == IntegratorKind::pathTracing;
        auto path = cameraPath;
        RadianceReplay remaining;
        // An exceptional inversion pauses just one differential vertex. Saving
        // its post-scatter state preserves its medium, roulette and random draws.
        Step pending;
        ForwardPathRay afterPending;
        uint32_t pendingDepth = 0, d = 0, limit = 0;
        Reconnection vertices[maxScatters + 1];
        float3 prefix = adjoint, nextDirectionBar{};
        bool previousDelta = false;
        // One call site for the traversal keeps the AdaptiveCpp device compiler
        // from inlining a complete second BVH and light sampler for every pass.
        while (true) {
            Step s;
            const bool differentiating = pass == Pass::Differentiate;
            if (differentiating)
                s.barRayDirection = nextDirectionBar;
            const bool hit = advanceReplay<true, skipPrimaryGather, false, false, withRims>(
                sink, settings, lights, sample, d, previousDelta, path, s, differentiating, prefix);
            if (!differentiating) {
                if (hit) {
                    remaining.accumulate(s, d);
                    if (s.hasScatter) {
                        previousDelta = s.scatter.delta;
                        ++d;
                        continue;
                    }
                }
                remaining.finish();
                if (pass == Pass::Measure) {
                    limit = sycl::min(remaining.endDepth, settings.maxAdjointBounces + 1u);
                    if (!limit)
                        return;
                    pass = Pass::Differentiate;
                    path = cameraPath;
                    d = 0;
                    previousDelta = false;
                    continue;
                }
                // The recovered RGB is already incident at the pending vertex.
                // Its local light derivatives were accumulated before the pause.
                pass = Pass::Differentiate;
                s = pending;
                path = afterPending;
                d = pendingDepth;
            } else if (!remaining.recoverIncident(s, d)) {
                pending = s;
                afterPending = path;
                pendingDepth = d;
                remaining = {};
                pass = Pass::RecoverSuffix;
                previousDelta = s.scatter.delta;
                ++d;
                continue;
            }
            if (withRims && d < settings.maxAdjointBounces)
                continuationRimAdjoint(sink, settings, lights, s, path, sample, d,
                                       prefix * s.segment.value() * s.roulette);
            differentiateStep(sink, settings, sample, d, s, d ? &vertices[d - 1] : nullptr,
                              prefix, remaining.rgb(), nextDirectionBar);
            vertices[d] = s;
            previousDelta = s.delta;
            prefix *= s.segment.value() * s.continuation;
            if (++d == limit)
                break;
        }

        reconnect(sink, settings, vertices, limit);
    }
} // namespace Pale::replay

namespace Pale {
    void ReplayWorkspace::release(sycl::queue& queue) {
        if (storage) sycl::free(storage, queue);
        storage = nullptr;
        capacity = 0;
    }

    // Keep the 32-byte pointer alignment used for AdaptiveCpp specialization
    // stable when the active camera changes the sizes of earlier arrays.
    static constexpr size_t replayAlignment = 32;

    void* ReplayWorkspace::acquire(sycl::queue& queue, size_t bytes) {
        if (!bytes) return nullptr;
        if (capacity >= bytes) return storage;
        // Geometric growth avoids reallocations when successive cameras reveal a few
        // more pixels. Try the exact request if the growth reserve cannot be allocated.
        const size_t extra = capacity / 2;
        size_t requested = capacity <= std::numeric_limits<size_t>::max() - extra
                               ? std::max(bytes, capacity + extra) : bytes;
        auto allocate = [&](size_t n) -> void* {
            try {
                return sycl::aligned_alloc_device(replayAlignment, n, queue);
            } catch (const sycl::exception& e) {
                if (e.code() != sycl::errc::memory_allocation) throw;
            } catch (const std::bad_alloc&) {}
            return nullptr;
        };
        void* replacement = allocate(requested);
        if (!replacement && requested != bytes) {
            requested = bytes;
            replacement = allocate(requested);
        }
        if (!replacement) return nullptr;
        if (storage) {
            try { queue.wait_and_throw(); }
            catch (...) { sycl::free(replacement, queue); throw; }
            release(queue);
        }
        storage = replacement;
        capacity = requested;
        return storage;
    }

    // Standalone VJPs have no primary cache. Use the same staged kernels on
    // the full raster, without specializing the JIT on a nullable ID pointer.
    static inline uint32_t replayPixel(const ReplayLaunchArguments* args, uint32_t local) {
        const auto* ids = args->primary.activePixelIds;
        return ids ? ids[local] : local;
    }

    template <uint32_t> class GroupCameraFootprintAdjoints;

    template <uint32_t cameraGroupSamples>
    static void submitGroupedCameraAdjoints(sycl::queue& queue, const ReplayLaunchArguments* args,
                    uint32_t firstPixel, uint32_t activePixels, const replay::CameraAdjointDraw* draws) {
        const AdjointKernelDispatch dispatch("Group camera footprint adjoints");
        const auto event = queue.parallel_for<GroupCameraFootprintAdjoints<cameraGroupSamples>>(
            sycl::range<1>(activePixels), [=](sycl::id<1> id) {
            const uint32_t local = id[0], pixel = replayPixel(args, firstPixel + local);
            const auto& sensor = args->sensor;
            const auto& settings = args->settings;
            const replay::GradientSink sink{args->scene, args->gradients, sensor, args->debug, pixel,
                sensor.cameraSlotIndex, settings.surfelIndexForDebugImages,
                sycl::max(settings.surfelIndexForDebugImages, settings.lastSurfelIndexForDebugImages), false, args->primary};
            const auto ray = makePrimaryRayFromPixelJitteredFov(sensor.camera, float(pixel % sensor.width),
                                                                 float(pixel / sensor.width), 0.f, 0.f);
            replay::groupedCameraAdjoint<cameraGroupSamples>(sink, settings, draws + local, activePixels, ray);
        });
        dispatch.submitted(event);
    }

    // Spill memory is reused by successive shadow launches on the in-order renderer queue.
    constexpr size_t maxShadowBatch = 196608;
    struct ReplayArena {
        std::byte* storage;
        size_t bytes = 0;
        template <class T> T* take(size_t count) {
            constexpr size_t alignment = std::max(replayAlignment, alignof(T));
            bytes = (bytes + alignment - 1) & ~(alignment - 1);
            T* result = storage ? reinterpret_cast<T*>(storage + bytes) : nullptr;
            bytes += sizeof(T) * count;
            return result;
        }
    };

    // The light sampler and continuation share the original stream. Recording draws the
    // light immediately, then evaluates visibility after the independent scatter choices.
    static void submitShadowBuckets(sycl::queue& queue, const ReplayLaunchArguments* args,
                                    uint32_t firstPixel, uint32_t activePixels, size_t first, size_t count,
                                    uint32_t shadowGroupCount, uint32_t bounces, replay::PathTape tape,
                                    replay::CameraAdjointDraw* draws, bool shadowBatch, bool primaryCache) {
        const auto bins = cellsPerShadowGroup * shadowGroupCount;
        queue.fill(tape.bucketCounts, 0u, bins + 2u);
        // Keep all eight draws from nearby pixels in the same replay batch.
        // The tape is lane-local. Camera draws, pixel IDs and random keys
        // remain sample-major, including in the partial final batch.
        const auto pathSlot = [=](size_t lane) {
            const size_t k = first + lane;
            return args->settings.adjointSamplesPerPixel == 8 ? (k % 8) * activePixels + k / 8 : k;
        };
        const auto makeSink = [=](uint32_t pixel, replay::CameraAdjointDraw* draw) {
            const auto& settings = args->settings;
            return replay::GradientSink{
                args->scene,
                args->gradients,
                args->sensor,
                args->debug,
                pixel,
                args->sensor.cameraSlotIndex,
                settings.surfelIndexForDebugImages,
                sycl::max(settings.surfelIndexForDebugImages, settings.lastSurfelIndexForDebugImages),
                false,
                args->primary,
                draw};
        };
        // The common recorder needs only the camera prefix and the batched
        // secondary traversal. Keep the much larger generic walk in a separate
        // kernel, and borrow the unused shadow order array until the prefix scan.
        auto transport = [&]<bool record, bool cachedCamera = false>(bool retry = false) {
            const AdjointKernelDispatch dispatch(record ? "Short-path replay · Record paths" :
                                                           "Short-path replay · Differentiate recorded paths");
            const auto event = queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t lane = id[0];
                if (retry) {
                    if (lane >= tape.bucketCounts[bins + 1]) return;
                    lane = tape.order[lane];
                }
                const auto slot = pathSlot(lane);
                auto* draw = draws ? draws + slot : nullptr;
                if constexpr (record) {
                    tape.counts[lane] = 0;
                    if (draw)
                        draw->distance = 0.f;
                }
                const uint32_t pixel = replayPixel(args, firstPixel + slot % activePixels);
                const auto& sensor = args->sensor;
                const auto adjoint = float3(sensor.framebuffer[pixel]) / float(args->settings.adjointSamplesPerPixel);
                if (adjoint == float3{})
                    return;
                const auto sample = args->settings.pathSampleOffset + uint32_t(slot / activePixels);
                const auto sink = makeSink(pixel, draw);
                if constexpr (record) {
                    const auto ray = makePrimaryRayFromPixelJitteredFov(sensor.camera, float(pixel % sensor.width),
                                                                        float(pixel / sensor.width), 0.f, 0.f);
                    if (!replay::recordShort<cachedCamera>(sink, args->settings, args->lights, ray, adjoint,
                                                           sample, tape, lane)) {
                        // Only an incomplete primary prefix can request a retry.
                        // No task or vertex was published. Preserve the lane for
                        // the original sample, pixel, RNG key and tape indices.
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>
                            cursor(tape.bucketCounts[bins + 1]);
                        tape.order[cursor.fetch_add(1u)] = uint32_t(lane);
                    }
                } else {
                    replay::reverseShort(sink, args->settings, adjoint, sample, tape, lane);
                }
            });
            dispatch.submitted(event);
        };
        const bool cached = shadowBatch && primaryCache;
        if (cached) transport.template operator()<true, true>();
        transport.template operator()<true>(cached);
        prefixRayBins(queue, tape.bucketCounts, bins + 1u);
        queue.parallel_for(sycl::range<1>(count * bounces), [=](sycl::id<1> id) {
            const uint32_t lane = id[0] % count, d = id[0] / count;
            if (d >= tape.counts[lane]) return;
            const size_t task = size_t(d) * tape.stride + lane;
            if (tape.tasks[task].index == kInvalidIndex) return;
            const auto key = tape.keys[task];
            tape.order[tape.bucketCounts[key] + tape.ranks[task]] = task;
        });
        const size_t shadowStride = std::min(maxShadowBatch, tape.stride * bounces);
        for (size_t firstShadow = 0; firstShadow < count * bounces; firstShadow += shadowStride) {
            const size_t work = std::min(count * bounces - firstShadow, shadowStride);
            const AdjointKernelDispatch dispatch("Short-path replay · Evaluate shadow visibility");
            auto launch = [&]<bool fast>() {
                return queue.parallel_for(sycl::range<1>(work), [=](sycl::id<1> id) {
                    size_t offset = firstShadow + id[0];
                    if (offset >= tape.bucketCounts[bins]) return;
                    size_t task = tape.order[offset];
                    const uint32_t depth = uint32_t(task / tape.stride);
                    const size_t lane = task % tape.stride;
                    const auto pixel = replayPixel(args, firstPixel + pathSlot(lane) % activePixels);
                    auto sink = makeSink(pixel, nullptr);
                    sink.shadowOverflow = tape.spill + id[0];
                    sink.shadowStride = uint32_t(shadowStride);
                    replay::shadeSaved<fast>(sink, args->settings, args->lights, tape, lane, depth);
                });
            };
            const auto event = shadowBatch ? launch.template operator()<true>() : launch.template operator()<false>();
            dispatch.submitted(event);
        }
        if (!tape.vertices || !draws)
            return transport.template operator()<false>();
        // Sort only scheduled secondary events, by starting region and ray octant.
        // Each entry retains its original path lane, tape location and random samples.
        constexpr uint32_t sortTile = 2048, groupSize = 128, slots = sortTile / groupSize;
        // Put cached chains together so their warps skip the entire BVH walk.
        constexpr uint32_t cachedBin = 8, cachedSlabBin = 9, binCount = cachedSlabBin + 1;
        const size_t sortTiles = (count + sortTile - 1) / sortTile;
        const AdjointKernelDispatch sortDispatch("Short-path replay · Sort secondary vertices");
        const auto sortEvent = queue.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<uint32_t, 1> bins{sycl::range<1>{2 * binCount}, cgh};
            cgh.parallel_for(
                sycl::nd_range<1>{{sortTiles * bounces * groupSize}, {groupSize}}, [=](sycl::nd_item<1> item) {
                    const uint32_t thread = item.get_local_linear_id();
                    const size_t group = item.get_group_linear_id();
                    const uint32_t depth = 1u + uint32_t(group / sortTiles);
                    const uint32_t base = uint32_t(group % sortTiles) * sortTile;
                    if (thread < binCount)
                        bins[thread] = 0u;
                    item.barrier(sycl::access::fence_space::local_space);
                    uint32_t keys[slots], ranks[slots];
                    for (uint32_t j = 0; j < slots; ++j) {
                        const uint32_t lane = base + j * groupSize + thread;
                        uint32_t key = binCount;
                        if (lane < count && depth < tape.counts[lane]) {
                            const auto v = tape.load(lane, depth);
                            const auto dir = v.direction;
                            if (std::bit_cast<float>(v.cameraMemberOrProbability) >= 0.f)
                                key = v.selectedCount() > 1 ? cachedSlabBin : cachedBin;
                            else
                                key = (dir.x < 0.f) + 2 * (dir.y < 0.f) + 4 * (dir.z < 0.f);
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                counter(bins[key]);
                            ranks[j] = counter.fetch_add(1u);
                        }
                        keys[j] = key;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                    if (thread < binCount) {
                        uint32_t start = 0;
                        for (uint32_t k = 0; k < thread; ++k)
                            start += bins[k];
                        bins[binCount + thread] = start;
                        if (thread + 1 == binCount)
                            tape.sortedCounts[group] = start + bins[thread];
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                    for (uint32_t j = 0; j < slots; ++j) {
                        const auto key = keys[j];
                        if (key < binCount)
                            tape.sorted[(depth - 1) * tape.stride + base + bins[binCount + key] + ranks[j]] =
                                base + j * groupSize + thread;
                    }
                });
        });
        sortDispatch.submitted(sortEvent);
        auto reverseVertices = [&]<bool camera>() {
            const size_t jobs = camera ? count : count * bounces;
            const AdjointKernelDispatch dispatch(camera ? "Short-path replay · Differentiate camera vertices" :
                                                           "Short-path replay · Differentiate secondary vertices");
            const auto event = queue.parallel_for(sycl::range<1>(jobs), [=](sycl::id<1> id) {
                uint32_t lane = camera ? id[0] : id[0] % count;
                const uint32_t depth = camera ? 0u : (1u + id[0] / count);
                if constexpr (!camera) {
                    if (lane % sortTile >= tape.sortedCounts[(depth - 1) * sortTiles + lane / sortTile])
                        return;
                    lane = tape.sorted[(depth - 1) * tape.stride + lane];
                } else if (!tape.counts[lane]) {
                    return;
                }
                const size_t slot = pathSlot(lane);
                const uint32_t pixel = replayPixel(args, firstPixel + slot % activePixels);
                const auto& sensor = args->sensor;
                const float3 adjoint = float3(sensor.framebuffer[pixel]) / float(args->settings.adjointSamplesPerPixel);
                if (adjoint == float3{})
                    return;
                const auto sample = args->settings.pathSampleOffset + uint32_t(slot / activePixels);
                replay::pullRecordedVertex<camera>(makeSink(pixel, draws + slot), args->settings, tape, lane, depth,
                                                   sample, adjoint);
            });
            dispatch.submitted(event);
        };
        reverseVertices.template operator()<true>();
        reverseVertices.template operator()<false>();
        const AdjointKernelDispatch reconnectDispatch("Short-path replay · Reconnect vertices");
        const auto reconnectEvent = queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            const size_t slot = pathSlot(id[0]);
            const uint32_t pixel = replayPixel(args, firstPixel + slot % activePixels);
            if (!tape.counts[id[0]])
                return;
            replay::reconnectRecordedVertices(makeSink(pixel, draws + slot), args->settings, tape, id[0]);
        });
        reconnectDispatch.submitted(reconnectEvent);
    }
    void launchPathReplayCamera(RenderPackage& pkg, uint32_t cameraIndex, const PlanarLightGuide& guide,
                                ReplayLaunchArguments* arguments) {
        auto settings = pkg.settings;
        if (settings.integratorKind == IntegratorKind::direct)
            settings.pathBounces = 1; // Only the primary gather and visible emission are differentiated.
        if (!settings.pathBounces || settings.pathBounces > replay::maxScatters ||
            !settings.maxAdjointBounces || !settings.adjointSamplesPerPixel)
            throw std::invalid_argument("Path replay requires 1–12 forward bounces, a "
                                        "positive adjoint depth and positive samples");
        if (uint64_t(settings.pathSampleOffset) + settings.adjointSamplesPerPixel - 1u > UINT32_MAX)
            throw std::invalid_argument("Invalid path replay sample interval");
        settings.maxAdjointBounces = std::min(settings.maxAdjointBounces, settings.pathBounces);
        // Keep the radiance Jacobian independent of a sampled linear-HDR loss
        // cotangent.
        settings.seed ^= 0x9e3779b9u;
        const auto sensor = pkg.sensors[cameraIndex];
        const auto gradients = pkg.gradients;
        auto scene = pkg.scene;
        scene.profileCounters = nullptr;
        const auto debug = settings.renderDebugGradientImages && pkg.debugImages
                               ? pkg.debugImages[cameraIndex]
                               : DebugImages{};
        const auto lights = guide;
        // Draws outside the sharp-footprint regime have exactly zero weight.
        // Recompute eligibility on device after every update, once for all
        // cameras on this in-order queue. Rim RNG streams are independent.
        const bool rims = replay::supportsShadowRim(scene, settings);
        auto* eligible = rims && settings.adjointShortPathCache ? pkg.hasShadowRims : nullptr;
        if (eligible && cameraIndex == 0) {
            const auto* points = scene.points;
            pkg.queue.fill(eligible, 0u, 1);
            pkg.queue.parallel_for(sycl::range<1>(scene.pointCount), [=](sycl::id<1> id) {
                if (replay::sampleShadowRim(4.f * sycl::exp(points[id[0]].beta))) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(*eligible).store(1u);
                }
            });
        }
        const uint32_t pixels = sensor.width * sensor.height;
        if (!pixels)
            return;
        // Many paths finish early. Queue several waves per launch so a long
        // path does not stall the next batch. RNG keys never use the group ID.
        const bool cached = settings.adjointShortPathCache && settings.pathBounces <= replay::cachedScatters;
        const size_t batchSize = cached ? 262144 : 32768;
        constexpr size_t groupSize = 64;
        // Separate pure paths without rim draws from the larger hybrid/rim
        // kernel. When eligibility lives on device, complementary guards
        // select exactly one kernel without a readback or host wait.
        // The signed derivative view only needs one render at a time. Launch
        // one rim-capable path kernel and retain its per-scene eligibility test,
        // avoiding compilation of a second kernel that immediately returns.
        const bool debugPath = settings.renderDebugGradientImages && rims &&
                               settings.integratorKind == IntegratorKind::pathTracing;
        const bool specialize = !debugPath && cached && settings.integratorKind == IntegratorKind::pathTracing &&
                                (!rims || eligible);
        // Select the replay algorithm on the host. The generic JIT inlines the
        // reachable call graph before it can discard runtime-disabled branches.
        // Upload once per camera on the renderer's in-order queue. The single work item
        // owns its captured values across asynchronous submission. The replay kernels
        // can then reference the same immutable data from every sample.
        const ReplayLaunchArguments host{settings, scene, gradients, sensor, debug, lights, pkg.primaryHits};
        pkg.queue.single_task([=] { *arguments = host; });
        const auto* activeIds = pkg.primaryHits.activePixelIds;
        const uint32_t activePixels = activeIds ? pkg.primaryHits.activePixelCount : pixels;
        replay::CameraAdjointDraw* cameraDraws = nullptr;
        const bool shortReplay = cached && specialize && !rims && activePixels && pkg.replayWorkspace;
        const bool bucketLights = settings.pathLightSamples == 1 && scene.shadowGroupCount > 0 &&
                                  scene.shadowGroupCount <= 16;
        // Keep all draws for a pixel together. Shrink tiles above 8 spp to
        // bound the draw buffer to three path batches at every sample count.
        const auto spp = settings.adjointSamplesPerPixel;
        const bool groupCamera = shortReplay && spp <= replay::maxCameraGroupSamples &&
                                 (activeIds || bucketLights || sensor.densificationAbsGradient);
        constexpr uint32_t pathBatch = 655360u;
        const uint32_t tilePixels = groupCamera
            ? std::min(activePixels, 3u * pathBatch / std::max(8u, spp)) : activePixels;
        const size_t slots = size_t(tilePixels) * settings.adjointSamplesPerPixel;
        replay::PathTape tape{};
        if (shortReplay && bucketLights && (activeIds || groupCamera)) {
            // On dense views, a large tile amortizes launches and fills each emitter queue.
            tape.stride = std::min(size_t{pathBatch}, slots);
            auto describe = [&](ReplayArena& arena) {
                const size_t n = tape.stride * (1u + settings.pathBounces);
                cameraDraws = groupCamera ? arena.take<replay::CameraAdjointDraw>(slots) : nullptr;
                if (groupCamera) {
                    tape.sorted = arena.take<uint32_t>(tape.stride * settings.pathBounces);
                    tape.sortedCounts = arena.take<uint32_t>(((tape.stride + 2047) / 2048) * settings.pathBounces);
                    tape.vertices = arena.take<replay::VertexSlot>(n);
                    tape.segmentSpill = arena.take<replay::SegmentSpill>(tape.stride);
                }
                tape.words = arena.take<uint32_t>(n * tape.wordCount);
                tape.counts = arena.take<uint32_t>(tape.stride);
                // A terminal vertex never samples a light. Spend that storage
                // on the secondary cache instead of a dead task/result pair.
                tape.tasks = arena.take<replay::ShadowDraw>(tape.stride * settings.pathBounces);
                tape.results = arena.take<replay::ShadowResult>(tape.stride * settings.pathBounces);
                tape.keys = arena.take<uint32_t>(tape.stride * settings.pathBounces);
                tape.ranks = arena.take<uint32_t>(tape.stride * settings.pathBounces);
                tape.order = arena.take<uint32_t>(tape.stride * settings.pathBounces);
                tape.bucketCounts = arena.take<uint32_t>(scene.shadowGroupCount * cellsPerShadowGroup + 2u);
                tape.spill =
                    arena.take<replay::ShadowOperand>(std::min(maxShadowBatch, tape.stride * settings.pathBounces) *
                                                      replay::ShadowPullbackCache::overflowCapacity);
            };
            while (tape.stride) {
                ReplayArena size{nullptr};
                describe(size);
                ReplayArena arena{static_cast<std::byte*>(pkg.replayWorkspace->acquire(pkg.queue, size.bytes))};
                if (arena.storage) {
                    describe(arena);
                    break;
                }
                // Retry a smaller batch before falling back to ordinary replay.
                if (tape.stride <= 8192)
                    break;
                tape.stride /= 2;
            }
        }
        if (groupCamera && !cameraDraws)
            cameraDraws = static_cast<replay::CameraAdjointDraw*>(
                pkg.replayWorkspace->acquire(pkg.queue, slots * sizeof(replay::CameraAdjointDraw)));
        // Taking absolute values per Monte Carlo draw would score sampling noise
        // even when a pixel's net footprint derivative is zero.
        if (sensor.densificationAbsGradient && activePixels && !cameraDraws)
            throw std::invalid_argument("Absolute image gradients require grouped camera replay "
                                        "(cached path tracing, <=3 bounces, <=32 adjoint spp, no shadow rim draws)");
        auto launch = [&]<bool shortPath, bool pathWithoutRims, bool directOnly = false,
                          bool withRims = !pathWithoutRims, bool skipPrimaryGather = pathWithoutRims>(
                              uint32_t firstPixel = 0u, uint32_t tile = 0u) {
            const uint32_t dispatchPixels = tile ? tile : (pathWithoutRims ? activePixels : pixels);
            const size_t total = size_t(dispatchPixels) * settings.adjointSamplesPerPixel;
            if (!total) return;
            if constexpr (shortPath && pathWithoutRims) {
                if (tape.words) {
                    for (size_t first = 0; first < total; first += tape.stride) {
                        submitShadowBuckets(pkg.queue, arguments, firstPixel, dispatchPixels, first,
                                            std::min(total - first, tape.stride), scene.shadowGroupCount,
                                            settings.pathBounces, tape, cameraDraws,
                                            forward_path::canBatchTransport(scene, settings),
                                            pkg.primaryHits.instances && pkg.primaryHits.records);
                    }
                    return;
                }
            }
            const char* name = shortPath ? "Short-path replay" : "Long-path replay";
            if constexpr (directOnly)
                name = "Direct-light replay";
            if constexpr (pathWithoutRims)
                name = shortPath ? "Short-path replay (pure path tracing)" : "Long-path replay (pure path tracing)";
            const AdjointKernelDispatch dispatch(name);
            for (size_t first = 0; first < total; first += batchSize) {
                const size_t work = std::min(total - first, batchSize);
                const size_t padded = ((work + groupSize - 1) / groupSize) * groupSize;
                const auto event = pkg.queue.parallel_for(sycl::nd_range<1>{{padded}, {groupSize}}, [=](sycl::nd_item<1> id) {
                    const size_t lane = id.get_global_linear_id();
                    if (lane >= work) return;
                    const bool sampleRims = rims && (!eligible || *eligible != 0u);
                    if (specialize && pathWithoutRims == sampleRims) return;
                    const auto& settings = arguments->settings;
                    const auto& sensor = arguments->sensor;
                    const auto& scene = arguments->scene;
                    const auto& gradients = arguments->gradients;
                    const auto& lights = arguments->lights;
                    const auto& debug = arguments->debug;
                    const auto primary = arguments->primary;
                    const size_t slot = first + lane;
                    const uint32_t localPixel = firstPixel + slot % dispatchPixels;
                    const uint32_t pixel = pathWithoutRims && activeIds ? activeIds[localPixel] : localPixel;
                    const uint32_t sample = settings.pathSampleOffset + uint32_t(slot / dispatchPixels);
                    auto* cameraDraw = shortPath && pathWithoutRims && cameraDraws ? cameraDraws + slot : nullptr;
                    if (cameraDraw) cameraDraw->distance = 0.f;
                    const auto adjoint =
                        float3(sensor.framebuffer[pixel]) / float(settings.adjointSamplesPerPixel);
                    if (adjoint == float3{})
                        return;
                    const replay::GradientSink sink{
                        scene,
                        gradients,
                        sensor,
                        debug,
                        pixel,
                        sensor.cameraSlotIndex,
                        settings.surfelIndexForDebugImages,
                        sycl::max(settings.surfelIndexForDebugImages, settings.lastSurfelIndexForDebugImages),
                        withRims && sampleRims, primary, cameraDraw};
                    const auto ray = makePrimaryRayFromPixelJitteredFov(
                        sensor.camera, float(pixel % sensor.width), float(pixel / sensor.width), 0.f, 0.f);
                    if constexpr (directOnly)
                        replay::differentiateDirect<withRims>(sink, settings, ray, adjoint, sample);
                    else if constexpr (shortPath)
                        replay::differentiateShortPath<skipPrimaryGather, withRims>(sink, settings, lights, ray, adjoint, sample);
                    else
                        replay::differentiatePath<skipPrimaryGather, withRims>(sink, settings, lights, ray, adjoint, sample);
                });
                if (first == 0) dispatch.submitted(event);
            }
        };
        // A disabled rim sampler excludes its transport and pullbacks from
        // compilation even when primary gather needs the generic replay path.
        if (settings.integratorKind == IntegratorKind::direct) {
            if (rims) launch.template operator()<false, false, true>();
            else launch.template operator()<false, false, true, false>();
        } else if (debugPath) {
            // Trace every pixel as in the rim pass. Only hybrid and direct
            // integrators need the additional primary illumination estimator.
            if (cached) launch.template operator()<true, false, false, true, true>();
            else launch.template operator()<false, false, false, true, true>();
        } else if (cached) {
            if (rims) launch.template operator()<true, false>();
            else if (!specialize) launch.template operator()<true, false, false, false>();
            if (specialize) {
                // Keep the original 8-draw kernel's per-thread storage for low-spp runs.
                const auto submitCamera = spp <= 8 ? submitGroupedCameraAdjoints<8>
                                        : spp <= 16 ? submitGroupedCameraAdjoints<16>
                                                    : submitGroupedCameraAdjoints<replay::maxCameraGroupSamples>;
                for (uint32_t first = 0; first < activePixels;) {
                    const auto tile = std::min(tilePixels, activePixels - first);
                    launch.template operator()<true, true>(first, tile);
                    if (cameraDraws)
                        submitCamera(pkg.queue, arguments, first, tile, cameraDraws);
                    first += tile;
                }
            }
        } else if (settings.integratorKind == IntegratorKind::pathTracing && !rims) {
            launch.template operator()<false, true>();
        } else if (!rims) {
            launch.template operator()<false, false, false, false>();
        } else {
            launch.template operator()<false, false>();
        }
    }
} // namespace Pale
