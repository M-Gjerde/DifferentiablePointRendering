#include "PathReplayLighting.h"
#include "Renderer/AdjointKernelProgress.h"
#include <stdexcept>

namespace Pale::replay {
    using forward_path::Scatter;
    namespace fp = forward_path;
    constexpr uint32_t maxScatters = 12;
    constexpr float supportMix = .05f;

    struct Choice {
        uint32_t member;
        float probability, weight;
    };
    inline Choice sampleLayer(const PointCloudLocalLayer& layer, rng::Xorshift128& rng, bool terminal) {
        float u = rng.nextFloat();
        if (terminal) {
            bool emits = false;
            for (uint32_t i = 0; i < layer.hitCount; ++i)
                emits |= layer.hits[i].emitterFrontFacing;
            // No scattering remains. Every interaction in this slab has zero
            // terminal radiance and zero intrinsic emission derivative. Sum
            // them out, keeping the complete physical null weight and its VJP.
            if (!emits)
                return {kInvalidIndex, 1.f, layer.transmission};
        }
        const float uniform = supportMix / float(layer.hitCount + 1u);
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            const float p = (1.f - supportMix) * layer.weight[i] + uniform;
            if (u < p)
                return {i, p, layer.weight[i]};
            u -= p;
        }
        return {kInvalidIndex, (1.f - supportMix) * layer.transmission + uniform, layer.transmission};
    }

    // Only the geometry pullback needs the neighboring interactions in reverse.
    // Long paths retain only these records and replay the radiance.
    struct Reconnection {
        Vertex hit;
        Ray ray;
        GeometryAdjoint bar;
        float3 barRayDirection{};
        float eta = 1.f, normalSign = 1.f, offset = 0.f, barLogArea = 0.f;
        bool delta = false, refracted = false;
    };

    struct Step : Reconnection {
        fp::WeightProduct segment;
        uint32_t cameraSlabs = kInvalidIndex, cameraMember = kInvalidIndex;
        float3 source{}, directLighting{}, continuation{};
        uint32_t incomingMediumCount = 0;
        float roulette = 1.f, emissionWeight = 0.f;
        bool hasScatter = false, terminal = false;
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
                        s.normalSign * s.hit.normal, -s.ray.direction, s.eta);
    }
    inline fp::DiffuseGuide guideAt(const PathTracerSettings& settings, const PlanarLightGuide& lights,
                                    const Step& s, const Material& m, uint32_t depth) {
        if (settings.surfelBrdfKind == SurfelBrdfKind::Ggx && settings.pathLightSamples &&
            depth + 1 < settings.pathBounces && m.opaque * (1.f - m.opaqueSpec) > 0.f)
            return fp::reflectedLightDirections(lights, s.hit.position, m.n);
        return {};
    }

    template <bool pathWithoutRims>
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
            sum += directConnection(sink, settings, s.hit, m, s.hit.position, m.n, s.offset,
                                    index, light, inv, guide, true, differentiate, barValue, bar);
            if (!pathWithoutRims && differentiate && sink.sampleRims) {
                rng::Xorshift128 shadowRng(rng::hashCombine64(
                    (uint64_t(rng.stateX) << 32) | rng.stateY, (uint64_t(rng.stateZ) << 32) | rng.stateW));
                shadowRimAdjoint(sink, settings, m, s.hit.position, m.n, s.offset, index, inv, guide,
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

    inline bool selectHit(const GradientSink& sink, const PathTracerSettings& settings, rng::Xorshift128& rng,
                          Step& s, bool primaryGather, SampledFootprint* footprint = nullptr) {
        if (s.ray.cameraRay && sink.primaryHits.instances && !primaryGather && !footprint && !s.terminal) {
            const auto result = selectCameraPrefix(sink, settings, rng, s);
            if (result != CameraResult::Continue) return result == CameraResult::Hit;
        }
        return fp::walkLayers(
            sink.scene, settings, s.ray,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                const auto c = sampleLayer(layer, rng, s.terminal);
                s.segment.multiply(c.weight / c.probability);
                if (footprint && footprint->instance == instance) {
                    const float slope = slidingMemberDerivative(layer, c.member, footprint->hit.primitiveIndex);
                    if (slope != 0.f) {
                        footprint->weightOverPdf = c.weight / c.probability;
                        footprint->derivativeOverPdf = slope / c.probability;
                    }
                }
                if (c.member == kInvalidIndex)
                    return false;
                s.hit = surfelVertex(sink.scene, layer.hits[c.member], instance);
                // A zero null-event weight still has an opacity derivative. The
                // light behind it is the suffix multiplying that derivative.
                s.gatherVisible = primaryGather;
                if (s.gatherVisible) {
                    s.cameraEmission = layer.hits[c.member].emitterFrontFacing;
                    s.gatherPosition = s.hit.position;
                    if (settings.rendererDebugShareLocalLayerDirectLighting) {
                        const auto consensus = computePointCloudLocalLayerConsensus(
                            layer, s.ray, sink.scene, &sink.scene.transforms[s.hit.transform]);
                        s.gatherPosition = consensus.valid ? consensus.pointW : layer.hits[0].hitPositionW;
                        s.gatherShadowNormal = layer.referenceNormalW;
                    }
                }
                return true;
            },
            [&](const WorldHit& world) {
                s.gatherVisible = primaryGather;
                s.gatherPosition = world.hitPositionW;
                s.cameraEmission = s.gatherVisible && (sink.scene.instances[world.instanceIndex].twoSided ||
                                                       dot(world.geometricNormalW, -s.ray.direction) > 0.f);
                s.hit.mesh = true;
                s.hit.position = world.hitPositionW;
                s.hit.normal = world.geometricNormalW;
                s.hit.primitive = world.primitiveIndex;
                s.hit.instance = world.instanceIndex;
            }, footprint ? &footprint->hit : nullptr, footprint ? footprint->instance : kInvalidIndex,
               s.ray.cameraRay ? sink.primaryHits : PrimaryHitCache{}, sink.pixel, s.terminal && !footprint);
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

    inline void segmentAdjoint(const GradientSink& sink, const PathTracerSettings& settings, const Step& s,
                               bool fixedUV, uint64_t seed, float barWeight, float3& barOrigin,
                               float3& barEnd, bool cameraSegment, bool separateRim) {
        const bool shared =
            s.gatherVisible && !s.hit.mesh && settings.rendererDebugShareLocalLayerDirectLighting;
        if (!shared && barWeight == 0.f)
            return;
        const float distance = length(s.hit.position - s.ray.origin);
        if (cameraSegment && s.cameraSlabs != kInvalidIndex && !fixedUV && !separateRim && !shared) {
            compactSegmentAdjoint(sink, s, barWeight, distance, barOrigin, barEnd);
            return;
        }
        rng::Xorshift128 rng(seed);
        fp::walkLayers(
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
            s = fp::sample(m, rng, guide);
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
                if (differentiate && sink.sampleRims)
                    shadowRimAdjoint(sink, settings, m, s.gatherPosition, shadowNormal, eps, l,
                                     1.f / settings.emitterSamples, {}, false, barValue, shadowRng,
                                     s.gatherBar.position, s.gatherBar.shadowNormal);
            }
        }
        return sum;
    }

    inline uint64_t traversalSeed(uint32_t seed, uint32_t pixel, uint32_t depth, uint32_t sample) {
        return rng::makeSeed(seed, pixel, depth, rng::kStreamTraversal, sample);
    }

    // One deterministic replay step. A hit can end at an emitter, roulette
    // termination, or the prescribed forward depth without scattering again.
    // A material-chart suffix estimates radiance only. Keep its GPU call stack
    // free of the shadow adjoint and its traversal workspaces.
    template <bool allowAdjoint = true, bool pathWithoutRims = false>
    [[gnu::noinline]] inline bool advanceReplay(const GradientSink& sink, const PathTracerSettings& settings,
                              const PlanarLightGuide& lights, uint32_t sample, uint32_t depth,
                              bool previousDelta, ForwardPathRay& path, Step& s, bool differentiate,
                              float3 prefix = {}, SampledFootprint* footprint = nullptr) {
        s.ray = path.ray;
        s.incomingMediumCount = path.mediumCount;
        s.terminal = depth == settings.pathBounces;
        rng::Xorshift128 rng(traversalSeed(settings.seed, sink.pixel, depth, sample));
        const bool primaryGather = !pathWithoutRims && depth == 0 && settings.integratorKind != IntegratorKind::pathTracing;
        if (!selectHit(sink, settings, rng, s, primaryGather, footprint))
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
        if (!pathWithoutRims && s.gatherVisible && settings.includesScatteringOrder(1u)) {
            s.directLighting = gatheredLighting(sink, settings, s, sample, localGradient, barOutput);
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
            ShadingAdjoint direct;
            const bool retain = settings.includesScatteringOrder(depth + 1u);
            const auto light = s.roulette * pathDirect<pathWithoutRims>(
                sink, settings, s, m, guide, rng, localGradient && retain, barOutput * s.roulette, direct);
            if (retain) {
                s.source += light;
                s.directLighting += light;
            }
            if (localGradient && retain) {
                s.bar.position += direct.position;
                s.bar.normal += s.normalSign * (direct.normal + direct.shadowNormal);
                s.barRayDirection -= direct.outgoing;
            }
        }
        s.scatter = sampleContinuation(m, rng, guide);
        if (dot(s.scatter.wi, s.scatter.wi) < .5f)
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
        path.ray = {s.hit.position + (dot(m.n, s.scatter.wi) > 0.f ? s.offset : -s.offset) * m.n,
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
            const auto start = parent.hit.position + (float(side) * parent.offset) * m.n;
            for (uint32_t j = 0; j < settings.adjointShadowFootprintSamples; ++j) {
                const auto draw = sampleSlidingFootprint(sink.scene, start, rng);
                if (draw.weight == 0.)
                    continue;
                const float cosine = dot(m.n, draw.ray.direction);
                if (side * cosine <= 0.f)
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
                if (!advanceReplay<false>(sink, settings, lights, suffixSample, depth + 1u, false, path,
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
                    if (!advanceReplay<false>(sink, settings, lights, suffixSample, d, delta, path, next, false))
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

    inline void differentiateStep(const GradientSink& sink, const PathTracerSettings& settings,
                                  uint32_t sample, uint32_t d, Step& s, Reconnection* parent,
                                  float3 prefix, float3 incident, float3& nextDirectionBar) {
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
            s.bar.normal += s.normalSign * g.normal;
            s.barRayDirection -= g.outgoing;
        }
        float3 start{}, end{};
        const bool fixedUV = parent && !parent->delta;
        const bool separateRim = fixedUV && supportsShadowRim(sink.scene, settings);
        segmentAdjoint(sink, settings, s, fixedUV,
                       traversalSeed(settings.seed, sink.pixel, d, sample), dot(prefix, outgoing),
                       start, end, d == 0, separateRim);
        s.bar.position += end;
        if (parent)
            addRayOriginAdjoint(*parent, s.ray.direction, start);
        s.barLogArea = dot(barOutput, outgoing);
        s.delta = s.scatter.delta;
        s.refracted = s.scatter.refracted;
    }

    template <class V>
    inline void reconnect(const GradientSink& sink, V* vertices, uint32_t limit) {
        // Reconnect adjacent vertices at fixed material coordinates. The angular
        // density at the detached direction is converted to the material chart by
        // |n_y . (-w)| |U_y x V_y| / r^2 exactly once for each continuous edge.
        for (uint32_t i = limit; i > 0; --i) {
            auto& s = vertices[i - 1];
            const auto wi = s.ray.direction;
            const float r = length(s.hit.position - s.ray.origin);
            if (i > 1 && !vertices[i - 2].delta) {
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
                    const auto g = deltaDirectionAdjoint(prev.normalSign * prev.hit.normal,
                                                         -prev.ray.direction, prev.eta, prev.refracted,
                                                         projectTangent(s.barRayDirection + r * free, wi));
                    prev.bar.normal += prev.normalSign * g.normal;
                    prev.barRayDirection -= g.outgoing;
                }
            }
        }
    }

    constexpr uint32_t cachedScatters = 3;

    // At short depths four complete steps fit in less private storage than
    // the long-path reconnections. Evaluate local light derivatives on the
    // first visit, while the prefix and medium stack are available.
    template <bool pathWithoutRims>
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
            if (!advanceReplay<true, pathWithoutRims>(sink, settings, lights, sample, d, delta, path, s, true, prefix))
                break;
            ++count;
            if (!pathWithoutRims && d < settings.maxAdjointBounces)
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
        reconnect(sink, steps, limit);
    }

    template <bool pathWithoutRims>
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
            const bool hit = advanceReplay<true, pathWithoutRims>(sink, settings, lights, sample, d,
                                                                  previousDelta, path, s, differentiating, prefix);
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
            if (!pathWithoutRims && d < settings.maxAdjointBounces)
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

        reconnect(sink, vertices, limit);
    }
} // namespace Pale::replay

namespace Pale {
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
        const bool specialize = cached && settings.integratorKind == IntegratorKind::pathTracing &&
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
        auto launch = [&]<bool shortPath, bool pathWithoutRims>() {
            const uint32_t dispatchPixels = pathWithoutRims ? activePixels : pixels;
            const size_t total = size_t(dispatchPixels) * settings.adjointSamplesPerPixel;
            const char* name = shortPath ? "Short-path replay" : "Long-path replay";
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
                    const uint32_t localPixel = slot % dispatchPixels;
                    const uint32_t pixel = pathWithoutRims && activeIds ? activeIds[localPixel] : localPixel;
                    const uint32_t sample = settings.pathSampleOffset + uint32_t(slot / dispatchPixels);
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
                        sampleRims, primary};
                    const auto ray = makePrimaryRayFromPixelJitteredFov(
                        sensor.camera, float(pixel % sensor.width), float(pixel / sensor.width), 0.f, 0.f);
                    if constexpr (shortPath)
                        replay::differentiateShortPath<pathWithoutRims>(sink, settings, lights, ray, adjoint, sample);
                    else
                        replay::differentiatePath<pathWithoutRims>(sink, settings, lights, ray, adjoint, sample);
                });
                if (first == 0) dispatch.submitted(event);
            }
        };
        if (cached) {
            if (!specialize || rims) launch.template operator()<true, false>();
            if (specialize) launch.template operator()<true, true>();
        } else if (settings.integratorKind == IntegratorKind::pathTracing && !rims) {
            launch.template operator()<false, true>();
        } else {
            launch.template operator()<false, false>();
        }
    }
} // namespace Pale
