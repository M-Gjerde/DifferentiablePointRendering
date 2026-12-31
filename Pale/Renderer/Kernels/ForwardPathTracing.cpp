#include "RayOrder.h"
#include "ForwardPathTracing.h"
#include "CameraPixelList.h"
#include "Core/ScopedTimer.h"
#include "PrimalKernels.h"
#include "PostprocessKernel.h"
#include "PbrLighting.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace Pale::forward_path {
    // The first two words remain the ping-pong ray counters. Reuse the
    // remaining workspace at each depth, after the preceding trace finishes.
    struct SecondaryOrder {
        static constexpr uint32_t bins = 4096u * 64u;
        static constexpr uint32_t threshold = 65536u;

        static size_t storage(uint32_t capacity) {
            return 2u + (capacity >= threshold ? bins + 3u * size_t(capacity) : 0u);
        }

        // Quantization only affects scheduling. The path, including its
        // origin, direction, sample slot and medium stack, stays untouched.
        static uint32_t key(const Ray& ray, const GPUSceneBuffers& scene) {
            auto cell = [](float x) {
                return uint32_t(sycl::fmin(7.f, sycl::fmax(0.f, 8.f * x)));
            };
            const auto& root = scene.tlasNodes[0];
            const auto o = scene.soleCloudInstance != kInvalidIndex && scene.blasNodes
                ? cloudCoordinates(scene, ray.origin)
                : (ray.origin - root.aabbMin) / (root.aabbMax - root.aabbMin);
            // Use more of the spatial bins for the dense center of the cloud.
            auto locate = [](float v) {
                return uint32_t(sycl::fmin(15.f, sycl::fmax(0.f, 8.f + 36.f * (v - .5f))));
            };
            const uint32_t position = (locate(o.x()) << 8) | (locate(o.y()) << 4) | locate(o.z());
            // Octahedral projection. Morton order keeps adjacent direction
            // cells together when one cell contains less than a subgroup.
            const auto d = ray.direction;
            const float scale = 1.f / (sycl::fabs(d.x()) + sycl::fabs(d.y()) + sycl::fabs(d.z()));
            const float x = d.x() * scale, y = d.y() * scale;
            const float u = d.z() < 0.f ? sycl::copysign(1.f - sycl::fabs(y), x) : x;
            const float v = d.z() < 0.f ? sycl::copysign(1.f - sycl::fabs(x), y) : y;
            const auto spread = [](uint32_t a) {
                return (a & 1u) | ((a & 2u) << 1) | ((a & 4u) << 2);
            };
            return (position << 6) | spread(cell(.5f * u + .5f)) | (spread(cell(.5f * v + .5f)) << 1);
        }

        static const uint32_t* sort(sycl::queue& queue, const CameraGatherArguments* args, const ForwardPathRay* rays,
                                    const uint32_t* active, uint32_t* scratch, uint32_t count) {
            auto* offsets = scratch;
            auto* keys = offsets + bins;
            auto* ranks = keys + count;
            auto* order = ranks + count;
            queue.fill(offsets, 0u, bins);
            queue.parallel_for<class RankForwardSecondaryRays>(sycl::range<1>(count), [=](sycl::id<1> id) {
                const uint32_t i = id[0];
                if (i >= *active) return;
                const uint32_t k = key(rays[i].ray, args->scene);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> counter(offsets[k]);
                keys[i] = k;
                ranks[i] = counter.fetch_add(1u);
            });
            prefixRayBins(queue, offsets, bins);
            queue.parallel_for<class OrderForwardSecondaryRays>(sycl::range<1>(count), [=](sycl::id<1> id) {
                const uint32_t i = id[0];
                if (i < *active) order[offsets[keys[i]] + ranks[i]] = i;
            });
            return order;
        }
    };

    inline float3 environmentMiss(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                  const ForwardPathRay& path, uint32_t depth) {
        // A primary miss remains transparent. Hybrid gathers already include
        // the first environment connection for their non-glossy members.
        if (!depth || !path.includeHitEmission || !settings.includesScatteringOrder(depth) ||
            !(scene.pbrEnvironmentIntensity > 0.f)) return {};
        return path.throughput * path.environmentOcclusion * pbrEnvironmentRadiance(scene, path.ray.direction);
    }

    // Preserve the sampled ray and the order of the scalar products around
    // visibility. Folding throughput or the MIS weight into the BSDF here can
    // change the rounded radiance. Store three floats per vector without padding.
    struct ShadowDraw {
        struct Vector {
            float x, y, z;
            Vector(float3 v) : x(v.x()), y(v.y()), z(v.z()) {}
            float3 value() const { return {x, y, z}; }
        };
        Vector origin, direction, lightPosition, bsdfRadiance, throughput;
        float absoluteCosine, emitterCosine, denominator, misWeight, minimumT;
        uint32_t triangle, lightIndex;
    };

    // With one light sample at most one draw can own each sample slot per
    // bounce. Each lamp can receive the entire wave, even with a skewed CDF.
    struct ShadowQueue {
        ShadowDraw* draws = nullptr;
        uint32_t* slots = nullptr;
        uint32_t* counts = nullptr;
        uint32_t* keys = nullptr;
        uint32_t* ranks = nullptr;
        uint32_t bins = 0;

        void append(const GPUSceneBuffers& scene, uint32_t slot, const ShadowDraw& draw) const {
            draws[slot] = draw;
            const auto key = shadowKey(scene, draw.lightIndex, draw.origin.value());
            keys[slot] = key;
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> counter(counts[key]);
            ranks[slot] = counter.fetch_add(1u);
        }
    };

    static ShadowQueue prepareShadowQueue(RenderPackage& pkg, uint32_t capacity) {
        // Forward and replay are disjoint on the renderer's in-order queue.
        // The primary cache needed by both passes has separate storage.
        const uint32_t bins = pkg.scene.shadowGroupCount * cellsPerShadowGroup;
        const size_t bytes = sizeof(ShadowDraw) * capacity + sizeof(uint32_t) * (3u * capacity + bins + 1u);
        auto* draws = static_cast<ShadowDraw*>(pkg.replayWorkspace->acquire(pkg.queue, bytes));
        if (!draws) return {}; // Use inline lighting if scratch is unavailable.
        auto* slots = reinterpret_cast<uint32_t*>(draws + capacity);
        return {draws, slots, slots + 3u * capacity, slots + capacity, slots + 2u * capacity, bins};
    }

    template <bool shadowBatch>
    static void resolveShadowQueue(sycl::queue& queue, const CameraGatherArguments* arguments,
                                   ShadowQueue shadows, float3* samples, uint32_t count) {
        prefixRayBins(queue, shadows.counts, shadows.bins + 1u);
        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            const auto key = shadows.keys[id[0]];
            if (key != kInvalidIndex)
                shadows.slots[shadows.counts[key] + shadows.ranks[id[0]]] = id[0];
        });
        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            if (id[0] >= shadows.counts[shadows.bins]) return;
            auto scene = arguments->scene;
            scene.pbrMaterials = nullptr;
            scene.hasBlend = false;
            const auto slot = shadows.slots[id[0]];
            const auto& draw = shadows.draws[slot];
            const auto lamp = draw.lightIndex;
            AreaLightSample light{};
            light.positionW = draw.lightPosition.value();
            light.meshTriangleIndex = draw.triangle;
            const Ray ray{draw.origin.value(), draw.direction.value(), draw.minimumT};
            Connection connection;
            if (shadowBatch && scene.lights[lamp].lightType == LightType::Mesh &&
                arguments->settings.rendererDebugLocalLayerDepth.mode == LocalLayerDepthMode::SymmetricRayDepth) {
                connection = meshConnection<false>(scene, arguments->settings, ray, lamp,
                    dot(light.positionW - ray.origin, ray.direction), draw.triangle, nullptr);
            } else {
                using Record = std::conditional_t<shadowBatch, SurfelShadowHit, LocalSurfelLayerHit>;
                connection = connectLight<false, shadowBatch, false, Record>(
                    scene, arguments->settings, ray, lamp, light,
                    [](const auto&, uint32_t, uint32_t, float) {});
            }
            const auto direct = draw.bsdfRadiance.value() *
                (connection.weight() * draw.absoluteCosine * draw.emitterCosine / draw.denominator * draw.misWeight);
            samples[slot] += draw.throughput.value() * direct;
        });
    }

    template <bool countQueries, bool deferShadows>
    inline float3 direct(const GPUSceneBuffers& scene, const PathTracerSettings& settings, const Hit& hit,
                         const Material& m, const DiffuseGuide& guide, rng::Xorshift128& rng, RayExclusion exclusion,
                         const ForwardPathRay& path, ShadowQueue shadows) {
        float3 sum{0.f};
        if (!scene.lightCount || !settings.pathLightSamples) return sum;
        for (uint32_t s=0; s<settings.pathLightSamples; ++s) {
            const uint32_t index=chooseLight(scene,rng.nextFloat());
            const auto light=sampleAreaLightByIndex(scene,settings,index,rng);
            if (!light.valid) continue;
            const auto displacement = light.positionW - hit.position;
            const float side = dot(m.n, displacement) > 0.f ? 1.f : -1.f;
            if (m.mesh || settings.ggxSlabShadingNormal) {
                const auto geometric = dot(hit.normal, m.wo) >= 0.f ? hit.normal : -hit.normal;
                if (dot(geometric, displacement) * side <= 0.f) continue;
            }
            const float distance2 = dot(displacement, displacement);
            if (distance2 <= RayEpsilon * RayEpsilon || light.pdfArea <= 0.f) continue;
            const auto ray = makeEmitterShadowRay(hit.position, displacement, sycl::sqrt(distance2), exclusion);
            const auto wi = ray.direction;
            const float emitterCos=light.cosine(-wi), ci=dot(m.n,wi);
            if (emitterCos<=0.f || ci*side<=0.f) continue;
            const auto bsdf=evaluate(m,wi,guide);
            if (peak(bsdf.f)<=0.f) continue;
            const auto radianceOverPdf=emitterRadianceOverAreaPdf(scene,settings,index,light);
            const float p=selectPdf(scene,index);
            const float lightPdf=p*light.pdfArea*distance2/emitterCos;
            const float weight = mis(settings.pathLightSamples * lightPdf, bsdf.pdf);
            if constexpr (deferShadows) {
                shadows.append(scene, path.sampleSlot,
                               {ray.origin, wi, light.positionW, bsdf.f * radianceOverPdf, path.throughput,
                                sycl::fabs(ci), emitterCos, p * distance2, weight, ray.minimumT,
                                light.meshTriangleIndex, index});
            } else {
                const auto connection =
                    connectLight<countQueries>(scene, settings, ray, index, light,
                                               [](const PointCloudLocalLayer&, uint32_t, uint32_t, float) {});
                sum += bsdf.f * radianceOverPdf * (connection.weight() * sycl::fabs(ci) * emitterCos /
                                                   (p * distance2) * weight);
            }
        }
        return sum/float(settings.pathLightSamples);
    }

    template <bool countQueries = true, bool deferShadows = false>
    inline bool bounce(const GPUSceneBuffers& scene, const PathTracerSettings& settings, const PlanarLightGuide& lights,
                       const CameraGPU& camera, const Hit& hit, uint32_t depth, ForwardPathRay& path,
                       float3& radiance, rng::Xorshift128& rng, ShadowQueue shadows = {},
                       const float3* slabNormal = nullptr) {
        const auto& instance=scene.instances[hit.instance];
        const auto pbr = hit.mesh ? meshPbrIndex(scene, instance.materialIndex) : kInvalidIndex;
        const bool unlit = pbr != kInvalidIndex && scene.pbrMaterials[pbr].unlit;
        const bool includeEmission = path.includeHitEmission && settings.includesScatteringOrder(depth);
        const bool scatterAllowed = depth < settings.pathBounces && path.nextScatterWeight != 0.f;
        // The SSCP JIT fully inlines device calls. Share texture evaluation
        // across unlit and scattering surfaces at this hit.
        MeshSurface surface;
        if (pbr != kInvalidIndex && (unlit ? includeEmission : scatterAllowed)) {
            const float footprint = depth == 0 ? meshPixelFootprint(camera, hit.position) : 0.f;
            surface = evaluateMeshSurface(scene, instance, hit.primitive, hit.barycentric, hit.normal, footprint);
        }
        if (unlit) {
            if (includeEmission) radiance += path.throughput * surface.baseColor;
            return false;
        }
        if (includeEmission) radiance += path.throughput * emitted(scene, settings, hit, path);
        // The BSDF ray also samples direct emission for MIS. Integrate that term before
        // roulette, which only thins the subsequent scattering contribution at this hit.
        if (!scatterAllowed) return false;
        path.throughput*=path.nextScatterWeight;
        path.nextScatterWeight=1.f;
        const auto wo=-path.ray.direction;
        const bool front=dot(hit.normal,wo)>=0.f;
        const auto geometric=front ? hit.normal : -hit.normal;
        // Keep the sampled disk's position, geometric hemisphere and material.
        auto normal = slabNormal && !hit.mesh ? *slabNormal : geometric;
        auto kind = settings.surfelBrdfKind;
        Point point;
        if (pbr != kInvalidIndex) {
            orientMeshSurface(surface, hit.normal, wo);
            point = meshBsdfPoint(surface);
            normal = surface.normal;
            kind = SurfelBrdfKind::Ggx;
        } else if (hit.mesh) {
            const auto& mat=scene.materials[instance.materialIndex];
            if (mat.isEmissive()) return false;
            point.albedo=mat.baseColor;
            point.alpha_r=1.f;
            kind=SurfelBrdfKind::Lambertian;
        } else point=scene.points[hit.primitive];
        const float current=path.mediumCount ? path.mediumIor[path.mediumCount-1] : (front ? 1.f : point.ior);
        const float next=front ? point.ior : (path.mediumCount>1 ? path.mediumIor[path.mediumCount-2] : 1.f);
        Material material(point, kind, normal, wo, next/current, pbr != kInvalidIndex ? &surface : nullptr);
        const bool gatheredDirect = depth == 0 && settings.integratorKind == IntegratorKind::hybrid &&
                                    !traceHybridPrimaryLighting(settings, point, material.kind);
        if (gatheredDirect && settings.pathBounces == 1) return false;
        const auto exclusion = material.rayExclusion(hit.mesh, geometric, settings);
        DiffuseGuide guide;
        if (settings.surfelBrdfKind==SurfelBrdfKind::Ggx && settings.pathLightSamples &&
            depth+1<settings.pathBounces && material.opaque*(1.f-material.opaqueSpec)>0.f)
            guide=reflectedLightDirections(lights,hit.position,normal);
        if (!gatheredDirect && !material.idealConductor()) {
            // Consume the same random numbers even for a suppressed source.
            auto light = direct<countQueries, deferShadows>(scene, settings, hit, material, guide, rng, exclusion,
                                                           path, shadows);
            if constexpr (!deferShadows) {
                if (scene.pbrLightCount) {
                    light += estimatePbrLights<countQueries>(scene, settings, hit.position, normal, exclusion,
                        [&](float3 wi) { return evaluate(material, wi, guide).f; }, geometric);
                }
                if (settings.includesScatteringOrder(depth+1u)) radiance+=path.throughput*light;
            }
        }
        // A scatter straight to a lamp is also direct light. Later scatters can
        // still shade this same hit, even when the hit is itself emissive.
        path.includeHitEmission = !gatheredDirect;
        const auto scatter=sample(material,rng,guide);
        if ((material.mesh || slabNormal) && dot(scatter.wi, geometric) * dot(scatter.wi, normal) <= 0.f) return false;
        path.environmentOcclusion = material.mesh ? surface.occlusion : 1.f;
        path.throughput*=scatter.weight;
        if (!(peak(path.throughput)>0.f) || !sycl::isfinite(path.throughput.x()) ||
            !sycl::isfinite(path.throughput.y()) || !sycl::isfinite(path.throughput.z())) return false;
        if (scatter.refracted && !material.thinSheet()) {
            if (front) path.mediumIor[path.mediumCount++]=next;
            else if (path.mediumCount) --path.mediumCount;
            path.rouletteEtaScale*=square(material.eta);
        }
        if (depth+1>=settings.pathRouletteStart && depth+1<settings.pathBounces) {
            const float bsdfSurvival=sycl::clamp(peak(path.throughput)*path.rouletteEtaScale,.05f,.98f);
            // Emitter-directed continuations are sampled to reach bright radiance. Their small
            // inverse-PDF weight alone is a poor roulette criterion. Marginalize which proposal
            // generated this direction, with survival one for the guide and ordinary BSDF roulette.
            const float survival=scatter.guideShare+(1.f-scatter.guideShare)*bsdfSurvival;
            path.nextScatterWeight=rng.nextFloat()<survival ? 1.f/survival : 0.f;
        }
        path.previousPdf=scatter.marginalPdf;
        path.ray = exclusion.launch(hit.position, normalize(scatter.wi));
        return true;
    }

    // Start at a known camera hit. Its compositing weight is applied outside
    // the path so that low coverage cannot thin it again through roulette.
    [[gnu::noinline]] inline float3 hybridMember(
        const GPUSceneBuffers& scene, const PathTracerSettings& settings, const PlanarLightGuide& lights,
        const CameraGPU& camera, Ray cameraRay, Hit hit, uint64_t pathId, uint32_t sampleIndex) {
        ForwardPathRay path;
        path.ray = cameraRay;
        path.includeHitEmission = false; // Camera gather already owns visible emission.
        float3 radiance{};
        for (uint32_t depth = 0; depth <= settings.pathBounces; ++depth) {
            rng::Xorshift128 rng(rng::makeSeed(settings.seed, pathId, depth, rng::kStreamTraversal, sampleIndex));
            if (depth == 0) {
                // Reserve the path tracer's layer draw to keep scattering samples
                // identical on a single opaque surfel. No visibility test here.
                if (!hit.mesh) rng.nextUint();
            } else if (!intersect(scene, settings, path.ray, rng, hit, {}, 0, depth == settings.pathBounces)) {
                radiance += environmentMiss(scene, settings, path, depth);
                break;
            }
            if (!bounce(scene, settings, lights, camera, hit, depth, path, radiance, rng)) break;
            if (!path.includeHitEmission && path.nextScatterWeight == 0.f) break;
        }
        return radiance;
    }

    // Enumerate the same members and transmission prefixes as the camera
    // gather. Only rays leaving those members sample opacity.
    inline float3 hybridSample(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                               const PlanarLightGuide& lights, const CameraGPU& camera, Ray ray,
                               uint32_t pixel, uint32_t sampleIndex) {
        // Trace continuations in camera order without reserving a hit for
        // every possible layer/member pair in each GPU work-item.
        float3 radiance{};
        float transmission = 1.f;
        uint32_t branch = 0;
        const auto add = [&](const Hit& hit, float weight, uint32_t index) {
            const uint64_t pathId = (uint64_t(index) << 32) | pixel;
            radiance += weight * hybridMember(scene, settings, lights, camera, ray, hit, pathId, sampleIndex);
        };
        walkLayers(scene, settings, ray,
            [&](const PointCloudLocalLayer& layer, uint32_t instance) {
                for (uint32_t i = 0; i < layer.hitCount; ++i, ++branch) {
                    const float weight = transmission * layer.weight[i];
                    if (weight <= 0.f) continue;
                    const auto& member = layer.hits[i];
                    if (settings.pathBounces == 1 && !traceHybridPrimaryLighting(
                            settings, scene.points[member.primitiveIndex], settings.surfelBrdfKind)) continue;
                    add(surfelHit(scene, member, instance), weight, branch);
                }
                transmission *= layer.transmission;
                return transmission == 0.f;
            },
            [&](const WorldHit& world) {
                add(meshHit(world), transmission * world.alphaGeom, branch++);
                transmission *= 1.f - world.alphaGeom;
                return transmission <= 0.f;
            });
        return radiance;
    }
}

namespace Pale {
    void freeForwardPaths(sycl::queue& queue,ForwardPathWorkspace& w) {
        for (auto* ptr : w.rays) if (ptr) sycl::free(ptr,queue);
        if (w.counts) sycl::free(w.counts,queue);
        if (w.samples) sycl::free(w.samples,queue);
        if (w.primaryHits.instances) sycl::free(w.primaryHits.instances,queue);
        if (w.primaryHits.records) sycl::free(w.primaryHits.records,queue);
        w={};
    }

    // Both gathers record the slabs they actually visit. On a truncated
    // batched prefix the sampler restarts the original ray with its RNG intact,
    // so a partially consumed batch never loses its lookahead.
    static PrimaryHitCache preparePrimaryHits(RenderPackage& pkg, ForwardPathWorkspace& w, const SensorGPU& sensor) {
        const auto settings = pkg.settings;
        const size_t pixels = size_t(sensor.width) * sensor.height;
        if (settings.sharedHeightEnabled || settings.integratorKind != IntegratorKind::pathTracing ||
            !pixels || pixels > UINT32_MAX)
            return {};
        // Even a single draw reuses the gather in forward transport and replay.
        // Start with the sparse film budget. If a view overflows it, grow once
        // on the next gather, up to 768 x 768 full prefixes (1,296 MiB).
        constexpr size_t maxRecords = 27u * 1024u * 1024u;
        constexpr size_t stride = PrimaryHitRecord::recordsPerActiveRay;
        const size_t capacity = std::max<size_t>(pixels, w.primaryCapacity);
        const size_t sparse = capacity * PrimaryHitRecord::recordsPerPixel;
        const size_t budget = std::min(maxRecords, w.peakActivePixels * stride > sparse ? capacity * stride : sparse);
        if (pixels > w.primaryCapacity || budget > w.primaryRecordBudget) {
            pkg.queue.wait_and_throw();
            // Compaction and staged replay need only the pixel list. Bound
            // prefix storage independently of film size and keep the list
            // usable even when no records fit. Overflow rays retrace normally.
            const auto allocate = [&]<class T>(size_t n) -> T* {
                try {
                    return sycl::malloc_device<T>(n, pkg.queue);
                } catch (const sycl::exception& e) {
                    if (e.code() != sycl::errc::memory_allocation) throw;
                } catch (const std::bad_alloc&) {}
                return nullptr;
            };
            auto& cache = w.primaryHits;
            if (pixels > w.primaryCapacity) {
                if (cache.instances) sycl::free(cache.instances, pkg.queue);
                cache.instances = allocate.template operator()<uint32_t>(CameraPixelList::storage(pixels));
                w.primaryCapacity = cache.instances ? static_cast<uint32_t>(pixels) : 0u;
                if (!cache.instances) return {};
            }
            if (cache.records) sycl::free(cache.records, pkg.queue);
            cache.records = nullptr;
            cache.recordCapacity = 0;
            w.primaryRecordBudget = static_cast<uint32_t>(budget);
            for (size_t n = budget; n >= stride; n /= 2) {
                cache.records = allocate.template operator()<PrimaryHitRecord>(n);
                if (cache.records) {
                    cache.recordCapacity = static_cast<uint32_t>(n);
                    break;
                }
                if (n <= 1024u * 1024u) break;
            }
        }
        // On dense films a full prefix for every active ray can exceed the
        // arena. Spread the same storage across the observed working set.
        // A short prefix still avoids retracing the first sampled slab.
        auto cache = w.primaryHits;
        const auto active = std::clamp<size_t>(w.peakActivePixels, 1u, pixels);
        cache.recordStride = std::clamp<size_t>(cache.recordCapacity / active, 3u, stride);
        return cache;
    }

    // A center-camera geometric miss has zero path radiance at every sample.
    // Keep IDs in gather order and restore the gathered alpha on these misses.
    static uint32_t compactCameraPixels(sycl::queue& queue, const SensorGPU& sensor,
                                        const PrimaryHitCache primary, const uint32_t pixels) {
        const CameraPixelList list(primary, pixels);
        constexpr size_t groupSize = CameraPixelList::groupSize;
        const size_t groups = CameraPixelList::groups(pixels);
        queue.parallel_for<class RankCameraPixels>(sycl::nd_range<1>{{groups * groupSize}, {groupSize}},
            [=](sycl::nd_item<1> item) {
                const uint32_t lane = item.get_global_linear_id();
                const uint32_t i = cameraPixelIndex(lane, sensor.width, sensor.height);
                const uint32_t present = lane < pixels && primary.instances[i] != kInvalidIndex;
                const uint32_t rank = sycl::exclusive_scan_over_group(item.get_group(), present, sycl::plus<uint32_t>{});
                if (lane < pixels) {
                    list.localRanks[lane] = present ? rank : kInvalidIndex;
                    if (!present) sensor.framebuffer[i] = float4{0.f, 0.f, 0.f, sensor.framebuffer[i].w()};
                }
                if (item.get_local_linear_id() + 1 == groupSize)
                    list.offsets[item.get_group_linear_id()] = rank + present;
            });
        queue.single_task<class PrefixCameraPixelGroups>([=]() {
            uint32_t total = 0;
            for (size_t g = 0; g < groups; ++g) {
                const uint32_t n = list.offsets[g];
                list.offsets[g] = total;
                total += n;
            }
            *list.count = total;
        });
        uint32_t count;
        auto copied = queue.memcpy(&count, list.count, sizeof(count));
        queue.parallel_for<class ScatterCameraPixels>(sycl::range<1>(pixels), [=](sycl::id<1> id) {
            const uint32_t i = id[0], rank = list.localRanks[i];
            if (rank != kInvalidIndex)
                list.pixels[list.offsets[i / groupSize] + rank] = cameraPixelIndex(i, sensor.width, sensor.height);
        });
        copied.wait_and_throw();
        return count;
    }

    void submitForwardPaths(RenderPackage& pkg,ForwardPathWorkspace& w,const PlanarLightGuide& guide) {
        const auto settings=pkg.settings;
        const auto scene=pkg.scene;
        auto& queue=pkg.queue;
        if (!settings.pathSamples || !settings.pathBounces || settings.pathBounces>12)
            throw std::invalid_argument("Path tracing requires 1–12 bounces and at least one sample");
        const bool hybrid = settings.integratorKind == IntegratorKind::hybrid;
        const bool sortSecondary = scene.pointCount && scene.tlasNodeCount;
        if (uint64_t(settings.pathSampleOffset) + settings.pathSamples - 1 > UINT32_MAX)
            throw std::invalid_argument("Path sample interval exceeds the index range");
        if (hybrid && settings.sharedHeightEnabled)
            throw std::invalid_argument("Hybrid lighting requires the standard surfel traversal");
        if (hybrid && uint64_t(CameraLightSamples::groupCount(settings)) * settings.emitterSamples > UINT32_MAX)
            throw std::invalid_argument("Hybrid direct-light sample count exceeds the index range");
        for (const auto& sensor : pkg.sensors) {
            const uint32_t pixels=sensor.width*sensor.height;
            if (!pixels) continue;
            // A wide wave fits eight samples for up to 440 Ki active pixels.
            // Keep the smaller workspace for low-resolution and hybrid paths.
            constexpr uint32_t standardWave = 1u << 20;
            const bool wide = pixels >= standardWave && settings.pathSamples >= 8 && scene.triangleCount &&
                              settings.integratorKind == IntegratorKind::pathTracing && !settings.sharedHeightEnabled;
            const uint32_t preferred = hybrid ? 131072u : (wide ? 8u * 440u * 1024u : standardWave);
            const uint32_t limit = std::min(preferred, w.wavefrontLimit);
            const uint32_t capacity = static_cast<uint32_t>(
                std::min<uint64_t>(limit, uint64_t(pixels) * settings.pathSamples));
            if (capacity > w.capacity || (!hybrid && !w.counts)) {
                const auto wavefrontLimit = w.wavefrontLimit;
                queue.wait_and_throw();
                freeForwardPaths(queue, w);
                auto allocate = [&](uint32_t n) {
                    try {
                        w.samples = sycl::malloc_device<float3>(n, queue);
                        if (!w.samples)
                            throw std::bad_alloc();
                        if (!hybrid) {
                            for (auto& rays : w.rays) {
                                rays = sycl::malloc_device<ForwardPathRay>(n, queue);
                                if (!rays)
                                    throw std::bad_alloc();
                            }
                            w.counts = sycl::malloc_device<uint32_t>(forward_path::SecondaryOrder::storage(n), queue);
                            if (!w.counts)
                                throw std::bad_alloc();
                        }
                        w.capacity = n;
                    } catch (...) {
                        freeForwardPaths(queue, w);
                        throw;
                    }
                };
                for (uint32_t n = capacity;; n = n > standardWave ? standardWave : 262144u) {
                    try {
                        allocate(n);
                        w.wavefrontLimit = n == capacity ? wavefrontLimit : n;
                        break;
                    } catch (const sycl::exception& error) {
                        if (error.code() != sycl::errc::memory_allocation || n <= 262144u)
                            throw;
                    } catch (const std::bad_alloc&) {
                        if (n <= 262144u) throw;
                    }
                }
            }
        }
        for (uint32_t cameraIndex=0; cameraIndex<pkg.sensors.size(); ++cameraIndex) {
            const auto sensor=pkg.sensors[cameraIndex];
            const uint32_t pixels=sensor.width*sensor.height;
            if (!pixels) continue;
            // Keep deterministic primary coverage and the existing depth/picking outputs.
            auto primary = preparePrimaryHits(pkg, w, sensor);
            // The camera upload also supplies the following path kernels on
            // this in-order queue. Compaction fills the list after gathering.
            if (primary.instances) {
                const CameraPixelList list(primary, pixels);
                primary.activePixelIds = list.pixels;
                // The gather uses the scan count as a temporary arena cursor.
                // The subsequent on-device prefix scan writes the active count.
                queue.fill(list.count, 0u, 1);
            }
            auto coverage=pkg;
            coverage.primaryHits = primary;
            if (!hybrid || !settings.includesScatteringOrder(1u)) coverage.settings.emitterSamples=0;
            {
                ScopedTimer gather("Forward paths: coverage and gather");
                launchCameraGatherKernel(coverage, cameraIndex, !hybrid);
                if (ScopedTimerDetail::isProfilingEnabled()) queue.wait_and_throw();
            }
            ScopedTimer paths(hybrid ? "Forward paths: hybrid continuation" : "Forward paths: transport");
            if (primary.instances) {
                primary.activePixelCount = compactCameraPixels(queue, sensor, primary, pixels);
                w.peakActivePixels = std::max(w.peakActivePixels, primary.activePixelCount);
            }
            if (pkg.sensors.size() == 1) pkg.primaryHits = primary;
            const auto* arguments = pkg.cameraArguments;
            const auto camera = sensor.camera;
            const auto* activeIds = primary.activePixelIds;
            const uint32_t activePixels = activeIds ? primary.activePixelCount : pixels;
            const bool plainScene = !scene.pbrMaterials && !scene.pbrLightCount && !scene.hasBlend &&
                                    scene.pbrEnvironmentIntensity == 0.f;
            forward_path::ShadowQueue shadows{};
            if (activePixels && !hybrid && plainScene && !scene.profileCounters && pkg.replayWorkspace &&
                settings.pathLightSamples == 1 && scene.shadowGroupCount && scene.shadowGroupCount <= 8u)
                shadows = forward_path::prepareShadowQueue(pkg, w.capacity);
            for (uint32_t first=0; first<activePixels;) {
                const uint32_t tile=std::min(activePixels-first,w.capacity);
                const auto pixelId = [=](uint32_t local) { return activeIds ? activeIds[first + local] : first + local; };
                for (uint32_t base=0;base<settings.pathSamples;) {
                    const uint32_t batch=std::min(settings.pathSamples-base,w.capacity/tile);
                    const uint32_t count=tile*batch;
                    auto* samples=w.samples;
                    const auto width = sensor.width;
                    const auto cameraRay = [width](const CameraGPU& view, uint32_t pixel) {
                        return makePrimaryRayFromPixelJitteredFov(view, float(pixel % width),
                                                                 float(pixel / width), 0.f, 0.f);
                    };
                    if (hybrid) {
                        const auto* framebuffer = sensor.framebuffer;
                        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                            const uint32_t slot = id[0], pixel = first + slot % tile;
                            const uint32_t sample = settings.pathSampleOffset + base + slot / tile;
                            samples[slot] = framebuffer[pixel].w() > 0.f
                                ? forward_path::hybridSample(arguments->scene, settings, guide, camera, cameraRay(camera, pixel), pixel, sample)
                                : float3{0.f};
                        });
                    } else {
                        queue.fill(w.counts,count,1);
                        for (uint32_t d=0;d<=settings.pathBounces;++d) {
                            auto* in=w.rays[d%2]; auto* out=w.rays[(d+1)%2];
                            // Capturing the two offset pointers separately makes
                            // odd and even bounces compile identical kernels twice.
                            auto* counts = w.counts;
                            queue.fill(counts + (d+1)%2, 0u, 1);
                            const uint32_t* order = nullptr;
                            if (sortSecondary && d && d < settings.pathBounces &&
                                count >= forward_path::SecondaryOrder::threshold)
                                order = forward_path::SecondaryOrder::sort(
                                    queue, arguments, in, counts + d%2, counts + 2, count);
                            // Exclude the texture and environment branches from the
                            // common training kernel only when the scene cannot use them.
                            auto trace = [&]<bool countQueries, bool noPbr = false, bool deferShadows = false,
                                             bool secondaryBatch = false, bool unguidedGgx = false>() {
                                constexpr uint32_t group = 64;
                                const uint32_t padded = (count + group - 1) / group * group;
                                queue.parallel_for(sycl::nd_range<1>{{padded}, {group}}, [=](sycl::nd_item<1> it) {
                                    const uint32_t slot = it.get_global_linear_id();
                                    ForwardPathRay ray;
                                    uint32_t survives = 0;
                                    if (slot < counts[d%2]) {
                                        auto scene = arguments->scene;
                                        auto transport = settings;
                                        if constexpr (unguidedGgx) {
                                            transport.ggxSlabShadingNormal = false;
                                            transport.surfelBrdfKind = SurfelBrdfKind::Ggx;
                                            transport.integratorKind = IntegratorKind::pathTracing;
                                            transport.pathLightSamples = 1u;
                                            transport.stableGgx = true;
                                        }
                                        if constexpr (noPbr) {
                                            scene.pbrMaterials = nullptr;
                                            scene.pbrLightCount = 0;
                                            scene.pbrEnvironmentIntensity = 0.f;
                                            scene.hasBlend = false;
                                        }
                                        const auto& primary = arguments->cache;
                                        // Construct the primary directly in the tracing lane. Group its
                                        // draws by pixel but keep sample-major slots for RNG and reduction.
                                        if (d)
                                            ray = in[order ? order[slot] : slot];
                                        else
                                            ray.sampleSlot = (slot % batch) * tile + slot / batch;
                                        const uint32_t local = first + ray.sampleSlot % tile;
                                        const uint32_t pixel = primary.activePixelIds ? primary.activePixelIds[local] : local;
                                        if (!d) ray.ray = cameraRay(camera, pixel);
                                        const uint32_t sample =
                                            settings.pathSampleOffset + base + ray.sampleSlot / tile;
                                        rng::Xorshift128 rng(
                                            rng::makeSeed(settings.seed, pixel, d, rng::kStreamTraversal, sample));
                                        auto color = d ? samples[ray.sampleSlot] : float3{0.f};
                                        forward_path::Hit hit;
                                        float3 slabNormal{};
                                        auto* shading = transport.ggxSlabShadingNormal && d < settings.pathBounces
                                            ? &slabNormal : nullptr;
                                        if (forward_path::intersect<countQueries, secondaryBatch>(scene, transport, ray.ray, rng, hit,
                                                d == 0 ? primary : PrimaryHitCache{}, pixel, d == settings.pathBounces, shading))
                                            survives = forward_path::bounce<countQueries, deferShadows>(
                                                scene, transport, unguidedGgx ? PlanarLightGuide{} : guide,
                                                camera, hit, d, ray, color, rng, shadows, shading);
                                        else
                                            color += forward_path::environmentMiss(scene, settings, ray, d);
                                        samples[ray.sampleSlot] = color;
                                    }
                                    const auto subgroup = it.get_sub_group();
                                    const uint32_t offset =
                                        sycl::exclusive_scan_over_group(subgroup, survives, sycl::plus<uint32_t>());
                                    const uint32_t total =
                                        sycl::reduce_over_group(subgroup, survives, sycl::plus<uint32_t>());
                                    uint32_t start = 0;
                                    if (subgroup.leader() && total) {
                                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                         sycl::memory_scope::device,
                                                         sycl::access::address_space::global_space>
                                            counter(counts[(d+1)%2]);
                                        start = counter.fetch_add(total);
                                    }
                                    start = sycl::group_broadcast(subgroup, start);
                                    if (survives)
                                        out[start + offset] = ray;
                                });
                            };
                            if (shadows.draws && d < settings.pathBounces && settings.includesScatteringOrder(d + 1u)) {
                                // Resolve even paths that died at this scatter, before
                                // the next bounce can add to their original sample.
                                queue.fill(shadows.counts, 0u, shadows.bins + 1u);
                                queue.fill(shadows.keys, kInvalidIndex, count);
                                const bool batched = forward_path::canBatchTransport(scene, settings);
                                // An empty guide cannot generate a reflected-light proposal.
                                // Make that known at compile time in the common GGX path so
                                // every ray avoids carrying the guide and its sampling code.
                                if (batched && !guide.count && settings.surfelBrdfKind == SurfelBrdfKind::Ggx &&
                                    settings.integratorKind == IntegratorKind::pathTracing &&
                                    !settings.ggxSlabShadingNormal && settings.stableGgx) {
                                    if (d)
                                        trace.template operator()<false, true, true, true, true>();
                                    else
                                        trace.template operator()<false, true, true, false, true>();
                                } else if (batched && d)
                                    trace.template operator()<false, true, true, true>();
                                else
                                    trace.template operator()<false, true, true>();
                                if (batched)
                                    forward_path::resolveShadowQueue<true>(queue, arguments, shadows, samples, count);
                                else
                                    forward_path::resolveShadowQueue<false>(queue, arguments, shadows, samples, count);
                            } else if (scene.profileCounters)
                                trace.template operator()<true>();
                            else if (plainScene)
                                trace.template operator()<false, true>();
                            else
                                trace.template operator()<false>();
                        }
                    }
                    queue.parallel_for(sycl::range<1>(tile),[=](sycl::id<1> id) {
                        const auto pixel=pixelId(id[0]);
                        auto value=sensor.framebuffer[pixel];
                        const float3 previous{value.x(), value.y(), value.z()};
                        float3 rgb = !hybrid && base ? previous : float3{0.f};
                        for (uint32_t s=0;s<batch;++s) rgb+=samples[id[0]+s*tile]/float(settings.pathSamples);
                        if (hybrid) rgb += previous;
                        sensor.framebuffer[pixel]=float4{rgb,value.w()};
                    });
                    base+=batch;
                }
                first+=tile;
            }
            if (ScopedTimerDetail::isProfilingEnabled()) queue.wait_and_throw();
        }
        ScopedTimer postprocess("Forward paths: postprocess");
        launchPostProcessKernel(pkg);
        if (ScopedTimerDetail::isProfilingEnabled()) queue.wait_and_throw();
    }
}
