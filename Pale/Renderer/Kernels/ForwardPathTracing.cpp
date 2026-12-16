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
    // Replace counts with exclusive bucket starts. One group scans contiguous
    // tiles on the in-order renderer queue, without a host count or readback.
    static void prefixRayBins(sycl::queue& queue, uint32_t* bins, uint32_t binCount) {
        constexpr uint32_t threads = 128, width = 8;
        queue.parallel_for(sycl::nd_range<1>{{threads}, {threads}}, [=](sycl::nd_item<1> it) {
            uint32_t carry = 0;
            for (uint32_t base = 0; base < binCount; base += threads * width) {
                const uint32_t first = base + it.get_local_linear_id() * width;
                uint32_t local[width], total = 0;
                for (uint32_t j = 0; j < width; ++j) {
                    local[j] = total;
                    if (first + j < binCount) total += bins[first + j];
                }
                const auto group = it.get_group();
                const uint32_t start = carry + sycl::exclusive_scan_over_group(group, total, sycl::plus<uint32_t>{});
                for (uint32_t j = 0; j < width; ++j)
                    if (first + j < binCount) bins[first + j] = start + local[j];
                carry = sycl::group_broadcast(group, start + total, threads - 1);
            }
        });
    }

    // The first two words remain the ping-pong ray counters. Reuse the
    // remaining workspace at each depth, after the preceding trace finishes.
    struct SecondaryOrder {
        static constexpr uint32_t bins = 512u * 64u;
        static constexpr uint32_t threshold = 65536u;

        static size_t storage(uint32_t capacity) {
            return 2u + (capacity >= threshold ? bins + 3u * size_t(capacity) : 0u);
        }

        // Quantization only affects scheduling. The path, including its
        // origin, direction, sample slot and medium stack, stays untouched.
        static uint32_t key(const Ray& ray, const TLASNode& root) {
            auto cell = [](float x) {
                return uint32_t(sycl::fmin(7.f, sycl::fmax(0.f, 8.f * x)));
            };
            const auto o = (ray.origin - root.aabbMin) / (root.aabbMax - root.aabbMin);
            const uint32_t position = (cell(o.x()) << 6) | (cell(o.y()) << 3) | cell(o.z());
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

        static const uint32_t* sort(sycl::queue& queue, const TLASNode* root, const ForwardPathRay* rays,
                                    const uint32_t* active, uint32_t* scratch, uint32_t count) {
            auto* offsets = scratch;
            auto* keys = offsets + bins;
            auto* ranks = keys + count;
            auto* order = ranks + count;
            queue.fill(offsets, 0u, bins);
            queue.parallel_for<class RankForwardSecondaryRays>(sycl::range<1>(count), [=](sycl::id<1> id) {
                const uint32_t i = id[0];
                if (i >= *active) return;
                const uint32_t k = key(rays[i].ray, *root);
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
        float absoluteCosine, emitterCosine, denominator, misWeight;
        uint32_t triangle;
    };

    // With one light sample at most one draw can own each sample slot per
    // bounce. Each lamp can receive the entire wave, even with a skewed CDF.
    struct ShadowQueue {
        ShadowDraw* draws = nullptr;
        uint32_t* slots = nullptr;
        uint32_t* counts = nullptr;
        uint32_t stride = 0;

        void append(uint32_t lamp, uint32_t slot, const ShadowDraw& draw) const {
            draws[slot] = draw;
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> counter(counts[lamp]);
            slots[size_t(lamp) * stride + counter.fetch_add(1u)] = slot;
        }
    };

    static ShadowQueue prepareShadowQueue(RenderPackage& pkg, uint32_t capacity) {
        // Forward and replay are disjoint on the renderer's in-order queue.
        // The primary cache needed by both passes has separate storage.
        const size_t lamps = pkg.scene.lightCount;
        const size_t slotCount = lamps * capacity;
        const size_t bytes = sizeof(ShadowDraw) * capacity + sizeof(uint32_t) * (slotCount + lamps);
        auto* draws = static_cast<ShadowDraw*>(pkg.replayWorkspace->acquire(pkg.queue, bytes));
        if (!draws) return {}; // Use inline lighting if scratch is unavailable.
        auto* slots = reinterpret_cast<uint32_t*>(draws + capacity);
        return {draws, slots, slots + slotCount, capacity};
    }

    template <bool shadowBatch>
    static void resolveShadowQueue(sycl::queue& queue, const CameraGatherArguments* arguments,
                                   ShadowQueue shadows, float3* samples, uint32_t count) {
        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            auto scene = arguments->scene;
            scene.pbrMaterials = nullptr;
            scene.hasBlend = false;
            uint32_t rank = id[0], lamp = 0;
            for (; lamp < scene.lightCount; ++lamp) {
                const auto n = shadows.counts[lamp];
                if (rank < n) break;
                rank -= n;
            }
            if (lamp == scene.lightCount) return;
            const auto slot = shadows.slots[size_t(lamp) * shadows.stride + rank];
            const auto& draw = shadows.draws[slot];
            AreaLightSample light{};
            light.positionW = draw.lightPosition.value();
            light.meshTriangleIndex = draw.triangle;
            const auto connection = connectLight<false, shadowBatch>(
                scene, arguments->settings, {draw.origin.value(), draw.direction.value()}, lamp, light,
                [](const PointCloudLocalLayer&, uint32_t, uint32_t, float) {});
            const auto direct = draw.bsdfRadiance.value() *
                (connection.weight() * draw.absoluteCosine * draw.emitterCosine / draw.denominator * draw.misWeight);
            samples[slot] += draw.throughput.value() * direct;
        });
    }

    template <bool countQueries, bool deferShadows>
    inline float3 direct(const GPUSceneBuffers& scene, const PathTracerSettings& settings, const Hit& hit,
                         const Material& m, const DiffuseGuide& guide, rng::Xorshift128& rng, float eps,
                         const ForwardPathRay& path, ShadowQueue shadows) {
        float3 sum{0.f};
        if (!scene.lightCount || !settings.pathLightSamples) return sum;
        for (uint32_t s=0; s<settings.pathLightSamples; ++s) {
            const uint32_t index=chooseLight(scene,rng.nextFloat());
            const auto light=sampleAreaLightByIndex(scene,settings,index,rng);
            if (!light.valid) continue;
            const float side=dot(m.n,light.positionW-hit.position)>0.f ? 1.f : -1.f;
            auto offsetNormal = m.n;
            if (m.mesh) {
                offsetNormal = dot(hit.normal, m.wo) >= 0.f ? hit.normal : -hit.normal;
                if (dot(offsetNormal, light.positionW - hit.position) * side <= 0.f) continue;
            }
            const auto start=hit.position+(side*eps)*offsetNormal;
            const auto displacement=light.positionW-start;
            const float distance2=dot(displacement,displacement);
            if (distance2<=0.f || light.pdfArea<=0.f) continue;
            const auto wi=displacement/sycl::sqrt(distance2);
            const float emitterCos=light.cosine(-wi), ci=dot(m.n,wi);
            if (emitterCos<=0.f || ci*side<=0.f) continue;
            const auto bsdf=evaluate(m,wi,guide);
            if (peak(bsdf.f)<=0.f) continue;
            const auto radianceOverPdf=emitterRadianceOverAreaPdf(scene,settings,index,light);
            const float p=selectPdf(scene,index);
            const float lightPdf=p*light.pdfArea*distance2/emitterCos;
            const float weight = mis(settings.pathLightSamples * lightPdf, bsdf.pdf);
            if constexpr (deferShadows) {
                shadows.append(index, path.sampleSlot,
                               {start, wi, light.positionW, bsdf.f * radianceOverPdf, path.throughput,
                                sycl::fabs(ci), emitterCos, p * distance2, weight, light.meshTriangleIndex});
            } else {
                const auto connection =
                    connectLight<countQueries>(scene, settings, {start, wi}, index, light,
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
                       float3& radiance, rng::Xorshift128& rng, ShadowQueue shadows = {}) {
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
        auto normal = geometric;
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
        const float eps=material.rayOffset(hit.mesh, rendererDebugLocalLayerDepthEpsilon(settings));
        DiffuseGuide guide;
        if (settings.surfelBrdfKind==SurfelBrdfKind::Ggx && settings.pathLightSamples &&
            depth+1<settings.pathBounces && material.opaque*(1.f-material.opaqueSpec)>0.f)
            guide=reflectedLightDirections(lights,hit.position,normal);
        if (!gatheredDirect && !material.idealConductor()) {
            // Consume the same random numbers even for a suppressed source.
            auto light = direct<countQueries, deferShadows>(scene, settings, hit, material, guide, rng, eps,
                                                           path, shadows);
            if constexpr (!deferShadows) {
                if (scene.pbrLightCount) {
                    light += estimatePbrLights<countQueries>(scene, settings, hit.position, normal, eps,
                        [&](float3 wi) { return evaluate(material, wi, guide).f; }, geometric);
                }
                if (settings.includesScatteringOrder(depth+1u)) radiance+=path.throughput*light;
            }
        }
        // A scatter straight to a lamp is also direct light. Later scatters can
        // still shade this same hit, even when the hit is itself emissive.
        path.includeHitEmission = !gatheredDirect;
        const auto scatter=sample(material,rng,guide);
        if (material.mesh && dot(scatter.wi, geometric) * dot(scatter.wi, normal) <= 0.f) return false;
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
        path.ray={hit.position+(dot(geometric,scatter.wi)>0.f?eps:-eps)*geometric,normalize(scatter.wi)};
        path.previousVertex=path.ray.origin;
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
        struct CameraBranch {
            Hit hit;
            float weight;
            uint32_t index;
        };
        CameraBranch branches[kMaxSplatEventsPerRay * kMaxLocalSurfelHits + 1];
        float transmission = 1.f;
        uint32_t branch = 0;
        uint32_t count = 0;
        const auto add = [&](const Hit& hit, float weight, uint32_t index) {
            branches[count++] = {hit, weight, index};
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
        // Keep continuation transport at one call site. The device compiler
        // otherwise inlines it into both traversal loops and both hit visitors.
        float3 radiance{};
        for (uint32_t i = 0; i < count; ++i) {
            const auto& member = branches[i];
            const uint64_t pathId = (uint64_t(member.index) << 32) | pixel;
            radiance += member.weight * hybridMember(scene, settings, lights, camera, ray, member.hit, pathId, sampleIndex);
        }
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

    // The batched pure-cloud walk owns its lookahead across null events. Use
    // this cache only where the production walk already advances slab by slab.
    static PrimaryHitCache preparePrimaryHits(RenderPackage& pkg, ForwardPathWorkspace& w, const SensorGPU& sensor) {
        const auto settings = pkg.settings;
        const auto scene = pkg.scene;
        const size_t pixels = size_t(sensor.width) * sensor.height;
        if (settings.sharedHeightEnabled || settings.integratorKind != IntegratorKind::pathTracing ||
            settings.pathSamples < 2 ||
            (!scene.triangleCount && scene.soleCloudInstance != kInvalidIndex &&
             rendererDebugPointHitBatchSize(settings) > 1) ||
            !pixels || pixels > 262144)
            return {};
        if (pixels > w.primaryCapacity) {
            pkg.queue.wait_and_throw();
            if (w.primaryHits.records) sycl::free(w.primaryHits.records, pkg.queue);
            if (w.primaryHits.instances) sycl::free(w.primaryHits.instances, pkg.queue);
            w.primaryHits = {};
            w.primaryCapacity = 0;
            const size_t recordCount = pixels * PrimaryHitRecord::recordsPerRay;
            PrimaryHitRecord* records = nullptr;
            uint32_t* instances = nullptr;
            try {
                records = sycl::malloc_device<PrimaryHitRecord>(recordCount, pkg.queue);
                if (!records) return {};
                instances = sycl::malloc_device<uint32_t>(CameraPixelList::storage(pixels), pkg.queue);
            } catch (const sycl::exception& e) {
                if (records) sycl::free(records, pkg.queue);
                if (e.code() != sycl::errc::memory_allocation) throw;
                return {};
            } catch (const std::bad_alloc&) {
                if (records) sycl::free(records, pkg.queue);
                return {};
            } catch (...) {
                if (records) sycl::free(records, pkg.queue);
                throw;
            }
            if (!instances) {
                sycl::free(records, pkg.queue);
                return {};
            }
            w.primaryHits = {instances, records};
            w.primaryCapacity = static_cast<uint32_t>(pixels);
        }
        return w.primaryHits;
    }

    // A center-camera geometric miss has zero path radiance at every sample.
    // Keep pixel IDs in raster order and restore the gathered alpha on these misses.
    static uint32_t compactCameraPixels(sycl::queue& queue, const SensorGPU& sensor,
                                        const PrimaryHitCache primary, const uint32_t pixels) {
        const CameraPixelList list(primary, pixels);
        constexpr size_t groupSize = CameraPixelList::groupSize;
        const size_t groups = CameraPixelList::groups(pixels);
        queue.parallel_for<class RankCameraPixels>(sycl::nd_range<1>{{groups * groupSize}, {groupSize}},
            [=](sycl::nd_item<1> item) {
                const uint32_t i = item.get_global_linear_id();
                const uint32_t present = i < pixels && primary.instances[i] != kInvalidIndex;
                const uint32_t rank = sycl::exclusive_scan_over_group(item.get_group(), present, sycl::plus<uint32_t>{});
                if (i < pixels) {
                    list.localRanks[i] = present ? rank : kInvalidIndex;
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
            if (rank != kInvalidIndex) list.pixels[list.offsets[i / groupSize] + rank] = i;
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
            // A full 500x500 training camera fits in one wavefront. Each
            // sample keeps its pixel, RNG key and accumulation order.
            const uint32_t limit = hybrid ? 131072u : w.wavefrontLimit;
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
                try {
                    allocate(capacity);
                    w.wavefrontLimit = wavefrontLimit;
                } catch (const sycl::exception& error) {
                    if (error.code() != sycl::errc::memory_allocation || capacity <= 262144u)
                        throw;
                    allocate(262144u);
                    w.wavefrontLimit = w.capacity;
                } catch (const std::bad_alloc&) {
                    if (capacity <= 262144u)
                        throw;
                    allocate(262144u);
                    w.wavefrontLimit = w.capacity;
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
            if (primary.instances)
                primary.activePixelIds = CameraPixelList(primary, pixels).pixels;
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
                settings.pathLightSamples == 1 && scene.lightCount && scene.lightCount <= 8u)
                shadows = forward_path::prepareShadowQueue(pkg, w.capacity);
            for (uint32_t first=0; first<activePixels;) {
                const uint32_t tile=std::min(activePixels-first,w.capacity);
                const auto pixelId = [=](uint32_t local) { return activeIds ? activeIds[first + local] : first + local; };
                for (uint32_t base=0;base<settings.pathSamples;) {
                    const uint32_t batch=std::min(settings.pathSamples-base,w.capacity/tile);
                    const uint32_t count=tile*batch;
                    auto* samples=w.samples;
                    const auto width = sensor.width;
                    const auto cameraRay = [=](uint32_t pixel) {
                        return makePrimaryRayFromPixelJitteredFov(camera, float(pixel % width),
                                                                 float(pixel / width), 0.f, 0.f);
                    };
                    if (hybrid) {
                        const auto* framebuffer = sensor.framebuffer;
                        queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                            const uint32_t slot = id[0], pixel = first + slot % tile;
                            const uint32_t sample = settings.pathSampleOffset + base + slot / tile;
                            samples[slot] = framebuffer[pixel].w() > 0.f
                                ? forward_path::hybridSample(arguments->scene, settings, guide, camera, cameraRay(pixel), pixel, sample)
                                : float3{0.f};
                        });
                    } else {
                        auto* initial=w.rays[0];
                        queue.fill(w.counts,count,1);
                        queue.parallel_for(sycl::range<1>(count),[=](sycl::id<1> id) {
                            const uint32_t slot=id[0], pixel=pixelId(slot%tile);
                            ForwardPathRay ray;
                            ray.sampleSlot=slot;
                            ray.ray=cameraRay(pixel);
                            initial[slot]=ray;
                            samples[slot]=float3{0.f};
                        });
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
                                    queue, scene.tlasNodes, in, counts + d%2, counts + 2, count);
                            // Exclude the texture and environment branches from the
                            // common training kernel only when the scene cannot use them.
                            auto trace = [&]<bool countQueries, bool noPbr = false, bool deferShadows = false,
                                             bool secondaryBatch = false>() {
                                constexpr uint32_t group = 64;
                                const uint32_t padded = (count + group - 1) / group * group;
                                queue.parallel_for(sycl::nd_range<1>{{padded}, {group}}, [=](sycl::nd_item<1> it) {
                                    const uint32_t slot = it.get_global_linear_id();
                                    ForwardPathRay ray;
                                    uint32_t survives = 0;
                                    if (slot < counts[d%2]) {
                                        auto scene = arguments->scene;
                                        if constexpr (noPbr) {
                                            scene.pbrMaterials = nullptr;
                                            scene.pbrLightCount = 0;
                                            scene.pbrEnvironmentIntensity = 0.f;
                                            scene.hasBlend = false;
                                        }
                                        const auto& primary = arguments->cache;
                                        ray = in[order ? order[slot] : slot];
                                        const uint32_t local = first + ray.sampleSlot % tile;
                                        const uint32_t pixel = primary.activePixelIds ? primary.activePixelIds[local] : local;
                                        const uint32_t sample =
                                            settings.pathSampleOffset + base + ray.sampleSlot / tile;
                                        rng::Xorshift128 rng(
                                            rng::makeSeed(settings.seed, pixel, d, rng::kStreamTraversal, sample));
                                        auto color = samples[ray.sampleSlot];
                                        forward_path::Hit hit;
                                        if (forward_path::intersect<countQueries, secondaryBatch>(scene, settings, ray.ray, rng, hit,
                                                d == 0 ? primary : PrimaryHitCache{}, pixel, d == settings.pathBounces))
                                            survives = forward_path::bounce<countQueries, deferShadows>(
                                                scene, settings, guide, camera, hit, d, ray, color, rng, shadows);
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
                                queue.fill(shadows.counts, 0u, scene.lightCount);
                                const bool batched = scene.soleCloudInstance != kInvalidIndex &&
                                                     rendererDebugPointHitBatchSize(settings) > 1;
                                if (batched && d)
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
