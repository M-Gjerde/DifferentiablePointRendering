#include "ForwardPathTracing.h"
#include "PrimalKernels.h"
#include "PostprocessKernel.h"
#include "PathTransport.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace Pale::forward_path {
    inline float3 direct(const GPUSceneBuffers& scene,const PathTracerSettings& settings,
                         const Hit& hit,const Material& m,const DiffuseGuide& guide,rng::Xorshift128& rng,float eps) {
        float3 sum{0.f};
        if (!scene.lightCount || !settings.pathLightSamples) return sum;
        for (uint32_t s=0; s<settings.pathLightSamples; ++s) {
            const uint32_t index=chooseLight(scene,rng.nextFloat());
            const auto light=sampleAreaLightByIndex(scene,settings,index,rng);
            if (!light.valid) continue;
            const float side=dot(m.n,light.positionW-hit.position)>0.f ? 1.f : -1.f;
            const auto start=hit.position+(side*eps)*m.n;
            const auto displacement=light.positionW-start;
            const float distance2=dot(displacement,displacement);
            if (distance2<=0.f || light.pdfArea<=0.f) continue;
            const auto wi=displacement/sycl::sqrt(distance2);
            const float emitterCos=dot(light.normalW,-wi), ci=dot(m.n,wi);
            if (emitterCos<=0.f || ci*side<=0.f) continue;
            const auto bsdf=evaluate(m,wi,guide);
            if (peak(bsdf.f)<=0.f) continue;
            const auto connection=connectLight(scene,settings,{start,wi},index,light,
                [](const PointCloudLocalLayer&,uint32_t,uint32_t,float){});
            const auto radianceOverPdf=emitterRadianceOverAreaPdf(scene,settings,index,light);
            const float p=selectPdf(scene,index);
            const float lightPdf=p*light.pdfArea*distance2/emitterCos;
            sum+=bsdf.f*radianceOverPdf*(connection.weight()*sycl::fabs(ci)*emitterCos/(p*distance2)*
                                        mis(settings.pathLightSamples*lightPdf,bsdf.pdf));
        }
        return sum/float(settings.pathLightSamples);
    }

    inline bool bounce(const GPUSceneBuffers& scene,const PathTracerSettings& settings,const PlanarLightGuide& lights,
                       uint32_t depth,
                       ForwardPathRay& path,float3& radiance,rng::Xorshift128& rng) {
        Hit hit;
        if (!intersect(scene,settings,path.ray,rng,hit)) return false;
        if (path.includeHitEmission)
            radiance+=path.throughput*emitted(scene,settings,hit,path);
        // The BSDF ray also samples direct emission for MIS. Integrate that term before
        // roulette, which only thins the subsequent scattering contribution at this hit.
        if (depth>=settings.pathBounces || path.nextScatterWeight==0.f) return false;
        path.throughput*=path.nextScatterWeight;
        path.nextScatterWeight=1.f;
        const auto& instance=scene.instances[hit.instance];
        Point point;
        if (hit.mesh) {
            const auto& mat=scene.materials[instance.materialIndex];
            if (mat.isEmissive()) return false;
            point.albedo=mat.baseColor;
            point.alpha_r=1.f;
        } else point=scene.points[hit.primitive];
        const auto wo=-path.ray.direction;
        const bool front=dot(hit.normal,wo)>=0.f;
        const auto normal=front ? hit.normal : -hit.normal;
        const float current=path.mediumCount ? path.mediumIor[path.mediumCount-1] : (front ? 1.f : point.ior);
        const float next=front ? point.ior : (path.mediumCount>1 ? path.mediumIor[path.mediumCount-2] : 1.f);
        Material material(point,hit.mesh?SurfelBrdfKind::Lambertian:settings.surfelBrdfKind,normal,wo,next/current);
        const bool gatheredDirect = depth == 0 && settings.integratorKind == IntegratorKind::hybrid &&
                                    !traceHybridPrimaryLighting(settings, point, material.kind);
        if (gatheredDirect && settings.pathBounces == 1) return false;
        const float eps=hit.mesh ? 2.f*RayEpsilon :
            sycl::fmax(2.f*RayEpsilon,rendererDebugLocalLayerDepthEpsilon(settings));
        DiffuseGuide guide;
        if (settings.surfelBrdfKind==SurfelBrdfKind::Ggx && settings.pathLightSamples &&
            depth+1<settings.pathBounces && material.opaque*(1.f-material.opaqueSpec)>0.f)
            guide=reflectedLightDirections(lights,hit.position,normal);
        if (!gatheredDirect)
            radiance+=path.throughput*direct(scene,settings,hit,material,guide,rng,eps);
        // A scatter straight to a lamp is also direct light. Later scatters can
        // still shade this same hit, even when the hit is itself emissive.
        path.includeHitEmission = !gatheredDirect;
        const auto scatter=sample(material,rng,guide);
        path.throughput*=scatter.weight;
        if (!(peak(path.throughput)>0.f) || !sycl::isfinite(path.throughput.x()) ||
            !sycl::isfinite(path.throughput.y()) || !sycl::isfinite(path.throughput.z())) return false;
        if (scatter.refracted) {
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
        path.ray={hit.position+(dot(normal,scatter.wi)>0.f?eps:-eps)*normal,normalize(scatter.wi)};
        path.previousVertex=path.ray.origin;
        return true;
    }
}

namespace Pale {
    void freeForwardPaths(sycl::queue& queue,ForwardPathWorkspace& w) {
        for (auto* ptr : w.rays) if (ptr) sycl::free(ptr,queue);
        if (w.counts) sycl::free(w.counts,queue);
        if (w.samples) sycl::free(w.samples,queue);
        w={};
    }

    void submitForwardPaths(RenderPackage& pkg,ForwardPathWorkspace& w,const PlanarLightGuide& guide) {
        const auto settings=pkg.settings;
        const auto scene=pkg.scene;
        auto& queue=pkg.queue;
        if (!settings.pathSamples || !settings.pathBounces || settings.pathBounces>12)
            throw std::invalid_argument("Path tracing requires 1–12 bounces and at least one sample");
        const bool hybrid = settings.integratorKind == IntegratorKind::hybrid;
        if (uint64_t(settings.pathSampleOffset) + settings.pathSamples - 1 > UINT32_MAX)
            throw std::invalid_argument("Path sample interval exceeds the index range");
        if (hybrid && settings.sharedHeightEnabled)
            throw std::invalid_argument("Hybrid lighting requires the standard surfel traversal");
        if (hybrid && uint64_t(CameraLightSamples::groupCount(settings)) * settings.numShadowRays > UINT32_MAX)
            throw std::invalid_argument("Hybrid direct-light sample count exceeds the index range");
        for (const auto& sensor : pkg.sensors) {
            const uint32_t pixels=sensor.width*sensor.height;
            if (!pixels) continue;
            const uint32_t capacity=static_cast<uint32_t>(std::min<uint64_t>(131072,uint64_t(pixels)*settings.pathSamples));
            if (capacity>w.capacity) {
                queue.wait_and_throw();
                freeForwardPaths(queue,w);
                try {
                    for (auto& ptr : w.rays) ptr=sycl::malloc_device<ForwardPathRay>(capacity,queue);
                    w.samples=sycl::malloc_device<float3>(capacity,queue);
                    w.counts=sycl::malloc_device<uint32_t>(2,queue);
                    if (!w.rays[0] || !w.rays[1] || !w.samples || !w.counts) throw std::bad_alloc();
                    w.capacity=capacity;
                } catch (...) { freeForwardPaths(queue,w); throw; }
            }
        }
        for (uint32_t cameraIndex=0; cameraIndex<pkg.sensors.size(); ++cameraIndex) {
            const auto sensor=pkg.sensors[cameraIndex];
            const uint32_t pixels=sensor.width*sensor.height;
            if (!pixels) continue;
            // Keep deterministic primary coverage and the existing depth/picking outputs.
            auto coverage=pkg;
            if (!hybrid) coverage.settings.numShadowRays=0;
            coverage.settings.emitterSamplePass=0;
            launchCameraGatherKernel2(coverage,cameraIndex,0);
            for (uint32_t first=0;first<pixels;) {
                const uint32_t tile=std::min(pixels-first,w.capacity);
                for (uint32_t base=0;base<settings.pathSamples;) {
                    const uint32_t batch=std::min(settings.pathSamples-base,w.capacity/tile);
                    const uint32_t count=tile*batch;
                    auto* samples=w.samples;
                    auto* initial=w.rays[0];
                    queue.fill(w.counts,count,1);
                    queue.parallel_for(sycl::range<1>(count),[=](sycl::id<1> id) {
                        const uint32_t slot=id[0], pixel=first+slot%tile;
                        ForwardPathRay ray;
                        ray.sampleSlot=slot;
                        ray.includeHitEmission = !hybrid;
                        ray.ray=makePrimaryRayFromPixelJitteredFov(sensor.camera,float(pixel%sensor.width),
                                                                  float(pixel/sensor.width),0.f,0.f);
                        initial[slot]=ray;
                        samples[slot]=float3{0.f};
                    });
                    for (uint32_t d=0;d<=settings.pathBounces;++d) {
                        auto* in=w.rays[d%2]; auto* out=w.rays[(d+1)%2];
                        auto* active=w.counts+d%2; auto* next=w.counts+(d+1)%2;
                        queue.fill(next,0u,1);
                        queue.parallel_for(sycl::range<1>(count),[=](sycl::id<1> id) {
                            if (id[0]>=*active) return;
                            auto ray=in[id[0]];
                            const uint32_t pixel=first+ray.sampleSlot%tile;
                            const uint32_t sample=settings.pathSampleOffset+base+ray.sampleSlot/tile;
                            rng::Xorshift128 rng(rng::makeSeed(settings.random.seed,pixel,d,rng::kStreamTraversal,sample));
                            auto color=samples[ray.sampleSlot];
                            if (forward_path::bounce(scene,settings,guide,d,ray,color,rng)) {
                                sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,
                                    sycl::access::address_space::global_space> counter(*next);
                                out[counter.fetch_add(1)]=ray;
                            }
                            samples[ray.sampleSlot]=color;
                        });
                    }
                    queue.parallel_for(sycl::range<1>(tile),[=](sycl::id<1> id) {
                        const auto pixel=first+id[0];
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
        }
        launchPostProcessKernel(pkg);
    }
}
