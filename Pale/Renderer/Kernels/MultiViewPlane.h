#pragma once

#include "CameraPixelList.h"
#include "CameraSurfaceTraversal.h"
#include "PlaneDepth.h"

namespace Pale {

// Trace the neighbor's regularizer hits without lighting, path records, or
// visibility updates. Keep the candidate budget and both termination tests
// identical to launchSurfaceRegularizersBackwardKernel's surface replay.
inline void launchMultiViewPlane(sycl::queue queue, const GPUSceneBuffers &scene,
                                 const PathTracerSettings &settings, const CameraGPU &camera,
                                 float *depth) {
    const uint32_t width = camera.width, height = camera.height;
    const uint32_t maxSurfaceHits = rendererDebugMaxSplatEventsPerRay(settings);
    const bool batched = useBatchedCameraTraversal(scene, settings);
    queue.parallel_for(sycl::range<1>(width * height), [=](sycl::id<1> tid) {
        const uint32_t pixel = cameraPixelIndex(tid[0], width, height);
        const Ray ray = makePrimaryRayFromPixelJitteredFov(
            camera, static_cast<float>(pixel % width), static_cast<float>(pixel / width), 0.f, 0.f);
        PlaneDepth plane;
        float transmittance = 1.f;
        const auto recordHit = [&](const LocalSurfelLayerHit &hit) {
            if (hit.primitiveIndex == kInvalidIndex || hit.primitiveIndex >= scene.pointCount)
                return true;
            const Point &surfel = scene.points[hit.primitiveIndex];
            if (hit.alphaGeom <= kSurfaceAlphaEpsilon) return true;
            const float alpha = hit.alphaGeom * surfel.opacity;
            if (alpha <= kSurfaceAlphaEpsilon) return true;
            const float z = dot(hit.position() - camera.pos, camera.forward);
            if (z <= 0.f) return true;

            float3 normal = normalize(cross(surfel.tanU, surfel.tanV));
            if (dot(normal, -ray.direction) < 0.f) normal = -normal;
            plane.add(transmittance * alpha, -dot(normal, ray.direction), z);
            transmittance *= 1.f - alpha;
            return transmittance > kSurfaceAlphaEpsilon;
        };

        uint32_t examined = 0u;
        bool traceHits = true;
        float slabTransmittance = 1.f;
        const auto visitLayer = [&](const Ray &, const CameraSurfaceLayer &layer) {
            layer.visitHits(maxSurfaceHits, examined, traceHits, recordHit);
            slabTransmittance *= layer.slab.transmission;
            return slabTransmittance > 0.f && traceHits && examined < maxSurfaceHits;
        };
        const auto query = [](bool, uint32_t) {};
        const auto stopAtMesh = [](const WorldHit &, const InstanceRecord &) { return false; };
        if (batched) {
            traceCameraSurfaces<true, false>(ray, scene, settings, query, visitLayer, stopAtMesh);
        } else {
            traceCameraSurfaces<false, false>(ray, scene, settings, query, visitLayer, stopAtMesh);
        }
        depth[pixel] = plane.depth();
    });
}

} // namespace Pale
