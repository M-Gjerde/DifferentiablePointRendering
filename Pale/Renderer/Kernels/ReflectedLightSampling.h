#pragma once
#include "ForwardPathTracing.h"
#include "KernelHelpers.h"

namespace Pale::forward_path {
    struct DiffuseGuide {
        struct Lobe { float3 axis{}; float widthSquared{}, weight{}; };
        Lobe lobes[PlanarLightGuide::maxLamps]{};
        uint32_t count{};
        float totalWeight{}, fraction{};

        float density(float3 direction) const {
            float sum = 0.f;
            for (uint32_t i = 0; i < count; ++i) {
                const auto& lobe = lobes[i];
                // tan(theta/2) has CDF t²/(width²+t²). The Jacobian below is per steradian.
                const auto delta = direction-lobe.axis;
                const float denom = .5f*dot(delta,delta)*(1.f-lobe.widthSquared)+2.f*lobe.widthSquared;
                sum += (lobe.weight/totalWeight)*(lobe.widthSquared/denom)*(M_1_PIf/denom);
            }
            return sum;
        }

        float3 sample(rng::Xorshift128& rng) const {
            float pick = rng.nextFloat()*totalWeight;
            uint32_t i = 0;
            while (i+1 < count && pick >= lobes[i].weight) {
                pick -= lobes[i].weight;
                ++i;
            }
            const auto& lobe = lobes[i];
            const float u = rng.nextFloat(), a = lobe.widthSquared*u, b = 1.f-u;
            const float cosine = (b-a)/(a+b), sine = 2.f*sycl::sqrt(a*b)/(a+b);
            const float phi = 2.f*M_PIf*rng.nextFloat();
            const auto up = sycl::fabs(lobe.axis.z()) < .99f ? float3{0,0,1} : float3{0,1,0};
            const auto tangent = normalize(cross(up,lobe.axis));
            return normalize(cosine*lobe.axis + sine*(sycl::cos(phi)*tangent +
                             sycl::sin(phi)*cross(lobe.axis,tangent)));
        }
    };

    inline DiffuseGuide reflectedLightDirections(const PlanarLightGuide& scene, float3 position, float3 normal) {
        DiffuseGuide guide;
        if (!scene.count) return guide;
        const float height = dot(position-scene.center,scene.normal);
        if (sycl::fabs(height) <= RayEpsilon) return guide;
        for (uint32_t i = 0; i < scene.count; ++i) {
            const auto& lamp = scene.lamps[i];
            if (height*lamp.height <= 0.f) continue;
            const auto toImage = lamp.image-position;
            const float distance2 = dot(toImage,toImage);
            const auto axis = toImage/sycl::sqrt(distance2);
            const float cosLight = -dot(lamp.normal,axis), cosReceiver = dot(normal,axis);
            if (cosLight <= 0.f || cosReceiver <= 0.f) continue;

            const float t = height/(height+lamp.height);
            const auto onMirror = position + t*toImage - scene.center;
            // The light's angular footprint and GGX half-vector spread both broaden the proposal.
            const float rough = scene.alpha*(1.f-t);
            // Width one is uniform on the sphere. Wider estimates carry no preferred direction.
            const float width2 = sycl::fmin(1.f, rough*rough + .25f*lamp.rmsRadius*lamp.rmsRadius/distance2);
            const float cosMirror = sycl::fabs(dot(axis,scene.normal));
            if (!(cosMirror > 0.f && width2 > 0.f) || !sycl::isfinite(M_1_PIf/(4.f*width2))) continue;
            const float footprint = 2.f*t*sycl::sqrt(distance2*width2);
            const float radiusOnPlane = footprint/cosMirror;
            const float u = dot(onMirror,scene.dualU)/(1.f+radiusOnPlane*length(scene.dualU));
            const float v = dot(onMirror,scene.dualV)/(1.f+radiusOnPlane*length(scene.dualV));
            const float inside = 1.f-u*u-v*v;
            if (inside <= 0.f) continue;
            const float aperture = sycl::fmin(1.f,cosMirror/(footprint*footprint*length(cross(scene.dualU,scene.dualV))));
            const float coverage = aperture*scene.opacity*sycl::pow(inside,scene.betaExponent);
            const float weight = coverage*lamp.power*cosLight*cosReceiver/distance2;
            if (!(weight > 0.f) || !sycl::isfinite(weight+guide.totalWeight)) continue;
            guide.lobes[guide.count++] = {axis,width2,weight};
            guide.totalWeight += weight;
            // Always retain a cosine component, including directions missed by the mirror approximation.
            guide.fraction = sycl::fmax(guide.fraction,.5f*coverage);
        }
        return guide;
    }
}
