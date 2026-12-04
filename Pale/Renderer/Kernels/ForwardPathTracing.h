#pragma once
#include "Renderer/RenderPackage.h"

namespace Pale {
    // Virtual images of beta area lights in the dominant planar metallic surfel.
    // These are direction proposals. Only intersections with real geometry emit light.
    struct PlanarLightGuide {
        static constexpr uint32_t maxLamps = 4;
        struct Lamp {
            float3 image{}, normal{};
            float height{}, rmsRadius{}, power{};
        };
        float3 center{}, normal{}, dualU{}, dualV{};
        float alpha{}, opacity{}, betaExponent{};
        uint32_t count{};
        Lamp lamps[maxLamps]{};
    };

    struct ForwardPathRay;
    struct ForwardPathWorkspace {
        ForwardPathRay* rays[2]{};
        uint32_t* counts = nullptr;
        float3* samples = nullptr;
        uint32_t capacity = 0;
        PrimaryHitCache primaryHits{};
        uint32_t primaryCapacity = 0;
    };
    void launchPathReplayCamera(RenderPackage& pkg, uint32_t cameraIndex, const PlanarLightGuide& guide);
    void freeForwardPaths(sycl::queue& queue, ForwardPathWorkspace& workspace);
    void submitForwardPaths(RenderPackage& pkg, ForwardPathWorkspace& workspace, const PlanarLightGuide& guide);
}
