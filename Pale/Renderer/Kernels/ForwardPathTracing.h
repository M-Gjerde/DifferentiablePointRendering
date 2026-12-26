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

    struct ReplayWorkspace {
        void* storage = nullptr;
        size_t capacity = 0;
        void* acquire(sycl::queue& queue, size_t bytes);
        void release(sycl::queue& queue);
    };

    struct ReplayLaunchArguments {
        PathTracerSettings settings;
        GPUSceneBuffers scene;
        PointGradients gradients;
        SensorGPU sensor;
        DebugImages debug;
        PlanarLightGuide lights;
        PrimaryHitCache primary;
    };

    struct ForwardPathRay;
    struct ForwardPathWorkspace {
        ForwardPathRay* rays[2]{};
        uint32_t* counts = nullptr;
        float3* samples = nullptr;
        uint32_t capacity = 0;
        PrimaryHitCache primaryHits{};
        uint32_t primaryCapacity = 0;
        uint32_t peakActivePixels = 0;
        uint32_t primaryRecordBudget = 0; // Requested size, even if allocation fell back.
        // Remember a successful smaller allocation on devices with less memory.
        uint32_t wavefrontLimit = UINT32_MAX;
    };
    void launchPathReplayCamera(RenderPackage& pkg, uint32_t cameraIndex, const PlanarLightGuide& guide,
                                ReplayLaunchArguments* arguments);
    void freeForwardPaths(sycl::queue& queue, ForwardPathWorkspace& workspace);
    void submitForwardPaths(RenderPackage& pkg, ForwardPathWorkspace& workspace, const PlanarLightGuide& guide);
}
