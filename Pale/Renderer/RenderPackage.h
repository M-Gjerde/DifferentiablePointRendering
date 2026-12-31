#pragma once

#include "Renderer/GPUDataStructures.h"
#include "Renderer/ViewportPick.h"

namespace Pale {

    struct DenoiseGuides {
        float4 albedo{0.f}; // RGB guides OIDN. W is camera-visible emitter coverage.
        float4 normal{0.f};
    };

    // One bit per surfel reached by the deterministic camera pass. The mask
    // belongs to the film so a later backward pass can select any rendered view.
    struct SurfelVisibility {
        uint32_t *words = nullptr;

        static constexpr size_t wordCount(size_t points) { return (points + 31u) / 32u; }
        bool contains(size_t i) const { return (words[i / 32u] & (1u << (i % 32u))) != 0u; }

        void mark(uint32_t i) const {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> word(words[i / 32u]);
            word.fetch_or(1u << (i % 32u));
        }
    };

    struct SensorGPU {
        CameraGPU camera; // camera parameters
        float4 *framebuffer = nullptr; // RAW framebuffer
        bool alphaAdjointEnabled = false; // framebuffer.w is a camera-coverage cotangent during backward.
        bool alphaLossOpacityOnly = false; // Detach footprint/intersection geometry for the alpha term only.
        bool alphaLossBetaGradients = true; // Applies only when the alpha loss differentiates geometry.
        bool computeIntraSlabDepth = true; // Fused training can omit unused per-layer diagnostics.
        bool densificationImageSpace = false;
        bool densificationAbsGradient = false; // Sum absolute NDC components across pixels.
        bool densifyEmitters = false;
        SurfelVisibility visibleSurfels{};
        uint32_t width{}, height{};
        uint32_t cameraSlotIndex; // original scene.xml camera index

        float gammaCorrection = 1.0f;
        float exposureCorrection = 1.0f;
        bool useSrgbEncoding = true;
        float* ldrFramebuffer = nullptr; // Low Dynamic Range framebuffer
        sycl::uchar4* outputFramebuffer = nullptr; // uint8 converted framebuffer
        char name[kCameraNameCapacity]{};

        // Depth distortion buffer
        float* depthDistortionBuffer = nullptr;
        float* depthDistortionAdjointBuffer = nullptr;
        float* intraSlabDepthBuffer = nullptr;
        // Optional forward-only comparison: unweighted variance of ray hit depths / h^2.
        float* intraSlabRayDepthBuffer = nullptr;
        float* intraSlabDepthAdjointBuffer = nullptr;
        uint32_t* intraSlabDepthActiveSlabCountBuffer = nullptr;
        // Optional dominant primitive from the visible slab, or UINT32_MAX.
        uint32_t* visiblePrimitiveIndexBuffer = nullptr;
        // Exact individual surfel supplying medianDepthBuffer (not slab dominance).
        // Optional diagnostic output; UINT32_MAX denotes missing/unsupported identity.
        uint32_t* medianPrimitiveIndexBuffer = nullptr;

        float*  medianDepthBuffer;        // scalar visualization depth
        float*  meanDepthBuffer;        // scalar visualization depth
        // Optional PGSR depth for normal consistency. Keep all extraction depths independent.
        float* planeDepthBuffer = nullptr;
        const float* normalDepth(bool useMean) const {
            return planeDepthBuffer ? planeDepthBuffer : (useMean ? meanDepthBuffer : medianDepthBuffer);
        }
        float4* medianWorldPositionBuffer;        // xyz = world-space median point, w = valid
        float4* visibleNormalBuffer;        // xyz = world-space normal, w = accumulated opacity (0 if invalid)
        float4* normalFromDepthBuffer;       // xyz = normal, w = valid

        float * medianDepthAdjointBuffer;
        // Per-submission flags. A paired view only replays its plane-depth seed.
        bool hasPlaneDepthSeed = false;
        bool planeDepthOnly = false;
        float4 * visibleNormalAdjointBuffer;
        float4 * normalFromDepthAdjointBuffer;
        // Optional viewer output from the deterministic camera coverage pass.
        DenoiseGuides* denoiseGuides = nullptr;
        // Optional forward-only depth at 35% opacity on rays reaching 65%.
        float* frontDepthBuffer = nullptr;
        // Optional viewport selection map. See ViewportPick.h for surfel IDs.
        uint32_t* meshInstanceIndexBuffer = nullptr;
    };

    // GPU Struct
    // WE use SoA for actual optimizer gradients since  pytorch likely consumes each parameter gradient as a contiguous array
    struct PointGradients {
        float3 *gradPosition = nullptr;
        float3 *cloneSignal = nullptr;
        float3 *gradRotation = nullptr;
        float2 *gradScale = nullptr;
        float3 *gradAlbedo = nullptr;
        float3 *gradEmission = nullptr;
        float *gradOpacity = nullptr;
        float *gradBeta = nullptr;
        float *gradRoughness = nullptr;
        float *gradMetalness = nullptr;

        // Per-primitive/per-camera translation accumulation.
        float3 *gradPositionPerPrimitivePerCamera = nullptr;
        uint32_t *gradPositionRecordCountPerPrimitivePerCamera = nullptr;
        float3 *cloneSignalPerPrimitivePerCamera = nullptr;
        // Signed or componentwise absolute pixel derivatives of NDC translation (x, y, 0).
        float3 *cloneImageSignalPerPrimitivePerCamera = nullptr;
        uint32_t *cloneSignalRecordCountPerPrimitivePerCamera = nullptr;

        // Final per-primitive clone-signal stats.
        float *cloneSignalMeanNorm = nullptr;
        float *cloneSignalStd = nullptr;
        float *cloneSignalCoherence = nullptr;
        float *cloneSignalDisagreement = nullptr;
        uint32_t *cloneSignalActiveCameraCount = nullptr;

        size_t numPoints{0};
        size_t cameraSlotCount{0};
    };

    // Deterministic forward-transport liveness used by topology pruning.
    // These counts and scores are structural statistics, not adjoints. They are reset
    // before each forward render and accumulated atomically by camera/slab and
    // area-light shadow traversal.
    struct PrimalActivityStats {
        uint32_t *cameraSurfaceHitCount = nullptr;
        uint32_t *shadowOccluderHitCount = nullptr;
        // Camera: incoming transmission * symmetric slab member weight.
        // Shadow: receiver camera weight * incoming shadow transmission * opacity.
        float *cameraSurfaceScore = nullptr;
        float *shadowOccluderScore = nullptr;
        size_t numPoints{0};
    };

    struct DebugImages {
        // debug
        float *framebufferPosX = nullptr; // gradient image
        float *framebufferPosY = nullptr; // gradient image
        float *framebufferPosZ = nullptr; // gradient image
        float *framebufferRotX = nullptr;
        float *framebufferRotY = nullptr;
        float *framebufferRotZ = nullptr;
        float *framebufferScaleU = nullptr; // gradient image
        float *framebufferScaleV = nullptr; // gradient image
        float *framebufferOpacity = nullptr; // gradient image
        float *framebufferAlbedo = nullptr; // gradient image
        float *framebufferBeta = nullptr; // gradient image

        uint32_t numPixels = 0;
    };

    struct PrimaryHitRecord;
    struct PrimaryHitCache {
        uint32_t* instances = nullptr; // Per-pixel record offsets and terminal markers.
        PrimaryHitRecord* records = nullptr;
        const uint32_t* activePixelIds = nullptr;
        uint32_t activePixelCount = 0;
        uint32_t recordCapacity = 0;
        uint32_t recordStride = 0; // Per-hit-ray reservation, including the end marker.
    };

    // Uploaded once per camera. The gather and path kernels share these
    // arguments, including the optional pointers for meshes and guides.
    struct CameraGatherArguments {
        GPUSceneBuffers scene;
        PathTracerSettings settings;
        SensorGPU sensor;
        PrimalActivityStats activity;
        PrimaryHitCache cache;
    };

    struct ReplayWorkspace;

    struct RenderPackage {
        sycl::queue queue;
        PathTracerSettings settings{};
        GPUSceneBuffers scene{};
        CameraGatherArguments* cameraArguments = nullptr;
        uint32_t* hasShadowRims = nullptr;
        ReplayWorkspace* replayWorkspace = nullptr;
        PrimaryHitCache primaryHits{};
        PointGradients gradients{}; // photometric
        PointGradients depthDistortionGradients{};
        PointGradients normalConsistencyGradients{};
        PointGradients intraSlabDepthGradients{};
        PrimalActivityStats primalActivityStats{};
        std::vector<SensorGPU> sensors{};
        DebugImages* debugImages{};
        uint32_t numSensors{};

    };

}
