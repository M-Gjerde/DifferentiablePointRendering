#pragma once

#include <cstddef>
#include <cstdio>
#include <numbers>
#include <string>
#include <type_traits>

#include "entt/entity/entity.hpp"
#include "Asset/PbrTypes.h"
#include "Renderer/OptimizationConstraints.h"
#include "Renderer/EmitterSpectrum.h"
#include "Renderer/GPUDataTypes.h"
#include "Renderer/LocalLayerMembership.h"
#include "Renderer/SurfelLimits.h"


namespace Pale {
    /*────────────────────────────────────────────────────────────────────────────*/
    /*  Helper macro – verify every struct is 16‑byte aligned & sized             */
    /*────────────────────────────────────────────────────────────────────────────*/
#define CHECK_16(T) static_assert(alignof(T)==16 && sizeof(T)%16==0,           \
                                 "" #T " must be 16‑byte aligned & sized")

    /*************************  Core Geometry *************************/
    struct alignas(16) Vertex {
        float3 pos; // 16 B
        float3 norm; // 16 B
    };

    CHECK_16(Vertex);

    struct alignas(16) Triangle {
        uint32_t v0{}, v1{}, v2{}; // 12 B
        float3 centroid; // 16 B
    };

    CHECK_16(Triangle);

    // At a zero-width cone the emitter has no outgoing radiance. The
    // threshold is zero for a full front hemisphere.
    inline bool emissionConeContains(float cosine, float minCosine) {
        return cosine > 0.f && minCosine < 1.f && cosine >= minCosine;
    }

    // GPU Struct
    struct alignas(16) Point {
        float3 position{0.0f};
        float3 tanU{0.0f};
        float3 tanV{0.0f};
        float2 scale{0.0f};
        float roughness{kDefaultSurfelRoughness};
        float metalness{kDefaultSurfelMetalness};
        float3 albedo{0.0f};
        float alpha_t{0.0f};
        float diffuseTransmission{0.0f};
        float ior{1.5f};
        float alpha_r{0.0f};
        float opacity{0.0f};
        float beta{kBetaMax};
        bool emitter = false; // keep designated emitters even at zero radiance
        float3 emission{0.0f}; // integrated spectral radiance in the three fixed RBFs

        uint64_t pointId{0};
        float minEmissionCosine = 0.f;
        float emissionConeDegrees = 180.f;

        bool isEmissive() const {
            return emitter;
        };
    };

    CHECK_16(Point);

    struct alignas(16) SurfelTraversalData {
        // A float3 occupies 16 bytes, so use scalar triples to fit each vector
        // and its accompanying scalar in one 16-byte block.
        float positionX{0.0f}, positionY{0.0f}, positionZ{0.0f};
        uint32_t primitiveIndex{UINT32_MAX};

        float normalX{0.0f}, normalY{0.0f}, normalZ{1.0f};
        uint32_t flags{0u};

        float invScaleTanUX{0.0f}, invScaleTanUY{0.0f}, invScaleTanUZ{0.0f};
        float opacity{0.0f};

        float invScaleTanVX{0.0f}, invScaleTanVY{0.0f}, invScaleTanVZ{0.0f};
        float betaExponent{4.0f};

        float3 position() const { return {positionX, positionY, positionZ}; }
        float3 normal() const { return {normalX, normalY, normalZ}; }
        float3 invScaleTanU() const { return {invScaleTanUX, invScaleTanUY, invScaleTanUZ}; }
        float3 invScaleTanV() const { return {invScaleTanVX, invScaleTanVY, invScaleTanVZ}; }

        bool isEmissive() const {
            return (flags & 1u) != 0u;
        }
    };

    CHECK_16(SurfelTraversalData);
    static_assert(sizeof(SurfelTraversalData) == 64);
    static_assert(std::is_standard_layout_v<SurfelTraversalData>);
    static_assert(std::is_trivially_copyable_v<SurfelTraversalData>);
    static_assert(offsetof(SurfelTraversalData, primitiveIndex) == 12);
    static_assert(offsetof(SurfelTraversalData, flags) == 28);
    static_assert(offsetof(SurfelTraversalData, opacity) == 44);
    static_assert(offsetof(SurfelTraversalData, betaExponent) == 60);

    struct alignas(16) BVHNode {
        float3 aabbMin; // 16
        float3 aabbMax; // 32
        uint32_t leftFirst{}; // 36
        uint32_t triCount{}; // 40
        bool isLeaf() const {
            return triCount > 0;
        }
    };

    CHECK_16(BVHNode);

    struct alignas(16) PackedPointBVHNode {
        float3 leftAabbMin{0.0f};
        uint32_t leftIndex{UINT32_MAX};

        float3 leftAabbMax{0.0f};
        uint32_t leftCount{0u};

        float3 rightAabbMin{0.0f};
        uint32_t rightIndex{UINT32_MAX};

        float3 rightAabbMax{0.0f};
        uint32_t rightCount{0u};
    };

    CHECK_16(PackedPointBVHNode);

    struct alignas(64) PackedPointQBVHNode {
        float minX[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float minY[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float minZ[4]{0.0f, 0.0f, 0.0f, 0.0f};

        float maxX[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float maxY[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float maxZ[4]{0.0f, 0.0f, 0.0f, 0.0f};

        uint32_t childIndex[4]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        uint32_t childCount[4]{0u, 0u, 0u, 0u};
    };
    static_assert(sizeof(PackedPointQBVHNode) == 128);

    // Refit-only links to the source binary tree. Traversal reads only the
    // adjacent 128-byte nodes and identifies empty slots by their child index.
    struct PointQBVHRefitSources {
        uint32_t childSourceNodeIndex[4]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    };

    static_assert(alignof(PackedPointQBVHNode) == 64);

    struct alignas(16) BLASRange {
        uint32_t firstNode{};
        uint32_t nodeCount{};
    };

    CHECK_16(BLASRange);

    struct alignas(16) TLASNode {
        float3 aabbMin; // 16
        float3 aabbMax; // 32
        uint32_t leftChild{}; // 36
        uint32_t count{}; // 40
        uint32_t rightChild{}; // 44
    };

    CHECK_16(TLASNode);

    /*************************  Appearance ***************************/
    struct alignas(16) GPUMaterial {
        float3 baseColor{};
        float power{};
        float diffuse{};
        float specular{};
        uint32_t pbrIndex = UINT32_MAX;

        bool isEmissive() const {
            return power > 0.f;
        }
    };

    CHECK_16(GPUMaterial);

    /*************************  Transform ****************************/
    struct alignas(16) Transform {
        float4x4 objectToWorld{}; //  64
        float4x4 worldToObject{}; // 128
    };

    CHECK_16(Transform);

    /*************************  Scene graph **************************/


    enum class GeometryType : uint32_t { Mesh = 0, PointCloud = 1, InvalidType = UINT32_MAX };

    struct alignas(16) MeshRange {
        uint32_t firstTri{}, triCount{};
        uint32_t firstVert{}, vertCount{}; // 16
    };

    CHECK_16(MeshRange);

    // Camera and sensor IDs are also the exact target image stems, including in Python.
    inline constexpr std::size_t kCameraNameCapacity = 128; // Includes the null terminator.

    struct alignas(16) CameraGPU {
        float4x4 view{};
        float4x4 proj{};
        float4x4 invView{};
        float4x4 invProj{};

        float3 pos{};
        uint32_t width = 0;

        float3 forward{};
        uint32_t height = 0;

        // Legacy (keep for debug / fallback)
        float fovy = 30.0f; // degrees

        // New: pinhole intrinsics in pixels
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;

        // Flags
        uint32_t hasPinholeIntrinsics = 0; // 0/1
        uint32_t useForAdjointPass = 1; // 0/1

        char name[kCameraNameCapacity]{};
        uint32_t orthographic = 0;
        float primaryNearClip = 0.0f; // Camera-space near plane for primary rays, when enabled.
    };

    CHECK_16(CameraGPU);


    enum class LightType : uint32_t { Mesh = 0, Surfel = 1 };

    struct GPULightRecord {
        LightType lightType; // 0 = mesh area
        uint32_t shadowGroup = 0; // Scheduling only. Selection and visibility use the exact light index.
        double selectionCdf = 0.0;
        uint32_t geometryIndex;
        uint32_t transformIndex;
        uint32_t materialIndex;
        uint32_t triangleOffset; // into emissiveTriangles[]
        uint32_t triangleCount;
        float3 radiance{}; // per emitting side, scene-linear RGB
        bool twoSided = false;
        float totalAreaWorld; // sum of worldArea of its triangles

        // Surfel
        uint32_t primitiveIndex;
    };


    struct GPUEmissiveTriangle {
        uint32_t globalTriangleIndex;
        float worldArea; // triangle area after transform
        double cdf; // preserve small triangles in the cumulative area sum
    };

    struct alignas(16) RenderProfilingCounters {
        uint64_t sceneRayQueries = 0u;

        uint64_t tlasNodeTests = 0u;
        uint64_t tlasNodeHits = 0u;
        uint64_t tlasLeafInstances = 0u;

        uint64_t blasMeshNodeTests = 0u;
        uint64_t blasMeshNodeHits = 0u;
        uint64_t triangleTests = 0u;
        uint64_t triangleHits = 0u;

        uint64_t blasPointNodeTests = 0u;
        uint64_t blasPointNodeHits = 0u;
        uint64_t pointLeafPrimitiveTests = 0u;
        uint64_t surfelPlaneTests = 0u;
        uint64_t surfelProfileTests = 0u;
        uint64_t surfelAcceptedHits = 0u;

        uint64_t forwardGatherPixels = 0u;
        uint64_t forwardGatherPointHitQueries = 0u;
        uint64_t forwardGatherPointHitCandidates = 0u;
        uint64_t forwardGatherLocalLayers = 0u;
        uint64_t forwardGatherLocalLayerHits = 0u;
        uint64_t forwardGatherFullLocalLayers = 0u;
        uint64_t forwardGatherObjectProfileHits = 0u;
        uint64_t forwardGatherRegularizerHits = 0u;
        uint64_t forwardGatherDirectLightCalls = 0u;
        uint64_t forwardGatherDirectLightLightVisits = 0u;
        uint64_t forwardGatherDepthPairIterations = 0u;
        uint64_t forwardGatherMeshHits = 0u;
        uint64_t forwardGatherNoHitTerminations = 0u;
        uint64_t forwardGatherOpacityTerminations = 0u;
        uint64_t forwardGatherMaxSplatTerminations = 0u;

    };

    CHECK_16(RenderProfilingCounters);

    struct InstanceRecord {
        GeometryType geometryType{GeometryType::InvalidType};
        uint32_t geometryIndex{0}; // meshRanges index or pointRanges index
        uint32_t materialIndex{0}; // mesh only; point cloud = kInvalidMaterialIndex
        uint32_t transformIndex{0}; // index into transforms
        uint32_t blasRangeIndex; // index into bottomLevelRanges of mesh or pointcloud
        uint32_t firstLight{0}, lightCount{0};
        bool radianceSpecified = false, twoSided = false, cameraVisible = true;
        char name[16];
    };

    template<std::size_t N>
    inline void copyName(char (&dst)[N], const std::string &src) {
        std::snprintf(dst, sizeof(dst), "%s", src.c_str()); // always null-terminated
    }

    static_assert(std::is_trivially_copyable_v<InstanceRecord>);
    static_assert(sycl::is_device_copyable<InstanceRecord>::value);

    // UPLOAD CPU-GPU Structures

    struct GPUSceneBuffers {
        BVHNode *blasNodes{nullptr};
        BLASRange *blasRanges{nullptr};
        TLASNode *tlasNodes{nullptr};
        Triangle *triangles{nullptr};
        Vertex *vertices{nullptr};
        Transform *transforms{nullptr};
        GPUMaterial *materials{nullptr};
        pbr::Vertex *pbrVertices{};
        pbr::Material *pbrMaterials{};
        pbr::Texture *pbrTextures{};
        uint32_t *pbrTexels{};
        pbr::Light *pbrLights{};
        uint32_t pbrVertexCount{};
        uint32_t pbrMaterialCount{};
        uint32_t pbrTextureCount{};
        uint32_t pbrTexelCount{};
        uint32_t pbrLightCount{};
        float3 *pbrEnvironment{};
        uint32_t pbrEnvironmentWidth{}, pbrEnvironmentHeight{};
        float pbrEnvironmentIntensity = 0.f;
        bool hasBlend = false;
        Point *points{nullptr};
        SurfelTraversalData *pointTraversalData{nullptr};
        PackedPointBVHNode *pointPackedBvhNodes{nullptr};
        BLASRange *pointPackedBvhRanges{nullptr};
        PackedPointQBVHNode *pointQbvhNodes{nullptr};
        PointQBVHRefitSources *pointQbvhSources{nullptr};
        BLASRange *pointQbvhRanges{nullptr};
        InstanceRecord *instances{nullptr};
        uint32_t *pointPermutation{nullptr};

        uint32_t blasNodeCount{0};
        uint32_t tlasNodeCount{0};
        uint32_t triangleCount{0};
        uint32_t soleCloudInstance = UINT32_MAX; // valid also with fixed meshes
        uint32_t vertexCount{0};
        uint32_t pointCount{0};
        uint32_t pointTraversalDataCount{0};
        uint32_t pointPackedBvhNodeCount{0};
        uint32_t pointPackedBvhRangeCount{0};
        uint32_t pointQbvhNodeCount{0};
        uint32_t pointQbvhSourceCount{0};
        uint32_t pointQbvhRangeCount{0};
        uint32_t pointPermutationCount{0};
        uint32_t shadowGroupCount{0};

        GPULightRecord *lights{nullptr};
        GPUEmissiveTriangle *emissiveTriangles{nullptr};
        uint32_t lightCount{0};
        uint32_t emissiveTriangleCount{0};

        // Optional device-owned profiling counters. Null means no instrumentation.
        RenderProfilingCounters *profileCounters{nullptr};
    };

    static_assert(std::is_trivially_copyable_v<GPUSceneBuffers>);
    static_assert(sycl::is_device_copyable<GPUSceneBuffers>::value);


    // ---- PODs ---------------------------------------------------------------
    // ---- Config -------------------------------------------------------------
    constexpr uint32_t kMaxPointHitBatch = 8;
    constexpr uint32_t kMaxPointHitBatchWithLookahead = kMaxPointHitBatch + kMaxLocalSurfelHits - 1u;   
    // Camera visibility gathers a complete slab even when the batch cap is smaller.
    constexpr uint32_t kMaxPointLayerCandidates =
        kMaxPointHitBatch > kMaxLocalSurfelHits ? kMaxPointHitBatch : kMaxLocalSurfelHits;


    constexpr float RayEpsilon = 1e-6f;
    constexpr uint32_t kInvalidMaterialIndex = 0xFFFFFFFFu;
    static constexpr std::uint32_t kInvalidIndex = 0xFFFFFFFFu;
    constexpr float LocalLayerDepthEpsilon = 5.00e-3f;
    constexpr float LocalLayerNormalCosineThreshold = -1.0f; // -1 disables normal rejection.
    constexpr float IntraSlabConsensusDenominatorEpsilon = 1.0e-6f;

    /*************************  Ray & Hit *****************************/
    struct alignas(16) Ray {
        float3 origin{0.0f}; // 16
        float3 direction{0.0f}; // 32
        // Surface normals belong to hit/surface records; rays do not consume
        // them. Keeping only the line and its bound avoids a fourth 16-byte block.
        // Continuation along this fixed ray starts here. Moving the origin can
        // round back in front of a surfel and count the same plane twice.
        float minimumT{0.0f};
        bool cameraRay = false;
    };

    CHECK_16(Ray);
    static_assert(sizeof(Ray) == 48);
    static_assert(offsetof(Ray, minimumT) == 32);
    static_assert(std::is_standard_layout_v<Ray>);
    static_assert(std::is_trivially_copyable_v<Ray>);
    static_assert(sycl::is_device_copyable<Ray>::value);

    // Per-ray arrays only populate their used prefix. SYCL vector constructors
    // would clear every position and UV in every batch, even for empty rays.
    struct LocalSurfelLayerHit {
        float tWorld;
        uint32_t primitiveIndex;
        float alphaGeom;
        float px, py, pz, u, v;
        bool emitterFrontFacing;

        LocalSurfelLayerHit() = default;
        LocalSurfelLayerHit(float t, uint32_t id, float alpha, float3 p, float2 uv, bool facing)
            : tWorld(t), primitiveIndex(id), alphaGeom(alpha), px(p.x()), py(p.y()), pz(p.z()),
              u(uv.x()), v(uv.y()), emitterFrontFacing(facing) {}
        float3 position() const { return {px, py, pz}; }
        float2 uv() const { return {u, v}; }
        void setPosition(float3 p) { px = p.x(); py = p.y(); pz = p.z(); }
        void setUV(float2 value) { u = value.x(); v = value.y(); }
    };
    static_assert(std::is_trivially_default_constructible_v<LocalSurfelLayerHit>);

    struct PointCloudLocalLayer {
        uint32_t hitCount = 0u;
        float furthestT = 0.0f;
        float transmission = 1.0f;
        float opacity = 0.0f;
        float3 referenceNormalW{0.0f};
        LocalSurfelLayerHit hits[kMaxLocalSurfelHits];
        float alphaEff[kMaxLocalSurfelHits];
        float weight[kMaxLocalSurfelHits];
        float directLightEpsilon[kMaxLocalSurfelHits];
    };

    struct alignas(16) LocalHit {
        float3 worldHit{0.0f};
        float t = FLT_MAX; // world-space t
        float alpha = 0.0f;
        uint32_t primitiveIndex = UINT32_MAX; // triangle or prim id within the BLAS geometry
        uint32_t geometryIndex = UINT32_MAX; // mesh/geometry id within scene
        float2 barycentric{};

    };

    static_assert(std::is_trivially_copyable_v<LocalHit>);

    struct alignas(16) WorldHit {
        bool hit = false;
        bool hitSurfel = false;
        GeometryType type = GeometryType::InvalidType;
        float t = FLT_MAX; // world-space t
        float alphaGeom = 0.0f;
        uint32_t primitiveIndex = UINT32_MAX;
        uint32_t instanceIndex = UINT32_MAX;
        float3 hitPositionW = float3(0.0f);
        float3 geometricNormalW = float3(0.0f);
        float2 barycentric{};
    };

    struct AreaLightSample {
        float3 positionW;
        float3 normalW;
        float3 radianceOverPdf;
        float2 uv{};
        float pdfArea = 0.f;
        uint32_t meshTriangleIndex = UINT32_MAX;
        float minEmissionCosine = 0.f;
        bool valid = false;
        bool twoSided = false;

        float cosine(float3 outgoing) const {
            const float c = dot(normalW, outgoing);
            if (minEmissionCosine > 0.f && !emissionConeContains(c, minEmissionCosine)) return 0.f;
            return twoSided ? sycl::fabs(c) : c;
        }
    };

    CHECK_16(AreaLightSample);

    static_assert(std::is_trivially_copyable_v<WorldHit>);

    enum class IntegratorKind : uint32_t {
        direct = 0x0004,
        pathTracing = 0x0008,
        hybrid = 0x0010
    };

    inline constexpr bool usesForwardPaths(IntegratorKind kind) {
        return kind == IntegratorKind::pathTracing || kind == IntegratorKind::hybrid;
    }

    inline constexpr uint32_t kDefaultHybridDirectSamplesPerLight = 4;

    enum class SurfelBrdfKind : uint32_t {
        Lambertian,
        Ggx,
    };

    // UINT32_MAX retains its existing meaning: no selected debug primitive.
    inline constexpr uint32_t kDebugGradientAllSurfels = UINT32_MAX - 1u;

    struct alignas(16) PathTracerSettings {
        IntegratorKind integratorKind = IntegratorKind::direct;
        pbr::Display meshDisplay{pbr::Display::Rendered};
        uint64_t seed = 42;
        uint32_t pathBounces = 4;
        // Diagnostic only. -1 retains every source, k selects exactly k scatters.
        int pathScatteringOrder = -1;
        bool includesScatteringOrder(uint32_t k) const {
            return pathScatteringOrder < 0 || uint32_t(pathScatteringOrder) == k;
        }
        uint32_t pathSamples = 1;
        uint32_t pathLightSamples = 2;
        uint32_t adjointShadowFootprintSamples = 1;
        uint32_t pathRouletteStart = 2;
        uint32_t pathSampleOffset = 0;
        uint32_t maxAdjointBounces = 6;
        uint32_t adjointSamplesPerPixel = 6;
        // Cache full steps for PRB through three scatters. False selects
        // measure/replay at every depth for numerical comparisons.
        bool adjointShortPathCache = true;
        spectrum::Response emitterResponse = spectrum::relativeResponse();
        uint32_t emitterSamples = 8;
        SurfelBrdfKind surfelBrdfKind = SurfelBrdfKind::Ggx;
        bool stableGgx = false;
        bool ggxSlabShadingNormal = false; // Use the opacity-weighted normal for GGX path scattering.
        bool renderDebugGradientImages = false;
        uint32_t lastSurfelIndexForDebugImages = 0; // inclusive end; a smaller end selects one surfel
        uint32_t surfelIndexForDebugImages = 1; // or kDebugGradientAllSurfels
        float depthDistortionWeight = 0.0f;
        // Absolute pairwise camera-forward depth differences in scene units.
        bool depthDistortionWorldSpace = false;
        bool depthDistortionSquared = false; // World-space only; NDC always uses squared differences.
        float normalConsistencyWeight = 0.0f;
        float intraSlabDepthRegularizerWeight = 0.0f;
        // Training retains surface outputs by default; RGB-only viewers can skip them.
        bool computeSurfaceDiagnostics = true;
        bool computeDepthNormalDiagnostics = true;
        // Request dominant primitive IDs for diagnostic views.
        bool computeVisiblePrimitiveDiagnostics = false;
        bool normalFromDepthUseMeanDepth = false;
        // Refine median depth and its world point within its physical surfel slab.
        bool surfaceDepthUseSlabConsensus = false;
        // Absolute accumulated opacity required to select the surface depth.
        float medianDepthThreshold = 0.5f;
        // Also keep the last accepted hit when a transparent ray ends naturally.
        // The existing hit-budget fallback remains active independently.
        bool medianDepthRetainLastHit = true;

        // Forward-only, one point-cloud instance: a pair or two multi-surfel slabs.
        bool sharedHeightEnabled = false;
        int sharedHeightMemberA = -1; // -1 selects the first non-emissive surfel
        int sharedHeightMemberB = -1; // -1 selects the next non-emissive surfel
        int sharedHeightShading = 0; // 0: unshadowed area lights, 1: albedo, 2: normals, 3: slab weights
        bool sharedHeightTwoSlabs = false;
        int sharedHeightSlabStartA = 0;
        int sharedHeightSlabStartB = 4;
        int sharedHeightSlabCountA = 4;
        int sharedHeightSlabCountB = 4;
        float sharedHeightSlabHalfWidth = 1.25f;
        float sharedHeightSlabHalfDepth = 0.6f;
        float sharedHeightSlabLateralShiftA = 0.0f;
        float sharedHeightSlabLateralShiftB = 0.0f;
        float sharedHeightSlabDepthShiftA = 0.0f;
        float sharedHeightSlabDepthShiftB = 0.0f;
        float sharedHeightSlabCoverage = 6.0f;

        // Crowd-control/overlap scoring, independent of rendering slab distance.
        bool surfaceOverlapNormalDistance = true;
        float surfaceOverlapDepthTolerance = 5.00e-3f;

        // Renderer debug controls. These clamp to the compile-time stack capacities above.
        float rendererDebugLocalLayerDepthEpsilon = LocalLayerDepthEpsilon;
        LocalLayerDepth rendererDebugLocalLayerDepth{};
        float rendererDebugLocalLayerNormalCosineThreshold = LocalLayerNormalCosineThreshold;
        uint32_t rendererDebugMaxSplatEventsPerRay = kDefaultSplatEventsPerRay;
        uint32_t rendererDebugMaxLocalSurfelHits = kDefaultLocalSurfelHits;
        uint32_t rendererDebugPointHitBatchSize = 8;
        bool rendererDebugPointHitBatchLookahead = true;
        bool rendererDebugShareLocalLayerDirectLighting = false;
    };

    inline uint32_t clampRendererDebugLimit(uint32_t requested, uint32_t hardMaximum) {
        if (requested == 0u) {
            return 1u;
        }
        return requested < hardMaximum ? requested : hardMaximum;
    }

    inline uint32_t rendererDebugMaxSplatEventsPerRay(const PathTracerSettings& settings) {
        return clampRendererDebugLimit(settings.rendererDebugMaxSplatEventsPerRay, kMaxSplatEventsPerRay);
    }

    inline uint32_t rendererDebugMaxLocalSurfelHits(const PathTracerSettings& settings) {
        return clampRendererDebugLimit(settings.rendererDebugMaxLocalSurfelHits, kMaxLocalSurfelHits);
    }

    inline uint32_t rendererDebugPointHitBatchSize(const PathTracerSettings& settings) {
        return clampRendererDebugLimit(settings.rendererDebugPointHitBatchSize, kMaxPointHitBatch);
    }

    inline uint32_t rendererDebugPointHitBatchLookaheadCapacity(const PathTracerSettings& settings) {
        const uint32_t coreBatchSize = rendererDebugPointHitBatchSize(settings);
        if (!settings.rendererDebugPointHitBatchLookahead) {
            return coreBatchSize;
        }

        const uint32_t localCandidateCount = rendererDebugMaxLocalSurfelHits(settings);
        const uint32_t requestedCapacity = coreBatchSize + localCandidateCount - 1u;
        return requestedCapacity < kMaxPointHitBatchWithLookahead
                   ? requestedCapacity
                   : kMaxPointHitBatchWithLookahead;
    }

    inline uint32_t rendererDebugPointLayerCandidateCapacity(const PathTracerSettings& settings) {
        return settings.rendererDebugPointHitBatchLookahead
                   ? rendererDebugMaxLocalSurfelHits(settings)
                   : rendererDebugPointHitBatchSize(settings);
    }

    inline float rendererDebugLocalLayerDepthEpsilon(const PathTracerSettings& settings) {
        return settings.rendererDebugLocalLayerDepthEpsilon > RayEpsilon
                   ? settings.rendererDebugLocalLayerDepthEpsilon
                   : RayEpsilon;
    }

    inline float rendererDebugLocalLayerNormalCosineThreshold(const PathTracerSettings& settings) {
        if (settings.rendererDebugLocalLayerNormalCosineThreshold < -1.0f) {
            return -1.0f;
        }
        if (settings.rendererDebugLocalLayerNormalCosineThreshold > 1.0f) {
            return 1.0f;
        }
        return settings.rendererDebugLocalLayerNormalCosineThreshold;
    }

    static_assert(std::is_trivially_copyable_v<PathTracerSettings>);
    static_assert(sycl::is_device_copyable<PathTracerSettings>::value);
}
