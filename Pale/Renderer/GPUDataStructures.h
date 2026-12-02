#pragma once

#include <cstddef>
#include <numbers>
#include <type_traits>

#include "entt/entity/entity.hpp"
#include "Renderer/OptimizationConstraints.h"
#include "Renderer/EmitterSpectrum.h"
#include "Renderer/GPUDataTypes.h"
#include "Renderer/LocalLayerMembership.h"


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

    enum PointType : uint32_t {
        Gaussian2DPoint,
        QuadricPoint
    };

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
        float beta{0.0f};
        float shape{0.0f};
        bool emitter = false; // keep designated emitters even at zero radiance
        float3 emission{0.0f}; // integrated spectral radiance in the three fixed RBFs

        uint64_t pointId{0};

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

    struct alignas(16) PackedPointQBVHNode {
        float minX[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float minY[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float minZ[4]{0.0f, 0.0f, 0.0f, 0.0f};

        float maxX[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float maxY[4]{0.0f, 0.0f, 0.0f, 0.0f};
        float maxZ[4]{0.0f, 0.0f, 0.0f, 0.0f};

        uint32_t childIndex[4]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        uint32_t childCount[4]{0u, 0u, 0u, 0u};
        uint32_t childSourceNodeIndex[4]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    };

    CHECK_16(PackedPointQBVHNode);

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
        float phongExp{}; // 16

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

        char name[16]{};
        uint32_t orthographic = 0;
        float primaryNearClip = 0.0f; // Camera-space near plane for primary rays, when enabled.
    };

    CHECK_16(CameraGPU);


    enum class LightType : uint32_t { Mesh = 0, Surfel = 1 };

    struct GPULightRecord {
        LightType lightType; // 0 = mesh area
        double selectionCdf = 0.0;
        uint32_t geometryIndex;
        uint32_t transformIndex;
        uint32_t materialIndex;
        uint32_t triangleOffset; // into emissiveTriangles[]
        uint32_t triangleCount;
        float3 color; // lght color
        float flux;
        float totalAreaWorld; // sum of worldArea of its triangles

        // Surfel
        uint32_t primitiveIndex;
    };


    struct GPUEmissiveTriangle {
        uint32_t globalTriangleIndex;
        float worldArea; // triangle area after transform
        float cdf; // inclusive CDF in [0,1] within its light’s triangle range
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
        uint64_t forwardGatherObjectProfileHits = 0u;
        uint64_t forwardGatherRegularizerHits = 0u;
        uint64_t forwardGatherPhotonGatherCalls = 0u;
        uint64_t forwardGatherDirectLightCalls = 0u;
        uint64_t forwardGatherDirectLightLightVisits = 0u;
        uint64_t forwardGatherDepthPairIterations = 0u;
        uint64_t forwardGatherMeshHits = 0u;
        uint64_t forwardGatherNoHitTerminations = 0u;
        uint64_t forwardGatherOpacityTerminations = 0u;
        uint64_t forwardGatherMaxSplatTerminations = 0u;

        uint64_t adjointIntersectionRays = 0u;
        uint64_t adjointLocalLayers = 0u;
        uint64_t adjointNullEvents = 0u;
        uint64_t adjointReflectEvents = 0u;
        uint64_t adjointNoHitTerminations = 0u;
        uint64_t adjointMaxSplatTerminations = 0u;
    };

    CHECK_16(RenderProfilingCounters);

    struct InstanceRecord {
        GeometryType geometryType{GeometryType::InvalidType};
        uint32_t geometryIndex{0}; // meshRanges index or pointRanges index
        uint32_t materialIndex{0}; // mesh only; point cloud = kInvalidMaterialIndex
        uint32_t transformIndex{0}; // index into transforms
        uint32_t blasRangeIndex; // index into bottomLevelRanges of mesh or pointcloud
        uint32_t firstLight{0}, lightCount{0};
        char name[16];
    };

    inline void copyName(char (&dst)[16], const std::string &src) {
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
        Point *points{nullptr};
        SurfelTraversalData *pointTraversalData{nullptr};
        PackedPointBVHNode *pointPackedBvhNodes{nullptr};
        BLASRange *pointPackedBvhRanges{nullptr};
        PackedPointQBVHNode *pointQbvhNodes{nullptr};
        BLASRange *pointQbvhRanges{nullptr};
        InstanceRecord *instances{nullptr};
        uint32_t *pointPermutation{nullptr};

        uint32_t blasNodeCount{0};
        uint32_t tlasNodeCount{0};
        uint32_t triangleCount{0};
        uint32_t vertexCount{0};
        uint32_t pointCount{0};
        uint32_t pointTraversalDataCount{0};
        uint32_t pointPackedBvhNodeCount{0};
        uint32_t pointPackedBvhRangeCount{0};
        uint32_t pointQbvhNodeCount{0};
        uint32_t pointQbvhRangeCount{0};
        uint32_t pointPermutationCount{0};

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
    enum class RayGenMode : uint32_t { Emitter = 1, Adjoint = 3 };

    enum class SurfelIntersectMode : uint32_t { Bernoulli = 0, Transmit = 1, FirstHit = 2, Uniform = 3 };

    enum class EventType : uint32_t { Null = 0, Reflect = 1, Transmit = 2, Absorb = 3, TransmittanceGradient = 4 };

    // Maximum expected per-ray surfel intersections.
    // Must be compile-time constant for stack arrays in SYCL device code.
    constexpr uint32_t kMaxSplatEventsPerRay = 12;
    constexpr uint32_t kMaxLocalSurfelHits = 8;
    constexpr uint32_t kMaxPointHitBatch = 8;
    constexpr uint32_t kMaxPointHitBatchWithLookahead = kMaxPointHitBatch + kMaxLocalSurfelHits - 1u;   
    // Camera visibility gathers a complete slab even when the batch cap is smaller.
    constexpr uint32_t kMaxPointLayerCandidates =
        kMaxPointHitBatch > kMaxLocalSurfelHits ? kMaxPointHitBatch : kMaxLocalSurfelHits;


    constexpr float RayEpsilon = 1e-6f;
    constexpr float RayEpsilon2 = 1e-6f;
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
    };

    CHECK_16(Ray);
    static_assert(sizeof(Ray) == 48);
    static_assert(offsetof(Ray, minimumT) == 32);
    static_assert(std::is_standard_layout_v<Ray>);
    static_assert(std::is_trivially_copyable_v<Ray>);
    static_assert(sycl::is_device_copyable<Ray>::value);

    struct alignas(16) RayState {
        Ray ray{};
        float3 pathThroughput{0.0f};
        float transmission = 1.0f;
        uint32_t bounceIndex{0};
        uint32_t traversalIndex{0};
        float openSegmentProposalInverse = 1.0f;
        uint32_t pixelIndex = UINT32_MAX; // NEW: source pixel that launched this adjoint path
        uint32_t lightIndex = UINT32_MAX;
        uint32_t hasTrackedParameter = UINT32_MAX;
        uint32_t pathId;
    };

    CHECK_16(RayState);
    static_assert(sizeof(RayState) == 96);
    static_assert(std::is_trivially_copyable_v<RayState>);


    struct LocalSurfelLayerHit {
        float tWorld;
        uint32_t primitiveIndex;
        float alphaGeom;
        float3 hitPositionW;
        float2 uv{0.0f, 0.0f};
        bool emitterFrontFacing = false;
    };

    struct PointCloudLocalLayer {
        uint32_t hitCount = 0u;
        float furthestT = 0.0f;
        float transmission = 1.0f;
        float opacity = 0.0f;
        float3 referenceNormalW{0.0f};
        LocalSurfelLayerHit hits[kMaxLocalSurfelHits];
        float alphaEff[kMaxLocalSurfelHits];
        float weight[kMaxLocalSurfelHits];
        float directLightEpsilon[kMaxLocalSurfelHits] = {RayEpsilon};
    };

    struct AdjointPrimarySlabCacheEntry {
        PointCloudLocalLayer layer;
        // Sampled area-light irradiance at each member's own hit point.
        // Lazily populated by the first reflecting sample, cleared by spp0.
        float3 incidentIrradiance[kMaxLocalSurfelHits];
        uint32_t lightingValid = 0u;
        uint32_t reflectionContributionsEmitted = 0u;
    };

    struct SurfelEvent {
        float t = FLT_MAX; // local space t
        float alphaGeom = 1.0f;
        float transmissivity = 1.0f;
        uint32_t primitiveIndex = UINT32_MAX; // primitiveIndex
    };

    struct alignas(16) LocalHit {
        float3 worldHit{0.0f};
        float t = FLT_MAX; // world-space t
        float transmissivity = FLT_MAX;
        float alpha = 0.0f;
        uint32_t primitiveIndex = UINT32_MAX; // triangle or prim id within the BLAS geometry
        uint32_t geometryIndex = UINT32_MAX; // mesh/geometry id within scene

        uint32_t invChosenSurfelPdf = 0; // Used only for adjoint pass
    };

    static_assert(std::is_trivially_copyable_v<LocalHit>);

    struct alignas(16) WorldHit {
        bool hit = false;
        bool hitSurfel = false;
        GeometryType type = GeometryType::InvalidType;
        float t = FLT_MAX; // world-space t
        float transmissivity = 1.0f;
        // 0.0 = No transmission. 1.0 Full transmission (I.e. default until we interact with someething)
        float alphaGeom = 0.0f;
        uint32_t primitiveIndex = UINT32_MAX;
        uint32_t instanceIndex = UINT32_MAX;
        float3 hitPositionW = float3(0.0f);
        float3 geometricNormalW = float3(0.0f);
        uint32_t invChosenSurfelPdf = 0; //chosen surfel PDF for adjoint pass
    };

    struct alignas(16) HitInfoContribution {
        float3 pathThroughput = float3(0.0f);
        float3 hitPositionW = float3(0.0f);
        float3 geometricNormalW = float3(0.0f);
        uint32_t primitiveIndex = UINT32_MAX;
        uint32_t instanceIndex = UINT32_MAX;
        GeometryType type = GeometryType::InvalidType;
        EventType eventType = EventType::Absorb;
        uint32_t pixelIndex;
        uint32_t rayIndex;
        float alphaGeom;
    };

    enum class PendingAdjointKind : uint8_t {
        None = 0,
        // Light transport
        NullTransmittance,
        ReflectScatter,
        TransmitScatter,
        // Projection states
        ProjectionScatter,
        Projection,
    };

    enum class SampledPointEventType : uint32_t {
        None = 0u,
        Null = 1u,
        Reflect = 2u,
        Transmit = 3u
    };

    struct PendingCameraSegment {
        bool valid = false;
        uint32_t pathId = 0u;
        uint32_t pixelIndex = UINT32_MAX;
        float3 cameraPathThroughput{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 cameraOriginWorld{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 cameraDirectionWorld{FLT_MAX, FLT_MAX, FLT_MAX};
    };

    struct PointCloudSurfaceRecord {
        bool emitterFrontFacing = false;
        uint32_t primitiveIndex = UINT32_MAX;
        float2 uv = float2{FLT_MAX, FLT_MAX};
        float alphaGeom = FLT_MAX;
        float3 hitPositionW{FLT_MAX, FLT_MAX, FLT_MAX};
        int32_t sideSign = 1;
        float3 incomingDirection = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        uint32_t pathId = UINT32_MAX;
    };


    struct AreaLightSample {
        float3 positionW;
        float3 normalW; // unit
        float3 direction;
        float3 radianceOverPdf; // L_e(y) / p_A(y), evaluated after cancelling the beta profile
        float opacityOverPdf;   // alpha(y) / p_A(y), for amplitude derivatives
        float pdfArea;
        float pdfSelectLight;
        bool valid;
        uint32_t lightIndex;
        uint32_t meshTriangleIndex = UINT32_MAX;
        PointCloudSurfaceRecord surface;
    };

    CHECK_16(AreaLightSample);

    struct DirectLightQuery {
        PointCloudSurfaceRecord surface{};

        // Adjoint weight transported to the current surface before local direct-light evaluation.
        float3 adjointWeight{0.0f, 0.0f, 0.0f};

        // Open-segment transmission on the incoming path up to this surface.
        float transmissionToSurface = 1.0f;

        // Local scattering factor at the current surface.
        float3 localBsdf{0.0f, 0.0f, 0.0f};

        // For non-Lambertian extensions. For diffuse this is not strictly needed,
        // but it is useful to keep.
        float3 outgoingDirectionWorld{0.0f, 0.0f, 0.0f};

        // Sampled emitter point.
        float3 lightPositionWorld{0.0f, 0.0f, 0.0f};
        float3 lightNormalWorld{0.0f, 0.0f, 0.0f};
        float3 lightRadiance{0.0f, 0.0f, 0.0f};
        float lightPdfArea = 1.0f;

        uint32_t pixelIndex = 0u;
        uint32_t pathId = 0u;
        uint32_t bounceIndex = 0u;
    };

    struct DirectLightGradientEvent {
        PointCloudSurfaceRecord surface{};

        // Prefix weight up to the current surface x.
        float3 xPathThroughput{0.0f, 0.0f, 0.0f};
        float3 localBsdf{0.0f, 0.0f, 0.0f};

        // Surface-to-light sample.
        float3 lightPositionWorld{0.0f, 0.0f, 0.0f};
        float3 lightNormalWorld{0.0f, 0.0f, 0.0f};
        float3 lightRadiance{0.0f, 0.0f, 0.0f};
        float lightPdfArea = 1.0f;

        // Prefix transmission up to x, kept separate for readability if you want it.
        float transmissionToSurface = 1.0f;

        // Optional, currently binary and not differentiated.
        float visibility = 1.0f;
        bool useImplicitRayHitJacobian = false;
    };

    struct PendingAdjointVertex {
        PointCloudSurfaceRecord surface{};

        uint32_t bounceIndex = 0u;

        // Throughput stored before the reflect-sampling factor of the current vertex
        // is applied in the next state update. This preserves your current convention.
        float3 pathThroughput = float3{FLT_MAX, FLT_MAX, FLT_MAX};

        // Segment metadata for the segment arriving at this vertex from the previous one.
        float transmission = FLT_MAX;
        float geometryFromPrevious = FLT_MAX;
        float areaPdfFromPrevious = FLT_MAX;

        // Local scattering factor stored at this vertex.
        float3 bsdf = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        float alpha = FLT_MAX;

        // Only used for the camera-attached path case.
        float cosineFromPrevious = FLT_MAX;
    };

    struct PendingAdjointStageX {
        bool valid = false;
        uint32_t pathId = 0u;
        uint32_t pixelIndex = UINT32_MAX;

        // Whether the CURRENT stored vertex was produced from the camera-attached
        // branch that uses the implicit ray-hit Jacobian convention.
        bool useImplicitRayHitJacobian = false;

        // Rolling two-vertex history:
        // previous = X, current = Y, live hit = Z
        bool hasPrevious = false;
        PendingAdjointVertex previous{};
        PendingAdjointVertex current{};
    };

    struct MeasurementGradientEvent {
        uint32_t sampleMultiplicity = 1u;
        PointCloudSurfaceRecord xSurface[kMaxLocalSurfelHits];
        float layerWeights[kMaxLocalSurfelHits];
        float directLightEps[kMaxLocalSurfelHits];
        float3 sharedDirectLightPositionW{0.0f};
        float3 sharedDirectLightAnchorNormalW{0.0f};
        float sharedDirectLightEps = 0.0f;
        uint32_t sharedDirectLightVertexValid = 0u;
        uint32_t surfelSlabCount = 0;
        float transmission{};
        float3 xPathThroughput;
        bool useImplicitRayHitJacobian = false;
    };

    struct OccluderDerivative {
        float3 gradPosition{0.0f, 0.0f, 0.0f};
        float gradScaleU = 0.0f;
        float gradScaleV = 0.0f;
        float gradEta = 0.0f;
        float gradBeta = 0.0f;
        float3 gradRotation{0.0f, 0.0f, 0.0f};

        float3 gradAlphaWrtSegmentStart{0.0f, 0.0f, 0.0f};
        float3 gradAlphaWrtStartPoint{0.0f, 0.0f, 0.0f};
        float3 gradAlphaWrtEndPoint{0.0f, 0.0f, 0.0f};

        float prefixTransmittance = 1.0f;
        float oneMinusAlpha = 1.0f;
        uint32_t primitiveIndex = kInvalidIndex;
    };

    struct MeasurementGradientEventXY {
        uint32_t sampleMultiplicity = 1u;
        PointCloudSurfaceRecord xSurface[kMaxLocalSurfelHits];
        float layerWeights[kMaxLocalSurfelHits];
        float directLightEps[kMaxLocalSurfelHits];
        float3 sharedDirectLightPositionW{0.0f};
        float3 sharedDirectLightAnchorNormalW{0.0f};
        float sharedDirectLightEps = 0.0f;
        uint32_t sharedDirectLightVertexValid = 0u;

        uint32_t surfelSlabCount = 0u;

        float3 xPathThroughput{0.0f};
        float3 emitterPositionW{0.0f};
        float3 emitterRadianceOverPdf{0.0f};

        float3 emitterNormalW{0.0f};
        float emitterOpacityOverPdf = 0.0f;
        uint32_t emitterPrimitiveIndex = kInvalidIndex;
        uint32_t emitterTransform = kInvalidIndex;
        uint32_t surfaceLightGeometryMask = 0u;
    };

    struct MaterialVertexGradientEvent {
        PointCloudSurfaceRecord surface;
        float3 adjointWeightAtVertex{0.0f, 0.0f, 0.0f};
        uint32_t pathId = kInvalidIndex;
        uint32_t bounceIndex = 0u;
    };


    struct MaterialEdgeGradientEvent {
        PointCloudSurfaceRecord startSurface{};
        PointCloudSurfaceRecord endSurface{};
        float3 sampledEdgeThroughput{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 betaIncrement{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 bsdf{FLT_MAX, FLT_MAX, FLT_MAX};
        float alpha = FLT_MAX;
        float invSamplePDF = FLT_MAX;
        float segmentTransmittance = 1.0f;
        float segmentGeometricTerm = 1.0f;
        float segmentAreaPdf = 1.0f;
        float3 directLightRadiance{0.0f, 0.0f, 0.0f};
        bool isDirectLightSample = false;
        bool writeOcclusionGradients = true; // True only for the first time as we handled camera rays spearately
        uint32_t pathId = kInvalidIndex;
        uint32_t startBounceIndex = 0u;
    };

    struct ReconstructedSurfelState {
        float3 position = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 canonicalNormal = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 orientedNormal = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 tangentUWorld = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        float3 tangentVWorld = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        float areaWorld = FLT_MAX;
    };

    struct SurfelGradientRecord {
        uint32_t primitiveIndex = UINT32_MAX;
        uint32_t sampleMultiplicity = 1u;

        float gradBeta = FLT_MAX;
        float gradEta = FLT_MAX;

        float gradAlbedoR = FLT_MAX;
        float gradAlbedoG = FLT_MAX;
        float gradAlbedoB = FLT_MAX;
        float gradRoughness = 0.0f;
        float gradMetalness = 0.0f;

        float gradPositionX = FLT_MAX;
        float gradPositionY = FLT_MAX;
        float gradPositionZ = FLT_MAX;
        float cloneSignalX = 0.0f;
        float cloneSignalY = 0.0f;
        float cloneSignalZ = 0.0f;
        float cloneImageSignalX = 0.0f;
        float cloneImageSignalY = 0.0f;
        uint32_t hasCloneSignal = 0u;
        // Relative statistics can retain a contribution discarded by an
        // absolute photometric threshold without changing optimizer gradients.
        uint32_t accumulatePhotometric = 1u;

        float gradScaleU = FLT_MAX;
        float gradScaleV = FLT_MAX;

        float gradRotationX = FLT_MAX;
        float gradRotationY = FLT_MAX;
        float gradRotationZ = FLT_MAX;
    };


    struct GradientRecordRanges {
        uint32_t measurementOffset = 0u;
        uint32_t measurementCount = 0u;

        uint32_t measurementTwoPointOffset = 0u;
        uint32_t measurementTwoPointCount = 0u;

        uint32_t materialVertexOffset = 0u;
        uint32_t materialVertexCount = 0u;

        uint32_t materialEndEdgeOffset = 0u;
        uint32_t materialEndEdgeCount = 0u;

        uint32_t materialStartEdgeOffset = 0u;
        uint32_t materialStartEdgeCount = 0u;

        uint32_t totalCount = 0u;
    };


    struct CompletedGradientEvent {
        bool valid = false;

        uint32_t pathId = UINT32_MAX;
        uint32_t pixelIndex = UINT32_MAX;
        PendingAdjointKind kind = PendingAdjointKind::ReflectScatter;

        // X = first surfel
        uint32_t xInstanceIndex = UINT32_MAX;
        uint32_t xPrimitiveIndex = UINT32_MAX;
        GeometryType xGeometryType = GeometryType::InvalidType;
        float xAlphaGeom = 0.0f;
        float xCosine = 0.0f;
        float3 xPosition{0.0f};
        float3 xNormal{0.0f};
        Ray xIncomingRay{};
        float3 xPathThroughput{0.0f};

        // Y = second surfel
        uint32_t yInstanceIndex = UINT32_MAX;
        uint32_t yPrimitiveIndex = UINT32_MAX;
        GeometryType yGeometryType = GeometryType::InvalidType;
        float yAlphaGeom = 0.0f;
        float yCosine = 0.0f;
        float3 yPosition{0.0f};
        float3 yNormal{0.0f};
        Ray yIncomingRay{};
        float3 yPathThroughput{0.0f};
        // Z = final mesh hit
        uint32_t zInstanceIndex = UINT32_MAX;
        uint32_t zPrimitiveIndex = UINT32_MAX;
        GeometryType zGeometryType = GeometryType::InvalidType;
        float zAlphaGeom = 0.0f;
        float zCosine = 0.0f;
        float3 zPosition{0.0f};
        float3 zNormal{0.0f};
        Ray zIncomingRay{};
        float3 zPathThroughput{0.0f};
    };


    struct alignas(16) HitTransmittanceContribution {
        float3 pathThroughput = float3(0.0f);
        float3 hitPositionSurfel = float3(0.0f);
        float3 hitPositionEnd = float3(0.0f);
        float3 geometricNormalEndW = float3(0.0f);
        uint32_t primitiveIndex = UINT32_MAX;
        uint32_t instanceIndex = UINT32_MAX;
        uint32_t pixelIndex;
        uint32_t rayIndex;
        float alphaGeom;
        bool valid = false;
        bool validEnd = false;
        float cosine = 0.0f;
    };

    static_assert(std::is_trivially_copyable_v<WorldHit>);

    enum class IntegratorKind : uint32_t {
        lightTracing = 0x0001,
        lightTracingCylinderRay = 0x0002,
        photonMapping = 0x0004,
        pathTracing = 0x0008,
        hybrid = 0x0010
    };

    inline constexpr bool usesForwardPaths(IntegratorKind kind) {
        return kind == IntegratorKind::pathTracing || kind == IntegratorKind::hybrid;
    }

    inline constexpr uint32_t kDefaultHybridDirectSamplesPerLight = 4;

    enum class CameraGatherKernelKind : uint32_t {
        CameraGatherKernel = 0u,
        CameraGatherKernel2 = 1u,
    };

    enum class SurfelBrdfKind : uint32_t {
        Lambertian,
        Ggx,
    };

    struct Random {
        uint64_t seed = 42; // should be more than maxBounces
        uint32_t number = 42; // should be more than maxBounces
    };

    struct AdjointSampleSettings {
        float qNull = 0.5f;
        float qReflect = 0.5f;
        float qTransmit = 0.0f;
        float qAbsorb = 1.0f - qNull - qReflect - qTransmit;
    };

    // UINT32_MAX retains its existing meaning: no selected debug primitive.
    inline constexpr uint32_t kDebugGradientAllSurfels = UINT32_MAX - 1u;

    struct alignas(16) PathTracerSettings {
        IntegratorKind integratorKind = IntegratorKind::photonMapping;
        uint32_t photonsPerLaunch = 1e6;
        Random random{}; // should be more than maxBounces
        RayGenMode rayGenMode = RayGenMode::Emitter;
        uint32_t maxBounces = 6;
        uint32_t pathBounces = 4;
        uint32_t pathSamples = 8;
        uint32_t pathLightSamples = 2;
        uint32_t adjointShadowFootprintSamples = 1;
        uint32_t pathRouletteStart = 2;
        uint32_t pathSampleOffset = 0;
        uint32_t numForwardPasses = 6;
        uint32_t maxAdjointBounces = 6;
        uint32_t adjointSamplesPerPixel = 6;
        // Reuse only the deterministic initial camera slab across adjoint SPP.
        bool adjointPrimarySlabCache = true;
        bool adjointPrimarySampleCoalescing = true;
        // Training opts in through config.py; native callers retain fixed sampling.
        bool adjointOpacitySampling = false;
        // Mix with uniform sampling to keep both derivative branches supported.
        float adjointOpacityUniformMix = 0.2f;
        uint32_t russianRouletteStart = 12; // Which bounce to start RR
        spectrum::Response emitterResponse = spectrum::relativeResponse();
        uint32_t numShadowRays = 8;
        uint32_t emitterSamplePass = 0;
        uint32_t directSampleOffset = 0;
        uint32_t numGatherPasses = 1;
        CameraGatherKernelKind cameraGatherKernelKind = CameraGatherKernelKind::CameraGatherKernel2;
        SurfelBrdfKind surfelBrdfKind = SurfelBrdfKind::Ggx;
        bool stableGgx = false;
        uint32_t numAdjointShadowRays = 8;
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
        AdjointSampleSettings sampling;
        bool enableAdjointDirectLight = false;
        uint32_t numAdjointPathShadowRays = 1;

        // Cylinder ray:
        // EGWR 2000 point-sampled geometry debug renderer.
        float pointGeometrySupportRadius = 0.002f;
        float pointGeometryReconstructionLength = 0.04f;
        float pointGeometryRayOffsetMultiplier = 2.0f;
        float pointGeometryCoverageScale = 1.1f;
        uint32_t pointGeometryMinimumContributors = 1u;
        bool pointGeometryDebugShowAlbedo = false;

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
        LocalLayerDepthMode rendererDebugLocalLayerDepthMode = LocalLayerDepthMode::SymmetricRayDepth;
        float rendererDebugLocalLayerNormalCosineThreshold = LocalLayerNormalCosineThreshold;
        uint32_t rendererDebugMaxSplatEventsPerRay = kMaxSplatEventsPerRay;
        uint32_t rendererDebugMaxLocalSurfelHits = 8;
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
    // -------------------- Photon storage (device) --------------------------
    // Filled during the emitter pass by appending at an atomic counter.
    // One entry per stored photon (only diffuse hits).
    struct DevicePhotonSurface {
        // Positions in world space
        float3 position{0.0f};
        // Photon power (throughput × emission), RGB channels
        float3 flux{0.0f};
        float3 incomingDirection{0.0f};
        //float3 normal{0.0f};
        // |n · ω_i| at the hit (used to convert flux→irradiance)
        //int sideSign{}; // +1 or -1: hemisphere relative to canonical surfel normal
        //GeometryType geometryType{GeometryType::InvalidType};
        //float3 incomingDirection{0.0f};
        std::uint32_t isValid = 0;
    };

    static_assert(std::is_trivially_copyable_v<DevicePhotonSurface>);

    // ----------------- Full surface photon map handle (device) -------------------
    struct DeviceSurfacePhotonMapGrid {
        float minimumGatherRadiusWorld = 0.00f;
        float maximumGatherRadiusWorld = 0.00f;
        float gatherPadWorld = 0.00f;
        float3 cellSizeWorld = float3{0};
        float3 gridOriginWorld = float3{0};
        sycl::int3 gridResolution = sycl::int3{0};
        std::uint32_t totalCellCount = 0;

        // Photon storage (written during emission)
        DevicePhotonSurface *photons = nullptr;
        std::uint32_t photonCapacity = 0;
        std::uint32_t *photonCountDevicePtr = nullptr;
        std::uint32_t *photonStreamCountDevicePtr = nullptr;
        std::uint32_t allocatedCellCount = 0;
        std::uint32_t allocatedPhotonCapacity = 0;
        std::uint32_t allocatedBlockCount = 0;
        // Per-photon build buffers
        std::uint32_t *photonCellId = nullptr; // [photonCapacity]
        std::uint32_t *photonIndex = nullptr; // [photonCapacity] optional if you scatter into sortedPhotonIndex
        std::uint32_t *sortedPhotonIndex = nullptr; // [photonCapacity]

        // Per-cell build buffers
        std::uint32_t *cellStart = nullptr; // [totalCellCount]
        std::uint32_t *cellEnd = nullptr; // [totalCellCount]
        std::uint32_t *cellCount = nullptr; // [totalCellCount]
        std::uint32_t *cellWriteOffset = nullptr; // [totalCellCount]

        // Scan temporaries
        std::uint32_t *blockSums = nullptr; // [numBlocks]
        std::uint32_t *blockPrefix = nullptr; // [numBlocks] (optional; can reuse blockSums if you overwrite carefully)
    };


    static_assert(std::is_trivially_copyable_v<DeviceSurfacePhotonMapGrid>);


    struct alignas(16) RenderIntermediatesGPU {
        RayState *primaryRays;
        RayState *extensionRaysA;
        WorldHit *hitRecords;

        HitInfoContribution *hitContribution;
        uint32_t maxHitContributionCount = 0;
        uint32_t *countContributions;

        PendingAdjointStageX *pendingStageX = nullptr;
        uint32_t maxPendingAdjointStateCount = 0;
        AdjointPrimarySlabCacheEntry *adjointPrimarySlabCache = nullptr;
        uint32_t adjointPrimarySlabCacheCapacity = 0u;

        MeasurementGradientEvent *measurementEvents;
        MeasurementGradientEventXY *measurementTwoPointEvents = nullptr;

        MaterialVertexGradientEvent *materialVertexEvents = nullptr;
        MaterialEdgeGradientEvent *materialEndEdgeEvents = nullptr;
        MaterialEdgeGradientEvent *materialStartEdgeEvents = nullptr;

        SurfelGradientRecord *gradientRecords = nullptr;
        PendingCameraSegment *pendingCameraSegments = nullptr;

        uint32_t *countMeasurementEvents = nullptr;
        uint32_t *countMeasurementTwoPointEvents = nullptr;
        uint32_t *countMaterialVertexEvents = nullptr;
        uint32_t *countMaterialEndEdgeEvents = nullptr;
        uint32_t *countMaterialStartEdgeEvents = nullptr;
        uint32_t *countGradientRecords = nullptr;

        // capacities
        uint32_t maxMeasurementEventCount = 0u;
        uint32_t maxMeasurementTwoPointEventCount = 0u;
        uint32_t maxMaterialVertexEventCount = 0u;
        uint32_t maxMaterialEndEdgeEventCount = 0u;
        uint32_t maxMaterialStartEdgeEventCount = 0u;
        uint32_t maxGradientRecordCount = 0;
        uint32_t maxRayQueueCapacity = 0;

        uint32_t *countPrimary;
        uint32_t *countExtensionOut;
        DeviceSurfacePhotonMapGrid map;
    };

    static_assert(std::is_trivially_copyable_v<RenderIntermediatesGPU>);
    static_assert(sycl::is_device_copyable<RenderIntermediatesGPU>::value);
}
