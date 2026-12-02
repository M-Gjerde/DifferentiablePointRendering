// pale_bindings.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "Renderer/RenderPackage.h"
#include "Renderer/Kernels/NormalConsistency.h"
#include "Renderer/AdjointKernelProgress.h"
#include "Renderer/SurfaceOverlapScene.h"
#include <chrono>
#include "Renderer/Kernels/KernelHelpers.h"
#include "Renderer/Kernels/CameraCoverage.h"
#include "Renderer/Kernels/BvhRefitKernels.h"
#include "Renderer/Kernels/DensificationKernels.h"
#include "Renderer/OptimizationConstraints.h"
#include "Core/ScopedTimer.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <memory>
#include <filesystem>
#include <entt/entt.hpp>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define GLM_ENABLE_EXPERIMENTAL
#include "glm/gtx/string_cast.hpp"
#include <glm/gtc/quaternion.hpp>

import Pale.DeviceSelector;
import Pale.Scene.Components;
import Pale.SceneSerializer;
import Pale.Log;
import Pale.Utils.ImageIO;
import Pale.Assets;
import Pale.Assets.Core;
import Pale.Render.SceneBuild;
import Pale.Render.SceneUpload;
import Pale.Render.PathTracer;
import Pale.Render.Sensors;
import Pale.Scene;


namespace py = pybind11;

// replace your get_u64 with this
static inline uint64_t get_u64(const py::dict& d, const char* k, uint64_t def)
{
    if (!d.contains(k)) return def;
    py::int_ v = d[k];
    try
    {
        // Coerce anything numeric (float, numpy scalar) via Python int()
        return py::int_(v).cast<uint64_t>();
    }
    catch (const py::error_already_set&)
    {
        return def; // or throw if you prefer strict
    }
}

static inline int get_i(const py::dict& d, const char* k, int def)
{
    if (d.contains(k)) return py::cast<int>(d[k]);
    return def;
}

static inline bool get_b(const py::dict& d, const char* k, bool def)
{
    if (d.contains(k)) return py::cast<bool>(d[k]);
    return def;
}

static inline float get_f(const py::dict& d, const char* k, float def)
{
    if (d.contains(k)) return py::cast<float>(d[k]);
    return def;
}

static inline std::string get_s(const py::dict& d, const char* k, const std::string& def)
{
    if (d.contains(k)) return py::cast<std::string>(d[k]);
    return def;
}

static inline glm::quat normalizeQuaternionOrIdentity(glm::quat q)
{
    const bool finite = std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
    const float lengthSquared = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (!finite || lengthSquared <= 1.0e-20f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    const float invLength = 1.0f / std::sqrt(lengthSquared);
    q.w *= invLength;
    q.x *= invLength;
    q.y *= invLength;
    q.z *= invLength;
    if (q.w < 0.0f)
    {
        q.w = -q.w;
        q.x = -q.x;
        q.y = -q.y;
        q.z = -q.z;
    }
    return q;
}

static inline float glmLengthSquared(const glm::vec3& v) { return v.x * v.x + v.y * v.y + v.z * v.z; }

static inline void frameFromQuaternion(const glm::quat& inputQuaternion, Pale::float3& tangentUOut,
                                       Pale::float3& tangentVOut)
{
    const glm::quat q = normalizeQuaternionOrIdentity(inputQuaternion);
    const glm::mat3 rotation = glm::mat3_cast(q);
    glm::vec3 tangentU = glm::vec3(rotation[0]);
    glm::vec3 tangentV = glm::vec3(rotation[1]);
    if (glmLengthSquared(tangentU) <= 1.0e-20f) tangentU = glm::vec3(1.0f, 0.0f, 0.0f);
    tangentU = glm::normalize(tangentU);
    tangentV -= glm::dot(tangentV, tangentU) * tangentU;
    if (glmLengthSquared(tangentV) <= 1.0e-20f)
    {
        const glm::vec3 fallback = std::abs(tangentU.y) < 0.9f
                                       ? glm::vec3(0.0f, 1.0f, 0.0f)
                                       : glm::vec3(1.0f, 0.0f, 0.0f);
        tangentV = fallback - glm::dot(fallback, tangentU) * tangentU;
    }
    tangentV = glm::normalize(tangentV);
    tangentUOut = tangentU;
    tangentVOut = tangentV;
}

static inline glm::quat quaternionFromFrame(const Pale::float3& tangentUIn,
                                            const Pale::float3& tangentVIn)
{
    glm::vec3 tangentU(tangentUIn.x(), tangentUIn.y(), tangentUIn.z());
    glm::vec3 tangentV(tangentVIn.x(), tangentVIn.y(), tangentVIn.z());

    if (glmLengthSquared(tangentU) <= 1.0e-20f)
    {
        tangentU = glm::vec3(1.0f, 0.0f, 0.0f);
    }
    tangentU = glm::normalize(tangentU);

    tangentV -= glm::dot(tangentV, tangentU) * tangentU;
    if (glmLengthSquared(tangentV) <= 1.0e-20f)
    {
        const glm::vec3 fallback =
            std::abs(tangentU.y) < 0.9f
                ? glm::vec3(0.0f, 1.0f, 0.0f)
                : glm::vec3(1.0f, 0.0f, 0.0f);
        tangentV = fallback - glm::dot(fallback, tangentU) * tangentU;
    }
    tangentV = glm::normalize(tangentV);

    const glm::vec3 normal = glm::normalize(glm::cross(tangentU, tangentV));
    glm::mat3 frame(1.0f);
    frame[0] = tangentU;
    frame[1] = tangentV;
    frame[2] = normal;

    return normalizeQuaternionOrIdentity(glm::quat_cast(frame));
}


// A fixed target guides the averaging of both linear radiance images. With
// a constant guide, interior weights are the outer product of [1, 2, 1] / 4.
// Suppressed or out-of-bounds neighbor weights stay at the center. The resulting
// matrix is symmetric, including at borders, so the same stencil is its transpose.
template<class Pixels>
static inline Pale::float4 denoiseTrainingPixel(
    Pixels image, Pixels guide, int width, int height, size_t pixel)
{
    const auto center = image[pixel];
    const auto reference = guide[pixel];
    auto result = center;
    const int col = static_cast<int>(pixel % width);
    const int row = static_cast<int>(pixel / width);
    constexpr float relativeSigma = 0.15f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = col + dx, y = row + dy;
            if ((!dx && !dy) || x < 0 || x >= width || y < 0 || y >= height) continue;
            const size_t j = static_cast<size_t>(y) * width + x;
            const auto neighbor = guide[j];
            float distance2 = 0.f, radius2 = 0.f;
            for (int c = 0; c < 3; ++c) {
                const float delta = reference[c] - neighbor[c];
                distance2 += delta * delta;
                radius2 += sycl::fmax(reference[c] * reference[c], neighbor[c] * neighbor[c]);
            }
            const float contrast2 = distance2 / sycl::fmax(radius2, 1e-12f);
            const float spatial = (dx && dy) ? 1.f / 16.f : 1.f / 8.f;
            const float weight = spatial * sycl::exp(-contrast2 / (2.f * relativeSigma * relativeSigma));
            const auto sample = image[j];
            for (int c = 0; c < 3; ++c) result[c] += weight * (sample[c] - center[c]);
        }
    }
    return result; // Preserve the alpha value or its adjoint.
}

// Initial/final loss reports and snapshot adjoints use the same stencil on the host.
using PackedRgb = py::array_t<float, py::array::c_style | py::array::forcecast>;
static py::array_t<float> denoiseTrainingRgb(const PackedRgb& image, const PackedRgb& guide)
{
    if (image.ndim() != 3 || image.shape(2) != 3 || guide.ndim() != 3 ||
        !std::equal(image.shape(), image.shape() + 3, guide.shape()))
        throw std::invalid_argument("Expected equally sized (height, width, 3) RGB arrays");
    struct Pixels {
        const float* data;
        Pale::float4 operator[](size_t i) const {
            return {data[3*i], data[3*i+1], data[3*i+2], 0.f};
        }
    };
    const Pixels input{image.data()}, target{guide.data()};
    const auto height = image.shape(0), width = image.shape(1);
    py::array_t<float> output({height, width, py::ssize_t{3}});
    float* values = output.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if (width * height >= 65536)
        for (py::ssize_t i = 0; i < width * height; ++i) {
            const auto filtered = denoiseTrainingPixel(input, target, width, height, i);
            for (int c = 0; c < 3; ++c) values[3*i+c] = filtered[c];
        }
    }
    return output;
}

class PythonRenderer
{
    struct TrainingTargetDevice
    {
        std::string cameraName;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        Pale::float4* rgba = nullptr;
        // Optimized RGB objective, weighted alpha loss and raw linear RGB half-MSE.
        float* loss = nullptr;
    };

    struct RgbLossOptions
    {
        float rgbAsinhScale = 0.0f;
        bool denoiseForward = false;
        float alphaLossWeight = 0.0f;
        bool alphaLossOpacityOnly = false;
        bool alphaLossAbsolute = false;
        bool relativeDensification = false;
        bool densificationFullPosition = true;
        bool densificationImageSpace = false;
        bool accumulateDensification = false;
        bool trackDensificationCameras = false;
        bool downweightNormal = false;
        float densificationRadianceFloor = 0.01f;
    };


    struct SurfaceRegularizerScratch
    {
        std::size_t cameraCapacity = 0;
        float* sums = nullptr;
        std::uint32_t* counts = nullptr;
    };

    struct DeviceTrainingStepOptions
    {
        float minimumRoughness = Pale::kMinimumGgxRoughness;
        std::string optimizer = "adam";
        bool skipZeroGradientSurfels = false;
        bool useLogScale = true;
        bool optimizeEmitterGeometry = false;
        float learningRatePosition = 0.0f;
        float learningRateRotation = 0.0f;
        float learningRateScale = 0.0f;
        float learningRateEmission = 0.0f;
        float learningRateAlbedo = 0.0f;
        float learningRateOpacity = 0.0f;
        float learningRateBeta = 0.0f;
        float learningRateRoughness = 0.0f;
        float learningRateMetalness = 0.0f;
        float cameraBatchScale = 1.0f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float epsilon = 1.0e-8f;
    };

    struct DeviceAdamState
    {
        std::size_t pointCount = 0;
        std::uint32_t step = 0;
        bool useLogScale = true;

        Pale::float3* positionM = nullptr;
        Pale::float3* positionV = nullptr;
        Pale::float3* rotationM = nullptr;
        Pale::float3* rotationV = nullptr;
        Pale::float2* scaleM = nullptr;
        Pale::float2* scaleV = nullptr;
        Pale::float3* albedoM = nullptr;
        Pale::float3* albedoV = nullptr;
        float* opacityM = nullptr;
        float* opacityV = nullptr;
        float* betaM = nullptr;
        float* betaV = nullptr;
        float* roughnessM = nullptr;
        float* roughnessV = nullptr;
        float* metalnessM = nullptr;
        float* metalnessV = nullptr;
    };

    struct SelectedTrainingBatch
    {
        std::vector<Pale::SensorGPU> sensors;
        std::vector<Pale::DebugImages> debugImages;
        std::vector<TrainingTargetDevice*> targets;
    };

public:
    PythonRenderer(const std::string& assetRootDir,
                   const std::string& sceneXml,
                   const std::string& pointCloudFile,
                   const py::dict& settingsDict // <-- accept dict
    )
    {
        std::filesystem::current_path(assetRootDir);
        int level = 2;
        if (!settingsDict.is_none())
        {
            level = (get_i(settingsDict, "logging", 2));
        }

        Pale::Log::init(level);

        m_settings.integratorKind = Pale::IntegratorKind::photonMapping;
        m_settings.pointGeometrySupportRadius = 0.1f;
        m_settings.pointGeometryReconstructionLength = 0.0f;
        m_settings.pointGeometryRayOffsetMultiplier = 1.0f;
        m_settings.pointGeometryMinimumContributors = 1u;
        m_settings.pointGeometryCoverageScale = 1.01f;

        assetManager = std::make_unique<Pale::AssetManager>(256);
        assetManager->enableHotReload(true);
        assetManager->registerLoader<Pale::Mesh>(Pale::AssetType::Mesh, std::make_shared<Pale::AssimpMeshLoader>());
        assetManager->registerLoader<Pale::Material>(Pale::AssetType::Material,
                                                     std::make_shared<Pale::YamlMaterialLoader>());
        assetManager->registerLoader<Pale::PointAsset>(Pale::AssetType::PointCloud,
                                                       std::make_shared<Pale::PLYPointLoader>());

        assetManager->registry().load("");

        scene = std::make_shared<Pale::Scene>();
        Pale::AssetIndexFromRegistry assetIndexer(assetManager->registry());
        Pale::SceneSerializer sceneSerializer(scene, assetIndexer);
        sceneSerializer.deserialize(sceneXml);

        std::filesystem::path pointCloudPath = pointCloudFile.empty()
                                                   ? std::filesystem::path("initial.ply")
                                                   : std::filesystem::path(pointCloudFile);
        auto pointCloudHandle = assetIndexer.importPath(
            pointCloudPath,
            Pale::AssetType::PointCloud
        );
        auto gaussianEntity = scene->createEntity("Gaussian");
        gaussianEntity.addComponent<Pale::PointCloudComponent>().pointCloudID = pointCloudHandle;

        // Store for later use in set_point_parameters
        pointCloudAssetHandle = pointCloudHandle;
        deviceSelector = std::make_unique<Pale::DeviceSelector>();
        Pale::AssetAccessFromManager assetAccessor(*assetManager);

        // Map python keys -> engine m_settings. Adjust names to your struct.
        // Example mappings based on your dict:
        //   "photons": 1e6, "bounces": 6, "gather_passes": 6,
        //   "adjoint_bounces": 1, "adjoint_passes": 6
        if (!settingsDict.is_none())
        {
            if (settingsDict.contains("emitter_response_matrix")) {
                auto matrix = settingsDict["emitter_response_matrix"].cast<Pale::spectrum::Response>();
                for (const auto& channel : matrix)
                    for (float v : channel)
                        if (!std::isfinite(v) || v < 0.f) throw std::invalid_argument("Invalid emitter_response_matrix");
                m_settings.emitterResponse = matrix;
            }
            // use integer types consistent with your struct
            m_settings.photonsPerLaunch = get_u64(settingsDict, "photons", m_settings.photonsPerLaunch);
            m_settings.maxBounces = get_i(settingsDict, "bounces", m_settings.maxBounces);
            if (settingsDict.contains("integrator")) {
                const auto kind=settingsDict["integrator"].cast<std::string>();
                if (kind=="path_tracing") m_settings.integratorKind=Pale::IntegratorKind::pathTracing;
                else if (kind=="hybrid") {
                    m_settings.integratorKind=Pale::IntegratorKind::hybrid;
                    m_settings.numShadowRays=Pale::kDefaultHybridDirectSamplesPerLight;
                }
                else if (kind!="direct") throw std::invalid_argument("integrator must be direct, path_tracing or hybrid");
            }
            const auto pathOption = [&](const char* key, uint32_t fallback, int low, int high) {
                const int value=get_i(settingsDict,key,static_cast<int>(fallback));
                if (value<low || value>high) throw std::invalid_argument(std::string("Invalid ")+key);
                return static_cast<uint32_t>(value);
            };
            constexpr uint32_t maxForwardDepth = 12;
            const bool replay = Pale::usesForwardPaths(m_settings.integratorKind);
            m_settings.pathBounces=pathOption("path_bounces",m_settings.pathBounces,1,maxForwardDepth);
            m_settings.pathSamples=pathOption("path_samples",m_settings.pathSamples,1,65536);
            m_settings.pathLightSamples=pathOption("path_light_samples",m_settings.pathLightSamples,0,256);
            m_settings.adjointShadowFootprintSamples = pathOption("adjoint_shadow_footprint_samples",
                m_settings.adjointShadowFootprintSamples, 0, 256);
            m_settings.pathRouletteStart=pathOption("path_roulette_start",m_settings.pathRouletteStart,1,13);
            m_settings.pathSampleOffset=pathOption("path_sample_offset",0,0,std::numeric_limits<int>::max());
            m_settings.numForwardPasses = get_i(settingsDict, "forward_passes", m_settings.numForwardPasses);
            const int gatherPasses = get_i(settingsDict, "gather_passes", m_settings.numGatherPasses);
            if (gatherPasses < 1) throw std::invalid_argument("gather_passes must be positive");
            m_settings.numGatherPasses = gatherPasses;
            const int primalShadowRays = get_i(settingsDict, "primal_shadow_rays", m_settings.numShadowRays);
            if (primalShadowRays < 0) throw std::invalid_argument("primal_shadow_rays must be nonnegative");
            m_settings.numShadowRays = primalShadowRays;
            m_settings.numAdjointShadowRays = get_i(settingsDict, "adjoint_shadow_rays",
                                                    m_settings.numAdjointShadowRays);
            // Replay clamps to the current forward depth, including after set_forward_path_sampling.
            m_settings.maxAdjointBounces = pathOption("adjoint_bounces",
                replay ? maxForwardDepth : m_settings.maxAdjointBounces, replay ? 1 : 0,
                std::numeric_limits<int>::max());
            m_settings.adjointSamplesPerPixel = pathOption("adjoint_passes",m_settings.adjointSamplesPerPixel,
                replay ? 1 : 0,std::numeric_limits<int>::max());
            m_settings.adjointPrimarySlabCache =
                get_b(settingsDict, "adjoint_primary_slab_cache", m_settings.adjointPrimarySlabCache);
            m_settings.adjointPrimarySampleCoalescing =
                get_b(settingsDict, "adjoint_primary_sample_coalescing", m_settings.adjointPrimarySampleCoalescing);
            m_settings.random.seed = get_i(settingsDict, "seed", m_settings.random.seed);
            m_settings.renderDebugGradientImages =
                get_b(settingsDict, "debug_images", m_settings.renderDebugGradientImages);
            m_settings.surfelIndexForDebugImages = get_b(settingsDict, "debug_all_surfels", false)
                ? Pale::kDebugGradientAllSurfels
                : get_i(settingsDict, "debug_surfel_index", m_settings.surfelIndexForDebugImages);
            m_settings.lastSurfelIndexForDebugImages = get_i(settingsDict, "debug_surfel_last_index", 0);
            m_settings.enableAdjointDirectLight =
                get_b(settingsDict, "enable_adjoint_shadow_rays", m_settings.enableAdjointDirectLight);
            const int adjointShadowRays = get_i(settingsDict, "adjoint_shadow_path_rays", m_settings.numAdjointPathShadowRays);
            if (adjointShadowRays < 0) throw std::invalid_argument("adjoint_shadow_path_rays must be nonnegative");
            m_settings.numAdjointPathShadowRays = adjointShadowRays;
            m_settings.sampling.qNull =
                get_f(settingsDict, "adjoint_q_null", m_settings.sampling.qNull);
            m_settings.sampling.qReflect =
                get_f(settingsDict, "adjoint_q_reflect", m_settings.sampling.qReflect);
            m_settings.adjointOpacitySampling =
                get_b(settingsDict, "adjoint_opacity_sampling", m_settings.adjointOpacitySampling);
            m_settings.adjointOpacityUniformMix =
                get_f(settingsDict, "adjoint_opacity_uniform_mix", m_settings.adjointOpacityUniformMix);
            if (!std::isfinite(m_settings.adjointOpacityUniformMix) ||
                m_settings.adjointOpacityUniformMix < 0.0f || m_settings.adjointOpacityUniformMix > 1.0f) {
                throw std::invalid_argument("adjoint_opacity_uniform_mix must be finite and in [0, 1]");
            }
            m_settings.depthDistortionWeight =
                get_f(settingsDict, "depth_distort_weight", m_settings.depthDistortionWeight);
            m_settings.depthDistortionWorldSpace =
                get_b(settingsDict, "depth_distort_world_space", m_settings.depthDistortionWorldSpace);
            m_settings.depthDistortionSquared =
                get_b(settingsDict, "depth_distort_squared", m_settings.depthDistortionSquared);
            m_settings.normalConsistencyWeight =
                get_f(settingsDict, "normal_consistency_weight", m_settings.normalConsistencyWeight);
            m_settings.surfaceDepthUseSlabConsensus = get_b(settingsDict, "surface_depth_use_slab_consensus", false);
            m_settings.normalFromDepthUseMeanDepth =
                get_b(settingsDict, "normal_from_depth_use_mean_depth", m_settings.normalFromDepthUseMeanDepth);
            m_settings.medianDepthThreshold =
                get_f(settingsDict, "median_depth_threshold", m_settings.medianDepthThreshold);
            if (!std::isfinite(m_settings.medianDepthThreshold) ||
                m_settings.medianDepthThreshold <= 0.0f || m_settings.medianDepthThreshold >= 1.0f) {
                throw std::invalid_argument("median_depth_threshold must be finite and strictly between 0 and 1");
            }
            m_settings.medianDepthRetainLastHit =
                get_b(settingsDict, "median_depth_retain_last_hit", m_settings.medianDepthRetainLastHit);

            m_settings.intraSlabDepthRegularizerWeight =
                get_f(settingsDict,
                      "intra_slab_depth_weight",
                      m_settings.intraSlabDepthRegularizerWeight);

            m_settings.rendererDebugShareLocalLayerDirectLighting =
                get_b(settingsDict,
                      "share_local_layer_direct_lighting",
                      m_settings.rendererDebugShareLocalLayerDirectLighting);
            m_settings.stableGgx = get_b(settingsDict, "stable_ggx", false);
            if (settingsDict.contains("surfel_bsdf")) {
                const auto bsdf = settingsDict["surfel_bsdf"].cast<std::string>();
                if (bsdf == "ggx") m_settings.surfelBrdfKind = Pale::SurfelBrdfKind::Ggx;
                else if (bsdf == "lambertian") m_settings.surfelBrdfKind = Pale::SurfelBrdfKind::Lambertian;
                else throw std::invalid_argument("surfel_bsdf must be 'lambertian' or 'ggx'");
            }
            parallelBvhRefit = get_b(settingsDict, "parallel_bvh_refit", true);

            primalActivityTrackingEnabled =
                get_b(settingsDict, "enable_primal_activity_tracking", false);
            m_settings.surfaceOverlapNormalDistance = get_b(
                settingsDict, "surface_overlap_normal_distance", m_settings.surfaceOverlapNormalDistance);
            m_settings.surfaceOverlapDepthTolerance = get_f(
                settingsDict, "surface_overlap_depth_tolerance", m_settings.surfaceOverlapDepthTolerance);
            if (!std::isfinite(m_settings.surfaceOverlapDepthTolerance) ||
                m_settings.surfaceOverlapDepthTolerance <= Pale::RayEpsilon)
            {
                throw std::invalid_argument("surface_overlap_depth_tolerance must be finite and greater than 1e-6");
            }
            // Finite-difference/debug controls. Exposing these through the
            // regular settings dictionary lets tests exercise both the batched
            // and scalar intersection paths with identical scene data.
            m_settings.rendererDebugLocalLayerDepthEpsilon =
                get_f(settingsDict,
                      "local_layer_depth_epsilon",
                      m_settings.rendererDebugLocalLayerDepthEpsilon);
            if (settingsDict.contains("local_layer_depth_mode"))
            {
                const std::string mode = settingsDict["local_layer_depth_mode"].cast<std::string>();
                if (mode == "normal_distance")
                {
                    m_settings.rendererDebugLocalLayerDepthMode = Pale::LocalLayerDepthMode::NormalDistance;
                }
                else if (mode == "symmetric_ray_depth")
                {
                    m_settings.rendererDebugLocalLayerDepthMode = Pale::LocalLayerDepthMode::SymmetricRayDepth;
                }
                else
                {
                    throw std::invalid_argument(
                        "local_layer_depth_mode must be 'normal_distance' or 'symmetric_ray_depth'");
                }
            }
            m_settings.rendererDebugLocalLayerNormalCosineThreshold =
                get_f(settingsDict,
                      "local_layer_normal_cosine_threshold",
                      m_settings.rendererDebugLocalLayerNormalCosineThreshold);
            m_settings.rendererDebugMaxSplatEventsPerRay =
                get_i(settingsDict,
                      "max_splat_events_per_ray",
                      m_settings.rendererDebugMaxSplatEventsPerRay);
            m_settings.rendererDebugMaxLocalSurfelHits =
                get_i(settingsDict,
                      "max_local_surfel_hits",
                      m_settings.rendererDebugMaxLocalSurfelHits);
            m_settings.rendererDebugPointHitBatchSize =
                get_i(settingsDict,
                      "point_hit_batch_size",
                      m_settings.rendererDebugPointHitBatchSize);
            m_settings.rendererDebugPointHitBatchLookahead =
                get_b(settingsDict,
                      "point_hit_batch_lookahead",
                      m_settings.rendererDebugPointHitBatchLookahead);
            // add other keys as needed, e.g., samplesPerPixel, exposure, etc.
        }

        buildProducts = Pale::SceneBuild::build(scene, assetAccessor, Pale::SceneBuild::BuildOptions());
        sceneGpu = Pale::SceneUpload::allocateAndUpload(buildProducts, deviceSelector->getQueue());
        sensorsForward = Pale::makeSensorsForScene(deviceSelector->getQueue(), buildProducts, true, false, false);
        // Optional forward-only diagnostic; training losses and adjoints remain unchanged.
        const bool previewRayDepth = get_b(settingsDict, "preview_intra_slab_ray_depth", false);
        if (previewRayDepth)
        {
            auto queue = deviceSelector->getQueue();
            try
            {
                for (auto& sensor : sensorsForward)
                {
                    const size_t pixelCount = static_cast<size_t>(sensor.width) * sensor.height;
                    if (previewRayDepth)
                    {
                        sensor.intraSlabRayDepthBuffer = sycl::malloc_device<float>(pixelCount, queue);
                        if (!sensor.intraSlabRayDepthBuffer) throw std::bad_alloc();
                        queue.fill(sensor.intraSlabRayDepthBuffer, 0.0f, pixelCount);
                    }
                }
                queue.wait();
            }
            catch (...)
            {
                queue.wait();
                for (auto& sensor : sensorsForward)
                {
                    if (sensor.intraSlabRayDepthBuffer) sycl::free(sensor.intraSlabRayDepthBuffer, queue);
                    sensor.intraSlabRayDepthBuffer = nullptr;
                }
                throw;
            }
        }
        //Pale::float4 color = {0.025, 0.075, 0.165, 1.0f};
        //Pale::setBackgroundColor(deviceSelector->getQueue(), sensorsForward, color);

        debugImages.resize(sensorsForward.size());
        // Backward buffers are allocated on first use, including after a topology change.
        if (primalActivityTrackingEnabled)
        {
            primalActivityStats = Pale::makePrimalActivityStatsForScene(
                deviceSelector->getQueue(), buildProducts);
        }

        // Print summary
        Pale::Log::PA_INFO("=== Renderer Settings ===");
        Pale::Log::PA_INFO("  Photons per launch        : {}", m_settings.photonsPerLaunch);
        Pale::Log::PA_INFO("  Max bounces               : {}", m_settings.maxBounces);
        Pale::Log::PA_INFO("  Forward passes            : {}", m_settings.numForwardPasses);
        Pale::Log::PA_INFO("  Shadow Rays               : {}", m_settings.numShadowRays);
        Pale::Log::PA_INFO("  Adjoint Shadow Rays       : {}", m_settings.numAdjointShadowRays);
        Pale::Log::PA_INFO("  Adjoint bounces           : {}", m_settings.maxAdjointBounces);
        Pale::Log::PA_INFO("  Adjoint samples per pixel : {}", m_settings.adjointSamplesPerPixel);
        Pale::Log::PA_INFO("  Using Adjoint Shadow rays : {}", m_settings.enableAdjointDirectLight);
        Pale::Log::PA_INFO("  Adjoint Shadow ray count  : {}", m_settings.numAdjointPathShadowRays);
        if (m_settings.adjointOpacitySampling) {
            Pale::Log::PA_INFO("  Adjoint sampling         : slab opacity (uniform mix {})",
                               m_settings.adjointOpacityUniformMix);
        } else {
            Pale::Log::PA_INFO("  Adjoint q(null/reflect)   : {}/{}",
                               m_settings.sampling.qNull,
                               m_settings.sampling.qReflect);
        }
        Pale::Log::PA_INFO("  Depth Distortion Weight   : {}", m_settings.depthDistortionWeight);
        Pale::Log::PA_INFO("  Normal Consistency Weight : {}", m_settings.normalConsistencyWeight);
        Pale::Log::PA_INFO("  Intra-slab depth weight   : {}", m_settings.intraSlabDepthRegularizerWeight);
        Pale::Log::PA_INFO("  Shared slab direct light  : {}", m_settings.rendererDebugShareLocalLayerDirectLighting);
        Pale::Log::PA_INFO("  Primal activity tracking  : {}", primalActivityTrackingEnabled);
        Pale::Log::PA_INFO("  Local layer depth epsilon : {}", m_settings.rendererDebugLocalLayerDepthEpsilon);
        Pale::Log::PA_INFO("  Local layer normal cosine : {}", m_settings.rendererDebugLocalLayerNormalCosineThreshold);
        Pale::Log::PA_INFO("  Max splat events per ray  : {}", m_settings.rendererDebugMaxSplatEventsPerRay);
        Pale::Log::PA_INFO("  Max local surfel hits     : {}", m_settings.rendererDebugMaxLocalSurfelHits);
        Pale::Log::PA_INFO("  Point-hit batch size      : {}", m_settings.rendererDebugPointHitBatchSize);
        Pale::Log::PA_INFO("  Point-hit lookahead       : {}", m_settings.rendererDebugPointHitBatchLookahead);
        Pale::Log::PA_INFO("=== Sensors (Forward) ===");
        for (size_t i = 0; i < sensorsForward.size(); ++i)
        {
            const auto& s = sensorsForward[i];

            Pale::Log::PA_INFO("  --- Sensor {} ---", i);
            Pale::Log::PA_INFO("      Name                : {}", s.name);
            Pale::Log::PA_INFO("      Resolution          : {} x {}", s.width, s.height);

            Pale::Log::PA_INFO("      Camera Position     : ({}, {}, {})",
                               s.camera.pos.x(), s.camera.pos.y(), s.camera.pos.z());
            Pale::Log::PA_INFO("      Exposure / Gamma    : {} / {}",
                               s.exposureCorrection,
                               s.gammaCorrection);
            Pale::Log::PA_INFO("      Output encoding     : {}",
                               s.useSrgbEncoding ? "sRGB" : "power gamma");
        }


        pathTracer = std::make_unique<Pale::PathTracer>(deviceSelector->getQueue(), m_settings);
        pathTracer->setScene(sceneGpu, buildProducts);

        pathTracer->setPrimalActivityStats(
            primalActivityTrackingEnabled ? &primalActivityStats : nullptr);
    }

    ~PythonRenderer()
    {
        if (deviceSelector)
        {
            auto queue = deviceSelector->getQueue();
            queue.wait();
            pathTracer.reset();
            sceneGpu.profileCounters = nullptr;
            if (deviceProfilingCounters) sycl::free(deviceProfilingCounters, queue);
            deviceProfilingCounters = nullptr;
            freePointBvhRefitPlan(queue);

            Pale::freeGradientsForScene(queue, gradients);
            Pale::freeGradientsForScene(queue, depthDistortionGradients);
            Pale::freeGradientsForScene(queue, normalConsistencyGradients);
            Pale::freeGradientsForScene(queue, intraSlabDepthGradients);

            Pale::freeDensificationAccumulator(queue, densificationAccumulator);
            Pale::freePrimalActivityStats(queue, primalActivityStats);

            Pale::freeDebugImagesForScene(queue, debugImages.data(), debugImages.size());
            freeTrainingTargets(queue);
            freeSurfaceRegularizerScratch(queue);
            freeDeviceTrainingState(queue);
            queue.wait();
            Pale::freeSensorsForScene(queue, sensorsForward);
            Pale::SceneUpload::freeBuffers(sceneGpu, queue);
        }

        if (assetManager)
        {
            assetManager->registry().save("asset_registry.yaml");
        }
    }

    void set_traversal_sampling_options(const py::dict& options)
    {
        for (auto item : options) {
            const auto key = py::cast<std::string>(item.first);
            if (key != "adjoint_passes" && key != "max_splat_events_per_ray" &&
                key != "adjoint_opacity_sampling" && key != "adjoint_opacity_uniform_mix")
                throw std::invalid_argument("Unsupported traversal/sampling option: " + key);
        }
        const bool opacity = get_b(options, "adjoint_opacity_sampling", m_settings.adjointOpacitySampling);
        const float mix = get_f(options, "adjoint_opacity_uniform_mix", m_settings.adjointOpacityUniformMix);
        const int spp = get_i(options, "adjoint_passes", m_settings.adjointSamplesPerPixel);
        const int events = get_i(options, "max_splat_events_per_ray", m_settings.rendererDebugMaxSplatEventsPerRay);
        if (!std::isfinite(mix) || mix < 0.0f || mix > 1.0f || spp < 1 ||
            events < 1 || events > static_cast<int>(Pale::kMaxSplatEventsPerRay))
            throw std::invalid_argument("Require uniform mix in [0, 1], positive SPP and event limit within compiled capacity");
        // Existing passes must finish before host settings change. Scratch uses
        // compiled capacities; the primary slab cache is refreshed at SPP zero.
        {
            py::gil_scoped_release release;
            deviceSelector->getQueue().wait_and_throw();
        }
        auto& settings = pathTracer->getSettings();
        settings.adjointOpacitySampling = m_settings.adjointOpacitySampling = opacity;
        settings.adjointOpacityUniformMix = m_settings.adjointOpacityUniformMix = mix;
        settings.adjointSamplesPerPixel = m_settings.adjointSamplesPerPixel = spp;
        settings.rendererDebugMaxSplatEventsPerRay = m_settings.rendererDebugMaxSplatEventsPerRay = events;
    }

    void set_forward_path_sampling(uint32_t bounces, uint32_t samples, uint32_t sampleOffset)
    {
        if (!Pale::usesForwardPaths(m_settings.integratorKind))
            throw std::invalid_argument("Forward path sampling requires path tracing or hybrid lighting");
        if (bounces < 1 || bounces > 12 || samples < 1 || samples > 65536 ||
            sampleOffset > std::numeric_limits<uint32_t>::max() - (samples - 1))
            throw std::invalid_argument("Require 1–12 bounces, 1–65536 samples and an in-range sample interval");
        auto& settings = pathTracer->getSettings();
        settings.pathBounces = m_settings.pathBounces = bounces;
        settings.pathSamples = m_settings.pathSamples = samples;
        settings.pathSampleOffset = m_settings.pathSampleOffset = sampleOffset;
    }

    void set_direct_light_sampling(uint32_t samplesPerLight, uint32_t passOffset)
    {
        if (m_settings.integratorKind != Pale::IntegratorKind::photonMapping)
            throw std::invalid_argument("Direct light sampling requires the direct integrator");
        auto& settings = pathTracer->getSettings();
        settings.numShadowRays = m_settings.numShadowRays = samplesPerLight;
        settings.directSampleOffset = m_settings.directSampleOffset = passOffset;
    }

    void set_profiling_enabled(bool timers = true, bool counters = false)
    {
        auto queue = deviceSelector->getQueue();
        py::gil_scoped_release release;
        // The scene is copied into PathTracer and kernel captures. Finish any
        // outstanding use before changing which counter buffer they observe.
        queue.wait_and_throw();
        if (counters && !deviceProfilingCounters)
        {
            auto* allocation = sycl::malloc_device<Pale::RenderProfilingCounters>(1u, queue);
            if (!allocation) throw std::bad_alloc();
            try
            {
                queue.memset(allocation, 0, sizeof(Pale::RenderProfilingCounters)).wait_and_throw();
            }
            catch (...)
            {
                queue.wait();
                sycl::free(allocation, queue);
                throw;
            }
            deviceProfilingCounters = allocation;
        }
        auto* desiredCounters = counters ? deviceProfilingCounters : nullptr;
        if (sceneGpu.profileCounters != desiredCounters)
        {
            sceneGpu.profileCounters = desiredCounters;
            pathTracer->setScene(sceneGpu, buildProducts);
        }
        gpuCounterProfilingEnabled = counters;
        // This is deliberately the same process-wide timer collector used by
        // the viewer; callers should disable it when their measured window ends.
        Pale::ScopedTimerDetail::setProfilingEnabled(timers);
    }

    void reset_profiling_stats()
    {
        auto queue = deviceSelector->getQueue();
        py::gil_scoped_release release;
        queue.wait_and_throw();
        if (deviceProfilingCounters)
            queue.memset(deviceProfilingCounters, 0, sizeof(Pale::RenderProfilingCounters)).wait_and_throw();
        Pale::ScopedTimerDetail::clearProfilingRecords();
    }

    py::dict get_profiling_stats()
    {
        Pale::RenderProfilingCounters values{};
        std::vector<Pale::ScopedTimerRecord> records;
        auto queue = deviceSelector->getQueue();
        try
        {
            py::gil_scoped_release release;
            if (deviceProfilingCounters)
                queue.memcpy(&values, deviceProfilingCounters, sizeof(values));
            queue.wait_and_throw();
            records = Pale::ScopedTimerDetail::snapshotProfilingRecords();
        }
        catch (...)
        {
            // The host destination must outlive an already enqueued copy.
            queue.wait();
            throw;
        }

        py::dict counters;
        counters["sceneRayQueries"] = values.sceneRayQueries;
        counters["tlasNodeTests"] = values.tlasNodeTests;
        counters["tlasNodeHits"] = values.tlasNodeHits;
        counters["tlasLeafInstances"] = values.tlasLeafInstances;
        counters["blasMeshNodeTests"] = values.blasMeshNodeTests;
        counters["blasMeshNodeHits"] = values.blasMeshNodeHits;
        counters["triangleTests"] = values.triangleTests;
        counters["triangleHits"] = values.triangleHits;
        counters["blasPointNodeTests"] = values.blasPointNodeTests;
        counters["blasPointNodeHits"] = values.blasPointNodeHits;
        counters["pointLeafPrimitiveTests"] = values.pointLeafPrimitiveTests;
        counters["surfelPlaneTests"] = values.surfelPlaneTests;
        counters["surfelProfileTests"] = values.surfelProfileTests;
        counters["surfelAcceptedHits"] = values.surfelAcceptedHits;
        counters["forwardGatherPixels"] = values.forwardGatherPixels;
        counters["forwardGatherPointHitQueries"] = values.forwardGatherPointHitQueries;
        counters["forwardGatherPointHitCandidates"] = values.forwardGatherPointHitCandidates;
        counters["forwardGatherLocalLayers"] = values.forwardGatherLocalLayers;
        counters["forwardGatherLocalLayerHits"] = values.forwardGatherLocalLayerHits;
        counters["forwardGatherObjectProfileHits"] = values.forwardGatherObjectProfileHits;
        counters["forwardGatherRegularizerHits"] = values.forwardGatherRegularizerHits;
        counters["forwardGatherPhotonGatherCalls"] = values.forwardGatherPhotonGatherCalls;
        counters["forwardGatherDirectLightCalls"] = values.forwardGatherDirectLightCalls;
        counters["forwardGatherDirectLightLightVisits"] = values.forwardGatherDirectLightLightVisits;
        counters["forwardGatherDepthPairIterations"] = values.forwardGatherDepthPairIterations;
        counters["forwardGatherMeshHits"] = values.forwardGatherMeshHits;
        counters["forwardGatherNoHitTerminations"] = values.forwardGatherNoHitTerminations;
        counters["forwardGatherOpacityTerminations"] = values.forwardGatherOpacityTerminations;
        counters["forwardGatherMaxSplatTerminations"] = values.forwardGatherMaxSplatTerminations;
        counters["adjointIntersectionRays"] = values.adjointIntersectionRays;
        counters["adjointLocalLayers"] = values.adjointLocalLayers;
        counters["adjointNullEvents"] = values.adjointNullEvents;
        counters["adjointReflectEvents"] = values.adjointReflectEvents;
        counters["adjointNoHitTerminations"] = values.adjointNoHitTerminations;
        counters["adjointMaxSplatTerminations"] = values.adjointMaxSplatTerminations;

        py::list timers;
        for (const auto& record : records)
        {
            py::dict timer;
            timer["name"] = record.name;
            timer["duration_ms"] = record.durationMs;
            timer["sequence"] = record.sequence;
            timer["log_level"] = static_cast<int>(record.logLevel);
            timers.append(std::move(timer));
        }
        py::dict sceneCounts;
        sceneCounts["point_count"] = sceneGpu.pointCount;
        sceneCounts["light_count"] = sceneGpu.lightCount;
        sceneCounts["blas_node_count"] = sceneGpu.blasNodeCount;
        sceneCounts["tlas_node_count"] = sceneGpu.tlasNodeCount;
        py::dict result;
        result["timers_enabled"] = Pale::ScopedTimerDetail::isProfilingEnabled();
        result["counters_enabled"] = gpuCounterProfilingEnabled;
        result["timers"] = std::move(timers);
        result["counters"] = std::move(counters);
        result["scene"] = std::move(sceneCounts);
        return result;
    }

    py::dict get_backward_allocation_stats() const
    {
        py::dict gradientBytes;
        auto addGradients = [&](const char* name, const Pale::PointGradients& g)
        {
            const size_t perPointBytes =
                sizeof(Pale::float3) * (size_t(g.gradPosition != nullptr) +
                    size_t(g.gradRotation != nullptr) + size_t(g.gradAlbedo != nullptr) +
                    size_t(g.gradEmission != nullptr) + size_t(g.cloneSignal != nullptr)) +
                sizeof(Pale::float2) * size_t(g.gradScale != nullptr) +
                sizeof(float) * (size_t(g.gradOpacity != nullptr) + size_t(g.gradBeta != nullptr) +
                    size_t(g.gradShape != nullptr) + size_t(g.gradRoughness != nullptr) +
                    size_t(g.gradMetalness != nullptr) + size_t(g.cloneSignalMeanNorm != nullptr) +
                    size_t(g.cloneSignalStd != nullptr) + size_t(g.cloneSignalCoherence != nullptr) +
                    size_t(g.cloneSignalDisagreement != nullptr)) +
                sizeof(uint32_t) * size_t(g.cloneSignalActiveCameraCount != nullptr);
            const size_t perCameraBytes =
                sizeof(Pale::float3) * (size_t(g.gradPositionPerPrimitivePerCamera != nullptr) +
                    size_t(g.cloneSignalPerPrimitivePerCamera != nullptr) +
                    size_t(g.cloneImageSignalPerPrimitivePerCamera != nullptr)) +
                sizeof(uint32_t) * (size_t(g.gradPositionRecordCountPerPrimitivePerCamera != nullptr) +
                    size_t(g.cloneSignalRecordCountPerPrimitivePerCamera != nullptr));
            gradientBytes[name] = g.numPoints * (perPointBytes + g.cameraSlotCount * perCameraBytes);
        };
        addGradients("rgb", gradients);
        addGradients("depth_distortion", depthDistortionGradients);
        addGradients("normal_consistency", normalConsistencyGradients);
        addGradients("intra_slab_depth", intraSlabDepthGradients);
        size_t sensorBytes = 0u;
        for (const auto& sensor : sensorsForward)
        {
            const size_t pixelCount = static_cast<size_t>(sensor.width) * sensor.height;
            sensorBytes += pixelCount * (
                sizeof(float) * (static_cast<size_t>(sensor.depthDistortionAdjointBuffer != nullptr) +
                    static_cast<size_t>(sensor.intraSlabDepthAdjointBuffer != nullptr) +
                    static_cast<size_t>(sensor.medianDepthAdjointBuffer != nullptr)) +
                sizeof(Pale::float4) * (static_cast<size_t>(sensor.visibleNormalAdjointBuffer != nullptr) +
                    static_cast<size_t>(sensor.normalFromDepthAdjointBuffer != nullptr)));
        }
        py::dict result;
        result["ray_queue_capacity"] = pathTracer->rayQueueCapacity();
        result["adjoint_scratch_allocated"] = pathTracer->hasAdjointScratch();
        result["primary_slab_cache_bytes"] =
            static_cast<size_t>(pathTracer->adjointPrimarySlabCacheCapacity()) *
            sizeof(Pale::AdjointPrimarySlabCacheEntry);
        result["gradient_bytes"] = std::move(gradientBytes);
        result["sensor_adjoint_bytes"] = sensorBytes;
        size_t debugBytes = 0u;
        for (const auto& debug : debugImages)
        {
            debugBytes += debug.numPixels * (11u * sizeof(float) + 3u * sizeof(Pale::float4));
        }
        result["debug_image_bytes"] = debugBytes;
        return result;
    }

    py::dict render_forward(std::string cameraName, bool depthProvenance = false)
    {
        py::gil_scoped_release release;
        auto queue = deviceSelector->getQueue();
        if (depthProvenance) {
            for (auto& sensor : sensorsForward) {
                const size_t count = static_cast<size_t>(sensor.width) * sensor.height;
                if (!sensor.medianPrimitiveIndexBuffer) {
                    sensor.medianPrimitiveIndexBuffer = sycl::malloc_device<uint32_t>(count, queue);
                    if (!sensor.medianPrimitiveIndexBuffer) throw std::bad_alloc();
                }
                // Unsupported render paths report invalid IDs instead of stale data.
                queue.fill(sensor.medianPrimitiveIndexBuffer, UINT32_MAX, count);
            }
            queue.wait();
        }

        std::vector<Pale::SensorGPU> selectedSensors =
            selectSensorsByName(cameraName.empty()
                                    ? std::optional<std::string>{}
                                    : std::optional<std::string>{cameraName});

        pathTracer->renderForward(selectedSensors);

        struct HostImage
        {
            std::string cameraName;
            std::uint32_t imageWidth;
            std::uint32_t imageHeight;
            Pale::float3x3 worldToCameraRotation;

            std::vector<float> imageData;
            std::vector<float> imageDataRAW;
            std::vector<float> depthDistortionData;
            std::vector<float> intraSlabDepthData;
            std::vector<float> intraSlabRayDepthData;
            std::vector<std::uint32_t> intraSlabDepthActiveSlabCountData;
            std::vector<std::uint32_t> medianPrimitiveIndexData;

            std::vector<float> medianDepthData;
            std::vector<float> meanDepthData;
            std::vector<float> medianWorldPositionData;
            std::vector<float> visibleNormalData;
            std::vector<float> normalFromDepthData;
        };

        std::vector<HostImage> hostImages;
        hostImages.reserve(selectedSensors.size());

        for (const auto& sensor : selectedSensors)
        {
            HostImage hostImage;

            hostImage.cameraName =
                std::string(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));

            hostImage.imageWidth = sensor.width;
            hostImage.imageHeight = sensor.height;
            hostImage.worldToCameraRotation = Pale::cameraNormalRotation(sensor);

            const std::size_t pixelCount =
                static_cast<std::size_t>(hostImage.imageWidth) *
                static_cast<std::size_t>(hostImage.imageHeight);

            hostImage.imageData = Pale::downloadSensorLDR(queue, sensor);
            hostImage.imageDataRAW = Pale::downloadSensorRGBARAW(queue, sensor);

            hostImage.depthDistortionData =
                Pale::downloadFloatBuffer(queue, sensor.depthDistortionBuffer, pixelCount);

            hostImage.intraSlabDepthData =
                Pale::downloadFloatBuffer(queue, sensor.intraSlabDepthBuffer, pixelCount);
            if (sensor.intraSlabRayDepthBuffer)
            {
                hostImage.intraSlabRayDepthData =
                    Pale::downloadFloatBuffer(queue, sensor.intraSlabRayDepthBuffer, pixelCount);
            }
            hostImage.intraSlabDepthActiveSlabCountData =
                Pale::downloadUint32Buffer(
                    queue, sensor.intraSlabDepthActiveSlabCountBuffer, pixelCount);
            if (depthProvenance) {
                hostImage.medianPrimitiveIndexData = Pale::downloadUint32Buffer(
                    queue, sensor.medianPrimitiveIndexBuffer, pixelCount);
            }



            hostImage.medianDepthData =
                Pale::downloadFloatBuffer(queue, sensor.medianDepthBuffer, pixelCount);

            hostImage.meanDepthData =
                Pale::downloadFloatBuffer(queue, sensor.meanDepthBuffer, pixelCount);

            hostImage.medianWorldPositionData =
                Pale::downloadFloat4Buffer(queue, sensor.medianWorldPositionBuffer, pixelCount);

            hostImage.visibleNormalData =
                Pale::downloadFloat4Buffer(queue, sensor.visibleNormalBuffer, pixelCount);

            hostImage.normalFromDepthData =
                Pale::downloadFloat4Buffer(queue, sensor.normalFromDepthBuffer, pixelCount);


            hostImages.push_back(std::move(hostImage));
        }

        py::gil_scoped_acquire acquire;

        py::dict result;

        for (auto& hostImage : hostImages)
        {
            const std::uint32_t imageWidth = hostImage.imageWidth;
            const std::uint32_t imageHeight = hostImage.imageHeight;

            std::vector<ssize_t> rgbaShape{
                static_cast<ssize_t>(imageHeight),
                static_cast<ssize_t>(imageWidth),
                static_cast<ssize_t>(4)
            };

            std::vector<ssize_t> rgbaStrides{
                static_cast<ssize_t>(imageWidth * 4 * sizeof(float)),
                static_cast<ssize_t>(4 * sizeof(float)),
                static_cast<ssize_t>(sizeof(float))
            };

            std::vector<ssize_t> scalarShape{
                static_cast<ssize_t>(imageHeight),
                static_cast<ssize_t>(imageWidth)
            };

            std::vector<ssize_t> scalarStrides{
                static_cast<ssize_t>(imageWidth * sizeof(float)),
                static_cast<ssize_t>(sizeof(float))
            };

            auto makeRGBAArray = [&](std::vector<float>& buffer) -> py::array_t<float>
            {
                auto* ownedBuffer = new std::vector<float>(std::move(buffer));
                return py::array_t<float>(
                    rgbaShape,
                    rgbaStrides,
                    ownedBuffer->data(),
                    py::capsule(ownedBuffer, [](void* ptr)
                    {
                        delete static_cast<std::vector<float>*>(ptr);
                    })
                );
            };

            auto makeScalarArray = [&](std::vector<float>& buffer) -> py::array_t<float>
            {
                auto* ownedBuffer = new std::vector<float>(std::move(buffer));
                return py::array_t<float>(
                    scalarShape,
                    scalarStrides,
                    ownedBuffer->data(),
                    py::capsule(ownedBuffer, [](void* ptr)
                    {
                        delete static_cast<std::vector<float>*>(ptr);
                    })
                );
            };

            auto makeUintScalarArray = [&](std::vector<std::uint32_t>& buffer)
                -> py::array_t<std::uint32_t>
            {
                auto* ownedBuffer = new std::vector<std::uint32_t>(std::move(buffer));
                std::vector<ssize_t> uintScalarStrides{
                    static_cast<ssize_t>(imageWidth * sizeof(std::uint32_t)),
                    static_cast<ssize_t>(sizeof(std::uint32_t))
                };
                return py::array_t<std::uint32_t>(
                    scalarShape,
                    uintScalarStrides,
                    ownedBuffer->data(),
                    py::capsule(ownedBuffer, [](void* ptr)
                    {
                        delete static_cast<std::vector<std::uint32_t>*>(ptr);
                    })
                );
            };

            py::dict cameraResult;
            py::array_t<float> rotation({3, 3});
            auto rotationRows = rotation.mutable_unchecked<2>();
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    rotationRows(row, col) = hostImage.worldToCameraRotation.row[row][col];
            cameraResult["world_to_camera_rotation"] = std::move(rotation);
            cameraResult[py::str("image")] = makeRGBAArray(hostImage.imageData);
            cameraResult[py::str("raw")] = makeRGBAArray(hostImage.imageDataRAW);

            cameraResult[py::str("depth_distortion")] =
                makeScalarArray(hostImage.depthDistortionData);

            cameraResult[py::str("intra_slab_depth")] =
                makeScalarArray(hostImage.intraSlabDepthData);
            if (!hostImage.intraSlabRayDepthData.empty())
            {
                cameraResult[py::str("intra_slab_ray_depth_preview")] =
                    makeScalarArray(hostImage.intraSlabRayDepthData);
            }
            cameraResult[py::str("intra_slab_depth_active_slab_count")] =
                makeUintScalarArray(hostImage.intraSlabDepthActiveSlabCountData);



            cameraResult[py::str("median_depth")] =
                makeScalarArray(hostImage.medianDepthData);
            if (depthProvenance) {
                cameraResult[py::str("median_primitive_index")] =
                    makeUintScalarArray(hostImage.medianPrimitiveIndexData);
            }
            cameraResult[py::str("mean_depth")] =
                makeScalarArray(hostImage.meanDepthData);
            cameraResult[py::str("median_world_position")] =
                makeRGBAArray(hostImage.medianWorldPositionData);

            cameraResult[py::str("visible_normal")] =
                makeRGBAArray(hostImage.visibleNormalData);

            cameraResult[py::str("normal_from_depth")] =
                makeRGBAArray(hostImage.normalFromDepthData);

            result[py::str(hostImage.cameraName)] = std::move(cameraResult);
        }

        return result;
    }

    void upload_training_targets(const py::dict& targetImagesDictionary)
    {
        auto syclQueue = deviceSelector->getQueue();

        for (const auto& sensor : sensorsForward)
        {
            const std::string cameraName(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));
            if (!targetImagesDictionary.contains(py::str(cameraName)))
            {
                continue;
            }

            py::array targetRgbArray = targetImagesDictionary[py::str(cameraName)].cast<py::array>();
            py::buffer_info bufferInfo = targetRgbArray.request();
            if (bufferInfo.ndim != 3 || (bufferInfo.shape[2] != 3 && bufferInfo.shape[2] != 4))
            {
                throw std::runtime_error(
                    "upload_training_targets: target image for camera '" + cameraName +
                    "' must be HxWx3 or HxWx4 float32");
            }
            if (!py::isinstance<py::array_t<float>>(targetRgbArray))
            {
                throw std::runtime_error(
                    "upload_training_targets: target image for camera '" + cameraName +
                    "' must have dtype float32");
            }

            const std::uint32_t height = static_cast<std::uint32_t>(bufferInfo.shape[0]);
            const std::uint32_t width = static_cast<std::uint32_t>(bufferInfo.shape[1]);
            if (width != sensor.width || height != sensor.height)
            {
                throw std::runtime_error(
                    "upload_training_targets: resolution mismatch for camera '" + cameraName +
                    "': target image is " + std::to_string(width) + "x" + std::to_string(height) +
                    ", but sensor is " + std::to_string(sensor.width) + "x" +
                    std::to_string(sensor.height));
            }

            py::array_t<float, py::array::c_style | py::array::forcecast> contiguous(targetRgbArray);
            const auto* rgbPointer = contiguous.data();
            const auto channels = static_cast<std::size_t>(bufferInfo.shape[2]);
            const std::size_t pixelCount = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            std::vector<Pale::float4> targetRgba(pixelCount);
            for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex)
            {
                const std::size_t rgbIndex = pixelIndex * channels;
                targetRgba[pixelIndex] = Pale::float4{
                    rgbPointer[rgbIndex + 0u],
                    rgbPointer[rgbIndex + 1u],
                    rgbPointer[rgbIndex + 2u],
                    channels == 4u ? rgbPointer[rgbIndex + 3u] : 1.0f
                };
                if (!std::isfinite(targetRgba[pixelIndex].w()) || targetRgba[pixelIndex].w() < 0.0f || targetRgba[pixelIndex].w() > 1.0f)
                    throw std::invalid_argument("Target alpha must be finite and in [0, 1]");
            }

            TrainingTargetDevice& target = trainingTargets[cameraName];
            ensureTrainingTargetCapacity(target, cameraName, width, height, syclQueue);
            // targetRgba owns the upload source and is destroyed each iteration.
            // Complete the asynchronous copy while that host storage is alive.
            syclQueue.memcpy(
                target.rgba,
                targetRgba.data(),
                pixelCount * sizeof(Pale::float4)).wait_and_throw();
        }

        syclQueue.wait_and_throw();
    }

    // Evaluate the current RAW framebuffer without replacing it with adjoints.
    py::dict evaluate_loss_from_current_forward(const py::list& cameraNamesList,
                                                const py::dict& optionsDictionary = py::dict())
    {
        auto queue = deviceSelector->getQueue();
        auto batch = selectTrainingBatch(cameraNamesList, "evaluate_loss_from_current_forward");
        const auto options = parseRgbLossOptions(optionsDictionary);
        std::vector<std::array<float, 3>> components(batch.sensors.size());
        try {
            py::gil_scoped_release release;
            for (std::size_t i = 0; i < batch.sensors.size(); ++i) {
                launchRgbLossAdjointKernel(queue, batch.sensors[i], *batch.targets[i], options, false);
                queue.memcpy(components[i].data(), batch.targets[i]->loss, sizeof(components[i]));
            }
            queue.wait_and_throw();
        } catch (...) { queue.wait(); throw; }
        py::dict total, rgb, linearL2, alpha;
        for (std::size_t i = 0; i < batch.sensors.size(); ++i) {
            const auto name = py::str(batch.targets[i]->cameraName);
            total[name] = components[i][0] + components[i][1];
            rgb[name] = components[i][0];
            linearL2[name] = components[i][2];
            alpha[name] = components[i][1];
        }
        py::dict result;
        result["loss_values"] = total;
        result["rgb_loss_values"] = rgb;
        result["l2_loss_values"] = linearL2;
        result["alpha_loss_values"] = alpha;
        return result;
    }

    py::tuple render_rgb_loss_backward(const py::list& cameraNamesList,
                                       const py::dict& optionsDictionary = py::dict())
    {
        auto syclQueue = deviceSelector->getQueue();
        ensureGradientBuffers(gradients);
        ensureDebugImages();

        SelectedTrainingBatch selectedBatch =
            selectTrainingBatch(cameraNamesList, "render_rgb_loss_backward");
        const RgbLossOptions rgbLossOptions = parseRgbLossOptions(optionsDictionary);

        {
            py::gil_scoped_release release;
            pathTracer->renderForward(selectedBatch.sensors);

            for (std::size_t cameraIndex = 0; cameraIndex < selectedBatch.sensors.size(); ++cameraIndex)
            {
                launchRgbLossAdjointKernel(
                    syclQueue,
                    selectedBatch.sensors[cameraIndex],
                    *selectedBatch.targets[cameraIndex],
                    rgbLossOptions);
            }
            syclQueue.wait_and_throw();

            pathTracer->renderBackward(
                selectedBatch.sensors,
                gradients,
                selectedBatch.debugImages.data());
        }

        py::dict lossValues;
        py::dict rgbLossValues, l2LossValues;
        py::dict alphaLossValues;
        for (std::size_t cameraIndex = 0; cameraIndex < selectedBatch.sensors.size(); ++cameraIndex)
        {
            std::array<float, 3> lossComponents{};
            syclQueue.memcpy(
                lossComponents.data(),
                selectedBatch.targets[cameraIndex]->loss,
                lossComponents.size() * sizeof(float)).wait();
            const std::string cameraName(
                selectedBatch.sensors[cameraIndex].name,
                strnlen(selectedBatch.sensors[cameraIndex].name, sizeof(selectedBatch.sensors[cameraIndex].name)));
            lossValues[py::str(cameraName)] = lossComponents[0] + lossComponents[1];
            alphaLossValues[py::str(cameraName)] = lossComponents[1];
            rgbLossValues[py::str(cameraName)] = lossComponents[0];
            l2LossValues[py::str(cameraName)] = lossComponents[2];
        }

        py::dict adjointImages;
        adjointImages["loss_values"] = std::move(lossValues);
        adjointImages["rgb_loss_values"] = std::move(rgbLossValues);
        adjointImages["l2_loss_values"] = std::move(l2LossValues);
        adjointImages["alpha_loss_values"] = std::move(alphaLossValues);
        adjointImages["gradient_stats"] = makeGradientStatsDictionary(gradients);

        return py::make_tuple(makeGradientDictionary(gradients), adjointImages);
    }

    py::dict render_rgb_training_step(const py::list& cameraNamesList,
                                      const py::dict& optionsDictionary = py::dict())
    {
        auto syclQueue = deviceSelector->getQueue();
        ensureGradientBuffers(gradients);
        ensureDebugImages();

        SelectedTrainingBatch selectedBatch =
            selectTrainingBatch(cameraNamesList, "render_rgb_training_step");
        DeviceTrainingStepOptions options = parseDeviceTrainingStepOptions(optionsDictionary);
        const RgbLossOptions rgbLossOptions = parseRgbLossOptions(optionsDictionary);
        const bool returnGradientStats =
            get_b(optionsDictionary, "return_gradient_stats", false);

        {
            py::gil_scoped_release release;

            pathTracer->renderForward(selectedBatch.sensors);

            for (std::size_t cameraIndex = 0; cameraIndex < selectedBatch.sensors.size(); ++cameraIndex)
            {
                launchRgbLossAdjointKernel(
                    syclQueue,
                    selectedBatch.sensors[cameraIndex],
                    *selectedBatch.targets[cameraIndex],
                    rgbLossOptions);
            }
            syclQueue.wait_and_throw();

            pathTracer->renderBackward(
                selectedBatch.sensors,
                gradients,
                selectedBatch.debugImages.data());
            accumulateDensificationStats(syclQueue, rgbLossOptions);

            ensureDeviceTrainingState(gradients.numPoints, syclQueue);
            // Adam may execute even if a later allocation, refit or readback throws.
            // A conservative dirty flag keeps subsequent host synchronization safe.
            devicePointParametersDirty = true;
            launchDeviceTrainingStepKernel(
                syclQueue, gradients, nullptr, nullptr, nullptr, options);
            launchPointBvhRefitKernel(syclQueue);
            syclQueue.wait_and_throw();
        }

        py::dict lossValues;
        py::dict rgbLossValues, l2LossValues;
        py::dict alphaLossValues;
        for (std::size_t cameraIndex = 0; cameraIndex < selectedBatch.sensors.size(); ++cameraIndex)
        {
            std::array<float, 3> lossComponents{};
            syclQueue.memcpy(
                lossComponents.data(),
                selectedBatch.targets[cameraIndex]->loss,
                lossComponents.size() * sizeof(float)).wait();
            const std::string cameraName(
                selectedBatch.sensors[cameraIndex].name,
                strnlen(selectedBatch.sensors[cameraIndex].name, sizeof(selectedBatch.sensors[cameraIndex].name)));
            lossValues[py::str(cameraName)] = lossComponents[0] + lossComponents[1];
            alphaLossValues[py::str(cameraName)] = lossComponents[1];
            rgbLossValues[py::str(cameraName)] = lossComponents[0];
            l2LossValues[py::str(cameraName)] = lossComponents[2];
        }

        py::dict result;
        result["loss_values"] = std::move(lossValues);
        result["rgb_loss_values"] = std::move(rgbLossValues);
        result["l2_loss_values"] = std::move(l2LossValues);
        result["alpha_loss_values"] = std::move(alphaLossValues);
        result["point_count"] = static_cast<std::uint64_t>(gradients.numPoints);
        result["optimizer_step"] = static_cast<std::uint64_t>(deviceTrainingState.step);
        if (returnGradientStats)
        {
            result["gradient_stats"] = makeGradientStatsDictionary(gradients);
        }
        return result;
    }

    py::dict render_rgb_backward_from_current_forward(const py::list& cameraNamesList,
                                                      const py::dict& optionsDictionary = py::dict())
    {
        auto syclQueue = deviceSelector->getQueue();
        ensureGradientBuffers(gradients);
        ensureDebugImages();

        SelectedTrainingBatch selectedBatch =
            selectTrainingBatch(cameraNamesList, "render_rgb_backward_from_current_forward");
        const RgbLossOptions rgbLossOptions = parseRgbLossOptions(optionsDictionary);
        const bool returnGradientStats =
            get_b(optionsDictionary, "return_gradient_stats", false);

        {
            py::gil_scoped_release release;

            for (std::size_t cameraIndex = 0; cameraIndex < selectedBatch.sensors.size(); ++cameraIndex)
            {
                launchRgbLossAdjointKernel(
                    syclQueue,
                    selectedBatch.sensors[cameraIndex],
                    *selectedBatch.targets[cameraIndex],
                    rgbLossOptions);
            }
            syclQueue.wait_and_throw();

            pathTracer->renderBackward(
                selectedBatch.sensors,
                gradients,
                selectedBatch.debugImages.data());
            accumulateDensificationStats(syclQueue, rgbLossOptions);
        }

        py::dict lossValues;
        py::dict rgbLossValues, l2LossValues;
        py::dict alphaLossValues;
        for (std::size_t cameraIndex = 0; cameraIndex < selectedBatch.sensors.size(); ++cameraIndex)
        {
            std::array<float, 3> lossComponents{};
            syclQueue.memcpy(
                lossComponents.data(),
                selectedBatch.targets[cameraIndex]->loss,
                lossComponents.size() * sizeof(float)).wait();
            const std::string cameraName(
                selectedBatch.sensors[cameraIndex].name,
                strnlen(selectedBatch.sensors[cameraIndex].name, sizeof(selectedBatch.sensors[cameraIndex].name)));
            lossValues[py::str(cameraName)] = lossComponents[0] + lossComponents[1];
            alphaLossValues[py::str(cameraName)] = lossComponents[1];
            rgbLossValues[py::str(cameraName)] = lossComponents[0];
            l2LossValues[py::str(cameraName)] = lossComponents[2];
        }

        py::dict result;
        result["loss_values"] = std::move(lossValues);
        result["rgb_loss_values"] = std::move(rgbLossValues);
        result["l2_loss_values"] = std::move(l2LossValues);
        result["alpha_loss_values"] = std::move(alphaLossValues);
        result["point_count"] = static_cast<std::uint64_t>(gradients.numPoints);
        if (returnGradientStats)
        {
            result["gradient_stats"] = makeGradientStatsDictionary(gradients);
        }
        return result;
    }

    py::dict apply_device_training_step(const py::dict& optionsDictionary = py::dict())
    {
        auto syclQueue = deviceSelector->getQueue();
        DeviceTrainingStepOptions options = parseDeviceTrainingStepOptions(optionsDictionary);
        const bool includeDepthDistortion =
            get_b(optionsDictionary, "include_depth_distortion", false);
        const bool includeNormalConsistency =
            get_b(optionsDictionary, "include_normal_consistency", false);
        const bool includeIntraSlabDepth =
            get_b(optionsDictionary, "include_intra_slab_depth", false);


        ensureGradientBuffers(gradients);
        if (includeDepthDistortion) ensureGradientBuffers(depthDistortionGradients, false);
        if (includeNormalConsistency) ensureGradientBuffers(normalConsistencyGradients, false);
        if (includeIntraSlabDepth) ensureGradientBuffers(intraSlabDepthGradients, false);

        const Pale::PointGradients* depthGradients =
            includeDepthDistortion ? &depthDistortionGradients : nullptr;
        const Pale::PointGradients* normalGradients =
            includeNormalConsistency ? &normalConsistencyGradients : nullptr;
        const Pale::PointGradients* intraSlabGradients =
            includeIntraSlabDepth ? &intraSlabDepthGradients : nullptr;


        {
            py::gil_scoped_release release;
            ensureDeviceTrainingState(gradients.numPoints, syclQueue);
            // Adam may execute even if a later allocation, refit or readback throws.
            // A conservative dirty flag keeps subsequent host synchronization safe.
            devicePointParametersDirty = true;
            launchDeviceTrainingStepKernel(
                syclQueue,
                gradients,
                depthGradients,
                normalGradients,
                intraSlabGradients,
                options);
            launchPointBvhRefitKernel(syclQueue);
            syclQueue.wait_and_throw();
        }

        py::dict result;
        result["point_count"] = static_cast<std::uint64_t>(gradients.numPoints);
        result["optimizer_step"] = static_cast<std::uint64_t>(deviceTrainingState.step);
        return result;
    }

    // One submission owns forward, both backwards and Adam. Counts never leave
    // the device to determine an adjoint; only final logging values are copied.
    py::dict render_training_step(const py::list& cameraNamesList,
                                  const py::dict& optionsDictionary = py::dict())
    {
        auto queue = deviceSelector->getQueue();
        const auto options = parseDeviceTrainingStepOptions(optionsDictionary);
        const auto rgbOptions = parseRgbLossOptions(optionsDictionary);
        const auto regularizers = parseSurfaceRegularizerOptions(optionsDictionary);
        const bool returnGradientStats = get_b(optionsDictionary, "return_gradient_stats", false);
        setSurfaceRegularizerSettings(regularizers);
        ensureGradientBuffers(gradients);
        ensureSurfaceGradientBuffers();
        ensureDebugImages();
        auto batch = selectTrainingBatch(cameraNamesList, "render_training_step");
        const bool hasRegularizers = regularizers.depth || regularizers.normal || regularizers.intra;
        if (hasRegularizers) ensureSensorAdjoints(batch.sensors);
        SurfaceRegularizerHostValues logging;
        std::vector<std::array<float, 3>> imageLosses(batch.sensors.size());
        try
        {
            py::gil_scoped_release release;
            pathTracer->renderForward(batch.sensors, false);
            if (hasRegularizers) enqueueSurfaceRegularizerAdjoints(queue, batch.sensors, regularizers);
            for (std::size_t i = 0; i < batch.sensors.size(); ++i)
                launchRgbLossAdjointKernel(queue, batch.sensors[i], *batch.targets[i], rgbOptions);
            pathTracer->renderBackward(batch.sensors, gradients, batch.debugImages.data(), false,
                                       returnGradientStats);
            accumulateDensificationStats(queue, rgbOptions);
            if (hasRegularizers)
                pathTracer->renderSurfaceRegularizersBackward(
                    batch.sensors, depthDistortionGradients, normalConsistencyGradients,
                    intraSlabDepthGradients, batch.debugImages.data(), false);
            ensureDeviceTrainingState(gradients.numPoints, queue);
            // Adam may execute even if a later allocation, refit or readback throws.
            // A conservative dirty flag keeps subsequent host synchronization safe.
            devicePointParametersDirty = true;
            launchDeviceTrainingStepKernel(queue, gradients,
                regularizers.depth && regularizers.depthWeight != 0.0f ? &depthDistortionGradients : nullptr,
                regularizers.normal && regularizers.normalWeight != 0.0f ? &normalConsistencyGradients : nullptr,
                regularizers.intra && regularizers.intraWeight != 0.0f ? &intraSlabDepthGradients : nullptr, options);
            launchPointBvhRefitKernel(queue);
            if (hasRegularizers) enqueueSurfaceRegularizerLogging(queue, logging);
            for (std::size_t i = 0; i < batch.sensors.size(); ++i)
                queue.memcpy(imageLosses[i].data(), batch.targets[i]->loss, sizeof(imageLosses[i]));
            queue.wait_and_throw();
        }
        catch (...)
        {
            // Host logging vectors and scene state must outlive pending copies.
            queue.wait();
            throw;
        }
        py::dict lossValues, rgbLossValues, l2LossValues, alphaLossValues;
        for (std::size_t i = 0; i < batch.sensors.size(); ++i) {
            const auto name = py::str(batch.targets[i]->cameraName);
            lossValues[name] = imageLosses[i][0] + imageLosses[i][1];
            rgbLossValues[name] = imageLosses[i][0];
            l2LossValues[name] = imageLosses[i][2];
            alphaLossValues[name] = imageLosses[i][1];
        }
        py::dict result;
        result["loss_values"] = lossValues;
        result["rgb_loss_values"] = rgbLossValues;
        result["l2_loss_values"] = l2LossValues;
        result["alpha_loss_values"] = alphaLossValues;
        if (hasRegularizers)
            result["regularizer_loss_state"] = makeSurfaceRegularizerLossValues(batch.sensors, regularizers, logging);
        result["point_count"] = static_cast<std::uint64_t>(gradients.numPoints);
        result["optimizer_step"] = static_cast<std::uint64_t>(deviceTrainingState.step);
        // No finite cotangent is discarded based on its magnitude.
        result["cotangent_culling_discarded_mass"] = 0.0f;
        if (returnGradientStats) result["gradient_stats"] = makeGradientStatsDictionary(gradients);
        return result;
    }

    py::dict render_forward_surface_regularizer_loss_and_adjoint(
        const py::list& cameraNamesList, const py::dict& optionsDictionary = py::dict())
    {
        auto queue = deviceSelector->getQueue();
        auto batch = selectTrainingBatch(cameraNamesList, "render_forward_surface_regularizer_loss_and_adjoint");
        ensureSensorAdjoints(batch.sensors);
        const auto options = parseSurfaceRegularizerOptions(optionsDictionary);
        setSurfaceRegularizerSettings(options);
        SurfaceRegularizerHostValues logging;
        try
        {
            py::gil_scoped_release release;
            pathTracer->renderForward(batch.sensors, false);
            enqueueSurfaceRegularizerAdjoints(queue, batch.sensors, options);
            enqueueSurfaceRegularizerLogging(queue, logging);
            queue.wait_and_throw();
        }
        catch (...)
        {
            queue.wait();
            throw;
        }
        return makeSurfaceRegularizerLossValues(batch.sensors, options, logging);
    }

    struct SurfaceRegularizerOptions
    {
        bool depth = false, normal = false, intra = false;
        float depthWeight = 0.0f, normalWeight = 0.0f, intraWeight = 0.0f;
    };

    struct SurfaceRegularizerHostValues
    {
        std::vector<float> sums;
        std::vector<std::uint32_t> counts;
    };

    static SurfaceRegularizerOptions parseSurfaceRegularizerOptions(const py::dict& d)
    {
        SurfaceRegularizerOptions o;
        o.depthWeight = get_f(d, "depth_distortion_weight", 0.0f);
        o.normalWeight = get_f(d, "normal_consistency_weight", 0.0f);
        o.intraWeight = get_f(d, "intra_slab_depth_weight", 0.0f);
        o.depth = get_b(d, "use_depth_distortion", false);
        o.normal = get_b(d, "use_normal_consistency", false);
        o.intra = get_b(d, "use_intra_slab_depth", false);
        return o;
    }

    void setSurfaceRegularizerSettings(const SurfaceRegularizerOptions& o)
    {
        auto& p = pathTracer->getSettings();
        p.depthDistortionWeight = m_settings.depthDistortionWeight = o.depth ? o.depthWeight : 0.0f;
        p.normalConsistencyWeight = m_settings.normalConsistencyWeight = o.normal ? o.normalWeight : 0.0f;
        p.intraSlabDepthRegularizerWeight = m_settings.intraSlabDepthRegularizerWeight = o.intra ? o.intraWeight : 0.0f;
    }

    void enqueueSurfaceRegularizerAdjoints(sycl::queue queue,
        const std::vector<Pale::SensorGPU>& sensors, const SurfaceRegularizerOptions& o)
    {
        ensureSurfaceRegularizerScratchCapacity(sensors.size(), queue);
        const auto capacity = surfaceRegularizerScratch.cameraCapacity;
        auto* sums = surfaceRegularizerScratch.sums;
        auto* counts = surfaceRegularizerScratch.counts;
        queue.fill(sums, 0.0f, 3u * capacity);
        queue.fill(counts, 0u, capacity);
        for (std::size_t i = 0; i < sensors.size(); ++i)
        {
            launchSurfaceRegularizerLossAccumulationKernel(queue, sensors[i],
                sums + i, sums + capacity + i, sums + 2u * capacity + i,
                counts + i, o.depth, o.normal, o.intra);
            // In-order queue: the fill consumes the completed device counts.
            launchSurfaceRegularizerAdjointFillKernel(queue, sensors[i],
                o.depthWeight, o.normalWeight, o.intraWeight,
                counts + i, o.depth, o.normal, o.intra);
        }
    }

    void enqueueSurfaceRegularizerLogging(sycl::queue queue, SurfaceRegularizerHostValues& host)
    {
        host.sums.resize(3u * surfaceRegularizerScratch.cameraCapacity);
        host.counts.resize(surfaceRegularizerScratch.cameraCapacity);
        queue.memcpy(host.sums.data(), surfaceRegularizerScratch.sums, host.sums.size() * sizeof(float));
        queue.memcpy(host.counts.data(), surfaceRegularizerScratch.counts, host.counts.size() * sizeof(std::uint32_t));
    }

    py::dict makeSurfaceRegularizerLossValues(const std::vector<Pale::SensorGPU>& sensors,
        const SurfaceRegularizerOptions& o, const SurfaceRegularizerHostValues& host) const
    {
        const auto capacity = surfaceRegularizerScratch.cameraCapacity;
        py::dict result = makeZeroLossValuesDictionary();
        result["depth_distortion_grad_images"] = py::dict();
        result["visible_normal_adjoints"] = py::dict();
        result["depth_normal_adjoints"] = py::dict();
        result["depth_distortion_maps_for_logging"] = py::dict();
        result["intra_slab_depth_maps_for_logging"] = py::dict();
        py::dict perCamera;
        for (std::size_t i = 0; i < sensors.size(); ++i)
        {
            const auto& sensor = sensors[i];
            const float pixels = std::max(1.0f, float(sensor.width) * float(sensor.height));
            const float depth = o.depth ? host.sums[i] / pixels : 0.0f;
            const float normal = o.normal ? host.sums[capacity + i] / pixels : 0.0f;
            const float intra = o.intra ? host.sums[2u * capacity + i] / float(std::max(1u, host.counts[i])) : 0.0f;
            auto values = makeZeroLossValuesDictionary();
            values["total_depth_distortion_loss_raw"] = depth;
            values["total_depth_distortion_loss_weighted"] = depth * o.depthWeight;
            values["total_normal_loss_raw"] = normal;
            values["total_normal_loss_weighted"] = normal * o.normalWeight;
            values["total_intra_slab_depth_loss_raw"] = intra;
            values["total_intra_slab_depth_loss_weighted"] = intra * o.intraWeight;
            values["total_loss_value"] = depth * o.depthWeight + normal * o.normalWeight + intra * o.intraWeight;
            for (auto item : values)
                result[item.first] = py::cast<float>(result[item.first]) + py::cast<float>(item.second);
            perCamera[py::str(std::string(sensor.name, strnlen(sensor.name, sizeof(sensor.name))))] = values;
        }
        result["per_camera_loss_values"] = perCamera;
        return result;
    }

    py::dict render_surface_regularizers_backward_from_current_adjoint(
        const py::list& cameraNamesList,
        bool returnGradients = false)
    {
        ensureSurfaceGradientBuffers();
        ensureDebugImages();
        SelectedTrainingBatch selectedBatch =
            selectTrainingBatch(cameraNamesList, "render_surface_regularizers_backward_from_current_adjoint");
        ensureSensorAdjoints(selectedBatch.sensors);

        {
            py::gil_scoped_release release;
            pathTracer->renderSurfaceRegularizersBackward(
                selectedBatch.sensors,
                depthDistortionGradients,
                normalConsistencyGradients,
                intraSlabDepthGradients,
                selectedBatch.debugImages.data());
        }

        if (!returnGradients)
        {
            return py::dict{};
        }

        py::dict result;
        result["depth_distortion"] = makeGradientDictionary(depthDistortionGradients);
        result["normal_consistency"] = makeGradientDictionary(normalConsistencyGradients);
        result["intra_slab_depth"] = makeGradientDictionary(intraSlabDepthGradients);
        return result;
    }


    py::tuple render_backward(const py::dict& targetImagesDictionary)
    {
        using std::int64_t;
        using std::size_t;

        auto syclQueue = deviceSelector->getQueue();
        ensureGradientBuffers(gradients);
        ensureDebugImages();

        struct HostAdjointImage
        {
            std::string cameraName;
            std::uint32_t imageWidth{};
            std::uint32_t imageHeight{};
            std::vector<float> imageRgbaData; // H * W * 4
        };

        std::vector<Pale::SensorGPU> availableAdjointSensors;
        std::vector<Pale::DebugImages> availableDebugImages;
        std::vector<HostAdjointImage> hostAdjointImages;

        // Map cameraName -> RGBA target buffer (HxWx4 float)
        std::unordered_map<std::string, std::vector<float>> targetRgbaPerCamera;

        // 1. WITH GIL: read Python dict, convert to RGBA buffers
        // ------------------------------------------------------------
        for (std::size_t sensorIndex = 0; sensorIndex < sensorsForward.size(); ++sensorIndex)
        {
            const auto& sensor = sensorsForward[sensorIndex];

            if (!sensor.camera.useForAdjointPass)
            {
                continue;
            }

            std::string cameraName(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));

            if (!targetImagesDictionary.contains(py::str(cameraName)))
            {
                continue;
            }

            py::array targetRgbArray =
                targetImagesDictionary[py::str(cameraName)].cast<py::array>();

            py::buffer_info bufferInfo = targetRgbArray.request();
            if (bufferInfo.ndim != 3 || (bufferInfo.shape[2] != 3 && bufferInfo.shape[2] != 4))
            {
                throw std::runtime_error(
                    "render_backward: target image for camera '" + cameraName +
                    "' must be HxWx3 or HxWx4 float32"
                );
            }
            if (!py::isinstance<py::array_t<float>>(targetRgbArray))
            {
                throw std::runtime_error(
                    "render_backward: target image for camera '" + cameraName +
                    "' must have dtype float32"
                );
            }

            const int64_t height = static_cast<int64_t>(bufferInfo.shape[0]);
            const int64_t width = static_cast<int64_t>(bufferInfo.shape[1]);

            if (static_cast<std::uint32_t>(width) != sensor.width ||
                static_cast<std::uint32_t>(height) != sensor.height)
            {
                throw std::runtime_error(
                    "render_backward: resolution mismatch for camera '" +
                    cameraName + "': target image is " + std::to_string(width) +
                    "x" + std::to_string(height) + ", but sensor is " +
                    std::to_string(sensor.width) + "x" +
                    std::to_string(sensor.height)
                );
            }

            py::array_t<float, py::array::c_style | py::array::forcecast> contiguous(targetRgbArray);
            const auto* rgbPointer = contiguous.data();
            const auto channels = static_cast<std::size_t>(bufferInfo.shape[2]);

            std::vector<float> rgbaTarget;
            rgbaTarget.resize(
                static_cast<size_t>(height) *
                static_cast<size_t>(width) * 4u
            );

            for (int64_t pixelY = 0; pixelY < height; ++pixelY)
            {
                for (int64_t pixelX = 0; pixelX < width; ++pixelX)
                {
                    const size_t rgbIndex =
                        static_cast<size_t>((pixelY * width + pixelX) * channels);
                    const size_t rgbaIndex =
                        static_cast<size_t>((pixelY * width + pixelX) * 4);

                    rgbaTarget[rgbaIndex + 0] = rgbPointer[rgbIndex + 0];
                    rgbaTarget[rgbaIndex + 1] = rgbPointer[rgbIndex + 1];
                    rgbaTarget[rgbaIndex + 2] = rgbPointer[rgbIndex + 2];
                    rgbaTarget[rgbaIndex + 3] = channels == 4u ? rgbPointer[rgbIndex + 3] : 0.0f;
                }
            }

            targetRgbaPerCamera.emplace(std::move(cameraName), std::move(rgbaTarget));
            availableAdjointSensors.push_back(sensor);
            availableAdjointSensors.back().alphaAdjointEnabled = channels == 4u;
            if (channels == 4u) Pale::requireCameraCoverageSupport(pathTracer->getSettings());
            availableDebugImages.push_back(debugImages[sensorIndex]);
        }

        // ------------------------------------------------------------
        // 2. WITHOUT GIL: upload targets, run adjoint, download gradients
        // ------------------------------------------------------------
        py::gil_scoped_release release;

        // 2a. Upload RGBA targets per sensor
        for (auto& sensor : availableAdjointSensors)
        {
            std::string cameraName(
                sensor.name,
                strnlen(sensor.name, sizeof(sensor.name))
            );
            auto it = targetRgbaPerCamera.find(cameraName);
            if (it == targetRgbaPerCamera.end())
            {
                continue; // should not happen given checks above
            }
            uploadSensorRGBA(syclQueue, sensor, it->second);
        }

        // 2b. Run backward pass (re-enable when ready)
        pathTracer->renderBackward(
            availableAdjointSensors,
            gradients,
            availableDebugImages.data());

        const std::size_t pointCount = gradients.numPoints;
        const std::size_t cameraSlotCount = gradients.cameraSlotCount;
        const std::size_t primitiveCameraCount = pointCount * cameraSlotCount;

        std::vector<Pale::float3> gradPositionHost(pointCount);
        std::vector<Pale::float3> cloneSignalHost(pointCount);
        std::vector<Pale::float3> gradRotationHost(pointCount);
        std::vector<Pale::float2> gradScaleHost(pointCount);
        std::vector<Pale::float3> gradColorHost(pointCount);
        std::vector<Pale::float3> gradEmissionHost(pointCount);
        std::vector<float> gradOpacityHost(pointCount);
        std::vector<float> gradBetaHost(pointCount);
        std::vector<float> gradShapeHost(pointCount);
        std::vector<float> gradRoughnessHost(pointCount);
        std::vector<float> gradMetalnessHost(pointCount);
        std::vector<float> gradPowerHost(pointCount);

        std::vector<float> cloneSignalMeanNormHost(pointCount);
        std::vector<float> cloneSignalStdHost(pointCount);
        std::vector<float> cloneSignalCoherenceHost(pointCount);
        std::vector<float> cloneSignalDisagreementHost(pointCount);
        std::vector<uint32_t> cloneSignalActiveCameraCountHost(pointCount);

        std::vector<Pale::float3> gradPositionPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<uint32_t> gradPositionRecordCountPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<Pale::float3> cloneSignalPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<Pale::float3> cloneImageSignalPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<uint32_t> cloneSignalRecordCountPerPrimitivePerCameraHost(primitiveCameraCount);

        if (pointCount > 0)
        {
            if (gradients.gradPosition)
            {
                syclQueue.memcpy(
                    gradPositionHost.data(),
                    gradients.gradPosition,
                    pointCount * sizeof(Pale::float3)
                );
            }
            if (gradients.cloneSignal)
            {
                syclQueue.memcpy(
                    cloneSignalHost.data(),
                    gradients.cloneSignal,
                    pointCount * sizeof(Pale::float3)
                );
            }
            if (gradients.gradRotation)
            {
                syclQueue.memcpy(
                    gradRotationHost.data(),
                    gradients.gradRotation,
                    pointCount * sizeof(Pale::float3)
                );
            }

            if (gradients.gradScale)
            {
                syclQueue.memcpy(
                    gradScaleHost.data(),
                    gradients.gradScale,
                    pointCount * sizeof(Pale::float2)
                );
            }
            if (gradients.gradEmission) syclQueue.memcpy(gradEmissionHost.data(), gradients.gradEmission, pointCount * sizeof(Pale::float3));
            if (gradients.gradAlbedo)
            {
                syclQueue.memcpy(
                    gradColorHost.data(),
                    gradients.gradAlbedo,
                    pointCount * sizeof(Pale::float3)
                );
            }
            if (gradients.gradOpacity)
            {
                syclQueue.memcpy(
                    gradOpacityHost.data(),
                    gradients.gradOpacity,
                    pointCount * sizeof(float)
                );
            }
            if (gradients.gradBeta)
            {
                syclQueue.memcpy(
                    gradBetaHost.data(),
                    gradients.gradBeta,
                    pointCount * sizeof(float)
                );
            }
            if (gradients.gradShape)
            {
                syclQueue.memcpy(
                    gradShapeHost.data(),
                    gradients.gradShape,
                    pointCount * sizeof(float)
                );
            }

            if (gradients.gradRoughness) {
                syclQueue.memcpy(gradRoughnessHost.data(), gradients.gradRoughness, pointCount * sizeof(float));
            }
            if (gradients.gradMetalness) {
                syclQueue.memcpy(gradMetalnessHost.data(), gradients.gradMetalness, pointCount * sizeof(float));
            }

            if (gradients.cloneSignalMeanNorm)
            {
                syclQueue.memcpy(
                    cloneSignalMeanNormHost.data(),
                    gradients.cloneSignalMeanNorm,
                    pointCount * sizeof(float));
            }

            if (gradients.cloneSignalStd)
            {
                syclQueue.memcpy(
                    cloneSignalStdHost.data(),
                    gradients.cloneSignalStd,
                    pointCount * sizeof(float));
            }

            if (gradients.cloneSignalCoherence)
            {
                syclQueue.memcpy(
                    cloneSignalCoherenceHost.data(),
                    gradients.cloneSignalCoherence,
                    pointCount * sizeof(float));
            }

            if (gradients.cloneSignalDisagreement)
            {
                syclQueue.memcpy(
                    cloneSignalDisagreementHost.data(),
                    gradients.cloneSignalDisagreement,
                    pointCount * sizeof(float));
            }

            if (gradients.cloneSignalActiveCameraCount)
            {
                syclQueue.memcpy(
                    cloneSignalActiveCameraCountHost.data(),
                    gradients.cloneSignalActiveCameraCount,
                    pointCount * sizeof(uint32_t));
            }

            if (primitiveCameraCount > 0 &&
                gradients.gradPositionPerPrimitivePerCamera)
            {
                syclQueue.memcpy(
                    gradPositionPerPrimitivePerCameraHost.data(),
                    gradients.gradPositionPerPrimitivePerCamera,
                    primitiveCameraCount * sizeof(Pale::float3));
            }

            if (primitiveCameraCount > 0 &&
                gradients.gradPositionRecordCountPerPrimitivePerCamera)
            {
                syclQueue.memcpy(
                    gradPositionRecordCountPerPrimitivePerCameraHost.data(),
                    gradients.gradPositionRecordCountPerPrimitivePerCamera,
                    primitiveCameraCount * sizeof(uint32_t));
            }

            if (primitiveCameraCount > 0 &&
                gradients.cloneSignalPerPrimitivePerCamera)
            {
                syclQueue.memcpy(
                    cloneSignalPerPrimitivePerCameraHost.data(),
                    gradients.cloneSignalPerPrimitivePerCamera,
                    primitiveCameraCount * sizeof(Pale::float3));
            }

            if (primitiveCameraCount > 0 && gradients.cloneImageSignalPerPrimitivePerCamera) {
                syclQueue.memcpy(cloneImageSignalPerPrimitivePerCameraHost.data(),
                                 gradients.cloneImageSignalPerPrimitivePerCamera,
                                 primitiveCameraCount * sizeof(Pale::float3));
            }
            if (primitiveCameraCount > 0 &&
                gradients.cloneSignalRecordCountPerPrimitivePerCamera)
            {
                syclQueue.memcpy(
                    cloneSignalRecordCountPerPrimitivePerCameraHost.data(),
                    gradients.cloneSignalRecordCountPerPrimitivePerCamera,
                    primitiveCameraCount * sizeof(uint32_t));
            }

            syclQueue.wait_and_throw();
        }

        // 2c. Download adjoint images per sensor
        for (auto& sensor : availableAdjointSensors)
        {
            HostAdjointImage hostImage;
            hostImage.cameraName = std::string(
                sensor.name,
                strnlen(sensor.name, sizeof(sensor.name))
            );
            hostImage.imageWidth = sensor.width;
            hostImage.imageHeight = sensor.height;
            hostImage.imageRgbaData =
                Pale::downloadSensorRGBARAW(syclQueue, sensor);

            hostAdjointImages.push_back(std::move(hostImage));
        }

        // ------------------------------------------------------------
        // 3. WITH GIL: wrap gradients and images into NumPy/Python objects
        // ------------------------------------------------------------
        py::gil_scoped_acquire gilAcquire;

        auto makeFloat3Array =
            [](std::vector<Pale::float3>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(elementCount),
                3
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    arrayShape,
                    arrayStrides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                })
            );
        };

        auto makeFloat2Array =
            [](std::vector<Pale::float2>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float2>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(elementCount),
                2
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(sizeof(Pale::float2)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    arrayShape,
                    arrayStrides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float2>*>(pointer);
                })
            );
        };

        auto makeFloat1Array =
            [](std::vector<float>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(elementCount)
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    1,
                    arrayShape,
                    arrayStrides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                })
            );
        };

        auto makeUint1Array =
            [](std::vector<uint32_t>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<uint32_t>(std::move(hostVector));

            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(elementCount)
            };

            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(sizeof(uint32_t))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(uint32_t),
                    py::format_descriptor<uint32_t>::format(),
                    1,
                    arrayShape,
                    arrayStrides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<uint32_t>*>(pointer);
                })
            );
        };

        auto makeFloat3CameraArray =
            [](std::vector<Pale::float3>& hostVector,
               std::size_t pointCount,
               std::size_t cameraSlotCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));

            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(pointCount),
                static_cast<ssize_t>(cameraSlotCount),
                3
            };

            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(cameraSlotCount * sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    3,
                    arrayShape,
                    arrayStrides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                })
            );
        };

        auto makeUintCameraArray =
            [](std::vector<uint32_t>& hostVector,
               std::size_t pointCount,
               std::size_t cameraSlotCount) -> py::array
        {
            auto* ownedVector = new std::vector<uint32_t>(std::move(hostVector));

            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(pointCount),
                static_cast<ssize_t>(cameraSlotCount)
            };

            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(cameraSlotCount * sizeof(uint32_t)),
                static_cast<ssize_t>(sizeof(uint32_t))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(uint32_t),
                    py::format_descriptor<uint32_t>::format(),
                    2,
                    arrayShape,
                    arrayStrides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<uint32_t>*>(pointer);
                })
            );
        };

        auto makeFloatCameraArray =
            [](std::vector<float>& hostVector,
               std::size_t pointCount,
               std::size_t cameraSlotCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(pointCount),
                static_cast<ssize_t>(cameraSlotCount)
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(cameraSlotCount * sizeof(float)),
                static_cast<ssize_t>(sizeof(float))
            };
            return py::array(
                py::buffer_info(
                    ownedVector->data(), sizeof(float),
                    py::format_descriptor<float>::format(), 2,
                    arrayShape, arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                })
            );
        };

        py::dict gradientDictionary;
        gradientDictionary["position"] = makeFloat3Array(gradPositionHost, pointCount);
        gradientDictionary["clone_signal"] = makeFloat3Array(cloneSignalHost, pointCount);
        gradientDictionary["rotation"] = makeFloat3Array(gradRotationHost, pointCount);
        gradientDictionary["scale"] = makeFloat2Array(gradScaleHost, pointCount);
        gradientDictionary["albedo"] = makeFloat3Array(gradColorHost, pointCount);
        gradientDictionary["emission"] = makeFloat3Array(gradEmissionHost, pointCount);
        gradientDictionary["opacity"] = makeFloat1Array(gradOpacityHost, pointCount);
        gradientDictionary["beta"] = makeFloat1Array(gradBetaHost, pointCount);
        gradientDictionary["shape"] = makeFloat1Array(gradShapeHost, pointCount);
        gradientDictionary["roughness"] = makeFloat1Array(gradRoughnessHost, pointCount);
        gradientDictionary["metalness"] = makeFloat1Array(gradMetalnessHost, pointCount);
        gradientDictionary["power"] = makeFloat1Array(gradPowerHost, pointCount);

        // Top-level container for all images
        py::dict adjointImagesDictionary;

        auto makeRgbaImageArray =
            [](std::vector<float>& imageBuffer,
               std::uint32_t imageWidth,
               std::uint32_t imageHeight) -> py::array
        {
            auto* ownedImageBuffer =
                new std::vector<float>(std::move(imageBuffer));

            std::vector<ssize_t> rgbaShape{
                static_cast<ssize_t>(imageHeight),
                static_cast<ssize_t>(imageWidth),
                4
            };
            std::vector<ssize_t> rgbaStrides{
                static_cast<ssize_t>(imageWidth * 4 * sizeof(float)),
                static_cast<ssize_t>(4 * sizeof(float)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedImageBuffer->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    3,
                    rgbaShape,
                    rgbaStrides
                ),
                py::capsule(ownedImageBuffer, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                })
            );
        };


        // 3a. Main adjoint source images per camera
        py::dict adjointSourceDict;
        for (auto& hostImage : hostAdjointImages)
        {
            py::array rgbaArray = makeRgbaImageArray(
                hostImage.imageRgbaData,
                hostImage.imageWidth,
                hostImage.imageHeight
            );

            adjointSourceDict[py::str(hostImage.cameraName)] = std::move(rgbaArray);
        }
        adjointImagesDictionary["adjoint_source"] = std::move(adjointSourceDict);


        if (pathTracer->getSettings().renderDebugGradientImages)
        {
            py::dict debugPerCameraDict;

            for (std::size_t i = 0; i < availableAdjointSensors.size(); ++i)
            {
                const auto& sensor = availableAdjointSensors[i];

                Pale::DebugGradientImagesHost debugImagesHost =
                    Pale::downloadDebugGradientImages(
                        deviceSelector->getQueue(),
                        sensor,
                        availableDebugImages[i]
                    );

                const std::uint32_t imageWidth = sensor.width;
                const std::uint32_t imageHeight = sensor.height;

                // Per-camera dict: {"position": img, "tangent_u": img, ...}
                py::dict cameraDebugDict;

                // Position gradient image
                if (!debugImagesHost.positionX.empty())
                {
                    cameraDebugDict["position_x"] = makeRgbaImageArray(
                        debugImagesHost.positionX,
                        imageWidth,
                        imageHeight
                    );
                }
                // Position gradient image
                if (!debugImagesHost.positionY.empty())
                {
                    cameraDebugDict["position_y"] = makeRgbaImageArray(
                        debugImagesHost.positionY,
                        imageWidth,
                        imageHeight
                    );
                }
                // Position gradient image
                if (!debugImagesHost.positionZ.empty())
                {
                    cameraDebugDict["position_z"] = makeRgbaImageArray(
                        debugImagesHost.positionZ,
                        imageWidth,
                        imageHeight
                    );
                }

                // Tangent U gradient image
                if (!debugImagesHost.rotationX.empty())
                {
                    cameraDebugDict["rotation_x"] = makeRgbaImageArray(
                        debugImagesHost.rotationX,
                        imageWidth,
                        imageHeight
                    );
                }

                // Tangent U gradient image
                if (!debugImagesHost.rotationY.empty())
                {
                    cameraDebugDict["rotation_y"] = makeRgbaImageArray(
                        debugImagesHost.rotationY,
                        imageWidth,
                        imageHeight
                    );
                }

                // Tangent U gradient image
                if (!debugImagesHost.rotationZ.empty())
                {
                    cameraDebugDict["rotation_z"] = makeRgbaImageArray(
                        debugImagesHost.rotationZ,
                        imageWidth,
                        imageHeight
                    );
                }


                // Scale gradient image
                if (!debugImagesHost.scaleU.empty())
                {
                    cameraDebugDict["scale_u"] = makeRgbaImageArray(
                        debugImagesHost.scaleU,
                        imageWidth,
                        imageHeight
                    );
                }

                // Scale gradient image
                if (!debugImagesHost.scaleV.empty())
                {
                    cameraDebugDict["scale_v"] = makeRgbaImageArray(
                        debugImagesHost.scaleV,
                        imageWidth,
                        imageHeight
                    );
                }

                // Color gradient image
                if (!debugImagesHost.albedo.empty())
                {
                    cameraDebugDict["albedo"] = makeRgbaImageArray(
                        debugImagesHost.albedo,
                        imageWidth,
                        imageHeight
                    );
                }

                // Opacity gradient image
                if (!debugImagesHost.opacity.empty())
                {
                    cameraDebugDict["opacity"] = makeRgbaImageArray(
                        debugImagesHost.opacity,
                        imageWidth,
                        imageHeight
                    );
                }

                // Beta gradient image
                if (!debugImagesHost.beta.empty())
                {
                    cameraDebugDict["beta"] = makeRgbaImageArray(
                        debugImagesHost.beta,
                        imageWidth,
                        imageHeight
                    );
                }

                if (cameraDebugDict.size() > 0)
                {
                    std::string cameraName(sensor.name,
                                           strnlen(sensor.name, sizeof(sensor.name)));
                    debugPerCameraDict[py::str(cameraName)] = std::move(cameraDebugDict);
                }
            }

            adjointImagesDictionary["debug"] = std::move(debugPerCameraDict);
        }

        py::dict gradientStatsDictionary;
        gradientStatsDictionary["position_per_camera"] = makeFloat3CameraArray(
            gradPositionPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["position_record_count_per_camera"] = makeUintCameraArray(
            gradPositionRecordCountPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["clone_signal_mean_norm"] =
            makeFloat1Array(cloneSignalMeanNormHost, pointCount);
        gradientStatsDictionary["clone_signal_std"] =
            makeFloat1Array(cloneSignalStdHost, pointCount);
        gradientStatsDictionary["clone_signal_coherence"] =
            makeFloat1Array(cloneSignalCoherenceHost, pointCount);
        gradientStatsDictionary["clone_signal_disagreement"] =
            makeFloat1Array(cloneSignalDisagreementHost, pointCount);
        gradientStatsDictionary["clone_signal_active_camera_count"] =
            makeUint1Array(cloneSignalActiveCameraCountHost, pointCount);
        gradientStatsDictionary["clone_signal_per_camera"] = makeFloat3CameraArray(
            cloneSignalPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["clone_image_signal_per_camera"] = makeFloat3CameraArray(
            cloneImageSignalPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["clone_signal_record_count_per_camera"] = makeUintCameraArray(
            cloneSignalRecordCountPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        adjointImagesDictionary["gradient_stats"] = std::move(gradientStatsDictionary);

        return py::make_tuple(gradientDictionary, adjointImagesDictionary);
    }

    py::dict render_depth_distortion_backward(const py::dict& distortionGradImagesDictionary)
    {
        using std::int64_t;
        using std::size_t;

        auto syclQueue = deviceSelector->getQueue();
        ensureGradientBuffers(gradients);
        ensureDebugImages();


        std::vector<Pale::SensorGPU> selectedCameras;
        selectedCameras.reserve(sensorsForward.size());

        std::unordered_map<std::string, std::vector<float>> distortionAdjointPerCamera;
        distortionAdjointPerCamera.reserve(sensorsForward.size());

        // ------------------------------------------------------------
        // 1. WITH GIL: read Python dict, validate HxW float32 images
        // ------------------------------------------------------------
        for (std::size_t i = 0; i < sensorsForward.size(); ++i)
        {
            const auto& sensor = sensorsForward[i];
            std::string cameraName(
                sensor.name,
                strnlen(sensor.name, sizeof(sensor.name))
            );

            if (!distortionGradImagesDictionary.contains(py::str(cameraName)))
            {
                continue;
            }

            py::array adjointArray =
                distortionGradImagesDictionary[py::str(cameraName)].cast<py::array>();

            py::buffer_info bufferInfo = adjointArray.request();

            if (bufferInfo.ndim != 2)
            {
                throw std::runtime_error(
                    "render_depth_distortion_backward: adjoint image for camera '" +
                    cameraName + "' must be HxW float32"
                );
            }
            if (bufferInfo.itemsize != sizeof(float))
            {
                throw std::runtime_error(
                    "render_depth_distortion_backward: adjoint image for camera '" +
                    cameraName + "' must have dtype float32"
                );
            }

            const int64_t height = static_cast<int64_t>(bufferInfo.shape[0]);
            const int64_t width = static_cast<int64_t>(bufferInfo.shape[1]);

            if (static_cast<std::uint32_t>(width) != sensor.width ||
                static_cast<std::uint32_t>(height) != sensor.height)
            {
                throw std::runtime_error(
                    "render_depth_distortion_backward: resolution mismatch for camera '" +
                    cameraName + "': adjoint image is " + std::to_string(width) +
                    "x" + std::to_string(height) + ", but sensor is " +
                    std::to_string(sensor.width) + "x" +
                    std::to_string(sensor.height)
                );
            }

            const auto* src = static_cast<const float*>(bufferInfo.ptr);
            const std::size_t pixelCount =
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

            std::vector<float> hostAdjoint(pixelCount);
            std::memcpy(hostAdjoint.data(), src, pixelCount * sizeof(float));

            distortionAdjointPerCamera.emplace(cameraName, std::move(hostAdjoint));

            selectedCameras.push_back(sensor);
        }

        // Nothing to do
        if (selectedCameras.empty())
        {
            py::dict emptyGradientDictionary;
            return emptyGradientDictionary;
        }

        // ------------------------------------------------------------
        // 2. WITHOUT GIL: upload adjoints, run backward pass, download gradients
        // ------------------------------------------------------------
        ensureSensorAdjoints(selectedCameras);

        py::gil_scoped_release release;

        // 2a. Upload per-camera HxW float adjoint images into storage buffers
        for (auto& entry : selectedCameras)
        {
            const std::string cameraName(
                entry.name,
                strnlen(entry.name, sizeof(entry.name))
            );

            auto it = distortionAdjointPerCamera.find(cameraName);
            if (it == distortionAdjointPerCamera.end())
            {
                continue;
            }
            Pale::uploadFloatImage(
                syclQueue,
                entry.depthDistortionAdjointBuffer,
                it->second
            );
        }

        // 2c. Run regularizer backward pass
        // Replace with your actual path tracer entry point if the signature differs.
        pathTracer->renderDepthDistortionBackward(selectedCameras, gradients);

        const std::size_t pointCount = gradients.numPoints;

        std::vector<Pale::float3> gradPositionHost(pointCount);
        std::vector<Pale::float3> gradRotationHost(pointCount);
        std::vector<Pale::float2> gradScaleHost(pointCount);
        std::vector<Pale::float3> gradColorHost(pointCount);
        std::vector<Pale::float3> gradEmissionHost(pointCount); // should remain zero
        std::vector<float> gradOpacityHost(pointCount);
        std::vector<float> gradBetaHost(pointCount);
        std::vector<float> gradShapeHost(pointCount); // should remain zero
        std::vector<float> gradRoughnessHost(pointCount);
        std::vector<float> gradMetalnessHost(pointCount);
        std::vector<float> gradPowerHost(pointCount); // should remain zero

        if (pointCount > 0)
        {
            if (gradients.gradPosition)
            {
                syclQueue.memcpy(
                    gradPositionHost.data(),
                    gradients.gradPosition,
                    pointCount * sizeof(Pale::float3)
                );
            }
            if (gradients.gradRotation)
            {
                syclQueue.memcpy(
                    gradRotationHost.data(),
                    gradients.gradRotation,
                    pointCount * sizeof(Pale::float3)
                );
            }

            if (gradients.gradScale)
            {
                syclQueue.memcpy(
                    gradScaleHost.data(),
                    gradients.gradScale,
                    pointCount * sizeof(Pale::float2)
                );
            }
            if (gradients.gradEmission) syclQueue.memcpy(gradEmissionHost.data(), gradients.gradEmission, pointCount * sizeof(Pale::float3));
            if (gradients.gradAlbedo)
            {
                syclQueue.memcpy(
                    gradColorHost.data(),
                    gradients.gradAlbedo,
                    pointCount * sizeof(Pale::float3)
                );
            }
            if (gradients.gradOpacity)
            {
                syclQueue.memcpy(
                    gradOpacityHost.data(),
                    gradients.gradOpacity,
                    pointCount * sizeof(float)
                );
            }
            if (gradients.gradBeta)
            {
                syclQueue.memcpy(
                    gradBetaHost.data(),
                    gradients.gradBeta,
                    pointCount * sizeof(float)
                );
            }

            syclQueue.wait_and_throw();
        }

        // ------------------------------------------------------------
        // 3. WITH GIL: wrap gradients into NumPy arrays
        // ------------------------------------------------------------
        py::gil_scoped_acquire gilAcquire;

        auto makeFloat3Array =
            [](std::vector<Pale::float3>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));
            std::vector<ssize_t> shape{
                static_cast<ssize_t>(elementCount),
                3
            };
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    shape,
                    strides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                })
            );
        };

        auto makeFloat2Array =
            [](std::vector<Pale::float2>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float2>(std::move(hostVector));
            std::vector<ssize_t> shape{
                static_cast<ssize_t>(elementCount),
                2
            };
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(Pale::float2)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    shape,
                    strides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float2>*>(pointer);
                })
            );
        };

        auto makeFloat1Array =
            [](std::vector<float>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> shape{
                static_cast<ssize_t>(elementCount)
            };
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    1,
                    shape,
                    strides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                })
            );
        };

        py::dict gradientDictionary;
        gradientDictionary["position"] = makeFloat3Array(gradPositionHost, pointCount);
        gradientDictionary["rotation"] = makeFloat3Array(gradRotationHost, pointCount);
        gradientDictionary["scale"] = makeFloat2Array(gradScaleHost, pointCount);
        gradientDictionary["albedo"] = makeFloat3Array(gradColorHost, pointCount);
        gradientDictionary["emission"] = makeFloat3Array(gradEmissionHost, pointCount);
        gradientDictionary["opacity"] = makeFloat1Array(gradOpacityHost, pointCount);
        gradientDictionary["beta"] = makeFloat1Array(gradBetaHost, pointCount);
        gradientDictionary["shape"] = makeFloat1Array(gradShapeHost, pointCount);
        gradientDictionary["roughness"] = makeFloat1Array(gradRoughnessHost, pointCount);
        gradientDictionary["metalness"] = makeFloat1Array(gradMetalnessHost, pointCount);
        gradientDictionary["power"] = makeFloat1Array(gradPowerHost, pointCount);

        return gradientDictionary;
    }

    py::dict render_normal_consistency_backward(
        const py::dict& visibleNormalGradImagesDictionary,
        const py::dict& normalFromDepthGradImagesDictionary)
    {
        using std::int64_t;
        using std::size_t;

        auto syclQueue = deviceSelector->getQueue();
        ensureGradientBuffers(gradients);
        ensureDebugImages();


        std::vector<Pale::SensorGPU> selectedCameras;
        selectedCameras.reserve(sensorsForward.size());

        std::unordered_map<std::string, std::vector<float>> visibleNormalAdjointPerCamera;
        std::unordered_map<std::string, std::vector<float>> normalFromDepthAdjointPerCamera;

        auto packNormalAdjointToRGBA =
            [](const py::array& adjointArray,
               std::uint32_t expectedWidth,
               std::uint32_t expectedHeight,
               const std::string& cameraName,
               const char* fieldName) -> std::vector<float>
        {
            py::buffer_info info = adjointArray.request();

            if (info.itemsize != sizeof(float))
            {
                throw std::runtime_error(
                    std::string("render_normal_consistency_backward: '") +
                    fieldName + "' for camera '" + cameraName + "' must have dtype float32");
            }

            if (info.ndim != 3)
            {
                throw std::runtime_error(
                    std::string("render_normal_consistency_backward: '") +
                    fieldName + "' for camera '" + cameraName +
                    "' must have shape HxWx3 or HxWx4");
            }

            const int64_t height = static_cast<int64_t>(info.shape[0]);
            const int64_t width = static_cast<int64_t>(info.shape[1]);
            const int64_t channels = static_cast<int64_t>(info.shape[2]);

            if (channels != 3 && channels != 4)
            {
                throw std::runtime_error(
                    std::string("render_normal_consistency_backward: '") +
                    fieldName + "' for camera '" + cameraName +
                    "' must have shape HxWx3 or HxWx4");
            }

            if (static_cast<std::uint32_t>(width) != expectedWidth ||
                static_cast<std::uint32_t>(height) != expectedHeight)
            {
                throw std::runtime_error(
                    std::string("render_normal_consistency_backward: resolution mismatch for '") +
                    fieldName + "' camera '" + cameraName + "'");
            }

            const float* src = static_cast<const float*>(info.ptr);

            std::vector<float> rgba(
                static_cast<size_t>(width) * static_cast<size_t>(height) * 4u, 0.0f);

            for (int64_t y = 0; y < height; ++y)
            {
                for (int64_t x = 0; x < width; ++x)
                {
                    const size_t srcBase = static_cast<size_t>((y * width + x) * channels);
                    const size_t dstBase = static_cast<size_t>((y * width + x) * 4);

                    rgba[dstBase + 0] = src[srcBase + 0];
                    rgba[dstBase + 1] = src[srcBase + 1];
                    rgba[dstBase + 2] = src[srcBase + 2];
                    rgba[dstBase + 3] = 0.0f;
                }
            }

            return rgba;
        };

        for (const auto& sensor : sensorsForward)
        {
            std::string cameraName(
                sensor.name,
                strnlen(sensor.name, sizeof(sensor.name)));

            const bool hasVisible =
                visibleNormalGradImagesDictionary.contains(py::str(cameraName));
            const bool hasDepth =
                normalFromDepthGradImagesDictionary.contains(py::str(cameraName));

            if (!hasVisible && !hasDepth)
            {
                continue;
            }

            if (!hasVisible || !hasDepth)
            {
                throw std::runtime_error(
                    "render_normal_consistency_backward: both visible_normal and "
                    "normal_from_depth adjoints must be provided for camera '" + cameraName + "'");
            }

            py::array visibleAdjointArray =
                visibleNormalGradImagesDictionary[py::str(cameraName)].cast<py::array>();

            py::array depthAdjointArray =
                normalFromDepthGradImagesDictionary[py::str(cameraName)].cast<py::array>();

            visibleNormalAdjointPerCamera.emplace(
                cameraName,
                packNormalAdjointToRGBA(
                    visibleAdjointArray,
                    sensor.width,
                    sensor.height,
                    cameraName,
                    "visible_normal"));

            normalFromDepthAdjointPerCamera.emplace(
                cameraName,
                packNormalAdjointToRGBA(
                    depthAdjointArray,
                    sensor.width,
                    sensor.height,
                    cameraName,
                    "normal_from_depth"));

            selectedCameras.push_back(sensor);
        }

        if (selectedCameras.empty())
        {
            py::dict emptyGradientDictionary;
            return emptyGradientDictionary;
        }

        ensureSensorAdjoints(selectedCameras);

        py::gil_scoped_release release;

        for (auto& sensor : selectedCameras)
        {
            const std::string cameraName(
                sensor.name,
                strnlen(sensor.name, sizeof(sensor.name)));

            auto visIt = visibleNormalAdjointPerCamera.find(cameraName);
            auto depIt = normalFromDepthAdjointPerCamera.find(cameraName);

            if (visIt == visibleNormalAdjointPerCamera.end() ||
                depIt == normalFromDepthAdjointPerCamera.end())
            {
                continue;
            }

            const std::size_t pixelCount =
                static_cast<std::size_t>(sensor.width) *
                static_cast<std::size_t>(sensor.height);

            syclQueue.memcpy(
                sensor.visibleNormalAdjointBuffer,
                visIt->second.data(),
                pixelCount * 4 * sizeof(float));

            syclQueue.memcpy(
                sensor.normalFromDepthAdjointBuffer,
                depIt->second.data(),
                pixelCount * 4 * sizeof(float));
        }

        syclQueue.wait_and_throw();

        pathTracer->renderNormalConsistencyBackward(selectedCameras, gradients);

        const std::size_t pointCount = gradients.numPoints;

        std::vector<Pale::float3> gradPositionHost(pointCount);
        std::vector<Pale::float3> gradRotationHost(pointCount);
        std::vector<Pale::float2> gradScaleHost(pointCount);
        std::vector<Pale::float3> gradColorHost(pointCount);
        std::vector<Pale::float3> gradEmissionHost(pointCount);
        std::vector<float> gradOpacityHost(pointCount);
        std::vector<float> gradBetaHost(pointCount);
        std::vector<float> gradShapeHost(pointCount);
        std::vector<float> gradRoughnessHost(pointCount);
        std::vector<float> gradMetalnessHost(pointCount);
        std::vector<float> gradPowerHost(pointCount);

        if (pointCount > 0)
        {
            if (gradients.gradPosition)
            {
                syclQueue.memcpy(
                    gradPositionHost.data(),
                    gradients.gradPosition,
                    pointCount * sizeof(Pale::float3));
            }
            if (gradients.gradRotation)
            {
                syclQueue.memcpy(
                    gradRotationHost.data(),
                    gradients.gradRotation,
                    pointCount * sizeof(Pale::float3));
            }

            if (gradients.gradScale)
            {
                syclQueue.memcpy(
                    gradScaleHost.data(),
                    gradients.gradScale,
                    pointCount * sizeof(Pale::float2));
            }
            if (gradients.gradEmission) syclQueue.memcpy(gradEmissionHost.data(), gradients.gradEmission, pointCount * sizeof(Pale::float3));
            if (gradients.gradAlbedo)
            {
                syclQueue.memcpy(
                    gradColorHost.data(),
                    gradients.gradAlbedo,
                    pointCount * sizeof(Pale::float3));
            }
            if (gradients.gradOpacity)
            {
                syclQueue.memcpy(
                    gradOpacityHost.data(),
                    gradients.gradOpacity,
                    pointCount * sizeof(float));
            }
            if (gradients.gradBeta)
            {
                syclQueue.memcpy(
                    gradBetaHost.data(),
                    gradients.gradBeta,
                    pointCount * sizeof(float));
            }

            syclQueue.wait_and_throw();
        }

        py::gil_scoped_acquire gilAcquire;

        auto makeFloat3Array =
            [](std::vector<Pale::float3>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));
            std::vector<ssize_t> shape{
                static_cast<ssize_t>(elementCount),
                3
            };
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    shape,
                    strides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                })
            );
        };

        auto makeFloat2Array =
            [](std::vector<Pale::float2>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float2>(std::move(hostVector));
            std::vector<ssize_t> shape{
                static_cast<ssize_t>(elementCount),
                2
            };
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(Pale::float2)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    shape,
                    strides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float2>*>(pointer);
                })
            );
        };

        auto makeFloat1Array =
            [](std::vector<float>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> shape{
                static_cast<ssize_t>(elementCount)
            };
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    1,
                    shape,
                    strides
                ),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                })
            );
        };

        py::dict gradientDictionary;
        gradientDictionary["position"] = makeFloat3Array(gradPositionHost, pointCount);
        gradientDictionary["rotation"] = makeFloat3Array(gradRotationHost, pointCount);
        gradientDictionary["scale"] = makeFloat2Array(gradScaleHost, pointCount);
        gradientDictionary["albedo"] = makeFloat3Array(gradColorHost, pointCount);
        gradientDictionary["emission"] = makeFloat3Array(gradEmissionHost, pointCount);
        gradientDictionary["opacity"] = makeFloat1Array(gradOpacityHost, pointCount);
        gradientDictionary["beta"] = makeFloat1Array(gradBetaHost, pointCount);
        gradientDictionary["shape"] = makeFloat1Array(gradShapeHost, pointCount);
        gradientDictionary["roughness"] = makeFloat1Array(gradRoughnessHost, pointCount);
        gradientDictionary["metalness"] = makeFloat1Array(gradMetalnessHost, pointCount);
        gradientDictionary["power"] = makeFloat1Array(gradPowerHost, pointCount);

        return gradientDictionary;
    }

    py::dict makeGradientDictionary(Pale::PointGradients& sourceGradients)
    {
        auto syclQueue = deviceSelector->getQueue();
        const std::size_t pointCount = sceneGpu.pointCount;

        std::vector<Pale::float3> gradPositionHost(pointCount, Pale::float3{0.0f});
        std::vector<Pale::float3> cloneSignalHost(pointCount, Pale::float3{0.0f});
        std::vector<Pale::float3> gradRotationHost(pointCount, Pale::float3{0.0f});
        std::vector<Pale::float2> gradScaleHost(pointCount, Pale::float2{0.0f});
        std::vector<Pale::float3> gradAlbedoHost(pointCount, Pale::float3{0.0f});
        std::vector<Pale::float3> gradEmissionHost(pointCount);
        std::vector<float> gradOpacityHost(pointCount, 0.0f);
        std::vector<float> gradBetaHost(pointCount, 0.0f);
        std::vector<float> gradShapeHost(pointCount, 0.0f);
        std::vector<float> gradRoughnessHost(pointCount);
        std::vector<float> gradMetalnessHost(pointCount);
        std::vector<float> gradPowerHost(pointCount, 0.0f);

        if (pointCount > 0)
        {
            if (sourceGradients.gradPosition)
            {
                syclQueue.memcpy(gradPositionHost.data(), sourceGradients.gradPosition,
                                 pointCount * sizeof(Pale::float3));
            }
            if (sourceGradients.cloneSignal)
            {
                syclQueue.memcpy(cloneSignalHost.data(), sourceGradients.cloneSignal,
                                 pointCount * sizeof(Pale::float3));
            }
            if (sourceGradients.gradRotation)
            {
                syclQueue.memcpy(gradRotationHost.data(), sourceGradients.gradRotation,
                                 pointCount * sizeof(Pale::float3));
            }
            if (sourceGradients.gradScale)
            {
                syclQueue.memcpy(gradScaleHost.data(), sourceGradients.gradScale, pointCount * sizeof(Pale::float2));
            }
            if (sourceGradients.gradEmission) syclQueue.memcpy(gradEmissionHost.data(), sourceGradients.gradEmission, pointCount * sizeof(Pale::float3));
            if (sourceGradients.gradAlbedo)
            {
                syclQueue.memcpy(gradAlbedoHost.data(), sourceGradients.gradAlbedo, pointCount * sizeof(Pale::float3));
            }
            if (sourceGradients.gradOpacity)
            {
                syclQueue.memcpy(gradOpacityHost.data(), sourceGradients.gradOpacity, pointCount * sizeof(float));
            }
            if (sourceGradients.gradBeta)
            {
                syclQueue.memcpy(gradBetaHost.data(), sourceGradients.gradBeta, pointCount * sizeof(float));
            }
            if (sourceGradients.gradShape)
            {
                syclQueue.memcpy(gradShapeHost.data(), sourceGradients.gradShape, pointCount * sizeof(float));
            }

            if (sourceGradients.gradRoughness) {
                syclQueue.memcpy(gradRoughnessHost.data(), sourceGradients.gradRoughness, pointCount * sizeof(float));
            }
            if (sourceGradients.gradMetalness) {
                syclQueue.memcpy(gradMetalnessHost.data(), sourceGradients.gradMetalness, pointCount * sizeof(float));
            }

            syclQueue.wait_and_throw();
        }

        auto makeFloat3Array = [](std::vector<Pale::float3>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount), 3};
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    arrayShape,
                    arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                }));
        };

        auto makeFloat2Array = [](std::vector<Pale::float2>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float2>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount), 2};
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(sizeof(Pale::float2)),
                static_cast<ssize_t>(sizeof(float))
            };

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    2,
                    arrayShape,
                    arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float2>*>(pointer);
                }));
        };

        auto makeFloat1Array = [](std::vector<float>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount)};
            std::vector<ssize_t> arrayStrides{static_cast<ssize_t>(sizeof(float))};

            return py::array(
                py::buffer_info(
                    ownedVector->data(),
                    sizeof(float),
                    py::format_descriptor<float>::format(),
                    1,
                    arrayShape,
                    arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                }));
        };

        py::dict gradientDictionary;
        gradientDictionary["position"] = makeFloat3Array(gradPositionHost, pointCount);
        gradientDictionary["clone_signal"] = makeFloat3Array(cloneSignalHost, pointCount);
        gradientDictionary["rotation"] = makeFloat3Array(gradRotationHost, pointCount);
        gradientDictionary["scale"] = makeFloat2Array(gradScaleHost, pointCount);
        gradientDictionary["albedo"] = makeFloat3Array(gradAlbedoHost, pointCount);
        gradientDictionary["emission"] = makeFloat3Array(gradEmissionHost, pointCount);
        gradientDictionary["opacity"] = makeFloat1Array(gradOpacityHost, pointCount);
        gradientDictionary["beta"] = makeFloat1Array(gradBetaHost, pointCount);
        gradientDictionary["shape"] = makeFloat1Array(gradShapeHost, pointCount);
        gradientDictionary["roughness"] = makeFloat1Array(gradRoughnessHost, pointCount);
        gradientDictionary["metalness"] = makeFloat1Array(gradMetalnessHost, pointCount);
        gradientDictionary["power"] = makeFloat1Array(gradPowerHost, pointCount);
        return gradientDictionary;
    }

    py::dict makeGradientStatsDictionary(Pale::PointGradients& sourceGradients)
    {
        auto syclQueue = deviceSelector->getQueue();
        const std::size_t pointCount = sourceGradients.numPoints;
        const std::size_t cameraSlotCount = sourceGradients.cameraSlotCount;
        const std::size_t primitiveCameraCount = pointCount * cameraSlotCount;

        std::vector<Pale::float3> gradPositionPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<uint32_t> gradPositionRecordCountPerPrimitivePerCameraHost(primitiveCameraCount, 0u);

        std::vector<float> cloneSignalMeanNormHost(pointCount, 0.0f);
        std::vector<float> cloneSignalStdHost(pointCount, 0.0f);
        std::vector<float> cloneSignalCoherenceHost(pointCount, 0.0f);
        std::vector<float> cloneSignalDisagreementHost(pointCount, 0.0f);
        std::vector<uint32_t> cloneSignalActiveCameraCountHost(pointCount, 0u);
        std::vector<Pale::float3> cloneSignalPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<Pale::float3> cloneImageSignalPerPrimitivePerCameraHost(primitiveCameraCount);
        std::vector<uint32_t> cloneSignalRecordCountPerPrimitivePerCameraHost(primitiveCameraCount, 0u);

        if (pointCount > 0)
        {
            if (sourceGradients.cloneSignalMeanNorm)
            {
                syclQueue.memcpy(cloneSignalMeanNormHost.data(), sourceGradients.cloneSignalMeanNorm,
                                 pointCount * sizeof(float));
            }
            if (sourceGradients.cloneSignalStd)
            {
                syclQueue.memcpy(cloneSignalStdHost.data(), sourceGradients.cloneSignalStd,
                                 pointCount * sizeof(float));
            }
            if (sourceGradients.cloneSignalCoherence)
            {
                syclQueue.memcpy(cloneSignalCoherenceHost.data(), sourceGradients.cloneSignalCoherence,
                                 pointCount * sizeof(float));
            }
            if (sourceGradients.cloneSignalDisagreement)
            {
                syclQueue.memcpy(cloneSignalDisagreementHost.data(), sourceGradients.cloneSignalDisagreement,
                                 pointCount * sizeof(float));
            }
            if (sourceGradients.cloneSignalActiveCameraCount)
            {
                syclQueue.memcpy(cloneSignalActiveCameraCountHost.data(), sourceGradients.cloneSignalActiveCameraCount,
                                 pointCount * sizeof(uint32_t));
            }
        }

        if (primitiveCameraCount > 0)
        {
            if (sourceGradients.gradPositionPerPrimitivePerCamera)
            {
                syclQueue.memcpy(gradPositionPerPrimitivePerCameraHost.data(),
                                 sourceGradients.gradPositionPerPrimitivePerCamera,
                                 primitiveCameraCount * sizeof(Pale::float3));
            }
            if (sourceGradients.gradPositionRecordCountPerPrimitivePerCamera)
            {
                syclQueue.memcpy(gradPositionRecordCountPerPrimitivePerCameraHost.data(),
                                 sourceGradients.gradPositionRecordCountPerPrimitivePerCamera,
                                 primitiveCameraCount * sizeof(uint32_t));
            }
            if (sourceGradients.cloneSignalPerPrimitivePerCamera)
            {
                syclQueue.memcpy(cloneSignalPerPrimitivePerCameraHost.data(),
                                 sourceGradients.cloneSignalPerPrimitivePerCamera,
                                 primitiveCameraCount * sizeof(Pale::float3));
            }
            if (primitiveCameraCount > 0 && sourceGradients.cloneImageSignalPerPrimitivePerCamera) {
                syclQueue.memcpy(cloneImageSignalPerPrimitivePerCameraHost.data(),
                                 sourceGradients.cloneImageSignalPerPrimitivePerCamera,
                                 primitiveCameraCount * sizeof(Pale::float3));
            }
            if (sourceGradients.cloneSignalRecordCountPerPrimitivePerCamera)
            {
                syclQueue.memcpy(cloneSignalRecordCountPerPrimitivePerCameraHost.data(),
                                 sourceGradients.cloneSignalRecordCountPerPrimitivePerCamera,
                                 primitiveCameraCount * sizeof(uint32_t));
            }
        }
        syclQueue.wait_and_throw();

        auto makeFloat1Array = [](std::vector<float>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount)};
            std::vector<ssize_t> arrayStrides{static_cast<ssize_t>(sizeof(float))};
            return py::array(
                py::buffer_info(ownedVector->data(), sizeof(float), py::format_descriptor<float>::format(), 1,
                                arrayShape, arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                }));
        };

        auto makeUint1Array = [](std::vector<uint32_t>& hostVector, std::size_t elementCount) -> py::array
        {
            auto* ownedVector = new std::vector<uint32_t>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount)};
            std::vector<ssize_t> arrayStrides{static_cast<ssize_t>(sizeof(uint32_t))};
            return py::array(
                py::buffer_info(ownedVector->data(), sizeof(uint32_t), py::format_descriptor<uint32_t>::format(), 1,
                                arrayShape, arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<uint32_t>*>(pointer);
                }));
        };

        auto makeFloat3CameraArray =
            [](std::vector<Pale::float3>& hostVector, std::size_t pointCount,
               std::size_t cameraSlotCount) -> py::array
        {
            auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(pointCount),
                static_cast<ssize_t>(cameraSlotCount),
                3
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(cameraSlotCount * sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(Pale::float3)),
                static_cast<ssize_t>(sizeof(float))
            };
            return py::array(
                py::buffer_info(ownedVector->data(), sizeof(float), py::format_descriptor<float>::format(), 3,
                                arrayShape, arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                }));
        };

        auto makeUintCameraArray =
            [](std::vector<uint32_t>& hostVector, std::size_t pointCount,
               std::size_t cameraSlotCount) -> py::array
        {
            auto* ownedVector = new std::vector<uint32_t>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(pointCount),
                static_cast<ssize_t>(cameraSlotCount)
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(cameraSlotCount * sizeof(uint32_t)),
                static_cast<ssize_t>(sizeof(uint32_t))
            };
            return py::array(
                py::buffer_info(ownedVector->data(), sizeof(uint32_t), py::format_descriptor<uint32_t>::format(), 2,
                                arrayShape, arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<uint32_t>*>(pointer);
                }));
        };

        auto makeFloatCameraArray =
            [](std::vector<float>& hostVector, std::size_t pointCount,
               std::size_t cameraSlotCount) -> py::array
        {
            auto* ownedVector = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> arrayShape{
                static_cast<ssize_t>(pointCount),
                static_cast<ssize_t>(cameraSlotCount)
            };
            std::vector<ssize_t> arrayStrides{
                static_cast<ssize_t>(cameraSlotCount * sizeof(float)),
                static_cast<ssize_t>(sizeof(float))
            };
            return py::array(
                py::buffer_info(ownedVector->data(), sizeof(float), py::format_descriptor<float>::format(), 2,
                                arrayShape, arrayStrides),
                py::capsule(ownedVector, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                }));
        };

        py::dict gradientStatsDictionary;
        gradientStatsDictionary["position_per_camera"] =
            makeFloat3CameraArray(gradPositionPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["position_record_count_per_camera"] =
            makeUintCameraArray(gradPositionRecordCountPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["clone_signal_mean_norm"] = makeFloat1Array(cloneSignalMeanNormHost, pointCount);
        gradientStatsDictionary["clone_signal_std"] = makeFloat1Array(cloneSignalStdHost, pointCount);
        gradientStatsDictionary["clone_signal_coherence"] = makeFloat1Array(cloneSignalCoherenceHost, pointCount);
        gradientStatsDictionary["clone_signal_disagreement"] = makeFloat1Array(cloneSignalDisagreementHost, pointCount);
        gradientStatsDictionary["clone_signal_active_camera_count"] =
            makeUint1Array(cloneSignalActiveCameraCountHost, pointCount);
        gradientStatsDictionary["clone_signal_per_camera"] =
            makeFloat3CameraArray(cloneSignalPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["clone_image_signal_per_camera"] = makeFloat3CameraArray(
            cloneImageSignalPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        gradientStatsDictionary["clone_signal_record_count_per_camera"] =
            makeUintCameraArray(cloneSignalRecordCountPerPrimitivePerCameraHost, pointCount, cameraSlotCount);
        return gradientStatsDictionary;
    }

    py::dict runSurfaceRegularizersBackward(
        const py::list& cameraNamesList,
        const py::dict& depthDistortionGradImagesDictionary,
        const py::dict& visibleNormalGradImagesDictionary,
        const py::dict& normalFromDepthGradImagesDictionary,
        const py::dict& intraSlabDepthGradImagesDictionary,
        bool returnGradients)
    {
        using std::int64_t;
        using std::size_t;

        auto syclQueue = deviceSelector->getQueue();
        ensureSurfaceGradientBuffers();
        ensureDebugImages();

        std::unordered_set<std::string> selectedCameraNames;
        for (const py::handle item : cameraNamesList)
        {
            selectedCameraNames.insert(py::cast<std::string>(item));
        }

        std::vector<Pale::SensorGPU> selectedCameras;
        std::vector<Pale::DebugImages> selectedDebugImages;

        selectedCameras.reserve(sensorsForward.size());
        selectedDebugImages.reserve(sensorsForward.size());

        std::unordered_map<std::string, std::vector<float>> depthAdjointPerCamera;
        std::unordered_map<std::string, std::vector<float>> visibleNormalAdjointPerCamera;
        std::unordered_map<std::string, std::vector<float>> normalFromDepthAdjointPerCamera;
        std::unordered_map<std::string, std::vector<float>> intraSlabDepthAdjointPerCamera;

        auto packFloatImage = [](const py::array& array,
                                 std::uint32_t expectedWidth,
                                 std::uint32_t expectedHeight,
                                 const std::string& cameraName,
                                 const char* fieldName) -> std::vector<float>
        {
            py::buffer_info info = array.request();

            if (info.ndim != 2 || info.itemsize != sizeof(float))
            {
                throw std::runtime_error(
                    std::string("render_surface_regularizers_backward: '") +
                    fieldName + "' for camera '" + cameraName + "' must be HxW float32");
            }

            const int64_t height = static_cast<int64_t>(info.shape[0]);
            const int64_t width = static_cast<int64_t>(info.shape[1]);

            if (static_cast<std::uint32_t>(width) != expectedWidth ||
                static_cast<std::uint32_t>(height) != expectedHeight)
            {
                throw std::runtime_error(
                    std::string("render_surface_regularizers_backward: resolution mismatch for '") +
                    fieldName + "' camera '" + cameraName + "'");
            }

            const auto* src = static_cast<const float*>(info.ptr);
            const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);

            std::vector<float> hostImage(pixelCount);
            std::memcpy(hostImage.data(), src, pixelCount * sizeof(float));
            return hostImage;
        };

        auto packNormalAdjointToRGBA = [](const py::array& array,
                                          std::uint32_t expectedWidth,
                                          std::uint32_t expectedHeight,
                                          const std::string& cameraName,
                                          const char* fieldName) -> std::vector<float>
        {
            py::buffer_info info = array.request();

            if (info.ndim != 3 || info.itemsize != sizeof(float))
            {
                throw std::runtime_error(
                    std::string("render_surface_regularizers_backward: '") +
                    fieldName + "' for camera '" + cameraName + "' must be HxWx3 or HxWx4 float32");
            }

            const int64_t height = static_cast<int64_t>(info.shape[0]);
            const int64_t width = static_cast<int64_t>(info.shape[1]);
            const int64_t channels = static_cast<int64_t>(info.shape[2]);

            if (channels != 3 && channels != 4)
            {
                throw std::runtime_error(
                    std::string("render_surface_regularizers_backward: '") +
                    fieldName + "' for camera '" + cameraName + "' must be HxWx3 or HxWx4");
            }

            if (static_cast<std::uint32_t>(width) != expectedWidth ||
                static_cast<std::uint32_t>(height) != expectedHeight)
            {
                throw std::runtime_error(
                    std::string("render_surface_regularizers_backward: resolution mismatch for '") +
                    fieldName + "' camera '" + cameraName + "'");
            }

            const float* src = static_cast<const float*>(info.ptr);
            std::vector<float> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u, 0.0f);

            for (int64_t y = 0; y < height; ++y)
            {
                for (int64_t x = 0; x < width; ++x)
                {
                    const size_t srcBase = static_cast<size_t>((y * width + x) * channels);
                    const size_t dstBase = static_cast<size_t>((y * width + x) * 4);

                    rgba[dstBase + 0] = src[srcBase + 0];
                    rgba[dstBase + 1] = src[srcBase + 1];
                    rgba[dstBase + 2] = src[srcBase + 2];
                    rgba[dstBase + 3] = 0.0f;
                }
            }

            return rgba;
        };

        for (std::size_t sensorIndex = 0; sensorIndex < sensorsForward.size(); ++sensorIndex)
        {
            const auto& sensor = sensorsForward[sensorIndex];
            const std::string cameraName(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));

            if (!sensor.camera.useForAdjointPass)
            {
                continue;
            }

            if (!selectedCameraNames.contains(cameraName))
            {
                continue;
            }

            selectedCameras.push_back(sensor);
            selectedDebugImages.push_back(debugImages[sensorIndex]);

            if (depthDistortionGradImagesDictionary.contains(py::str(cameraName)))
            {
                depthAdjointPerCamera.emplace(
                    cameraName,
                    packFloatImage(
                        depthDistortionGradImagesDictionary[py::str(cameraName)].cast<py::array>(),
                        sensor.width,
                        sensor.height,
                        cameraName,
                        "depth_distortion"));
            }

            if (intraSlabDepthGradImagesDictionary.contains(py::str(cameraName)))
            {
                intraSlabDepthAdjointPerCamera.emplace(
                    cameraName,
                    packFloatImage(
                        intraSlabDepthGradImagesDictionary[py::str(cameraName)].cast<py::array>(),
                        sensor.width,
                        sensor.height,
                        cameraName,
                        "intra_slab_depth"));
            }


            const bool hasVisibleNormal = visibleNormalGradImagesDictionary.contains(py::str(cameraName));
            const bool hasDepthNormal = normalFromDepthGradImagesDictionary.contains(py::str(cameraName));

            if (hasVisibleNormal != hasDepthNormal)
            {
                throw std::runtime_error(
                    "render_surface_regularizers_backward: visible_normal and normal_from_depth adjoints must either both "
                    "be present or both be absent for camera '" + cameraName + "'");
            }

            if (hasVisibleNormal)
            {
                visibleNormalAdjointPerCamera.emplace(
                    cameraName,
                    packNormalAdjointToRGBA(
                        visibleNormalGradImagesDictionary[py::str(cameraName)].cast<py::array>(),
                        sensor.width,
                        sensor.height,
                        cameraName,
                        "visible_normal"));

                normalFromDepthAdjointPerCamera.emplace(
                    cameraName,
                    packNormalAdjointToRGBA(
                        normalFromDepthGradImagesDictionary[py::str(cameraName)].cast<py::array>(),
                        sensor.width,
                        sensor.height,
                        cameraName,
                        "normal_from_depth"));
            }
        }

        if (selectedCameras.empty())
        {
            return py::dict{};
        }

        ensureSensorAdjoints(selectedCameras);

        py::gil_scoped_release release;

        for (auto& sensor : selectedCameras)
        {
            const std::string cameraName(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));
            const size_t pixelCount = static_cast<size_t>(sensor.width) * static_cast<size_t>(sensor.height);

            syclQueue.fill(sensor.depthDistortionAdjointBuffer, 0.0f, pixelCount);
            syclQueue.fill(sensor.intraSlabDepthAdjointBuffer, 0.0f, pixelCount);
            syclQueue.fill(sensor.visibleNormalAdjointBuffer, Pale::float4{0.0f}, pixelCount);
            syclQueue.fill(sensor.normalFromDepthAdjointBuffer, Pale::float4{0.0f}, pixelCount);
            syclQueue.fill(sensor.medianDepthAdjointBuffer, 0.0f, pixelCount);

            auto depthIt = depthAdjointPerCamera.find(cameraName);
            if (depthIt != depthAdjointPerCamera.end())
            {
                Pale::uploadFloatImage(
                    syclQueue,
                    sensor.depthDistortionAdjointBuffer,
                    depthIt->second);
            }

            auto intraSlabIt = intraSlabDepthAdjointPerCamera.find(cameraName);
            if (intraSlabIt != intraSlabDepthAdjointPerCamera.end())
            {
                Pale::uploadFloatImage(
                    syclQueue,
                    sensor.intraSlabDepthAdjointBuffer,
                    intraSlabIt->second);
            }


            auto visibleIt = visibleNormalAdjointPerCamera.find(cameraName);
            auto depthNormalIt = normalFromDepthAdjointPerCamera.find(cameraName);

            if (visibleIt != visibleNormalAdjointPerCamera.end() &&
                depthNormalIt != normalFromDepthAdjointPerCamera.end())
            {
                syclQueue.memcpy(
                    sensor.visibleNormalAdjointBuffer,
                    visibleIt->second.data(),
                    pixelCount * 4u * sizeof(float));

                syclQueue.memcpy(
                    sensor.normalFromDepthAdjointBuffer,
                    depthNormalIt->second.data(),
                    pixelCount * 4u * sizeof(float));
            }
        }

        syclQueue.wait_and_throw();

        pathTracer->renderSurfaceRegularizersBackward(
            selectedCameras,
            depthDistortionGradients,
            normalConsistencyGradients,
            intraSlabDepthGradients,
            selectedDebugImages.data());

        py::gil_scoped_acquire gilAcquire;

        if (!returnGradients)
        {
            return py::dict{};
        }

        py::dict result;
        result["depth_distortion"] = makeGradientDictionary(depthDistortionGradients);
        result["normal_consistency"] = makeGradientDictionary(normalConsistencyGradients);
        result["intra_slab_depth"] = makeGradientDictionary(intraSlabDepthGradients);
        return result;
    }

    py::dict render_surface_regularizers_backward(
        const py::list& cameraNamesList,
        const py::dict& depthDistortionGradImagesDictionary,
        const py::dict& visibleNormalGradImagesDictionary,
        const py::dict& normalFromDepthGradImagesDictionary,
        const py::dict& intraSlabDepthGradImagesDictionary)
    {
        return runSurfaceRegularizersBackward(
            cameraNamesList,
            depthDistortionGradImagesDictionary,
            visibleNormalGradImagesDictionary,
            normalFromDepthGradImagesDictionary,
            intraSlabDepthGradImagesDictionary,
            true);
    }

    void render_surface_regularizers_backward_no_gradients(
        const py::list& cameraNamesList,
        const py::dict& depthDistortionGradImagesDictionary,
        const py::dict& visibleNormalGradImagesDictionary,
        const py::dict& normalFromDepthGradImagesDictionary,
        const py::dict& intraSlabDepthGradImagesDictionary)
    {
        (void)runSurfaceRegularizersBackward(
            cameraNamesList,
            depthDistortionGradImagesDictionary,
            visibleNormalGradImagesDictionary,
            normalFromDepthGradImagesDictionary,
            intraSlabDepthGradImagesDictionary,
            false);
    }

    bool sync_point_parameters_from_gpu()
    {
        return syncPointParametersFromGpu(true);
    }

    py::dict capture_device_adam_state()
    {
        py::dict state;
        state["point_count"] = static_cast<std::uint64_t>(0u);
        state["step"] = static_cast<std::uint64_t>(0u);
        state["use_log_scale"] = deviceTrainingState.useLogScale;

        if (!isDeviceTrainingStateAllocated())
        {
            return state;
        }

        auto syclQueue = deviceSelector->getQueue();
        const std::size_t pointCount = deviceTrainingState.pointCount;

        std::vector<Pale::float3> positionM(pointCount);
        std::vector<Pale::float3> positionV(pointCount);
        std::vector<Pale::float3> rotationM(pointCount);
        std::vector<Pale::float3> rotationV(pointCount);
        std::vector<Pale::float2> scaleM(pointCount);
        std::vector<Pale::float2> scaleV(pointCount);
        std::vector<Pale::float3> albedoM(pointCount);
        std::vector<Pale::float3> albedoV(pointCount);
        std::vector<float> opacityM(pointCount);
        std::vector<float> opacityV(pointCount);
        std::vector<float> betaM(pointCount);
        std::vector<float> betaV(pointCount);
        std::vector<float> roughnessM(pointCount);
        std::vector<float> roughnessV(pointCount);
        std::vector<float> metalnessM(pointCount);
        std::vector<float> metalnessV(pointCount);

        {
            py::gil_scoped_release release;
            syclQueue.memcpy(positionM.data(), deviceTrainingState.positionM, pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(positionV.data(), deviceTrainingState.positionV, pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(rotationM.data(), deviceTrainingState.rotationM, pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(rotationV.data(), deviceTrainingState.rotationV, pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(scaleM.data(), deviceTrainingState.scaleM, pointCount * sizeof(Pale::float2));
            syclQueue.memcpy(scaleV.data(), deviceTrainingState.scaleV, pointCount * sizeof(Pale::float2));
            syclQueue.memcpy(albedoM.data(), deviceTrainingState.albedoM, pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(albedoV.data(), deviceTrainingState.albedoV, pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(opacityM.data(), deviceTrainingState.opacityM, pointCount * sizeof(float));
            syclQueue.memcpy(opacityV.data(), deviceTrainingState.opacityV, pointCount * sizeof(float));
            syclQueue.memcpy(betaM.data(), deviceTrainingState.betaM, pointCount * sizeof(float));
            syclQueue.memcpy(betaV.data(), deviceTrainingState.betaV, pointCount * sizeof(float));
            syclQueue.memcpy(roughnessM.data(), deviceTrainingState.roughnessM, pointCount * sizeof(float));
            syclQueue.memcpy(roughnessV.data(), deviceTrainingState.roughnessV, pointCount * sizeof(float));
            syclQueue.memcpy(metalnessM.data(), deviceTrainingState.metalnessM, pointCount * sizeof(float));
            syclQueue.memcpy(metalnessV.data(), deviceTrainingState.metalnessV, pointCount * sizeof(float));
            syclQueue.wait_and_throw();
        }

        state["point_count"] = static_cast<std::uint64_t>(pointCount);
        state["step"] = static_cast<std::uint64_t>(deviceTrainingState.step);
        state["position_m"] = makeDeviceAdamFloat3Array(std::move(positionM), pointCount);
        state["position_v"] = makeDeviceAdamFloat3Array(std::move(positionV), pointCount);
        state["rotation_m"] = makeDeviceAdamFloat3Array(std::move(rotationM), pointCount);
        state["rotation_v"] = makeDeviceAdamFloat3Array(std::move(rotationV), pointCount);
        state["scale_m"] = makeDeviceAdamFloat2Array(std::move(scaleM), pointCount);
        state["scale_v"] = makeDeviceAdamFloat2Array(std::move(scaleV), pointCount);
        state["albedo_m"] = makeDeviceAdamFloat3Array(std::move(albedoM), pointCount);
        state["albedo_v"] = makeDeviceAdamFloat3Array(std::move(albedoV), pointCount);
        state["opacity_m"] = makeDeviceAdamFloat1Array(std::move(opacityM), pointCount);
        state["opacity_v"] = makeDeviceAdamFloat1Array(std::move(opacityV), pointCount);
        state["beta_m"] = makeDeviceAdamFloat1Array(std::move(betaM), pointCount);
        state["beta_v"] = makeDeviceAdamFloat1Array(std::move(betaV), pointCount);
        state["roughness_m"] = makeDeviceAdamFloat1Array(std::move(roughnessM), pointCount);
        state["roughness_v"] = makeDeviceAdamFloat1Array(std::move(roughnessV), pointCount);
        state["metalness_m"] = makeDeviceAdamFloat1Array(std::move(metalnessM), pointCount);
        state["metalness_v"] = makeDeviceAdamFloat1Array(std::move(metalnessV), pointCount);
        return state;
    }

    void upload_device_adam_state(const py::dict& state)
    {
        auto syclQueue = deviceSelector->getQueue();
        const std::size_t pointCount =
            static_cast<std::size_t>(get_u64(state, "point_count", 0u));
        const std::uint32_t step =
            static_cast<std::uint32_t>(get_u64(state, "step", 0u));
        // Snapshots from the previous implementation used pure log-space scale moments.
        const bool useLogScale = get_b(state, "use_log_scale", true);

        if (pointCount == 0u)
        {
            freeDeviceTrainingState(syclQueue);
            return;
        }

        if (!sceneGpu.points || sceneGpu.pointCount != pointCount)
        {
            throw std::runtime_error(
                "upload_device_adam_state: state point count does not match current device scene");
        }

        std::vector<Pale::float3> positionM =
            readDeviceAdamFloat3Array(state, "position_m", pointCount);
        std::vector<Pale::float3> positionV =
            readDeviceAdamFloat3Array(state, "position_v", pointCount);
        std::vector<Pale::float3> rotationM =
            readDeviceAdamFloat3Array(state, "rotation_m", pointCount);
        std::vector<Pale::float3> rotationV =
            readDeviceAdamFloat3Array(state, "rotation_v", pointCount);
        std::vector<Pale::float2> scaleM =
            readDeviceAdamFloat2Array(state, "scale_m", pointCount);
        std::vector<Pale::float2> scaleV =
            readDeviceAdamFloat2Array(state, "scale_v", pointCount);
        std::vector<Pale::float3> albedoM =
            readDeviceAdamFloat3Array(state, "albedo_m", pointCount);
        std::vector<Pale::float3> albedoV =
            readDeviceAdamFloat3Array(state, "albedo_v", pointCount);
        std::vector<float> opacityM =
            readDeviceAdamFloat1Array(state, "opacity_m", pointCount);
        std::vector<float> opacityV =
            readDeviceAdamFloat1Array(state, "opacity_v", pointCount);
        std::vector<float> betaM =
            readDeviceAdamFloat1Array(state, "beta_m", pointCount);
        std::vector<float> betaV =
            readDeviceAdamFloat1Array(state, "beta_v", pointCount);
        const auto roughnessM = readDeviceAdamFloat1Array(state, "roughness_m", pointCount, true);
        const auto roughnessV = readDeviceAdamFloat1Array(state, "roughness_v", pointCount, true);
        const auto metalnessM = readDeviceAdamFloat1Array(state, "metalness_m", pointCount, true);
        const auto metalnessV = readDeviceAdamFloat1Array(state, "metalness_v", pointCount, true);

        {
            py::gil_scoped_release release;
            freeDeviceTrainingState(syclQueue);
            ensureDeviceTrainingState(pointCount, syclQueue);
            syclQueue.memcpy(deviceTrainingState.positionM, positionM.data(), pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(deviceTrainingState.positionV, positionV.data(), pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(deviceTrainingState.rotationM, rotationM.data(), pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(deviceTrainingState.rotationV, rotationV.data(), pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(deviceTrainingState.scaleM, scaleM.data(), pointCount * sizeof(Pale::float2));
            syclQueue.memcpy(deviceTrainingState.scaleV, scaleV.data(), pointCount * sizeof(Pale::float2));
            syclQueue.memcpy(deviceTrainingState.albedoM, albedoM.data(), pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(deviceTrainingState.albedoV, albedoV.data(), pointCount * sizeof(Pale::float3));
            syclQueue.memcpy(deviceTrainingState.opacityM, opacityM.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.opacityV, opacityV.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.betaM, betaM.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.betaV, betaV.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.roughnessM, roughnessM.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.roughnessV, roughnessV.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.metalnessM, metalnessM.data(), pointCount * sizeof(float));
            syclQueue.memcpy(deviceTrainingState.metalnessV, metalnessV.data(), pointCount * sizeof(float));
            syclQueue.wait_and_throw();
        }
        deviceTrainingState.step = step;
        deviceTrainingState.useLogScale = useLogScale;
    }

    py::dict get_surface_overlap_stats(const std::vector<std::string>& cameraNames)
    {
        syncPointParametersFromGpuIfDirty();
        // The optimizer addresses the single dynamic cloud by canonical row.
        // Never return instance-flattened scores for a scene with ambiguous rows.
        auto asset = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!asset || asset->points.size() != 1u ||
            asset->points.front().positions.size() != buildProducts.points.size())
            throw std::runtime_error("surface overlap requires one dynamic point geometry");
        std::size_t cloudInstances = 0;
        for (const auto& instance : buildProducts.instances) {
            if (instance.geometryType != Pale::GeometryType::PointCloud) continue;
            ++cloudInstances;
            const auto& range = buildProducts.pointCloudRanges.at(instance.geometryIndex);
            if (range.firstPoint != 0u || range.pointCount != buildProducts.points.size())
                throw std::runtime_error("surface overlap point rows do not match optimizer rows");
        }
        if (cloudInstances != 1u)
            throw std::runtime_error("surface overlap requires one dynamic point cloud instance");
        std::unordered_set<std::string> remaining(cameraNames.begin(), cameraNames.end());
        std::vector<Pale::SurfaceOverlapView> views;
        for (const auto& camera : buildProducts.cameras()) {
            if (cameraNames.empty() || remaining.erase(std::string(camera.name)) != 0u)
                views.push_back(Pale::surfaceOverlapView(camera));
        }
        if (!remaining.empty()) throw std::invalid_argument("surface overlap: unknown camera name");
        if (views.empty()) throw std::invalid_argument("surface overlap requires at least one camera");

        const auto start = std::chrono::steady_clock::now();
        std::vector<std::size_t> offsets;
        const auto footprints = Pale::surfaceOverlapFootprints(buildProducts, offsets);
        const auto scores = Pale::SurfaceOverlap(footprints, Pale::surfaceOverlapSettings(m_settings)).evaluate(views);
        const auto count = static_cast<py::ssize_t>(scores.size());
        py::array_t<float> mean(count), center(count), crowded(count);
        py::array_t<std::uint64_t> observations(count);
        for (py::ssize_t i = 0; i < count; ++i) {
            mean.mutable_data()[i] = scores[i].meanMembers;
            center.mutable_data()[i] = scores[i].centerMembers;
            crowded.mutable_data()[i] = scores[i].crowdedPercent;
            observations.mutable_data()[i] = scores[i].observations;
        }
        py::dict result;
        result["mean_members"] = std::move(mean);
        result["center_members"] = std::move(center);
        result["crowded_percent"] = std::move(crowded);
        result["observations"] = std::move(observations);
        result["elapsed_ms"] = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return result;
    }

    py::array_t<float> get_emitter_amplitudes() {
        syncPointParametersFromGpuIfDirty();
        const auto& points = buildProducts.points;
        const auto count = std::count_if(points.begin(), points.end(), [](const auto& p) { return p.isEmissive(); });
        py::array_t<float> amplitudes({py::ssize_t(count), py::ssize_t(3)});
        auto* out = amplitudes.mutable_data();
        for (const auto& p : points)
            if (p.isEmissive()) for (int k = 0; k < 3; ++k) *out++ = p.emission[k];
        return amplitudes;
    }

    py::dict get_point_parameters()
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager) throw std::runtime_error("get_point_parameters: assetManager is null");
        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr) throw std::runtime_error(
            "get_point_parameters: failed to get PointAsset for dynamic point cloud");
        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty()) throw std::runtime_error(
            "get_point_parameters: PointAsset has no PointGeometry blocks");
        Pale::PointGeometry& pointGeometry = pointAsset.points.front();
        const std::size_t pointCount = pointGeometry.positions.size();
        if (pointGeometry.quat.size() != pointCount || pointGeometry.scales.size() != pointCount || pointGeometry.
            albedos.size() != pointCount || pointGeometry.opacities.size() != pointCount || pointGeometry.betas.size()
            != pointCount || pointGeometry.powers.size() != pointCount)
        {
            throw std::runtime_error("get_point_parameters: PointGeometry size mismatch");
        }
        std::vector<Pale::float3> positionHost(pointCount);
        std::vector<float> rotationHost(pointCount * 4u);
        std::vector<Pale::float2> scaleHost(pointCount);
        std::vector<Pale::float3> albedoHost(pointCount), emissionHost(pointCount);
        std::vector<float> opacityHost(pointCount);
        std::vector<float> betaHost(pointCount);
        std::vector<float> shapeHost(pointCount);
        std::vector<float> roughnessHost(pointCount, Pale::kDefaultSurfelRoughness);
        std::vector<float> metalnessHost(pointCount, Pale::kDefaultSurfelMetalness);
        auto transmissionHost = pointGeometry.transmissions;
        auto diffuseTransmissionHost = pointGeometry.diffuseTransmissions;
        auto iorHost = pointGeometry.indicesOfRefraction;
        transmissionHost.resize(pointCount, 0.f);
        diffuseTransmissionHost.resize(pointCount, 0.f);
        iorHost.resize(pointCount, 1.5f);
        std::vector<float> powerHost(pointCount);
        std::vector<float> densificationOriginHost(pointCount, 0.0f);
        const bool hasPrimitiveAgeMetadata =
            pointGeometry.primitiveAges.size() == pointCount;
        std::vector<float> primitiveAgeHost;
        if (hasPrimitiveAgeMetadata)
        {
            primitiveAgeHost.resize(pointCount, 0.0f);
        }
        for (std::size_t pointIndex = 0; pointIndex < pointCount; ++pointIndex)
        {
            const glm::quat q = normalizeQuaternionOrIdentity(pointGeometry.quat[pointIndex]);
            positionHost[pointIndex] = pointGeometry.positions[pointIndex];
            rotationHost[pointIndex * 4u + 0u] = q.w;
            rotationHost[pointIndex * 4u + 1u] = q.x;
            rotationHost[pointIndex * 4u + 2u] = q.y;
            rotationHost[pointIndex * 4u + 3u] = q.z;
            scaleHost[pointIndex].x() = pointGeometry.scales[pointIndex].x;
            scaleHost[pointIndex].y() = pointGeometry.scales[pointIndex].y;
            albedoHost[pointIndex] = pointGeometry.albedos[pointIndex];
            emissionHost[pointIndex] = pointGeometry.emission.at(pointIndex);
            opacityHost[pointIndex] = pointGeometry.opacities[pointIndex];
            betaHost[pointIndex] = pointGeometry.betas[pointIndex];
            shapeHost[pointIndex] = pointGeometry.shapes.size() == pointCount ? pointGeometry.shapes[pointIndex] : 0.0f;
            if (pointIndex < pointGeometry.roughnesses.size())
                roughnessHost[pointIndex] = pointGeometry.roughnesses[pointIndex];
            if (pointIndex < pointGeometry.metalnesses.size())
                metalnessHost[pointIndex] = pointGeometry.metalnesses[pointIndex];
            powerHost[pointIndex] = pointGeometry.powers[pointIndex];
            if (pointGeometry.densificationOrigins.size() == pointCount)
            {
                densificationOriginHost[pointIndex] = static_cast<float>(
                    pointGeometry.densificationOrigins[pointIndex]);
            }
            if (hasPrimitiveAgeMetadata)
            {
                primitiveAgeHost[pointIndex] = static_cast<float>(
                    pointGeometry.primitiveAges[pointIndex]);
            }
        }
        auto makeFloat3Array = [](std::vector<Pale::float3>& hostVector, std::size_t count) -> py::array
        {
            auto* owner = new std::vector<Pale::float3>(std::move(hostVector));
            std::vector<ssize_t> shape{static_cast<ssize_t>(count), 3};
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(Pale::float3)), static_cast<ssize_t>(sizeof(float))
            };
            return py::array(
                py::buffer_info(owner->data(), sizeof(float), py::format_descriptor<float>::format(), 2, shape,
                                strides), py::capsule(owner, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float3>*>(pointer);
                }));
        };
        auto makeFloat4Array = [](std::vector<float>& hostVector, std::size_t count) -> py::array
        {
            auto* owner = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> shape{static_cast<ssize_t>(count), 4};
            std::vector<ssize_t> strides{static_cast<ssize_t>(4 * sizeof(float)), static_cast<ssize_t>(sizeof(float))};
            return py::array(
                py::buffer_info(owner->data(), sizeof(float), py::format_descriptor<float>::format(), 2, shape,
                                strides), py::capsule(owner, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                }));
        };
        auto makeFloat2Array = [](std::vector<Pale::float2>& hostVector, std::size_t count) -> py::array
        {
            auto* owner = new std::vector<Pale::float2>(std::move(hostVector));
            std::vector<ssize_t> shape{static_cast<ssize_t>(count), 2};
            std::vector<ssize_t> strides{
                static_cast<ssize_t>(sizeof(Pale::float2)), static_cast<ssize_t>(sizeof(float))
            };
            return py::array(
                py::buffer_info(owner->data(), sizeof(float), py::format_descriptor<float>::format(), 2, shape,
                                strides), py::capsule(owner, [](void* pointer)
                {
                    delete static_cast<std::vector<Pale::float2>*>(pointer);
                }));
        };
        auto makeFloat1Array = [](std::vector<float>& hostVector, std::size_t count) -> py::array
        {
            auto* owner = new std::vector<float>(std::move(hostVector));
            std::vector<ssize_t> shape{static_cast<ssize_t>(count)};
            std::vector<ssize_t> strides{static_cast<ssize_t>(sizeof(float))};
            return py::array(
                py::buffer_info(owner->data(), sizeof(float), py::format_descriptor<float>::format(), 1, shape,
                                strides), py::capsule(owner, [](void* pointer)
                {
                    delete static_cast<std::vector<float>*>(pointer);
                }));
        };
        py::dict parameterDictionary;
        parameterDictionary["position"] = makeFloat3Array(positionHost, pointCount);
        parameterDictionary["rotation"] = makeFloat4Array(rotationHost, pointCount);
        parameterDictionary["scale"] = makeFloat2Array(scaleHost, pointCount);
        parameterDictionary["albedo"] = makeFloat3Array(albedoHost, pointCount);
        parameterDictionary["emission"] = makeFloat3Array(emissionHost, pointCount);
        parameterDictionary["opacity"] = makeFloat1Array(opacityHost, pointCount);
        parameterDictionary["beta"] = makeFloat1Array(betaHost, pointCount);
        parameterDictionary["shape"] = makeFloat1Array(shapeHost, pointCount);
        parameterDictionary["roughness"] = makeFloat1Array(roughnessHost, pointCount);
        parameterDictionary["metalness"] = makeFloat1Array(metalnessHost, pointCount);
        parameterDictionary["transmission"] = makeFloat1Array(transmissionHost, pointCount);
        parameterDictionary["diffuse_transmission"] = makeFloat1Array(diffuseTransmissionHost, pointCount);
        parameterDictionary["ior"] = makeFloat1Array(iorHost, pointCount);
        parameterDictionary["power"] = makeFloat1Array(powerHost, pointCount);
        parameterDictionary["densification_origin"] =
            makeFloat1Array(densificationOriginHost, pointCount);
        if (hasPrimitiveAgeMetadata)
        {
            parameterDictionary["primitive_age"] =
                makeFloat1Array(primitiveAgeHost, pointCount);
        }
        return parameterDictionary;
    }


    py::dict get_densification_stats()
    {
        auto queue = deviceSelector->getQueue();
        const auto n = sceneGpu.pointCount;
        std::vector<float> position(n), count(n);
        std::vector<Pale::float3> direction(n);
        try
        {
            py::gil_scoped_release release;
            Pale::ensureDensificationAccumulator(queue, densificationAccumulator, n);
            if (n)
            {
                queue.memcpy(position.data(), densificationAccumulator.positionSum, n * sizeof(float));
                queue.memcpy(count.data(), densificationAccumulator.positionCount, n * sizeof(float));
                queue.memcpy(direction.data(), densificationAccumulator.directionSum, n * sizeof(Pale::float3));
            }
            queue.wait_and_throw();
        }
        catch (...) { queue.wait(); throw; }
        py::dict result;
        result["position_sum"] = makeDeviceAdamFloat1Array(std::move(position), n);
        result["position_count"] = makeDeviceAdamFloat1Array(std::move(count), n);
        result["direction_sum"] = makeDeviceAdamFloat3Array(std::move(direction), n);
        return result;
    }

    py::array_t<float> get_densification_camera_sums()
    {
        const auto n = sceneGpu.pointCount;
        const auto cameras = buildProducts.cameras().size();
        py::array_t<float> result({static_cast<ssize_t>(n), static_cast<ssize_t>(cameras)});
        auto* data = result.mutable_data();
        const size_t size = result.size();
        py::gil_scoped_release release;
        auto queue = deviceSelector->getQueue();
        Pale::ensureDensificationAccumulator(queue, densificationAccumulator, n);
        if (size && densificationAccumulator.cameraSum) {
            if (densificationAccumulator.cameraCount != cameras)
                throw std::runtime_error("Camera slots changed within a densification window");
            queue.memcpy(data, densificationAccumulator.cameraSum, size * sizeof(float)).wait_and_throw();
        } else if (size) {
            std::fill_n(data, size, 0.0f);
        }
        return result;
    }

    void reset_densification_stats()
    {
        auto queue = deviceSelector->getQueue();
        py::gil_scoped_release release;
        Pale::ensureDensificationAccumulator(queue, densificationAccumulator, sceneGpu.pointCount);
        Pale::resetDensificationAccumulator(queue, densificationAccumulator);
    }

    void upload_densification_stats(const py::dict& state)
    {
        const auto n = sceneGpu.pointCount;
        auto readScalar = [&](const char* key) {
            if (!state.contains(key)) throw std::invalid_argument(std::string("Missing densification statistic: ") + key);
            auto array = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(state[key]);
            if (!array || array.size() != n || (array.ndim() != 1 &&
                !(array.ndim() == 2 && array.shape(1) == 1)))
                throw std::invalid_argument(std::string("Invalid densification statistic shape: ") + key);
            std::vector<float> result(n);
            if (n) std::copy_n(array.data(), n, result.data());
            for (float x : result)
                if (!std::isfinite(x) || x < 0.0f)
                    throw std::invalid_argument(std::string("Invalid densification statistic value: ") + key);
            return result;
        };
        py::array_t<float, py::array::c_style | py::array::forcecast> cameraScores;
        const auto cameras = buildProducts.cameras().size();
        const bool hasCameraScores = state.contains("camera_sum");
        if (hasCameraScores) {
            cameraScores = decltype(cameraScores)::ensure(state["camera_sum"]);
            if (!cameraScores || cameraScores.ndim() != 2 || cameraScores.shape(0) != n ||
                cameraScores.shape(1) != static_cast<ssize_t>(cameras))
                throw std::invalid_argument("Invalid densification camera_sum shape");
            for (ssize_t i = 0; i < cameraScores.size(); ++i)
                if (!std::isfinite(cameraScores.data()[i]) || cameraScores.data()[i] < 0.0f)
                    throw std::invalid_argument("Invalid densification camera_sum value");
        }
        auto position = readScalar("position_sum");
        auto count = readScalar("position_count");
        auto direction = readDeviceAdamFloat3Array(state, "direction_sum", n);
        for (const auto& d : direction)
            if (!std::isfinite(d.x()) || !std::isfinite(d.y()) || !std::isfinite(d.z()))
                throw std::invalid_argument("Invalid densification direction");
        auto queue = deviceSelector->getQueue();
        try
        {
            py::gil_scoped_release release;
            Pale::ensureDensificationAccumulator(queue, densificationAccumulator, n);
            if (n)
            {
                if (hasCameraScores && cameras) {
                    Pale::ensureDensificationCameraSums(queue, densificationAccumulator, cameras);
                    queue.memcpy(densificationAccumulator.cameraSum, cameraScores.data(),
                                 n * cameras * sizeof(float));
                } else if (densificationAccumulator.cameraSum) {
                    queue.fill(densificationAccumulator.cameraSum, 0.0f, n * cameras);
                }
                queue.memcpy(densificationAccumulator.positionSum, position.data(), n * sizeof(float));
                queue.memcpy(densificationAccumulator.positionCount, count.data(), n * sizeof(float));
                queue.memcpy(densificationAccumulator.directionSum, direction.data(), n * sizeof(Pale::float3));
            }
            queue.wait_and_throw();
        }
        catch (...) { queue.wait(); throw; }
    }

    void accumulateDensificationStats(sycl::queue queue, const RgbLossOptions& options)
    {
        if (!options.accumulateDensification || sceneGpu.pointCount == 0u) return;
        Pale::ensureDensificationAccumulator(queue, densificationAccumulator, sceneGpu.pointCount);
        if (options.trackDensificationCameras)
            Pale::ensureDensificationCameraSums(queue, densificationAccumulator, gradients.cameraSlotCount);
        Pale::launchAccumulateDensificationStatistics(queue, densificationAccumulator,
            sceneGpu.points, gradients, nullptr, options.downweightNormal, options.densificationImageSpace,
            options.trackDensificationCameras);
    }

    py::dict get_primal_activity_stats()
    {
        const std::size_t pointCount = primalActivityStats.numPoints;
        py::array_t<std::uint32_t> cameraSurfaceHitCount(pointCount);
        py::array_t<std::uint32_t> shadowOccluderHitCount(pointCount);
        py::array_t<float> cameraSurfaceScore(pointCount);
        py::array_t<float> shadowOccluderScore(pointCount);

        if (pointCount > 0u)
        {
            if (!primalActivityStats.cameraSurfaceHitCount ||
                !primalActivityStats.shadowOccluderHitCount ||
                !primalActivityStats.cameraSurfaceScore ||
                !primalActivityStats.shadowOccluderScore)
            {
                throw std::runtime_error(
                    "get_primal_activity_stats: buffers are incomplete");
            }
            auto syclQueue = deviceSelector->getQueue();
            {
                py::gil_scoped_release release;
                syclQueue.memcpy(
                    cameraSurfaceHitCount.mutable_data(),
                    primalActivityStats.cameraSurfaceHitCount,
                    pointCount * sizeof(std::uint32_t));
                syclQueue.memcpy(
                    shadowOccluderHitCount.mutable_data(),
                    primalActivityStats.shadowOccluderHitCount,
                    pointCount * sizeof(std::uint32_t));
                syclQueue.memcpy(
                    cameraSurfaceScore.mutable_data(),
                    primalActivityStats.cameraSurfaceScore,
                    pointCount * sizeof(float));
                syclQueue.memcpy(
                    shadowOccluderScore.mutable_data(),
                    primalActivityStats.shadowOccluderScore,
                    pointCount * sizeof(float));
                syclQueue.wait_and_throw();
            }
        }

        py::dict result;
        result["camera_surface_hit_count"] = std::move(cameraSurfaceHitCount);
        result["shadow_occluder_hit_count"] = std::move(shadowOccluderHitCount);
        result["camera_surface_score"] = std::move(cameraSurfaceScore);
        result["shadow_occluder_score"] = std::move(shadowOccluderScore);
        return result;
    }


    static std::vector<glm::vec3> readEmission(const py::dict& parameters, std::size_t count) {
        if (!parameters.contains("emission")) return {};
        const auto array = parameters["emission"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        if (array.ndim() != 2 || array.shape(0) != ssize_t(count) || array.shape(1) != 3)
            throw std::invalid_argument("emission must have shape (N,3)");
        std::vector<glm::vec3> result(count);
        for (std::size_t i = 0; i < count; ++i) {
            for (int k = 0; k < 3; ++k) {
                const float v = array.data()[3*i+k];
                if (!std::isfinite(v) || v < 0) throw std::invalid_argument("Invalid emitter amplitude");
                result[i][k] = v;
            }
        }
        return result;
    }

    static std::vector<float> readOptionalSurfelMaterial(
        const py::dict& parameters, const char* key, std::size_t pointCount,
        float minimum = 0.f, float maximum = 1.f)
    {
        if (!parameters.contains(key)) return {};
        const auto array = parameters[key].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        const auto info = array.request();
        if ((info.ndim != 1 && (info.ndim != 2 || info.shape[1] != 1)) ||
            info.shape[0] != static_cast<ssize_t>(pointCount))
        {
            throw std::invalid_argument(std::string(key) + " must have shape (N,) or (N,1)");
        }
        const float* values = array.data();
        if (!std::all_of(values, values + pointCount, [=](float value) {
                return std::isfinite(value) && value >= minimum && value <= maximum;
            }))
        {
            throw std::invalid_argument(std::string(key) + " is outside its finite material range");
        }
        return {values, values + pointCount};
    }

    void apply_point_optimization(const py::dict& parameterDictionary)
    {
        if (!parameterDictionary.contains("position")) return;
        syncPointParametersFromGpuIfDirty();
        if (!parameterDictionary.contains("rotation")) throw std::runtime_error(
            "apply_point_optimization: expected key 'rotation' with shape (N,4)");
        py::array positionArray = parameterDictionary["position"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        py::buffer_info positionInfo = positionArray.request();
        if (positionInfo.ndim != 2 || positionInfo.shape[1] != 3) throw std::runtime_error(
            "Expected 'position' to have shape (N,3)");
        const std::size_t pointCount = static_cast<std::size_t>(positionInfo.shape[0]);
        const std::size_t currentPointCount = buildProducts.points.size();
        if (pointCount == 0) return;
        if (pointCount != currentPointCount)
        {
            Pale::Log::PA_ERROR(
                "apply_point_optimization: incoming point count {} does not match current buildProducts.points size {}. This function does not handle topology changes.",
                pointCount, currentPointCount);
            throw std::runtime_error(
                "apply_point_optimization expects consistent point count; use densification API for adding/removing points.");
        }
        if (deviceTrainingState.pointCount != 0u && deviceTrainingState.pointCount != pointCount)
        {
            freeDeviceTrainingState(deviceSelector->getQueue());
        }
        auto requireArray = [&](const char* key) -> py::array
        {
            if (!parameterDictionary.contains(key)) throw std::runtime_error(
                "apply_point_optimization: missing key: " + std::string(key));
            return parameterDictionary[key].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        };
        auto checkMatrix = [&](const py::buffer_info& info, const char* key, std::size_t dim)
        {
            if (info.ndim != 2 || info.shape[0] != static_cast<ssize_t>(pointCount) || info.shape[1] != static_cast<
                ssize_t>(dim)) throw std::runtime_error(
                std::string("Expected '") + key + "' to have shape (N," + std::to_string(dim) + ")");
            if (info.itemsize != sizeof(float)) throw std::runtime_error(
                std::string("Expected '") + key + "' to be float32");
        };
        auto checkVector = [&](const py::buffer_info& info, const char* key)
        {
            if (info.ndim != 1 || info.shape[0] != static_cast<ssize_t>(pointCount)) throw std::runtime_error(
                std::string("Expected '") + key + "' to have shape (N,)");
            if (info.itemsize != sizeof(float)) throw std::runtime_error(
                std::string("Expected '") + key + "' to be float32");
        };
        py::array rotationArray = requireArray("rotation");
        py::array scaleArray = requireArray("scale");
        py::array albedoArray = requireArray("albedo");
        py::array opacityArray = requireArray("opacity");
        py::array betaArray = requireArray("beta");
        py::array powerArray = requireArray("power");
        py::buffer_info rotationInfo = rotationArray.request();
        py::buffer_info scaleInfo = scaleArray.request();
        py::buffer_info albedoInfo = albedoArray.request();
        py::buffer_info opacityInfo = opacityArray.request();
        py::buffer_info betaInfo = betaArray.request();
        py::buffer_info powerInfo = powerArray.request();
        checkMatrix(positionInfo, "position", 3);
        checkMatrix(rotationInfo, "rotation", 4);
        checkMatrix(scaleInfo, "scale", 2);
        checkMatrix(albedoInfo, "albedo", 3);
        checkVector(opacityInfo, "opacity");
        checkVector(betaInfo, "beta");
        checkVector(powerInfo, "power");
        const auto emission = readEmission(parameterDictionary, pointCount);
        bool emitterListChanged = false;
        auto roughnesses = readOptionalSurfelMaterial(parameterDictionary, "roughness", pointCount);
        auto metalnesses = readOptionalSurfelMaterial(parameterDictionary, "metalness", pointCount);
        auto transmissions = readOptionalSurfelMaterial(parameterDictionary, "transmission", pointCount);
        auto diffuseTransmissions = readOptionalSurfelMaterial(parameterDictionary, "diffuse_transmission", pointCount);
        auto iors = readOptionalSurfelMaterial(parameterDictionary, "ior", pointCount, 1.f, 4.f);
        const float* positionData = static_cast<const float*>(positionInfo.ptr);
        const float* rotationData = static_cast<const float*>(rotationInfo.ptr);
        const float* scaleData = static_cast<const float*>(scaleInfo.ptr);
        const float* albedoData = static_cast<const float*>(albedoInfo.ptr);
        const float* opacityData = static_cast<const float*>(opacityInfo.ptr);
        const float* betaData = static_cast<const float*>(betaInfo.ptr);
        const float* powerData = static_cast<const float*>(powerInfo.ptr);
        for (std::size_t i = 0; i < pointCount; ++i)
        {
            const std::size_t i3 = i * 3u;
            const std::size_t i4 = i * 4u;
            const std::size_t i2 = i * 2u;
            Pale::Point& point = buildProducts.points[i];
            point.position = glm::vec3(positionData[i3 + 0u], positionData[i3 + 1u], positionData[i3 + 2u]);
            const glm::quat q = normalizeQuaternionOrIdentity(
                glm::quat(rotationData[i4 + 0u], rotationData[i4 + 1u], rotationData[i4 + 2u], rotationData[i4 + 3u]));
            frameFromQuaternion(q, point.tanU, point.tanV);
            point.scale.x() = scaleData[i2 + 0u];
            point.scale.y() = scaleData[i2 + 1u];
            point.albedo = glm::vec3(albedoData[i3 + 0u], albedoData[i3 + 1u], albedoData[i3 + 2u]);
            point.opacity = opacityData[i];
            point.beta = betaData[i];
            const bool wasEmitter = point.isEmissive();
            if (!emission.empty()) point.emission = emission[i];
            else if (!wasEmitter && powerData[i] > 0) {
                point.emission = point.albedo * Pale::spectrum::legacyRadiance(powerData[i], point.scale.x(), point.scale.y(), point.beta);
            } else if (powerData[i] <= 0) point.emission = Pale::float3{0.f};
            point.emitter = powerData[i] > 0 || !(point.emission == Pale::float3{0.f});
            emitterListChanged |= wasEmitter != point.isEmissive();
            if (!roughnesses.empty()) point.roughness = roughnesses[i];
            if (!metalnesses.empty()) point.metalness = metalnesses[i];
            if (!transmissions.empty()) point.alpha_t = transmissions[i];
            if (!diffuseTransmissions.empty()) point.diffuseTransmission = diffuseTransmissions[i];
            if (!iors.empty()) point.ior = iors[i];
        }
        if (!assetManager)
        {
            Pale::Log::PA_WARN("apply_point_optimization: assetManager is null, skipping asset point cloud update.");
        }
        else
        {
            auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
            if (!pointAssetSharedPtr)
            {
                Pale::Log::PA_ERROR("apply_point_optimization: failed to get PointAsset for handle {}",
                                    std::string(pointCloudAssetHandle));
            }
            else if (!pointAssetSharedPtr->points.empty())
            {
                Pale::PointGeometry& pointGeometry = pointAssetSharedPtr->points.front();
                if (pointGeometry.positions.size() != pointCount || pointGeometry.quat.size() != pointCount ||
                    pointGeometry.scales.size() != pointCount || pointGeometry.albedos.size() != pointCount ||
                    pointGeometry.betas.size() != pointCount || pointGeometry.opacities.size() != pointCount ||
                    pointGeometry.powers.size() != pointCount)
                {
                    throw std::runtime_error("apply_point_optimization: PointGeometry size mismatch");
                }
                if (!roughnesses.empty()) pointGeometry.roughnesses = std::move(roughnesses);
                if (!metalnesses.empty()) pointGeometry.metalnesses = std::move(metalnesses);
                if (!transmissions.empty()) pointGeometry.transmissions = std::move(transmissions);
                if (!diffuseTransmissions.empty()) pointGeometry.diffuseTransmissions = std::move(diffuseTransmissions);
                if (!iors.empty()) pointGeometry.indicesOfRefraction = std::move(iors);
                for (std::size_t i = 0; i < pointCount; ++i)
                {
                    const std::size_t i3 = i * 3u;
                    const std::size_t i4 = i * 4u;
                    const std::size_t i2 = i * 2u;
                    pointGeometry.positions[i] = glm::vec3(positionData[i3 + 0u], positionData[i3 + 1u],
                                                           positionData[i3 + 2u]);
                    pointGeometry.quat[i] = normalizeQuaternionOrIdentity(glm::quat(
                        rotationData[i4 + 0u], rotationData[i4 + 1u], rotationData[i4 + 2u], rotationData[i4 + 3u]));
                    pointGeometry.scales[i] = glm::vec2(scaleData[i2 + 0u], scaleData[i2 + 1u]);
                    pointGeometry.albedos[i] = glm::vec3(albedoData[i3 + 0u], albedoData[i3 + 1u], albedoData[i3 + 2u]);
                    pointGeometry.opacities[i] = opacityData[i];
                    pointGeometry.betas[i] = betaData[i];
                    pointGeometry.powers[i] = buildProducts.points[i].isEmissive();
                    const auto& e = buildProducts.points[i].emission;
                    pointGeometry.emission[i] = glm::vec3(e.x(), e.y(), e.z());
                }
            }
        }
        if (emitterListChanged) {
            devicePointParametersDirty = false;
            rebuildSceneAcceleration(false);
            return;
        }
        auto queue = deviceSelector->getQueue();
        Pale::SceneUpload::upload(buildProducts, sceneGpu, queue);
        // The upload retains the tree topology and its previous node bounds.
        // Refit before the next forward or replay ray uses the moved surfels.
        launchPointBvhRefitKernel(queue);
        queue.wait_and_throw();
        sceneGpu.profileCounters = gpuCounterProfilingEnabled ? deviceProfilingCounters : nullptr;
        pathTracer->setScene(sceneGpu, buildProducts);
        devicePointParametersDirty = false;
    }

    void rebuild_bvh()
    {
        rebuildSceneAcceleration(false);
    }

    void rebuildSceneAcceleration(bool reloadGeometryFromAssets)
    {
        syncPointParametersFromGpuIfDirty();
        freePointBvhRefitPlan(deviceSelector->getQueue());
        const std::size_t previousDeviceOptimizerPointCount = deviceTrainingState.pointCount;
        Pale::AssetAccessFromManager assetAccessor(*assetManager);
        if (reloadGeometryFromAssets) {
            buildProducts = Pale::SceneBuild::build(scene, assetAccessor, Pale::SceneBuild::BuildOptions());
        } else {
            // A BVH-only rebuild must preserve the exact optimized tangent frame.
            Pale::SceneBuild::rebuildBVHs(scene, assetAccessor, buildProducts, Pale::SceneBuild::BuildOptions());
        }
        Pale::SceneUpload::uploadOrReallocate(buildProducts, sceneGpu, deviceSelector->getQueue());
        sceneGpu.profileCounters = gpuCounterProfilingEnabled ? deviceProfilingCounters : nullptr;
        if (previousDeviceOptimizerPointCount != 0u &&
            previousDeviceOptimizerPointCount != buildProducts.points.size())
        {
            freeDeviceTrainingState(deviceSelector->getQueue());
        }
        Pale::freeGradientsForScene(deviceSelector->getQueue(), gradients);
        Pale::freeGradientsForScene(deviceSelector->getQueue(), depthDistortionGradients);
        Pale::freeGradientsForScene(deviceSelector->getQueue(), normalConsistencyGradients);
        Pale::freeGradientsForScene(deviceSelector->getQueue(), intraSlabDepthGradients);

        auto densityQueue = deviceSelector->getQueue();
        Pale::freeDensificationAccumulator(densityQueue, densificationAccumulator);
        Pale::freePrimalActivityStats(
            deviceSelector->getQueue(), primalActivityStats);
        Pale::freeDebugImagesForScene(deviceSelector->getQueue(), debugImages.data(), debugImages.size());
        debugImages.clear();
        debugImages.resize(sensorsForward.size());
        // Backward buffers are allocated on first use, including after a topology change.
        if (primalActivityTrackingEnabled)
        {
            primalActivityStats = Pale::makePrimalActivityStatsForScene(
                deviceSelector->getQueue(), buildProducts);
        }
        pathTracer->setScene(sceneGpu, buildProducts);

        pathTracer->setPrimalActivityStats(
            primalActivityTrackingEnabled ? &primalActivityStats : nullptr);
        devicePointParametersDirty = false;
    }

    void remove_points(const py::dict& parameterDictionary)
    {
        syncPointParametersFromGpuIfDirty();
        // -----------------------------------------------------------------
        // 0) Check required input
        // -----------------------------------------------------------------
        if (!parameterDictionary.contains("indices"))
        {
            throw std::runtime_error("remove_points: expected key 'indices' (1D int32 / int64 array)");
        }

        py::array indicesArray = parameterDictionary["indices"].cast<py::array>();
        py::buffer_info indicesInfo = indicesArray.request();

        if (indicesInfo.ndim != 1)
        {
            throw std::runtime_error("remove_points: 'indices' must be a 1D array");
        }

        const std::size_t removeCount = static_cast<std::size_t>(indicesInfo.shape[0]);
        if (removeCount == 0)
        {
            Pale::Log::PA_INFO("remove_points: no indices provided, nothing to remove.");
            return;
        }

        const void* indicesVoidPointer = indicesInfo.ptr;
        const bool indicesAreInt64 = (indicesInfo.itemsize == sizeof(std::int64_t));
        const bool indicesAreInt32 = (indicesInfo.itemsize == sizeof(std::int32_t));
        if (!indicesAreInt32 && !indicesAreInt64)
        {
            throw std::runtime_error("remove_points: 'indices' must have dtype int32 or int64");
        }

        // -----------------------------------------------------------------
        // 1) Get point cloud asset
        // -----------------------------------------------------------------
        if (!assetManager)
        {
            throw std::runtime_error("remove_points: assetManager is null");
        }

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error("remove_points: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("remove_points: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();
        const std::size_t currentPointCount = pointGeometry.positions.size();

        if (currentPointCount == 0)
        {
            Pale::Log::PA_INFO("remove_points: current point cloud is empty, nothing to remove.");
            return;
        }

        // -----------------------------------------------------------------
        // 2) Build keep-mask from indices to remove
        // -----------------------------------------------------------------
        std::vector<char> keepMask(currentPointCount, 1);

        auto markIndexForRemoval = [&](std::size_t removalIndex)
        {
            if (removalIndex >= currentPointCount)
            {
                throw std::out_of_range("remove_points: index out of range");
            }
            keepMask[removalIndex] = 0;
        };

        if (indicesAreInt64)
        {
            const auto* indexData = static_cast<const std::int64_t*>(indicesVoidPointer);
            for (std::size_t removeIndex = 0; removeIndex < removeCount; ++removeIndex)
            {
                const std::int64_t value = indexData[removeIndex];
                if (value < 0)
                {
                    throw std::out_of_range("remove_points: negative index is not allowed");
                }
                markIndexForRemoval(static_cast<std::size_t>(value));
            }
        }
        else
        {
            const auto* indexData = static_cast<const std::int32_t*>(indicesVoidPointer);
            for (std::size_t removeIndex = 0; removeIndex < removeCount; ++removeIndex)
            {
                const std::int32_t value = indexData[removeIndex];
                if (value < 0)
                {
                    throw std::out_of_range("remove_points: negative index is not allowed");
                }
                markIndexForRemoval(static_cast<std::size_t>(value));
            }
        }

        std::size_t newPointCount = 0;
        for (char keepFlag : keepMask)
        {
            if (keepFlag)
            {
                ++newPointCount;
            }
        }

        if (newPointCount == 0)
        {
            Pale::Log::PA_WARN(
                "remove_points: all points would be removed ({} total). "
                "Proceeding, but make sure your pipeline handles the empty case.",
                currentPointCount
            );
        }

        // -----------------------------------------------------------------
        // 3) Filter all attribute arrays in PointGeometry
        // -----------------------------------------------------------------
        auto filterVectorInPlace = [&](auto& vectorAttribute)
        {
            using AttributeType = typename std::decay_t<decltype(vectorAttribute)>::value_type;
            std::vector<AttributeType> filteredVector;
            filteredVector.reserve(newPointCount);

            for (std::size_t pointIndex = 0; pointIndex < currentPointCount; ++pointIndex)
            {
                if (keepMask[pointIndex])
                {
                    filteredVector.push_back(vectorAttribute[pointIndex]);
                }
            }

            vectorAttribute.swap(filteredVector);
        };

        filterVectorInPlace(pointGeometry.positions);
        filterVectorInPlace(pointGeometry.quat);
        filterVectorInPlace(pointGeometry.scales);
        filterVectorInPlace(pointGeometry.albedos);
        pointGeometry.roughnesses.resize(currentPointCount, Pale::kDefaultSurfelRoughness);
        pointGeometry.metalnesses.resize(currentPointCount, Pale::kDefaultSurfelMetalness);
        filterVectorInPlace(pointGeometry.roughnesses);
        filterVectorInPlace(pointGeometry.metalnesses);
        if (!pointGeometry.transmissions.empty()) filterVectorInPlace(pointGeometry.transmissions);
        if (!pointGeometry.diffuseTransmissions.empty()) filterVectorInPlace(pointGeometry.diffuseTransmissions);
        if (!pointGeometry.indicesOfRefraction.empty()) filterVectorInPlace(pointGeometry.indicesOfRefraction);
        filterVectorInPlace(pointGeometry.opacities);
        filterVectorInPlace(pointGeometry.shapes);
        filterVectorInPlace(pointGeometry.betas);
        filterVectorInPlace(pointGeometry.powers);
        filterVectorInPlace(pointGeometry.emission);
        if (pointGeometry.densificationOrigins.size() == currentPointCount)
        {
            filterVectorInPlace(pointGeometry.densificationOrigins);
        }
        if (pointGeometry.primitiveAges.size() == currentPointCount)
        {
            filterVectorInPlace(pointGeometry.primitiveAges);
        }

        Pale::Log::PA_INFO(
            "remove_points: removed {} points, new point count = {}",
            currentPointCount - newPointCount,
            newPointCount
        );

        // -----------------------------------------------------------------
        // 4) Rebuild BVH and GPU buffers from updated asset (renderer is ground truth)
        // -----------------------------------------------------------------
        rebuildSceneAcceleration(true);
    }

    void add_new_points(const py::dict& parameterDictionary)
    {
        syncPointParametersFromGpuIfDirty();
        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr) throw std::runtime_error(
            "add_new_points: failed to get PointAsset for dynamic point cloud");
        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty()) throw std::runtime_error(
            "add_new_points: PointAsset has no PointGeometry blocks");
        Pale::PointGeometry& pointGeometry = pointAsset.points.front();
        if (!parameterDictionary.contains("new"))
        {
            Pale::Log::PA_INFO("add_new_points: no 'new' block provided, nothing to append.");
            return;
        }
        py::dict newDict = parameterDictionary["new"].cast<py::dict>();
        auto getFloatArray = [&](const char* key) -> py::array_t<float, py::array::c_style | py::array::forcecast>
        {
            if (!newDict.contains(key)) throw std::runtime_error(
                std::string("add_new_points: missing key 'new.") + key + "'");
            return newDict[key].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        };
        auto getOptionalFloatArray = [&](
            const char* key) -> std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>>
        {
            if (!newDict.contains(key)) return std::nullopt;
            return newDict[key].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        };
        py::array_t<float, py::array::c_style | py::array::forcecast> positionArray = getFloatArray("position");
        py::array_t<float, py::array::c_style | py::array::forcecast> rotationArray = getFloatArray("rotation");
        py::array_t<float, py::array::c_style | py::array::forcecast> scaleArray = getFloatArray("scale");
        py::array_t<float, py::array::c_style | py::array::forcecast> albedoArray = getFloatArray("albedo");
        py::array_t<float, py::array::c_style | py::array::forcecast> opacityArray = getFloatArray("opacity");
        py::array_t<float, py::array::c_style | py::array::forcecast> betaArray = getFloatArray("beta");
        std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>> powerArrayOpt =
            getOptionalFloatArray("power");
        py::buffer_info positionInfo = positionArray.request();
        py::buffer_info rotationInfo = rotationArray.request();
        py::buffer_info scaleInfo = scaleArray.request();
        py::buffer_info albedoInfo = albedoArray.request();
        py::buffer_info opacityInfo = opacityArray.request();
        py::buffer_info betaInfo = betaArray.request();
        auto checkMatrixShape = [](const py::buffer_info& bufferInfo, std::size_t expectedCount,
                                   std::size_t expectedDim, const char* name)
        {
            if (bufferInfo.ndim != 2 || bufferInfo.shape[0] != static_cast<ssize_t>(expectedCount) || bufferInfo.shape[
                1] != static_cast<ssize_t>(expectedDim)) throw std::runtime_error(
                std::string("add_new_points: 'new.") + name + "' must have shape (N," + std::to_string(expectedDim) +
                ")");
            if (bufferInfo.itemsize != sizeof(float)) throw std::runtime_error(
                std::string("add_new_points: 'new.") + name + "' must be float32");
        };
        auto checkVectorShape = [](const py::buffer_info& bufferInfo, std::size_t expectedCount, const char* name)
        {
            const bool validShape = (bufferInfo.ndim == 1 && bufferInfo.shape[0] == static_cast<ssize_t>(expectedCount))
                || (bufferInfo.ndim == 2 && bufferInfo.shape[0] == static_cast<ssize_t>(expectedCount) && bufferInfo.
                    shape[1] == 1);
            if (!validShape) throw std::runtime_error(
                std::string("add_new_points: 'new.") + name + "' must have shape (N,) or (N,1)");
            if (bufferInfo.itemsize != sizeof(float)) throw std::runtime_error(
                std::string("add_new_points: 'new.") + name + "' must be float32");
        };
        if (positionInfo.ndim != 2 || positionInfo.shape[1] != 3) throw std::runtime_error(
            "add_new_points: 'new.position' must have shape (N,3)");
        if (positionInfo.itemsize != sizeof(float)) throw std::runtime_error(
            "add_new_points: 'new.position' must be float32");
        const std::size_t newPointCount = static_cast<std::size_t>(positionInfo.shape[0]);
        if (newPointCount == 0)
        {
            Pale::Log::PA_INFO("add_new_points: 'new' block has zero points, nothing to append.");
            return;
        }
        checkMatrixShape(rotationInfo, newPointCount, 4, "rotation");
        checkMatrixShape(scaleInfo, newPointCount, 2, "scale");
        checkMatrixShape(albedoInfo, newPointCount, 3, "albedo");
        checkVectorShape(opacityInfo, newPointCount, "opacity");
        checkVectorShape(betaInfo, newPointCount, "beta");
        const auto emission = readEmission(newDict, newPointCount);
        auto roughnesses = readOptionalSurfelMaterial(newDict, "roughness", newPointCount);
        auto metalnesses = readOptionalSurfelMaterial(newDict, "metalness", newPointCount);
        const auto transmissions = readOptionalSurfelMaterial(newDict, "transmission", newPointCount);
        const auto diffuseTransmissions = readOptionalSurfelMaterial(newDict, "diffuse_transmission", newPointCount);
        const auto iors = readOptionalSurfelMaterial(newDict, "ior", newPointCount, 1.f, 4.f);
        roughnesses.resize(newPointCount, Pale::kDefaultSurfelRoughness);
        metalnesses.resize(newPointCount, Pale::kDefaultSurfelMetalness);
        py::buffer_info powerInfo{};
        bool hasPower = false;
        if (powerArrayOpt.has_value())
        {
            powerInfo = powerArrayOpt.value().request();
            checkVectorShape(powerInfo, newPointCount, "power");
            hasPower = true;
        }
        const float* positionData = static_cast<const float*>(positionInfo.ptr);
        const float* rotationData = static_cast<const float*>(rotationInfo.ptr);
        const float* scaleData = static_cast<const float*>(scaleInfo.ptr);
        const float* albedoData = static_cast<const float*>(albedoInfo.ptr);
        const float* opacityData = static_cast<const float*>(opacityInfo.ptr);
        const float* betaData = static_cast<const float*>(betaInfo.ptr);
        const float* powerData = hasPower ? static_cast<const float*>(powerInfo.ptr) : nullptr;
        const std::size_t currentPointCount = pointGeometry.positions.size();
        const std::size_t newTotalPointCount = currentPointCount + newPointCount;
        pointGeometry.transmissions.resize(currentPointCount, 0.f);
        pointGeometry.diffuseTransmissions.resize(currentPointCount, 0.f);
        pointGeometry.indicesOfRefraction.resize(currentPointCount, 1.5f);
        auto reserveAttribute = [newTotalPointCount](auto& vectorAttribute)
        {
            vectorAttribute.reserve(newTotalPointCount);
        };
        reserveAttribute(pointGeometry.positions);
        reserveAttribute(pointGeometry.quat);
        reserveAttribute(pointGeometry.scales);
        reserveAttribute(pointGeometry.albedos);
        reserveAttribute(pointGeometry.roughnesses);
        reserveAttribute(pointGeometry.metalnesses);
        reserveAttribute(pointGeometry.opacities);
        reserveAttribute(pointGeometry.shapes);
        reserveAttribute(pointGeometry.betas);
        reserveAttribute(pointGeometry.powers);
        reserveAttribute(pointGeometry.emission);
        pointGeometry.roughnesses.resize(currentPointCount, Pale::kDefaultSurfelRoughness);
        pointGeometry.metalnesses.resize(currentPointCount, Pale::kDefaultSurfelMetalness);
        if (!pointGeometry.densificationOrigins.empty())
        {
            reserveAttribute(pointGeometry.densificationOrigins);
        }
        if (!pointGeometry.primitiveAges.empty())
        {
            reserveAttribute(pointGeometry.primitiveAges);
        }
        for (std::size_t pointIndex = 0; pointIndex < newPointCount; ++pointIndex)
        {
            const std::size_t i3 = pointIndex * 3u;
            const std::size_t i4 = pointIndex * 4u;
            const std::size_t i2 = pointIndex * 2u;
            pointGeometry.positions.push_back(glm::vec3(positionData[i3 + 0u], positionData[i3 + 1u],
                                                        positionData[i3 + 2u]));
            pointGeometry.quat.push_back(normalizeQuaternionOrIdentity(
                glm::quat(rotationData[i4 + 0u], rotationData[i4 + 1u], rotationData[i4 + 2u], rotationData[i4 + 3u])));
            pointGeometry.scales.push_back(glm::vec2(scaleData[i2 + 0u], scaleData[i2 + 1u]));
            pointGeometry.albedos.push_back(glm::vec3(albedoData[i3 + 0u], albedoData[i3 + 1u], albedoData[i3 + 2u]));
            pointGeometry.roughnesses.push_back(roughnesses[pointIndex]);
            pointGeometry.metalnesses.push_back(metalnesses[pointIndex]);
            pointGeometry.transmissions.push_back(transmissions.empty() ? 0.f : transmissions[pointIndex]);
            pointGeometry.diffuseTransmissions.push_back(diffuseTransmissions.empty() ? 0.f : diffuseTransmissions[pointIndex]);
            pointGeometry.indicesOfRefraction.push_back(iors.empty() ? 1.5f : iors[pointIndex]);
            pointGeometry.opacities.push_back(opacityData[pointIndex]);
            pointGeometry.betas.push_back(betaData[pointIndex]);
            const float power = hasPower ? powerData[pointIndex] : 0.f;
            const auto amplitudes = emission.empty()
                ? pointGeometry.albedos.back() * Pale::spectrum::legacyRadiance(power, scaleData[i2], scaleData[i2+1], betaData[pointIndex])
                : emission[pointIndex];
            pointGeometry.emission.push_back(amplitudes);
            pointGeometry.powers.push_back(power > 0 || amplitudes != glm::vec3(0.f) ? 1.f : 0.f);
            pointGeometry.shapes.push_back(0.0f);
            if (!pointGeometry.densificationOrigins.empty())
            {
                pointGeometry.densificationOrigins.push_back(0u);
            }
            if (!pointGeometry.primitiveAges.empty())
            {
                pointGeometry.primitiveAges.push_back(0u);
            }
        }
        Pale::Log::PA_INFO("add_new_points: final point count in geometry = {} (added {} new points)",
                           pointGeometry.positions.size(), newPointCount);
        rebuildSceneAcceleration(true);
    }

    std::vector<std::string> getCameraNames()
    {
        std::vector<std::string> names;
        for (const auto& camera : buildProducts.cameras())
        {
            names.emplace_back(camera.name);
        }
        return names;
    }

    std::vector<std::string> getTrainingCameras()
    {
        std::vector<std::string> names;
        for (const auto& camera : buildProducts.cameras())
        {
            if (camera.useForAdjointPass)
                names.emplace_back(camera.name);
        }
        return names;
    }

    void set_point_opacity(float newOpacity, int index)
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager)
        {
            throw std::runtime_error("set_gaussian_opacity: assetManager is null");
        }

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error("set_gaussian_opacity: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("set_gaussian_opacity: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();

        const int pointCount = static_cast<int>(pointGeometry.opacities.size());
        if (index < 0 || index >= pointCount)
        {
            throw std::runtime_error("set_gaussian_opacity: index out of range");
        }

        pointGeometry.opacities[index] = newOpacity;

        // Only needed if BVH / acceleration depends on opacity (often it doesn't).
        // If you can skip it, do so for performance.
        rebuildSceneAcceleration(true);
        //Pale::Log::PA_ERROR("Opacity: {}/{}", pointGeometry.opacities[index], buildProducts.points[index].opacity);
    }

    void set_point_translation(float newPosition, float axis, int index)
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager)
        {
            throw std::runtime_error("set_gaussian_opacity: assetManager is null");
        }

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error("set_gaussian_opacity: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("set_gaussian_opacity: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();

        const int pointCount = static_cast<int>(pointGeometry.positions.size());
        if (index < 0 || index >= pointCount)
        {
            throw std::runtime_error("set_gaussian_opacity: index out of range");
        }

        pointGeometry.positions[index][axis] = newPosition;

        // Only needed if BVH / acceleration depends on opacity (often it doesn't).
        // If you can skip it, do so for performance.
        rebuildSceneAcceleration(true);
        //Pale::Log::PA_ERROR("Opacity: {}/{}", pointGeometry.opacities[index], buildProducts.points[index].opacity);
    }

    void set_point_albedo(float newIntensity, float axis, int index)
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager)
        {
            throw std::runtime_error("set_point_albedo: assetManager is null");
        }

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error("set_point_albedo: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("set_point_albedo: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();

        const int pointCount = static_cast<int>(pointGeometry.positions.size());
        if (index < 0 || index >= pointCount)
        {
            throw std::runtime_error("set_point_albedo: index out of range");
        }

        pointGeometry.albedos[index][axis] = newIntensity;
        rebuildSceneAcceleration(true);
    }

    static inline void orthonormalizeFrame(glm::vec3& tanU, glm::vec3& tanV)
    {
        tanU = normalize(tanU);

        tanV = tanV - tanU * dot(tanV, tanU);
        tanV = normalize(tanV);

        // Optional: keep a right-handed frame if needed
        const glm::vec3 n = normalize(cross(tanU, tanV));
        tanV = normalize(cross(n, tanU));
    }

    static inline glm::vec3 rotateAxisAngle(
        const glm::vec3& v,
        const glm::vec3& axisUnit,
        float angleRadians)
    {
        const float c = std::cos(angleRadians);
        const float s = std::sin(angleRadians);

        return v * c
            + cross(axisUnit, v) * s
            + axisUnit * (dot(axisUnit, v) * (1.0f - c));
    }

    void set_point_rotation_degrees(float angleDegrees, int axisIndex, int index)
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager) throw std::runtime_error("set_point_rotation_degrees: assetManager is null");
        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr) throw std::runtime_error("set_point_rotation_degrees: failed to get PointAsset");
        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty()) throw std::runtime_error("set_point_rotation_degrees: no PointGeometry blocks");
        Pale::PointGeometry& pointGeometry = pointAsset.points.front();
        const int pointCount = static_cast<int>(pointGeometry.positions.size());
        if (index < 0 || index >= pointCount) throw
            std::runtime_error("set_point_rotation_degrees: index out of range");
        glm::vec3 axis(0.0f, 0.0f, 0.0f);
        switch (axisIndex)
        {
        case 0: axis = glm::vec3(1.0f, 0.0f, 0.0f);
            break;
        case 1: axis = glm::vec3(0.0f, 1.0f, 0.0f);
            break;
        case 2: axis = glm::vec3(0.0f, 0.0f, 1.0f);
            break;
        default: throw std::runtime_error("set_point_rotation_degrees: invalid axisIndex");
        }
        pointGeometry.quat[index] = normalizeQuaternionOrIdentity(glm::angleAxis(glm::radians(angleDegrees), axis));
        rebuildSceneAcceleration(true);
    }

    std::vector<Pale::SensorGPU> selectSensorsByName(const std::optional<std::string>& cameraName) const
    {
        if (!cameraName.has_value() || cameraName->empty())
        {
            return sensorsForward;
        }

        std::vector<Pale::SensorGPU> selectedSensors;

        for (const Pale::SensorGPU& sensor : sensorsForward)
        {
            const std::string sensorName(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));

            if (sensorName == cameraName.value())
            {
                selectedSensors.push_back(sensor);
                break;
            }
        }

        if (selectedSensors.empty())
        {
            throw std::runtime_error("Camera not found: " + cameraName.value());
        }

        return selectedSensors;
    }

    void set_point_scale(float newScale, float axis, int index)
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager)
        {
            throw std::runtime_error("set_gaussian_opacity: assetManager is null");
        }

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error("set_gaussian_opacity: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("set_gaussian_opacity: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();

        const int pointCount = static_cast<int>(pointGeometry.positions.size());
        if (index < 0 || index >= pointCount)
        {
            throw std::runtime_error("set_gaussian_opacity: index out of range");
        }

        pointGeometry.scales[index][axis] = newScale;

        // Only needed if BVH / acceleration depends on opacity (often it doesn't).
        // If you can skip it, do so for performance.
        rebuildSceneAcceleration(true);
        //Pale::Log::PA_ERROR("Opacity: {}/{}", pointGeometry.opacities[index], buildProducts.points[index].opacity);
    }


    void set_point_beta(float newBeta, int index)
    {
        syncPointParametersFromGpuIfDirty();
        if (!assetManager)
        {
            throw std::runtime_error("set_point_beta: assetManager is null");
        }

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error("set_point_beta: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("set_point_beta: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();

        const int pointCount = static_cast<int>(pointGeometry.opacities.size());
        if (index < 0 || index >= pointCount)
        {
            throw std::runtime_error("set_point_beta: index out of range");
        }

        pointGeometry.betas[index] = newBeta;

        // Only needed if BVH / acceleration depends on opacity (often it doesn't).
        // If you can skip it, do so for performance.
        rebuildSceneAcceleration(true);
        //Pale::Log::PA_ERROR("Beta: {}/{}", pointGeometry.betas[index], buildProducts.points[index].beta);
    }


    void set_point_properties(py::tuple translation3, py::tuple rotationQuat4, py::tuple scale3, py::tuple albedo3,
                              float opacity, float beta, int index = -1)
    {
        syncPointParametersFromGpuIfDirty();
        if (translation3.size() != 3 || rotationQuat4.size() != 4 || scale3.size() != 3 || albedo3.size() != 3) throw
            std::runtime_error("Expected translation(3), rotation_quat_wxyz(4), scale(3), albedo(3)");
        const glm::vec3 newTranslation{
            py::cast<float>(translation3[0]), py::cast<float>(translation3[1]), py::cast<float>(translation3[2])
        };
        const glm::quat rotationDelta = normalizeQuaternionOrIdentity(glm::quat(
            py::cast<float>(rotationQuat4[0]), py::cast<float>(rotationQuat4[1]), py::cast<float>(rotationQuat4[2]),
            py::cast<float>(rotationQuat4[3])));
        const glm::vec2 newScale{py::cast<float>(scale3[0]), py::cast<float>(scale3[1])};
        const glm::vec3 newColor{py::cast<float>(albedo3[0]), py::cast<float>(albedo3[1]), py::cast<float>(albedo3[2])};
        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr) throw std::runtime_error(
            "set_point_properties: failed to get PointAsset for dynamic point cloud");
        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty()) throw std::runtime_error(
            "set_point_properties: PointAsset has no PointGeometry blocks");
        Pale::PointGeometry& pointGeometry = pointAsset.points.front();
        if (index < 0)
        {
            for (std::size_t i = 0; i < pointGeometry.positions.size(); ++i)
            {
                pointGeometry.positions[i] += newTranslation;
                pointGeometry.quat[i] = normalizeQuaternionOrIdentity(rotationDelta * pointGeometry.quat[i]);
                pointGeometry.albedos[i] += newColor;
                pointGeometry.opacities[i] += opacity;
                pointGeometry.betas[i] += beta;
                pointGeometry.scales[i] *= newScale;
            }
        }
        else
        {
            if (index >= static_cast<int>(pointGeometry.positions.size())) throw std::runtime_error(
                "set_point_properties: index out of range");
            pointGeometry.positions[index] += newTranslation;
            pointGeometry.quat[index] = normalizeQuaternionOrIdentity(rotationDelta * pointGeometry.quat[index]);
            pointGeometry.albedos[index] = newColor;
            pointGeometry.opacities[index] = opacity;
            pointGeometry.betas[index] = beta;
            pointGeometry.scales[index] = newScale;
        }
        rebuildSceneAcceleration(true);
    }

private:
    void ensureGradientBuffers(Pale::PointGradients& buffers, bool includeStatistics = true)
    {
        if (buffers.numPoints == sceneGpu.pointCount &&
            buffers.cameraSlotCount == buildProducts.cameras().size() &&
            (sceneGpu.pointCount == 0u || (buffers.gradPosition != nullptr &&
                (buffers.cloneSignal != nullptr) == includeStatistics)))
            return;
        auto queue = deviceSelector->getQueue();
        Pale::freeGradientsForScene(queue, buffers);
        buffers = Pale::makeGradientsForScene(queue, buildProducts, nullptr, includeStatistics);
    }

    void ensureDebugImages()
    {
        if (m_settings.renderDebugGradientImages)
        {
            Pale::ensureDebugImagesForScene(deviceSelector->getQueue(), buildProducts, debugImages.data());
        }
    }

    void ensureSurfaceGradientBuffers()
    {
        if (m_settings.depthDistortionWeight != 0.0f) ensureGradientBuffers(depthDistortionGradients, false);
        if (m_settings.normalConsistencyWeight != 0.0f) ensureGradientBuffers(normalConsistencyGradients, false);
        if (m_settings.intraSlabDepthRegularizerWeight != 0.0f) ensureGradientBuffers(intraSlabDepthGradients, false);
    }

    void ensureSensorAdjoints(std::vector<Pale::SensorGPU>& selectedSensors)
    {
        auto queue = deviceSelector->getQueue();
        for (auto& selected : selectedSensors)
        {
            auto& owner = sensorsForward.at(selected.cameraSlotIndex);
            Pale::ensureSensorAdjointBuffers(queue, owner);
            selected = owner;
        }
    }

    SelectedTrainingBatch selectTrainingBatch(const py::list& cameraNamesList,
                                              const char* callerName)
    {
        SelectedTrainingBatch selectedBatch;
        selectedBatch.sensors.reserve(py::len(cameraNamesList));
        selectedBatch.debugImages.reserve(py::len(cameraNamesList));
        selectedBatch.targets.reserve(py::len(cameraNamesList));

        for (const auto& cameraNameObject : cameraNamesList)
        {
            const std::string cameraName = py::cast<std::string>(cameraNameObject);
            bool foundSensor = false;

            for (std::size_t sensorIndex = 0; sensorIndex < sensorsForward.size(); ++sensorIndex)
            {
                const Pale::SensorGPU& sensor = sensorsForward[sensorIndex];
                const std::string sensorName(sensor.name, strnlen(sensor.name, sizeof(sensor.name)));
                if (sensorName != cameraName)
                {
                    continue;
                }

                auto targetIt = trainingTargets.find(cameraName);
                if (targetIt == trainingTargets.end() || targetIt->second.rgba == nullptr)
                {
                    throw std::runtime_error(
                        std::string(callerName) + ": no uploaded target image for camera '" + cameraName + "'");
                }

                selectedBatch.sensors.push_back(sensor);
                selectedBatch.debugImages.push_back(debugImages[sensorIndex]);
                selectedBatch.targets.push_back(&targetIt->second);
                foundSensor = true;
                break;
            }

            if (!foundSensor)
            {
                throw std::runtime_error(std::string(callerName) + ": camera not found: " + cameraName);
            }
        }

        if (selectedBatch.sensors.empty())
        {
            throw std::runtime_error(std::string(callerName) + ": camera list is empty");
        }

        return selectedBatch;
    }

    DeviceTrainingStepOptions parseDeviceTrainingStepOptions(const py::dict& optionsDictionary) const
    {
        DeviceTrainingStepOptions options;
        options.optimizer = get_s(optionsDictionary, "optimizer", options.optimizer);
        if (options.optimizer != "adam" && options.optimizer != "sgd")
        {
            throw std::runtime_error(
                "render_rgb_training_step: expected optimizer to be 'adam' or 'sgd', got '" +
                options.optimizer + "'");
        }
        options.skipZeroGradientSurfels = get_b(optionsDictionary, "skip_zero_gradient_surfels",
                                                options.skipZeroGradientSurfels);
        if (options.skipZeroGradientSurfels && options.optimizer != "adam")
        {
            throw std::invalid_argument("skip_zero_gradient_surfels requires optimizer=adam");
        }
        options.learningRatePosition =
            get_f(optionsDictionary, "learning_rate_position", options.learningRatePosition);
        options.learningRateRotation =
            get_f(optionsDictionary, "learning_rate_rotation", options.learningRateRotation);
        options.learningRateScale =
            get_f(optionsDictionary, "learning_rate_scale", options.learningRateScale);
        options.useLogScale = get_b(optionsDictionary, "use_log_scale", options.useLogScale);
        options.optimizeEmitterGeometry = get_b(optionsDictionary, "optimize_emitter_geometry", false);
        options.learningRateEmission = get_f(optionsDictionary, "learning_rate_emission", 0.f);
        if (!std::isfinite(options.learningRateEmission) || options.learningRateEmission < 0)
            throw std::invalid_argument("learning_rate_emission must be finite and nonnegative");
        options.learningRateAlbedo =
            get_f(optionsDictionary, "learning_rate_albedo", options.learningRateAlbedo);
        options.learningRateOpacity =
            get_f(optionsDictionary, "learning_rate_opacity", options.learningRateOpacity);
        options.learningRateBeta =
            get_f(optionsDictionary, "learning_rate_beta", options.learningRateBeta);
        options.minimumRoughness = get_f(optionsDictionary, "minimum_roughness", Pale::kMinimumGgxRoughness);
        if (!std::isfinite(options.minimumRoughness) || options.minimumRoughness < Pale::kMinimumGgxRoughness || options.minimumRoughness > 1.0f)
            throw std::invalid_argument("minimum_roughness must be in [GGX_MIN_ROUGHNESS, 1]");
        options.learningRateRoughness = get_f(optionsDictionary, "learning_rate_roughness", 0.0f);
        options.learningRateMetalness = get_f(optionsDictionary, "learning_rate_metalness", 0.0f);
        if (!std::isfinite(options.learningRateRoughness) || options.learningRateRoughness < 0.0f ||
            !std::isfinite(options.learningRateMetalness) || options.learningRateMetalness < 0.0f)
        {
            throw std::invalid_argument("Roughness and metalness learning rates must be finite and nonnegative");
        }
        if ((options.learningRateRoughness > 0.0f || options.learningRateMetalness > 0.0f) &&
            m_settings.surfelBrdfKind != Pale::SurfelBrdfKind::Ggx)
        {
            throw std::invalid_argument("Roughness and metalness optimization requires surfel_bsdf='ggx'");
        }
        options.cameraBatchScale =
            get_f(optionsDictionary, "camera_batch_scale", options.cameraBatchScale);
        options.beta1 = get_f(optionsDictionary, "adam_beta1", options.beta1);
        options.beta2 = get_f(optionsDictionary, "adam_beta2", options.beta2);
        options.epsilon = get_f(optionsDictionary, "adam_epsilon", options.epsilon);
        return options;
    }

    static RgbLossOptions parseRgbLossOptions(const py::dict& optionsDictionary)
    {
        RgbLossOptions options;
        options.rgbAsinhScale = get_f(optionsDictionary, "rgb_asinh_scale", 0.0f);
        options.denoiseForward = get_b(optionsDictionary, "denoise_forward", false);
        if (!std::isfinite(options.rgbAsinhScale) || options.rgbAsinhScale < 0.0f)
            throw std::invalid_argument("rgb_asinh_scale must be finite and nonnegative");
        options.alphaLossWeight = get_f(optionsDictionary, "alpha_loss_weight", 0.0f);
        options.alphaLossOpacityOnly = get_b(optionsDictionary, "alpha_loss_opacity_only", false);
        options.alphaLossAbsolute = get_b(optionsDictionary, "alpha_loss_absolute", false);
        if (!std::isfinite(options.alphaLossWeight) || options.alphaLossWeight < 0.0f)
            throw std::invalid_argument("alpha_loss_weight must be finite and nonnegative");
        options.relativeDensification = get_b(optionsDictionary, "densification_relative_error", false);
        options.accumulateDensification = get_b(optionsDictionary, "accumulate_densification_stats", false);
        options.trackDensificationCameras = get_b(optionsDictionary, "track_densification_cameras", false);
        options.downweightNormal = get_b(optionsDictionary, "densification_downweight_normal_gradients", false);
        options.densificationImageSpace = get_b(optionsDictionary, "densification_image_space", false);
        options.densificationFullPosition = get_b(optionsDictionary, "densification_full_position", !options.densificationImageSpace);
        if (options.densificationImageSpace && options.densificationFullPosition)
            throw std::invalid_argument("Image-space densification requires footprint-only gradients (densification_full_position=false)");
        options.densificationRadianceFloor = get_f(
            optionsDictionary, "densification_radiance_floor", options.densificationRadianceFloor);
        const float floorSquared = options.densificationRadianceFloor * options.densificationRadianceFloor;
        if (!std::isfinite(options.densificationRadianceFloor) ||
            options.densificationRadianceFloor <= 0.0f || !std::isfinite(floorSquared) || floorSquared <= 0.0f)
        {
            throw std::runtime_error("densification_radiance_floor and its square must be finite and positive");
        }

        return options;
    }

    bool isDeviceTrainingStateAllocated() const
    {
        return deviceTrainingState.pointCount != 0u &&
            deviceTrainingState.positionM != nullptr &&
            deviceTrainingState.positionV != nullptr &&
            deviceTrainingState.rotationM != nullptr &&
            deviceTrainingState.rotationV != nullptr &&
            deviceTrainingState.scaleM != nullptr &&
            deviceTrainingState.scaleV != nullptr &&
            deviceTrainingState.albedoM != nullptr &&
            deviceTrainingState.albedoV != nullptr &&
            deviceTrainingState.opacityM != nullptr &&
            deviceTrainingState.opacityV != nullptr &&
            deviceTrainingState.betaM != nullptr &&
            deviceTrainingState.betaV != nullptr &&
            deviceTrainingState.roughnessM != nullptr &&
            deviceTrainingState.roughnessV != nullptr &&
            deviceTrainingState.metalnessM != nullptr &&
            deviceTrainingState.metalnessV != nullptr;
    }

    static py::array makeDeviceAdamFloat3Array(
        std::vector<Pale::float3>&& hostVector,
        std::size_t elementCount)
    {
        auto* ownedVector = new std::vector<Pale::float3>(std::move(hostVector));
        std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount), 3};
        std::vector<ssize_t> arrayStrides{
            static_cast<ssize_t>(sizeof(Pale::float3)),
            static_cast<ssize_t>(sizeof(float))
        };

        return py::array(
            py::buffer_info(
                ownedVector->data(),
                sizeof(float),
                py::format_descriptor<float>::format(),
                2,
                arrayShape,
                arrayStrides),
            py::capsule(ownedVector, [](void* pointer)
            {
                delete static_cast<std::vector<Pale::float3>*>(pointer);
            }));
    }

    static py::array makeDeviceAdamFloat2Array(
        std::vector<Pale::float2>&& hostVector,
        std::size_t elementCount)
    {
        auto* ownedVector = new std::vector<Pale::float2>(std::move(hostVector));
        std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount), 2};
        std::vector<ssize_t> arrayStrides{
            static_cast<ssize_t>(sizeof(Pale::float2)),
            static_cast<ssize_t>(sizeof(float))
        };

        return py::array(
            py::buffer_info(
                ownedVector->data(),
                sizeof(float),
                py::format_descriptor<float>::format(),
                2,
                arrayShape,
                arrayStrides),
            py::capsule(ownedVector, [](void* pointer)
            {
                delete static_cast<std::vector<Pale::float2>*>(pointer);
            }));
    }

    static py::array makeDeviceAdamFloat1Array(
        std::vector<float>&& hostVector,
        std::size_t elementCount)
    {
        auto* ownedVector = new std::vector<float>(std::move(hostVector));
        std::vector<ssize_t> arrayShape{static_cast<ssize_t>(elementCount)};
        std::vector<ssize_t> arrayStrides{static_cast<ssize_t>(sizeof(float))};

        return py::array(
            py::buffer_info(
                ownedVector->data(),
                sizeof(float),
                py::format_descriptor<float>::format(),
                1,
                arrayShape,
                arrayStrides),
            py::capsule(ownedVector, [](void* pointer)
            {
                delete static_cast<std::vector<float>*>(pointer);
            }));
    }

    static std::vector<Pale::float3> readDeviceAdamFloat3Array(
        const py::dict& state,
        const char* key,
        std::size_t pointCount)
    {
        if (!state.contains(key))
        {
            throw std::runtime_error(
                std::string("upload_device_adam_state: missing key '") + key + "'");
        }

        py::array_t<float, py::array::c_style | py::array::forcecast> array =
            state[py::str(key)].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        py::buffer_info info = array.request();
        if (info.ndim != 2 ||
            info.shape[0] != static_cast<ssize_t>(pointCount) ||
            info.shape[1] != 3)
        {
            throw std::runtime_error(
                std::string("upload_device_adam_state: expected '") +
                key +
                "' to have shape (N,3)");
        }

        const float* data = static_cast<const float*>(info.ptr);
        std::vector<Pale::float3> result(pointCount);
        for (std::size_t pointIndex = 0; pointIndex < pointCount; ++pointIndex)
        {
            const std::size_t base = pointIndex * 3u;
            result[pointIndex] = Pale::float3{
                data[base + 0u],
                data[base + 1u],
                data[base + 2u]
            };
        }
        return result;
    }

    static std::vector<Pale::float2> readDeviceAdamFloat2Array(
        const py::dict& state,
        const char* key,
        std::size_t pointCount)
    {
        if (!state.contains(key))
        {
            throw std::runtime_error(
                std::string("upload_device_adam_state: missing key '") + key + "'");
        }

        py::array_t<float, py::array::c_style | py::array::forcecast> array =
            state[py::str(key)].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        py::buffer_info info = array.request();
        if (info.ndim != 2 ||
            info.shape[0] != static_cast<ssize_t>(pointCount) ||
            info.shape[1] != 2)
        {
            throw std::runtime_error(
                std::string("upload_device_adam_state: expected '") +
                key +
                "' to have shape (N,2)");
        }

        const float* data = static_cast<const float*>(info.ptr);
        std::vector<Pale::float2> result(pointCount);
        for (std::size_t pointIndex = 0; pointIndex < pointCount; ++pointIndex)
        {
            const std::size_t base = pointIndex * 2u;
            result[pointIndex] = Pale::float2{data[base + 0u], data[base + 1u]};
        }
        return result;
    }

    static std::vector<float> readDeviceAdamFloat1Array(
        const py::dict& state,
        const char* key,
        std::size_t pointCount,
        bool allowMissing = false)
    {
        if (!state.contains(key))
        {
            if (allowMissing) return std::vector<float>(pointCount, 0.0f);
            throw std::runtime_error(
                std::string("upload_device_adam_state: missing key '") + key + "'");
        }

        py::array_t<float, py::array::c_style | py::array::forcecast> array =
            state[py::str(key)].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        py::buffer_info info = array.request();
        const bool isFlatVector =
            info.ndim == 1 &&
            info.shape[0] == static_cast<ssize_t>(pointCount);
        const bool isColumnVector =
            info.ndim == 2 &&
            info.shape[0] == static_cast<ssize_t>(pointCount) &&
            info.shape[1] == 1;
        if (!isFlatVector && !isColumnVector)
        {
            throw std::runtime_error(
                std::string("upload_device_adam_state: expected '") +
                key +
                "' to have shape (N,) or (N,1)");
        }

        const float* data = static_cast<const float*>(info.ptr);
        return std::vector<float>(data, data + pointCount);
    }

    void freeDeviceTrainingState(sycl::queue queue)
    {
        auto releasePointer = [&queue](auto*& pointer)
        {
            if (pointer)
            {
                sycl::free(pointer, queue);
                pointer = nullptr;
            }
        };

        releasePointer(deviceTrainingState.positionM);
        releasePointer(deviceTrainingState.positionV);
        releasePointer(deviceTrainingState.rotationM);
        releasePointer(deviceTrainingState.rotationV);
        releasePointer(deviceTrainingState.scaleM);
        releasePointer(deviceTrainingState.scaleV);
        releasePointer(deviceTrainingState.albedoM);
        releasePointer(deviceTrainingState.albedoV);
        releasePointer(deviceTrainingState.opacityM);
        releasePointer(deviceTrainingState.opacityV);
        releasePointer(deviceTrainingState.betaM);
        releasePointer(deviceTrainingState.betaV);
        releasePointer(deviceTrainingState.roughnessM);
        releasePointer(deviceTrainingState.roughnessV);
        releasePointer(deviceTrainingState.metalnessM);
        releasePointer(deviceTrainingState.metalnessV);
        deviceTrainingState.pointCount = 0;
        deviceTrainingState.step = 0;
        deviceTrainingState.useLogScale = true;
    }

    void ensureDeviceTrainingState(std::size_t pointCount, sycl::queue queue)
    {
        if (pointCount == 0u)
        {
            throw std::runtime_error("ensureDeviceTrainingState: point count is zero");
        }

        const bool alreadyAllocated =
            deviceTrainingState.pointCount == pointCount &&
            deviceTrainingState.positionM != nullptr &&
            deviceTrainingState.positionV != nullptr &&
            deviceTrainingState.rotationM != nullptr &&
            deviceTrainingState.rotationV != nullptr &&
            deviceTrainingState.scaleM != nullptr &&
            deviceTrainingState.scaleV != nullptr &&
            deviceTrainingState.albedoM != nullptr &&
            deviceTrainingState.albedoV != nullptr &&
            deviceTrainingState.opacityM != nullptr &&
            deviceTrainingState.opacityV != nullptr &&
            deviceTrainingState.betaM != nullptr &&
            deviceTrainingState.betaV != nullptr &&
            deviceTrainingState.roughnessM != nullptr &&
            deviceTrainingState.roughnessV != nullptr &&
            deviceTrainingState.metalnessM != nullptr &&
            deviceTrainingState.metalnessV != nullptr;

        if (alreadyAllocated)
        {
            return;
        }

        freeDeviceTrainingState(queue);
        deviceTrainingState.pointCount = pointCount;

        deviceTrainingState.positionM = sycl::malloc_device<Pale::float3>(pointCount, queue);
        deviceTrainingState.positionV = sycl::malloc_device<Pale::float3>(pointCount, queue);
        deviceTrainingState.rotationM = sycl::malloc_device<Pale::float3>(pointCount, queue);
        deviceTrainingState.rotationV = sycl::malloc_device<Pale::float3>(pointCount, queue);
        deviceTrainingState.scaleM = sycl::malloc_device<Pale::float2>(pointCount, queue);
        deviceTrainingState.scaleV = sycl::malloc_device<Pale::float2>(pointCount, queue);
        deviceTrainingState.albedoM = sycl::malloc_device<Pale::float3>(pointCount, queue);
        deviceTrainingState.albedoV = sycl::malloc_device<Pale::float3>(pointCount, queue);
        deviceTrainingState.opacityM = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.opacityV = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.betaM = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.betaV = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.roughnessM = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.roughnessV = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.metalnessM = sycl::malloc_device<float>(pointCount, queue);
        deviceTrainingState.metalnessV = sycl::malloc_device<float>(pointCount, queue);

        if (!deviceTrainingState.positionM || !deviceTrainingState.positionV ||
            !deviceTrainingState.rotationM || !deviceTrainingState.rotationV ||
            !deviceTrainingState.scaleM || !deviceTrainingState.scaleV ||
            !deviceTrainingState.albedoM || !deviceTrainingState.albedoV ||
            !deviceTrainingState.opacityM || !deviceTrainingState.opacityV ||
            !deviceTrainingState.betaM || !deviceTrainingState.betaV ||
            !deviceTrainingState.roughnessM || !deviceTrainingState.roughnessV ||
            !deviceTrainingState.metalnessM || !deviceTrainingState.metalnessV)
        {
            freeDeviceTrainingState(queue);
            throw std::runtime_error("ensureDeviceTrainingState: failed to allocate Adam state on device");
        }

        queue.memset(deviceTrainingState.positionM, 0, pointCount * sizeof(Pale::float3));
        queue.memset(deviceTrainingState.positionV, 0, pointCount * sizeof(Pale::float3));
        queue.memset(deviceTrainingState.rotationM, 0, pointCount * sizeof(Pale::float3));
        queue.memset(deviceTrainingState.rotationV, 0, pointCount * sizeof(Pale::float3));
        queue.memset(deviceTrainingState.scaleM, 0, pointCount * sizeof(Pale::float2));
        queue.memset(deviceTrainingState.scaleV, 0, pointCount * sizeof(Pale::float2));
        queue.memset(deviceTrainingState.albedoM, 0, pointCount * sizeof(Pale::float3));
        queue.memset(deviceTrainingState.albedoV, 0, pointCount * sizeof(Pale::float3));
        queue.memset(deviceTrainingState.opacityM, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.opacityV, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.betaM, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.betaV, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.roughnessM, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.roughnessV, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.metalnessM, 0, pointCount * sizeof(float));
        queue.memset(deviceTrainingState.metalnessV, 0, pointCount * sizeof(float));
        queue.wait_and_throw();
    }

    void launchDeviceTrainingStepKernel(sycl::queue queue,
                                        const Pale::PointGradients& pointGradients,
                                        const Pale::PointGradients* depthGradients,
                                        const Pale::PointGradients* normalGradients,
                                        const Pale::PointGradients* intraSlabGradients,
                                        const DeviceTrainingStepOptions& options)
    {
        if (!sceneGpu.points || sceneGpu.pointCount == 0u)
        {
            throw std::runtime_error("launchDeviceTrainingStepKernel: scene has no device points");
        }
        if (pointGradients.numPoints != sceneGpu.pointCount ||
            deviceTrainingState.pointCount != sceneGpu.pointCount)
        {
            throw std::runtime_error("launchDeviceTrainingStepKernel: point count mismatch");
        }
        auto validateOptionalGradientSource = [&](const Pale::PointGradients* gradientSource,
                                                  const char* sourceName)
        {
            if (gradientSource && gradientSource->numPoints != sceneGpu.pointCount)
            {
                throw std::runtime_error(
                    std::string("launchDeviceTrainingStepKernel: ") +
                    sourceName +
                    " point count mismatch");
            }
        };
        validateOptionalGradientSource(depthGradients, "depthDistortionGradients");
        validateOptionalGradientSource(normalGradients, "normalConsistencyGradients");
        validateOptionalGradientSource(intraSlabGradients, "intraSlabDepthGradients");

        // A scale-parameterization change invalidates the existing scale moments.
        const bool scaleParameterizationChanged =
            deviceTrainingState.useLogScale != options.useLogScale;
        if (deviceTrainingState.step != 0u && scaleParameterizationChanged)
        {
            throw std::invalid_argument(
                "Changing use_log_scale requires a fresh device optimizer state. "
                "Create a new renderer or call upload_device_adam_state({}) before continuing.");
        }
        deviceTrainingState.useLogScale = options.useLogScale;
        const bool useAdam = options.optimizer == "adam";
        const std::uint32_t adamStep = ++deviceTrainingState.step;
        const float biasCorrection1 =
            useAdam ? 1.0f - std::pow(options.beta1, static_cast<float>(adamStep)) : 1.0f;
        const float biasCorrection2 =
            useAdam ? 1.0f - std::pow(options.beta2, static_cast<float>(adamStep)) : 1.0f;

        const bool timeKernel = Pale::ScopedTimerDetail::isProfilingEnabled() ||
            Pale::ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug);
        Pale::ScopedTimer timer("Device optimizer: parameter update", spdlog::level::debug);
        sycl::event updateEvent = queue.parallel_for<class DeviceTrainingStepKernelTag>(
            sycl::range<1>(sceneGpu.pointCount),
            [points = sceneGpu.points,
                gradPosition = pointGradients.gradPosition,
                gradRotation = pointGradients.gradRotation,
                gradScale = pointGradients.gradScale,
                gradAlbedo = pointGradients.gradAlbedo,
                gradOpacity = pointGradients.gradOpacity,
                gradBeta = pointGradients.gradBeta,
                gradRoughness = pointGradients.gradRoughness,
                gradMetalness = pointGradients.gradMetalness,
                depthGradPosition = depthGradients ? depthGradients->gradPosition : nullptr,
                depthGradRotation = depthGradients ? depthGradients->gradRotation : nullptr,
                depthGradScale = depthGradients ? depthGradients->gradScale : nullptr,
                depthGradAlbedo = depthGradients ? depthGradients->gradAlbedo : nullptr,
                depthGradOpacity = depthGradients ? depthGradients->gradOpacity : nullptr,
                depthGradBeta = depthGradients ? depthGradients->gradBeta : nullptr,
                normalGradPosition = normalGradients ? normalGradients->gradPosition : nullptr,
                normalGradRotation = normalGradients ? normalGradients->gradRotation : nullptr,
                normalGradScale = normalGradients ? normalGradients->gradScale : nullptr,
                normalGradAlbedo = normalGradients ? normalGradients->gradAlbedo : nullptr,
                normalGradOpacity = normalGradients ? normalGradients->gradOpacity : nullptr,
                normalGradBeta = normalGradients ? normalGradients->gradBeta : nullptr,
                intraSlabGradPosition = intraSlabGradients ? intraSlabGradients->gradPosition : nullptr,
                intraSlabGradRotation = intraSlabGradients ? intraSlabGradients->gradRotation : nullptr,
                intraSlabGradScale = intraSlabGradients ? intraSlabGradients->gradScale : nullptr,
                intraSlabGradAlbedo = intraSlabGradients ? intraSlabGradients->gradAlbedo : nullptr,
                intraSlabGradOpacity = intraSlabGradients ? intraSlabGradients->gradOpacity : nullptr,
                intraSlabGradBeta = intraSlabGradients ? intraSlabGradients->gradBeta : nullptr,
                positionM = deviceTrainingState.positionM,
                positionV = deviceTrainingState.positionV,
                rotationM = deviceTrainingState.rotationM,
                rotationV = deviceTrainingState.rotationV,
                scaleM = deviceTrainingState.scaleM,
                scaleV = deviceTrainingState.scaleV,
                albedoM = deviceTrainingState.albedoM,
                albedoV = deviceTrainingState.albedoV,
                opacityM = deviceTrainingState.opacityM,
                opacityV = deviceTrainingState.opacityV,
                betaM = deviceTrainingState.betaM,
                betaV = deviceTrainingState.betaV,
                roughnessM = deviceTrainingState.roughnessM,
                roughnessV = deviceTrainingState.roughnessV,
                metalnessM = deviceTrainingState.metalnessM,
                metalnessV = deviceTrainingState.metalnessV,
                useAdam,
                skipZeroGradientSurfels = options.skipZeroGradientSurfels,
                useLogScale = options.useLogScale,
                optimizeEmitterGeometry = options.optimizeEmitterGeometry,
                beta1 = options.beta1,
                beta2 = options.beta2,
                epsilon = options.epsilon,
                biasCorrection1,
                biasCorrection2,
                lrPosition = options.learningRatePosition,
                lrRotation = options.learningRateRotation,
                lrScale = options.learningRateScale,
                lrAlbedo = options.learningRateAlbedo,
                lrEmission = options.learningRateEmission, gradEmission = pointGradients.gradEmission,
                lrOpacity = options.learningRateOpacity,
                lrBeta = options.learningRateBeta,
                lrRoughness = options.learningRateRoughness,
                minimumRoughness = options.minimumRoughness,
                lrMetalness = options.learningRateMetalness,
                cameraBatchScale = options.cameraBatchScale](sycl::id<1> itemId)
            {
                const std::uint32_t primitiveIndex = static_cast<std::uint32_t>(itemId[0]);
                Pale::Point& point = points[primitiveIndex];


                auto cleanGradient = [](float value) -> float
                {
                    constexpr float maxAbsGradientComponent = 1.0e6f;
                    if (!sycl::isfinite(value))
                    {
                        return 0.0f;
                    }
                    return sycl::fmin(
                        sycl::fmax(value, -maxAbsGradientComponent),
                        maxAbsGradientComponent);
                };
                auto cleanParameter = [](float value, float fallback) -> float
                {
                    return sycl::isfinite(value) ? value : fallback;
                };
                auto clampValue = [](float value, float minValue, float maxValue) -> float
                {
                    if (!sycl::isfinite(value))
                    {
                        return minValue;
                    }
                    return sycl::fmin(sycl::fmax(value, minValue), maxValue);
                };
                auto adamUpdate = [&](float gradientValue, float& m, float& v, float learningRate) -> float
                {
                    if (learningRate == 0.0f)
                    {
                        return 0.0f;
                    }
                    if (!useAdam)
                    {
                        return learningRate * gradientValue;
                    }
                    if (!sycl::isfinite(m))
                    {
                        m = 0.0f;
                    }
                    if (!sycl::isfinite(v))
                    {
                        v = 0.0f;
                    }
                    m = beta1 * m + (1.0f - beta1) * gradientValue;
                    v = beta2 * v + (1.0f - beta2) * gradientValue * gradientValue;
                    const float mHat = m / sycl::fmax(biasCorrection1, 1.0e-20f);
                    const float vHat = v / sycl::fmax(biasCorrection2, 1.0e-20f);
                    const float update = learningRate * mHat / (sycl::sqrt(vHat) + epsilon);
                    return sycl::isfinite(update) ? update : 0.0f;
                };
                if (point.isEmissive()) {
                    // Fixed emitter scattering leaves the RGB material moment slots
                    // available for the three emission amplitudes.
                    if (lrEmission > 0) {
                        for (int k = 0; k < 3; ++k) {
                            const float g = cleanGradient(gradEmission[primitiveIndex][k] * cameraBatchScale);
                            const float update = adamUpdate(g, albedoM[primitiveIndex][k], albedoV[primitiveIndex][k], lrEmission);
                            point.emission[k] = sycl::fmax(0.f, point.emission[k] - update);
                        }
                    }
                    if (!optimizeEmitterGeometry) return;
                }
                auto dot3 = [](const Pale::float3& a, const Pale::float3& b) -> float
                {
                    return a.x() * b.x() + a.y() * b.y() + a.z() * b.z();
                };
                auto cross3 = [](const Pale::float3& a, const Pale::float3& b) -> Pale::float3
                {
                    return Pale::float3{
                        a.y() * b.z() - a.z() * b.y(),
                        a.z() * b.x() - a.x() * b.z(),
                        a.x() * b.y() - a.y() * b.x()
                    };
                };
                auto normalizeOrFallback = [&](const Pale::float3& value,
                                               const Pale::float3& fallback) -> Pale::float3
                {
                    const float lengthSquared = dot3(value, value);
                    if (!sycl::isfinite(lengthSquared) || lengthSquared <= 1.0e-20f)
                    {
                        return fallback;
                    }
                    const float invLength = sycl::rsqrt(lengthSquared);
                    return value * invLength;
                };
                auto sumFloat3Gradient = [&](Pale::float3* depthPointer,
                                             Pale::float3* normalPointer,
                                             Pale::float3* intraSlabPointer,
                                             Pale::float3 baseGradient) -> Pale::float3
                {
                    Pale::float3 gradient = baseGradient;
                    if (depthPointer)
                    {
                        gradient += depthPointer[primitiveIndex];
                    }
                    if (normalPointer)
                    {
                        gradient += normalPointer[primitiveIndex];
                    }
                    if (intraSlabPointer)
                    {
                        gradient += intraSlabPointer[primitiveIndex];
                    }
                    return gradient;
                };
                auto sumFloatGradient = [&](float* depthPointer,
                                            float* normalPointer,
                                            float* intraSlabPointer,
                                            float baseGradient) -> float
                {
                    float gradient = baseGradient;
                    if (depthPointer)
                    {
                        gradient += depthPointer[primitiveIndex];
                    }
                    if (normalPointer)
                    {
                        gradient += normalPointer[primitiveIndex];
                    }
                    if (intraSlabPointer)
                    {
                        gradient += intraSlabPointer[primitiveIndex];
                    }
                    return gradient;
                };

                const Pale::float3 positionGradient = sumFloat3Gradient(
                    depthGradPosition,
                    normalGradPosition,
                    intraSlabGradPosition,
                    gradPosition[primitiveIndex]);
                const Pale::float3 rotationGradient = sumFloat3Gradient(
                    depthGradRotation,
                    normalGradRotation,
                    intraSlabGradRotation,
                    gradRotation[primitiveIndex]);
                const Pale::float2 baseScaleGradient = gradScale[primitiveIndex];
                float scaleGradientX = baseScaleGradient.x();
                float scaleGradientY = baseScaleGradient.y();
                if (depthGradScale)
                {
                    scaleGradientX += depthGradScale[primitiveIndex].x();
                    scaleGradientY += depthGradScale[primitiveIndex].y();
                }
                if (normalGradScale)
                {
                    scaleGradientX += normalGradScale[primitiveIndex].x();
                    scaleGradientY += normalGradScale[primitiveIndex].y();
                }
                if (intraSlabGradScale)
                {
                    scaleGradientX += intraSlabGradScale[primitiveIndex].x();
                    scaleGradientY += intraSlabGradScale[primitiveIndex].y();
                }
                const Pale::float3 albedoGradient = sumFloat3Gradient(
                    depthGradAlbedo,
                    normalGradAlbedo,
                    intraSlabGradAlbedo,
                    gradAlbedo[primitiveIndex]);
                const float opacityGradient = sumFloatGradient(
                    depthGradOpacity,
                    normalGradOpacity,
                    intraSlabGradOpacity,
                    gradOpacity[primitiveIndex]);
                const float optimizerOpacityGradient = cleanGradient(opacityGradient * cameraBatchScale);
                const float betaGradient = sumFloatGradient(
                    depthGradBeta,
                    normalGradBeta,
                    intraSlabGradBeta,
                    gradBeta[primitiveIndex]);
                const float roughnessGradient = lrRoughness > 0.0f
                    ? cleanGradient(gradRoughness[primitiveIndex] * cameraBatchScale) : 0.0f;
                const float metalnessGradient = lrMetalness > 0.0f
                    ? cleanGradient(gradMetalness[primitiveIndex] * cameraBatchScale) : 0.0f;
                // Project legacy values below the lobe floor even if the current gradient is zero.
                if (!point.isEmissive() && lrRoughness > 0.0f && point.roughness < minimumRoughness)
                {
                    point.roughness = minimumRoughness;
                }

                // Scene storage remains in physical radii in every optimization mode.
                constexpr float minSurfelScale = 1.0e-6f;
                constexpr float maxSurfelScale = 5.0f;
                const float physicalScaleX = clampValue(
                    cleanParameter(point.scale.x(), minSurfelScale), minSurfelScale, maxSurfelScale);
                const float physicalScaleY = clampValue(
                    cleanParameter(point.scale.y(), minSurfelScale), minSurfelScale, maxSurfelScale);
                // Log radii use dL/drho = s * dL/ds.
                const float scaleGradientMultiplierX =
                    useLogScale ? physicalScaleX : 1.0f;
                const float scaleGradientMultiplierY =
                    useLogScale ? physicalScaleY : 1.0f;
                const float optimizerScaleGradientX = cleanGradient(
                    scaleGradientX * cameraBatchScale * scaleGradientMultiplierX);
                const float optimizerScaleGradientY = cleanGradient(
                    scaleGradientY * cameraBatchScale * scaleGradientMultiplierY);
                // Whole-surfel gating: zero components of an active surfel still use Adam.
                if (skipZeroGradientSurfels)
                {
                    auto hasGradientComponent = [&](float gradientValue) -> bool
                    {
                        return cleanGradient(gradientValue) != 0.0f;
                    };
                    auto hasVectorGradient = [&](const Pale::float3& gradientValue) -> bool
                    {
                        return hasGradientComponent(gradientValue.x() * cameraBatchScale) ||
                            hasGradientComponent(gradientValue.y() * cameraBatchScale) ||
                            hasGradientComponent(gradientValue.z() * cameraBatchScale);
                    };
                    // Use exactly the same cleaned scale gradients as the optimizer.
                    const bool hasPositionGradient = lrPosition != 0.0f && hasVectorGradient(positionGradient);
                    const bool hasRotationGradient = lrRotation != 0.0f && hasVectorGradient(rotationGradient);
                    const bool hasScaleGradient = lrScale != 0.0f && (optimizerScaleGradientX != 0.0f || optimizerScaleGradientY != 0.0f);
                    const bool hasAlbedoGradient = lrAlbedo != 0.0f && hasVectorGradient(albedoGradient);
                    const bool hasOpacityGradient = lrOpacity != 0.0f && hasGradientComponent(
                        optimizerOpacityGradient);
                    const bool hasBetaGradient = lrBeta != 0.0f &&
                        hasGradientComponent(betaGradient * cameraBatchScale);
                    if (!(hasPositionGradient || hasRotationGradient || hasScaleGradient || hasAlbedoGradient ||
                        hasOpacityGradient || hasBetaGradient || roughnessGradient != 0.0f ||
                        metalnessGradient != 0.0f))
                    {
                        // Skip moment decay, momentum displacement, and further projection.
                        return;
                    }
                }

                const float positionUpdateX = adamUpdate(
                    cleanGradient(positionGradient.x() * cameraBatchScale),
                    positionM[primitiveIndex].x(),
                    positionV[primitiveIndex].x(),
                    lrPosition);
                const float positionUpdateY = adamUpdate(
                    cleanGradient(positionGradient.y() * cameraBatchScale),
                    positionM[primitiveIndex].y(),
                    positionV[primitiveIndex].y(),
                    lrPosition);
                const float positionUpdateZ = adamUpdate(
                    cleanGradient(positionGradient.z() * cameraBatchScale),
                    positionM[primitiveIndex].z(),
                    positionV[primitiveIndex].z(),
                    lrPosition);
                // Keep aligned with verify_positions_inplace in python/render_hooks.py.
                point.position.x() = clampValue(cleanParameter(point.position.x(), 0.0f) - positionUpdateX, -20.0f,
                                                20.0f);
                point.position.y() = clampValue(cleanParameter(point.position.y(), 0.0f) - positionUpdateY, -20.0f,
                                                20.0f);
                point.position.z() = clampValue(cleanParameter(point.position.z(), 0.0f) - positionUpdateZ, -20.0f,
                                                20.0f);

                float rotationDeltaX = -adamUpdate(
                    cleanGradient(rotationGradient.x() * cameraBatchScale),
                    rotationM[primitiveIndex].x(),
                    rotationV[primitiveIndex].x(),
                    lrRotation);
                float rotationDeltaY = -adamUpdate(
                    cleanGradient(rotationGradient.y() * cameraBatchScale),
                    rotationM[primitiveIndex].y(),
                    rotationV[primitiveIndex].y(),
                    lrRotation);
                float rotationDeltaZ = -adamUpdate(
                    cleanGradient(rotationGradient.z() * cameraBatchScale),
                    rotationM[primitiveIndex].z(),
                    rotationV[primitiveIndex].z(),
                    lrRotation);

                const float rotationLength = sycl::sqrt(
                    rotationDeltaX * rotationDeltaX +
                    rotationDeltaY * rotationDeltaY +
                    rotationDeltaZ * rotationDeltaZ);
                if (rotationLength > 1.0e-12f && sycl::isfinite(rotationLength))
                {
                    const float invRotationLength = 1.0f / sycl::fmax(rotationLength, 1.0e-12f);
                    const float axisX = rotationDeltaX * invRotationLength;
                    const float axisY = rotationDeltaY * invRotationLength;
                    const float axisZ = rotationDeltaZ * invRotationLength;

                    const float c = sycl::cos(rotationLength);
                    const float s = sycl::sin(rotationLength);
                    const float t = 1.0f - c;

                    const float r00 = t * axisX * axisX + c;
                    const float r01 = t * axisX * axisY - s * axisZ;
                    const float r10 = t * axisX * axisY + s * axisZ;
                    const float r11 = t * axisY * axisY + c;
                    const float r20 = t * axisX * axisZ - s * axisY;
                    const float r21 = t * axisY * axisZ + s * axisX;

                    Pale::float3 tangentU = normalizeOrFallback(point.tanU, Pale::float3{1.0f, 0.0f, 0.0f});
                    Pale::float3 tangentV = point.tanV - tangentU * dot3(tangentU, point.tanV);
                    const Pale::float3 fallbackV =
                        sycl::fabs(tangentU.y()) < 0.9f
                            ? Pale::float3{0.0f, 1.0f, 0.0f}
                            : Pale::float3{1.0f, 0.0f, 0.0f};
                    tangentV = normalizeOrFallback(tangentV, fallbackV - tangentU * dot3(tangentU, fallbackV));
                    const Pale::float3 tangentW = normalizeOrFallback(
                        cross3(tangentU, tangentV),
                        Pale::float3{0.0f, 0.0f, 1.0f});

                    Pale::float3 updatedTangentU =
                        tangentU * r00 +
                        tangentV * r10 +
                        tangentW * r20;
                    Pale::float3 updatedTangentV =
                        tangentU * r01 +
                        tangentV * r11 +
                        tangentW * r21;

                    updatedTangentU = normalizeOrFallback(updatedTangentU, tangentU);
                    updatedTangentV = updatedTangentV - updatedTangentU * dot3(updatedTangentU, updatedTangentV);
                    updatedTangentV = normalizeOrFallback(updatedTangentV, tangentV);

                    point.tanU = updatedTangentU;
                    point.tanV = updatedTangentV;
                }

                const float scaleUpdateX = adamUpdate(optimizerScaleGradientX, scaleM[primitiveIndex].x(), scaleV[primitiveIndex].x(), lrScale);
                const float scaleUpdateY = adamUpdate(optimizerScaleGradientY, scaleM[primitiveIndex].y(), scaleV[primitiveIndex].y(), lrScale);
                if (lrScale != 0.0f)
                {
                    if (useLogScale)
                    {
                        const float minLogScale = sycl::log(minSurfelScale);
                        const float maxLogScale = sycl::log(maxSurfelScale);
                        const float scaleX = physicalScaleX;
                        const float scaleY = physicalScaleY;
                        point.scale.x() = clampValue(
                            sycl::exp(clampValue(
                                sycl::log(scaleX) - scaleUpdateX, minLogScale, maxLogScale)),
                            minSurfelScale, maxSurfelScale);
                        point.scale.y() = clampValue(
                            sycl::exp(clampValue(
                                sycl::log(scaleY) - scaleUpdateY, minLogScale, maxLogScale)),
                            minSurfelScale, maxSurfelScale);
                    }
                    else
                    {
                        point.scale.x() = clampValue(
                            physicalScaleX - scaleUpdateX, minSurfelScale, maxSurfelScale);
                        point.scale.y() = clampValue(
                            physicalScaleY - scaleUpdateY, minSurfelScale, maxSurfelScale);
                    }
                }

                if (point.isEmissive()) return;
                const float albedoUpdateX = adamUpdate(
                    cleanGradient(albedoGradient.x() * cameraBatchScale),
                    albedoM[primitiveIndex].x(),
                    albedoV[primitiveIndex].x(),
                    lrAlbedo);
                const float albedoUpdateY = adamUpdate(
                    cleanGradient(albedoGradient.y() * cameraBatchScale),
                    albedoM[primitiveIndex].y(),
                    albedoV[primitiveIndex].y(),
                    lrAlbedo);
                const float albedoUpdateZ = adamUpdate(
                    cleanGradient(albedoGradient.z() * cameraBatchScale),
                    albedoM[primitiveIndex].z(),
                    albedoV[primitiveIndex].z(),
                    lrAlbedo);
                point.albedo.x() = clampValue(cleanParameter(point.albedo.x(), 0.0f) - albedoUpdateX, 0.0f, 1.0f);
                point.albedo.y() = clampValue(cleanParameter(point.albedo.y(), 0.0f) - albedoUpdateY, 0.0f, 1.0f);
                point.albedo.z() = clampValue(cleanParameter(point.albedo.z(), 0.0f) - albedoUpdateZ, 0.0f, 1.0f);

                const float opacityUpdate = adamUpdate(
                    optimizerOpacityGradient,
                    opacityM[primitiveIndex],
                    opacityV[primitiveIndex],
                    lrOpacity);
                point.opacity = clampValue(cleanParameter(point.opacity, 0.0f) - opacityUpdate, 0.0f, 1.0f);

                const float betaUpdate = adamUpdate(
                    cleanGradient(betaGradient * cameraBatchScale),
                    betaM[primitiveIndex],
                    betaV[primitiveIndex],
                    lrBeta);
                point.beta = clampValue(cleanParameter(point.beta, 1.0f) - betaUpdate, Pale::kBetaMin, Pale::kBetaMax);

                if (lrRoughness > 0.0f)
                {
                    const float update = adamUpdate(
                        roughnessGradient, roughnessM[primitiveIndex], roughnessV[primitiveIndex], lrRoughness);
                    point.roughness = clampValue(point.roughness - update, minimumRoughness, 1.0f);
                }
                if (lrMetalness > 0.0f)
                {
                    const float update = adamUpdate(
                        metalnessGradient, metalnessM[primitiveIndex], metalnessV[primitiveIndex], lrMetalness);
                    point.metalness = clampValue(point.metalness - update, 0.0f, 1.0f);
                }
            });
        if (timeKernel)
        {
            updateEvent.wait_and_throw();
        }
    }

    void freePointBvhRefitPlan(sycl::queue queue)
    {
        // USM frees do not wait for kernels holding these pointers.
        if (pointBvhRefitTasks || pointQbvhRefitTasks)
        {
            queue.wait_and_throw();
            sycl::free(pointBvhRefitTasks, queue);
            sycl::free(pointQbvhRefitTasks, queue);
        }
        pointBvhRefitTasks = nullptr;
        pointQbvhRefitTasks = nullptr;
        pointBvhRefitLevels.clear();
        pointQbvhRefitTaskCount = 0;
        pointBvhRefitPlanReady = false;
    }

    void ensurePointBvhRefitPlan(sycl::queue queue)
    {
        if (pointBvhRefitPlanReady) return;
        // Also clear a partially uploaded plan if a previous allocation failed.
        freePointBvhRefitPlan(queue);
        using Pale::PointBvhRefitDetail::NodeTask;
        std::vector<std::vector<NodeTask>> levels;
        std::vector<NodeTask> qbvhTasks;
        std::unordered_set<std::uint32_t> scheduledRanges;
        for (const Pale::InstanceRecord& instance : buildProducts.instances)
        {
            if (instance.geometryType != Pale::GeometryType::PointCloud ||
                !scheduledRanges.insert(instance.blasRangeIndex).second)
                continue;
            const auto range = buildProducts.bottomLevelRanges.at(instance.blasRangeIndex);
            std::vector<std::uint32_t> heights(range.nodeCount, 0u);
            // The builder appends both children after their parent. Schedule by
            // height, not storage depth, so each parent reads completed children.
            for (std::uint32_t remaining = range.nodeCount; remaining > 0u; --remaining)
            {
                const std::uint32_t index = remaining - 1u;
                const auto& node = buildProducts.bottomLevelNodes.at(range.firstNode + index);
                if (node.triCount == 0u)
                {
                    if (node.leftFirst <= index || node.leftFirst + 1u >= range.nodeCount)
                    {
                        throw std::runtime_error("Invalid point BVH child order for refit");
                    }
                    heights[index] = 1u + std::max(heights[node.leftFirst], heights[node.leftFirst + 1u]);
                }
                if (levels.size() <= heights[index]) levels.resize(heights[index] + 1u);
                levels[heights[index]].push_back({instance.blasRangeIndex, index});
            }
            if (sceneGpu.pointQbvhNodes && sceneGpu.pointQbvhRanges &&
                instance.blasRangeIndex < sceneGpu.pointQbvhRangeCount)
            {
                const auto packed = buildProducts.pointQbvhRanges.at(instance.blasRangeIndex);
                if (packed.firstNode + packed.nodeCount <= sceneGpu.pointQbvhNodeCount)
                {
                    for (std::uint32_t i = 0u; i < packed.nodeCount; ++i)
                    {
                        qbvhTasks.push_back({instance.blasRangeIndex, i});
                    }
                }
            }
        }
        std::vector<NodeTask> tasks;
        for (const auto& level : levels)
        {
            pointBvhRefitLevels.push_back({
                static_cast<std::uint32_t>(tasks.size()),
                static_cast<std::uint32_t>(level.size())
            });
            tasks.insert(tasks.end(), level.begin(), level.end());
        }
        if (!tasks.empty())
        {
            pointBvhRefitTasks = sycl::malloc_device<NodeTask>(tasks.size(), queue);
            if (!pointBvhRefitTasks) throw std::bad_alloc();
            queue.memcpy(pointBvhRefitTasks, tasks.data(), tasks.size() * sizeof(NodeTask)).wait_and_throw();
        }
        if (!qbvhTasks.empty())
        {
            pointQbvhRefitTasks = sycl::malloc_device<NodeTask>(qbvhTasks.size(), queue);
            if (!pointQbvhRefitTasks) throw std::bad_alloc();
            queue.memcpy(pointQbvhRefitTasks, qbvhTasks.data(), qbvhTasks.size() * sizeof(NodeTask)).wait_and_throw();
        }
        pointQbvhRefitTaskCount = qbvhTasks.size();
        pointBvhRefitPlanReady = true;
    }

    void launchPointBvhRefitKernel(sycl::queue queue)
    {
        if (!parallelBvhRefit)
        {
            const bool timeKernel = Pale::ScopedTimerDetail::isProfilingEnabled() ||
                Pale::ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug);
            Pale::ScopedTimer timer("Device optimizer: point BVH refit", spdlog::level::debug);
            auto event = launchSerialPointBvhRefitKernel(queue);
            if (timeKernel) event.wait_and_throw();
            return;
        }
        if (!sceneGpu.points || !sceneGpu.blasNodes || !sceneGpu.blasRanges ||
            !sceneGpu.tlasNodes || !sceneGpu.instances || !sceneGpu.transforms ||
            !sceneGpu.pointPermutation || !sceneGpu.pointTraversalData ||
            buildProducts.instances.empty() || sceneGpu.blasNodeCount == 0u ||
            sceneGpu.tlasNodeCount == 0u)
            return;

        ensurePointBvhRefitPlan(queue);
        const bool timeKernel = Pale::ScopedTimerDetail::isProfilingEnabled() ||
            Pale::ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug);
        Pale::ScopedTimer timer("Device optimizer: point BVH refit", spdlog::level::debug);
        const auto scene = sceneGpu;
        const auto* tasks = pointBvhRefitTasks;
        // DeviceSelector supplies an in-order queue: parameter updates precede
        // leaves, each level precedes its parents, and traversal follows refit.
        for (std::size_t level = 0; level < pointBvhRefitLevels.size(); ++level)
        {
            const auto range = pointBvhRefitLevels[level];
            if (range.nodeCount == 0u) continue;
            if (level == 0u)
            {
                queue.parallel_for<class PointBvhLeafRefitKernelTag>(
                    sycl::range<1>(range.nodeCount), [=](sycl::id<1> index)
                    {
                        Pale::PointBvhRefitDetail::refitNode<true>(scene, tasks[range.firstNode + index[0]]);
                    });
            }
            else
            {
                queue.parallel_for<class PointBvhInternalRefitKernelTag>(
                    sycl::range<1>(range.nodeCount), [=](sycl::id<1> index)
                    {
                        Pale::PointBvhRefitDetail::refitNode<false>(scene, tasks[range.firstNode + index[0]]);
                    });
            }
        }
        if (pointQbvhRefitTaskCount != 0u)
        {
            const auto* qbvhTasks = pointQbvhRefitTasks;
            queue.parallel_for<class PointQbvhRefitKernelTag>(
                sycl::range<1>(pointQbvhRefitTaskCount), [=](sycl::id<1> index)
                {
                    Pale::PointBvhRefitDetail::refitQbvhNode(scene, qbvhTasks[index[0]]);
                });
        }
        const auto instanceCount = static_cast<std::uint32_t>(buildProducts.instances.size());
        sycl::event refitEvent = queue.single_task<class PointTlasRefitKernelTag>([=]()
        {
            Pale::PointBvhRefitDetail::refitTlas(scene, instanceCount);
        });
        if (timeKernel) refitEvent.wait_and_throw();
    }

    sycl::event launchSerialPointBvhRefitKernel(sycl::queue queue)
    {
        if (!sceneGpu.points || !sceneGpu.blasNodes || !sceneGpu.blasRanges ||
            !sceneGpu.tlasNodes || !sceneGpu.instances || !sceneGpu.transforms ||
            !sceneGpu.pointPermutation || !sceneGpu.pointTraversalData)
        {
            return {};
        }

        const std::uint32_t instanceCount =
            static_cast<std::uint32_t>(buildProducts.instances.size());
        if (instanceCount == 0u || sceneGpu.blasNodeCount == 0u || sceneGpu.tlasNodeCount == 0u)
        {
            return {};
        }

        sycl::event refitEvent = queue.single_task<class PointBvhRefitKernelTag>(
            [scene = sceneGpu, instanceCount]()
            {
                using namespace Pale::PointBvhRefitDetail;

                for (std::uint32_t instanceIndex = 0u; instanceIndex < instanceCount; ++instanceIndex)
                {
                    const Pale::InstanceRecord& instance = scene.instances[instanceIndex];
                    if (instance.geometryType != Pale::GeometryType::PointCloud)
                    {
                        continue;
                    }

                    const Pale::BLASRange blasRange = scene.blasRanges[instance.blasRangeIndex];
                    if (blasRange.nodeCount == 0u)
                    {
                        continue;
                    }

                    Pale::BVHNode* nodes = scene.blasNodes + blasRange.firstNode;
                    Pale::PackedPointQBVHNode* qbvhNodes = nullptr;
                    std::uint32_t qbvhNodeCount = 0u;
                    if (scene.pointQbvhNodes != nullptr &&
                        scene.pointQbvhRanges != nullptr &&
                        instance.blasRangeIndex < scene.pointQbvhRangeCount)
                    {
                        const Pale::BLASRange qbvhRange = scene.pointQbvhRanges[instance.blasRangeIndex];
                        if (qbvhRange.nodeCount > 0u &&
                            qbvhRange.firstNode + qbvhRange.nodeCount <= scene.pointQbvhNodeCount)
                        {
                            qbvhNodes = scene.pointQbvhNodes + qbvhRange.firstNode;
                            qbvhNodeCount = qbvhRange.nodeCount;
                        }
                    }

                    for (int localNodeIndex = static_cast<int>(blasRange.nodeCount) - 1;
                         localNodeIndex >= 0;
                         --localNodeIndex)
                    {
                        const NodeTask task{
                            instance.blasRangeIndex,
                            static_cast<std::uint32_t>(localNodeIndex)
                        };
                        if (nodes[localNodeIndex].triCount > 0u)
                        {
                            refitNode<true>(scene, task);
                        }
                        else
                        {
                            refitNode<false>(scene, task);
                        }
                    }

                    if (qbvhNodes != nullptr)
                    {
                        for (std::uint32_t qbvhNodeIndex = 0u;
                             qbvhNodeIndex < qbvhNodeCount;
                             ++qbvhNodeIndex)
                        {
                            updatePackedPointQbvhNode(qbvhNodes[qbvhNodeIndex], nodes);
                        }
                    }
                }

                refitTlas(scene, instanceCount);
            });
        return refitEvent;
    }

    static py::dict makeZeroLossValuesDictionary()
    {
        py::dict result;
        result["total_rgb_loss_value"] = 0.0f;
        result["total_depth_distortion_loss_raw"] = 0.0f;
        result["total_depth_distortion_loss_weighted"] = 0.0f;
        result["total_normal_loss_raw"] = 0.0f;
        result["total_normal_loss_weighted"] = 0.0f;
        result["total_intra_slab_depth_loss_raw"] = 0.0f;
        result["total_intra_slab_depth_loss_weighted"] = 0.0f;
        result["total_loss_value"] = 0.0f;
        return result;
    }

    static void launchSurfaceRegularizerLossAccumulationKernel(
        sycl::queue queue,
        const Pale::SensorGPU& sensor,
        float* depthDistortionSum,
        float* normalConsistencySum,
        float* intraSlabDepthSum,
        std::uint32_t* intraSlabDepthActiveSlabCount,
        bool useDepthDistortion,
        bool useNormalConsistency,
        bool useIntraSlabDepth)
    {
        const std::uint32_t pixelCount = sensor.width * sensor.height;
        if (pixelCount == 0u)
        {
            return;
        }

        if (useDepthDistortion && (!sensor.depthDistortionBuffer || !depthDistortionSum))
        {
            throw std::runtime_error(
                "launchSurfaceRegularizerLossAccumulationKernel: missing depth distortion buffers");
        }
        if (useNormalConsistency &&
            (!sensor.visibleNormalBuffer ||
                !sensor.normalFromDepthBuffer ||
                !normalConsistencySum))
        {
            throw std::runtime_error(
                "launchSurfaceRegularizerLossAccumulationKernel: missing normal consistency buffers");
        }
        if (useIntraSlabDepth &&
            (!sensor.intraSlabDepthBuffer || !sensor.intraSlabDepthActiveSlabCountBuffer ||
                !intraSlabDepthSum || !intraSlabDepthActiveSlabCount))
        {
            throw std::runtime_error(
                "launchSurfaceRegularizerLossAccumulationKernel: missing intra-slab depth buffers");
        }

        queue.parallel_for<class SurfaceRegularizerLossAccumulationKernelTag>(
            sycl::range<1>(pixelCount),
            [depthDistortionBuffer = sensor.depthDistortionBuffer,
                visibleNormalBuffer = sensor.visibleNormalBuffer,
                normalFromDepthBuffer = sensor.normalFromDepthBuffer,
                intraSlabDepthBuffer = sensor.intraSlabDepthBuffer,
                intraSlabDepthCountBuffer = sensor.intraSlabDepthActiveSlabCountBuffer,
                depthDistortionSum,
                normalConsistencySum,
                intraSlabDepthSum,
                normalRotation = Pale::cameraNormalRotation(sensor),
                intraSlabDepthActiveSlabCount,
                useDepthDistortion,
                useNormalConsistency,
                useIntraSlabDepth](sycl::id<1> pixelId)
            {
                const std::uint32_t pixelIndex = static_cast<std::uint32_t>(pixelId[0]);

                auto clean = [](float value) -> float
                {
                    return sycl::isfinite(value) ? value : 0.0f;
                };

                if (useDepthDistortion)
                {
                    const float depthValue = clean(depthDistortionBuffer[pixelIndex]);
                    auto depthAtomic = sycl::atomic_ref<
                        float,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space>(*depthDistortionSum);
                    depthAtomic.fetch_add(depthValue);
                }


                if (useIntraSlabDepth)
                {
                    const float lossValue = clean(intraSlabDepthBuffer[pixelIndex]);
                    const std::uint32_t activeCount = intraSlabDepthCountBuffer[pixelIndex];
                    auto lossAtomic = sycl::atomic_ref<
                        float,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space>(*intraSlabDepthSum);
                    lossAtomic.fetch_add(lossValue);
                    auto countAtomic = sycl::atomic_ref<
                        std::uint32_t,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space>(*intraSlabDepthActiveSlabCount);
                    countAtomic.fetch_add(activeCount);
                }


                if (useNormalConsistency)
                {
                    float targetOpacity;
                    const auto residual = Pale::cameraNormalResidual(normalRotation, visibleNormalBuffer[pixelIndex],
                        normalFromDepthBuffer[pixelIndex], targetOpacity);
                    const float loss = Pale::sum(sycl::fabs(residual.v));
                    if (loss > 0.0f) {
                        auto normalAtomic = sycl::atomic_ref<float, sycl::memory_order::relaxed,
                            sycl::memory_scope::device, sycl::access::address_space::global_space>(*normalConsistencySum);
                        normalAtomic.fetch_add(loss);
                    }
                }
            });
    }

    static void launchSurfaceRegularizerAdjointFillKernel(
        sycl::queue queue,
        const Pale::SensorGPU& sensor,
        float depthDistortionWeight,
        float normalConsistencyWeight,
        float intraSlabDepthWeight,
        const std::uint32_t* intraSlabDepthActiveSlabCount,
        bool useDepthDistortion,
        bool useNormalConsistency,
        bool useIntraSlabDepth)
    {
        const std::uint32_t pixelCount = sensor.width * sensor.height;
        if (pixelCount == 0u)
        {
            return;
        }

        if (!sensor.depthDistortionAdjointBuffer ||
            !sensor.intraSlabDepthAdjointBuffer ||
            !sensor.visibleNormalAdjointBuffer ||
            !sensor.normalFromDepthAdjointBuffer ||
            !sensor.medianDepthAdjointBuffer)
        {
            throw std::runtime_error(
                "launchSurfaceRegularizerAdjointFillKernel: missing surface regularizer adjoint buffers");
        }
        if (useNormalConsistency &&
            (!sensor.visibleNormalBuffer || !sensor.normalFromDepthBuffer))
        {
            throw std::runtime_error(
                "launchSurfaceRegularizerAdjointFillKernel: missing normal consistency forward buffers");
        }

        const float depthScale = useDepthDistortion
                                     ? depthDistortionWeight / static_cast<float>(pixelCount)
                                     : 0.0f;
        queue.parallel_for<class SurfaceRegularizerAdjointFillKernelTag>(
            sycl::range<1>(pixelCount),
            [visibleNormalBuffer = sensor.visibleNormalBuffer,
                normalFromDepthBuffer = sensor.normalFromDepthBuffer,
                depthDistortionAdjointBuffer = sensor.depthDistortionAdjointBuffer,
                intraSlabDepthAdjointBuffer = sensor.intraSlabDepthAdjointBuffer,
                intraSlabDepthCountBuffer = sensor.intraSlabDepthActiveSlabCountBuffer,
                visibleNormalAdjointBuffer = sensor.visibleNormalAdjointBuffer,
                normalFromDepthAdjointBuffer = sensor.normalFromDepthAdjointBuffer,
                medianDepthAdjointBuffer = sensor.medianDepthAdjointBuffer,
                depthScale,
                normalScale = normalConsistencyWeight / static_cast<float>(pixelCount),
                normalRotation = Pale::cameraNormalRotation(sensor),
                intraSlabDepthWeight, intraSlabDepthActiveSlabCount,
                useIntraSlabDepth,
                useNormalConsistency](sycl::id<1> pixelId)
            {
                const float intraSlabDepthScale = useIntraSlabDepth
                    ? intraSlabDepthWeight / static_cast<float>(sycl::max(*intraSlabDepthActiveSlabCount, 1u)) : 0.0f;
                const std::uint32_t pixelIndex = static_cast<std::uint32_t>(pixelId[0]);

                depthDistortionAdjointBuffer[pixelIndex] = depthScale;
                intraSlabDepthAdjointBuffer[pixelIndex] =
                    useIntraSlabDepth && intraSlabDepthCountBuffer[pixelIndex] > 0u
                        ? intraSlabDepthScale
                        : 0.0f;
                medianDepthAdjointBuffer[pixelIndex] = 0.0f;

                Pale::float4 visibleAdjoint{0.0f, 0.0f, 0.0f, 0.0f};
                Pale::float4 depthAdjoint{0.0f, 0.0f, 0.0f, 0.0f};

                if (useNormalConsistency)
                {
                    Pale::normalConsistencyAdjoints(normalRotation, visibleNormalBuffer[pixelIndex],
                        normalFromDepthBuffer[pixelIndex], normalScale, visibleAdjoint, depthAdjoint);
                }

                visibleNormalAdjointBuffer[pixelIndex] = visibleAdjoint;
                normalFromDepthAdjointBuffer[pixelIndex] = depthAdjoint;
            });
    }

    bool syncPointParametersFromGpuIfDirty()
    {
        return syncPointParametersFromGpu(false);
    }

    bool syncPointParametersFromGpu(bool forceSync)
    {
        if (!forceSync && !devicePointParametersDirty)
        {
            return false;
        }
        if (!sceneGpu.points || sceneGpu.pointCount == 0u)
        {
            devicePointParametersDirty = false;
            return false;
        }
        if (!assetManager)
        {
            throw std::runtime_error("sync_point_parameters_from_gpu: assetManager is null");
        }

        const std::size_t pointCount = sceneGpu.pointCount;
        std::vector<Pale::Point> hostPoints(pointCount);
        auto queue = deviceSelector->getQueue();
        queue.memcpy(hostPoints.data(), sceneGpu.points, pointCount * sizeof(Pale::Point)).wait_and_throw();

        buildProducts.points = hostPoints;

        auto pointAssetSharedPtr = assetManager->get<Pale::PointAsset>(pointCloudAssetHandle);
        if (!pointAssetSharedPtr)
        {
            throw std::runtime_error(
                "sync_point_parameters_from_gpu: failed to get PointAsset for dynamic point cloud");
        }

        Pale::PointAsset& pointAsset = *pointAssetSharedPtr;
        if (pointAsset.points.empty())
        {
            throw std::runtime_error("sync_point_parameters_from_gpu: PointAsset has no PointGeometry blocks");
        }

        Pale::PointGeometry& pointGeometry = pointAsset.points.front();
        pointGeometry.positions.resize(pointCount);
        pointGeometry.quat.resize(pointCount);
        pointGeometry.scales.resize(pointCount);
        pointGeometry.albedos.resize(pointCount);
        pointGeometry.roughnesses.resize(pointCount);
        pointGeometry.metalnesses.resize(pointCount);
        pointGeometry.opacities.resize(pointCount);
        pointGeometry.shapes.resize(pointCount);
        pointGeometry.betas.resize(pointCount);
        pointGeometry.powers.resize(pointCount);
        pointGeometry.emission.resize(pointCount);

        for (std::size_t pointIndex = 0; pointIndex < pointCount; ++pointIndex)
        {
            const Pale::Point& point = hostPoints[pointIndex];
            pointGeometry.positions[pointIndex] =
                glm::vec3(point.position.x(), point.position.y(), point.position.z());
            pointGeometry.quat[pointIndex] = quaternionFromFrame(point.tanU, point.tanV);
            pointGeometry.scales[pointIndex] = glm::vec2(point.scale.x(), point.scale.y());
            pointGeometry.albedos[pointIndex] =
                glm::vec3(point.albedo.x(), point.albedo.y(), point.albedo.z());
            pointGeometry.opacities[pointIndex] = point.opacity;
            pointGeometry.roughnesses[pointIndex] = point.roughness;
            pointGeometry.metalnesses[pointIndex] = point.metalness;
            pointGeometry.shapes[pointIndex] = point.shape;
            pointGeometry.betas[pointIndex] = point.beta;
            pointGeometry.powers[pointIndex] = point.isEmissive();
            pointGeometry.emission[pointIndex] = glm::vec3(point.emission.x(), point.emission.y(), point.emission.z());
        }

        devicePointParametersDirty = false;
        return true;
    }

    static void freeTrainingTarget(TrainingTargetDevice& target, sycl::queue queue)
    {
        if (target.rgba)
        {
            sycl::free(target.rgba, queue);
            target.rgba = nullptr;
        }
        if (target.loss)
        {
            sycl::free(target.loss, queue);
            target.loss = nullptr;
        }
        target.width = 0;
        target.height = 0;
    }

    void freeTrainingTargets(sycl::queue queue)
    {
        if (denoiseAdjoints) sycl::free(denoiseAdjoints, queue);
        denoiseAdjoints = nullptr;
        denoiseCapacity = 0;
        for (auto& [cameraName, target] : trainingTargets)
        {
            freeTrainingTarget(target, queue);
        }
        trainingTargets.clear();
    }

    static void ensureTrainingTargetCapacity(TrainingTargetDevice& target,
                                             const std::string& cameraName,
                                             std::uint32_t width,
                                             std::uint32_t height,
                                             sycl::queue queue)
    {
        const bool sameShape =
            target.rgba != nullptr &&
            target.loss != nullptr &&
            target.width == width &&
            target.height == height;
        if (sameShape)
        {
            return;
        }

        freeTrainingTarget(target, queue);
        target.cameraName = cameraName;
        target.width = width;
        target.height = height;

        const std::size_t pixelCount = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        target.rgba = sycl::malloc_device<Pale::float4>(pixelCount, queue);
        // Optimized RGB objective, weighted alpha loss, and linear-RGB half-MSE.
        target.loss = sycl::malloc_device<float>(3u, queue);
        if (!target.rgba || !target.loss)
        {
            throw std::runtime_error("ensureTrainingTargetCapacity: failed to allocate device target buffers");
        }
    }

    void freeSurfaceRegularizerScratch(sycl::queue queue)
    {
        if (surfaceRegularizerScratch.sums) sycl::free(surfaceRegularizerScratch.sums, queue);
        if (surfaceRegularizerScratch.counts) sycl::free(surfaceRegularizerScratch.counts, queue);
        surfaceRegularizerScratch = {};
    }

    void ensureSurfaceRegularizerScratchCapacity(std::size_t cameraCount, sycl::queue queue)
    {
        if (cameraCount <= surfaceRegularizerScratch.cameraCapacity &&
            surfaceRegularizerScratch.sums && surfaceRegularizerScratch.counts)
            return;

        queue.wait_and_throw();
        const std::size_t capacity = std::max<std::size_t>(cameraCount, 1u);
        float* sums = nullptr;
        std::uint32_t* counts = nullptr;
        try
        {
            sums = sycl::malloc_device<float>(3u * capacity, queue);
            counts = sycl::malloc_device<std::uint32_t>(capacity, queue);
            if (!sums || !counts)
            {
                throw std::runtime_error("Failed to allocate surface regularizer loss buffers");
            }
        }
        catch (...)
        {
            if (sums) sycl::free(sums, queue);
            if (counts) sycl::free(counts, queue);
            throw;
        }
        freeSurfaceRegularizerScratch(queue);
        surfaceRegularizerScratch = {capacity, sums, counts};
    }

    static float relativeDensificationWeight(
        const Pale::float4& rendered, const Pale::float4& target, float floorSquared)
    {
        const float meanSquaredRadiance = (
            rendered.x() * rendered.x() + rendered.y() * rendered.y() + rendered.z() * rendered.z() +
            target.x() * target.x() + target.y() * target.y() + target.z() * target.z()) / 6.0f;
        return 1.0f / (meanSquaredRadiance + floorSquared);
    }

    void launchRgbLossAdjointKernel(sycl::queue queue,
                                    Pale::SensorGPU& sensor,
                                    TrainingTargetDevice& target,
                                    const RgbLossOptions& options,
                                    bool writeAdjoints = true)
    {
        if (!sensor.framebuffer || !target.rgba || !target.loss)
        {
            throw std::runtime_error("launchRgbLossAdjointKernel: missing framebuffer or target buffer");
        }
        if (sensor.width != target.width || sensor.height != target.height)
        {
            throw std::runtime_error("launchRgbLossAdjointKernel: sensor/target resolution mismatch");
        }

        const std::uint32_t pixelCount = sensor.width * sensor.height;
        sensor.alphaAdjointEnabled = options.alphaLossWeight > 0.0f;
        sensor.alphaLossOpacityOnly = options.alphaLossOpacityOnly;
        const auto coverageSettings = pathTracer->getSettings();
        if (sensor.alphaAdjointEnabled) Pale::requireCameraCoverageSupport(coverageSettings);
        auto coverageScene = sceneGpu;
        coverageScene.profileCounters = nullptr;
        const float invElementCount = pixelCount > 0u
                                          ? 1.0f / (static_cast<float>(pixelCount) * 3.0f)
                                          : 0.0f;

        // Selected batches copy SensorGPU by value: allocate on the owner so
        // the buffer survives subsequent batches and is freed with that sensor.
        auto& owner = sensorsForward.at(sensor.cameraSlotIndex);
        if (writeAdjoints && options.relativeDensification && !owner.relativeDensificationWeightBuffer && pixelCount > 0u)
        {
            owner.relativeDensificationWeightBuffer = sycl::malloc_device<float>(pixelCount, queue);
            if (!owner.relativeDensificationWeightBuffer) throw std::bad_alloc();
        }
        sensor.relativeDensificationWeightBuffer = owner.relativeDensificationWeightBuffer;

        sensor.relativeDensification = options.relativeDensification;
        sensor.densificationFullPosition = options.densificationFullPosition;
        sensor.densificationImageSpace = options.densificationImageSpace;
        const float floorSquared = options.densificationRadianceFloor * options.densificationRadianceFloor;

        // The loss reads neighboring predictions. Write its source out of place
        // until the transpose pass. The in-order queue reuses one image across cameras.
        const bool filteredBackward = options.denoiseForward && writeAdjoints;
        if (filteredBackward && pixelCount > denoiseCapacity) {
            queue.wait_and_throw();
            auto* buffer = sycl::malloc_device<Pale::float4>(pixelCount, queue);
            if (!buffer) throw std::bad_alloc();
            if (denoiseAdjoints) sycl::free(denoiseAdjoints, queue);
            denoiseAdjoints = buffer;
            denoiseCapacity = pixelCount;
        }
        auto* source = filteredBackward ? denoiseAdjoints : sensor.framebuffer;
        queue.fill(target.loss, 0.0f, 3u);

        queue.parallel_for<class RgbLossAdjointKernelTag>(
            sycl::range<1>(pixelCount),
            [framebuffer = sensor.framebuffer, source, denoise = options.denoiseForward,
                width = sensor.width, height = sensor.height,
                densificationWeights = sensor.relativeDensificationWeightBuffer,
                targetRgba = target.rgba,
                lossOut = target.loss,
                camera = sensor.camera, coverageSettings, coverageScene,
                alphaLossWeight = options.alphaLossWeight,
                alphaLossAbsolute = options.alphaLossAbsolute,
                invElementCount, relativeDensification = options.relativeDensification,
                floorSquared, rgbAsinhScale = options.rgbAsinhScale, writeAdjoints](sycl::id<1> pixelId)
            {
                const std::uint32_t pixelIndex = static_cast<std::uint32_t>(pixelId[0]);
                const auto raw = framebuffer[pixelIndex];
                const auto rendered = denoise
                    ? denoiseTrainingPixel(framebuffer, targetRgba, width, height, pixelIndex)
                    : raw;
                const Pale::float4 targetPixel = targetRgba[pixelIndex];
                // Compare at the same spatial bandwidth. Comparing D(I) to T
                // produces a nonzero camera source even when I equals T.
                const auto reference = denoise
                    ? denoiseTrainingPixel(targetRgba, targetRgba, width, height, pixelIndex)
                    : targetPixel;

                auto residual = [rgbAsinhScale](float prediction, float reference) {
                    if (rgbAsinhScale == 0.0f) return prediction - reference;
                    return rgbAsinhScale * (sycl::asinh(prediction / rgbAsinhScale) -
                                            sycl::asinh(reference / rgbAsinhScale));
                };
                auto pullback = [rgbAsinhScale](float prediction) {
                    if (rgbAsinhScale == 0.0f) return 1.0f;
                    return rgbAsinhScale / sycl::hypot(prediction, rgbAsinhScale);
                };
                const float diffR = residual(rendered.x(), reference.x());
                const float diffG = residual(rendered.y(), reference.y());
                const float diffB = residual(rendered.z(), reference.z());
                const float l2Contribution =
                    0.5f * (diffR * diffR + diffG * diffG + diffB * diffB) * invElementCount;

                auto lossAtomic = sycl::atomic_ref<
                    float,
                    sycl::memory_order::relaxed,
                    sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(lossOut[0]);
                lossAtomic.fetch_add(l2Contribution);
                const float rawR = raw.x() - targetPixel.x();
                const float rawG = raw.y() - targetPixel.y();
                const float rawB = raw.z() - targetPixel.z();
                auto linearL2Atomic = sycl::atomic_ref<
                    float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(lossOut[2]);
                linearL2Atomic.fetch_add(0.5f * (rawR*rawR + rawG*rawG + rawB*rawB) * invElementCount);

                float barAlpha = 0.0f;
                if (alphaLossWeight > 0.0f) {
                    const auto ray = Pale::makePrimaryRayFromPixelJitteredFov(camera,
                        float(pixelIndex % camera.width), float(pixelIndex / camera.width), 0.0f, 0.0f);
                    const auto coverage = Pale::traceCameraCoverage(ray, coverageScene, coverageSettings,
                        [](const Pale::PointCloudLocalLayer &, std::uint32_t) {});
                    if (coverage.interacted && coverage.complete) {
                        const float diffAlpha = rendered.w() - targetPixel.w();
                        // RGB is a mean over 3N elements; alpha is a mean over N rays.
                        const float alphaDerivative = alphaLossAbsolute
                            ? (diffAlpha > 0.0f ? 1.0f : (diffAlpha < 0.0f ? -1.0f : 0.0f))
                            : diffAlpha;
                        barAlpha = alphaLossWeight * alphaDerivative * (3.0f * invElementCount);
                        auto alphaAtomic = sycl::atomic_ref<float, sycl::memory_order::relaxed,
                            sycl::memory_scope::device, sycl::access::address_space::global_space>(lossOut[1]);
                        alphaAtomic.fetch_add(alphaLossAbsolute
                            ? alphaLossWeight * sycl::fabs(diffAlpha) * (3.0f * invElementCount)
                            : 0.5f * diffAlpha * barAlpha);
                    }
                }

                if (!writeAdjoints) return;
                if (densificationWeights)
                    densificationWeights[pixelIndex] = relativeDensification
                        ? relativeDensificationWeight(rendered, reference, floorSquared) : 0.0f;

                source[pixelIndex] = Pale::float4{
                    diffR * pullback(rendered.x()) * invElementCount,
                    diffG * pullback(rendered.y()) * invElementCount,
                    diffB * pullback(rendered.z()) * invElementCount,
                    barAlpha
                };
            });
        if (filteredBackward) {
            queue.parallel_for<class TrainingDenoiserTransposeTag>(
                sycl::range<1>(pixelCount),
                [source, guide = target.rgba, output = sensor.framebuffer,
                 width = sensor.width, height = sensor.height](sycl::id<1> i) {
                    output[i[0]] = denoiseTrainingPixel(source, guide, width, height, i[0]);
                });
        }
    }

    std::unique_ptr<Pale::AssetManager> assetManager{};
    std::shared_ptr<Pale::Scene> scene{};
    std::unique_ptr<Pale::DeviceSelector> deviceSelector{};
    Pale::PathTracerSettings m_settings{};

    std::vector<Pale::SensorGPU> sensorsForward{};
    std::unique_ptr<Pale::PathTracer> pathTracer{};
    std::vector<Pale::DebugImages> debugImages;

    Pale::AssetHandle pointCloudAssetHandle{};

    Pale::SceneBuild::BuildProducts buildProducts{};
    Pale::GPUSceneBuffers sceneGpu{};
    Pale::RenderProfilingCounters* deviceProfilingCounters{nullptr};
    bool gpuCounterProfilingEnabled{false};
    Pale::PointGradients gradients{};
    Pale::PointGradients depthDistortionGradients{};
    Pale::PointGradients normalConsistencyGradients{};
    Pale::PointGradients intraSlabDepthGradients{};
    Pale::PrimalActivityStats primalActivityStats{};
    bool primalActivityTrackingEnabled{false};
    std::unordered_map<std::string, TrainingTargetDevice> trainingTargets{};
    Pale::float4* denoiseAdjoints = nullptr;
    size_t denoiseCapacity = 0;
    SurfaceRegularizerScratch surfaceRegularizerScratch{};
    Pale::DensificationAccumulator densificationAccumulator{};
    DeviceAdamState deviceTrainingState{};
    bool devicePointParametersDirty{false};
    bool parallelBvhRefit{true};
    bool pointBvhRefitPlanReady{false};
    Pale::PointBvhRefitDetail::NodeTask* pointBvhRefitTasks{nullptr};
    Pale::PointBvhRefitDetail::NodeTask* pointQbvhRefitTasks{nullptr};
    std::vector<Pale::BLASRange> pointBvhRefitLevels{};
    std::size_t pointQbvhRefitTaskCount{0};

    // Adjoint buffers
    bool adjointBuffersAllocated{false};
    float* adjointFramebuffer{nullptr};
    float* adjointFramebufferGrad{nullptr};
    Pale::float3* gradientPkBuffer{nullptr};
    size_t gradCount{1024}; // set to your point count or resize after build
};

// ---- pybind11 module ----
PYBIND11_MODULE(pale, m)
{
    m.attr("IMAGE_SPACE_DENSIFICATION") = true;
    m.attr("IMAGE_SPACE_DENSIFICATION_COORDINATES") = "ndc";
    m.attr("BETA_MIN") = Pale::kBetaMin;
    m.attr("BETA_MAX") = Pale::kBetaMax;
    m.attr("SUPPORTS_HDR_TRAINING") = true;
    m.def("denoise_training_rgb", &denoiseTrainingRgb, py::arg("image"), py::arg("target"),
          "Apply the symmetric training filter to linear RGB or its adjoint.");
    m.attr("GGX_MIN_ROUGHNESS") = Pale::kMinimumGgxRoughness;
    m.def("emitter_spectral_basis", &Pale::spectrum::basis, py::arg("wavelength_nm"));
    m.def("default_emitter_response", &Pale::spectrum::relativeResponse);
    m.def("integrate_emitter_response", &Pale::spectrum::integrateResponse, py::arg("wavelengths_nm"), py::arg("rgb_sensitivity"));
    m.def("enable_adjoint_kernel_progress", &Pale::enableAdjointKernelProgress);
    m.def("adjoint_kernel_progress_message", &Pale::adjointKernelProgressMessage);
    py::class_<PythonRenderer>(m, "Renderer")
        .def(py::init<
                 const std::string&,
                 const std::string&,
                 const std::string&,
                 const py::dict&>(),
             py::arg("assetRootDir"),
             py::arg("sceneXml") = "cbox_custom.xml",
             py::arg("pointCloudFile") = "initial.ply",
             py::arg("settings") = py::dict()
        ).def("supports_zero_gradient_surfel_skipping", [](const PythonRenderer &) -> bool { return true; })
        .def("supports_optional_log_scale", [](const PythonRenderer&) -> bool { return true; })
        .def("set_traversal_sampling_options", &PythonRenderer::set_traversal_sampling_options,
             py::arg("options"),
             "Synchronize and set the event limit or adjoint proposal/SPP without rebuilding the scene. "
             "The event limit also applies to forward rendering. Unsupported keys and out-of-capacity limits are rejected.")
        .def("set_profiling_enabled", &PythonRenderer::set_profiling_enabled,
             py::arg("timers") = true, py::arg("counters") = false,
             "Enable the viewer's process-wide wall timers and this renderer's software GPU counters. "
             "Counters perturb execution; measure timings separately. Does not reset existing records.")
        .def("reset_profiling_stats", &PythonRenderer::reset_profiling_stats,
             "Synchronize and reset the shared timer records and this renderer's counters.")
        .def("get_profiling_stats", &PythonRenderer::get_profiling_stats,
             "Synchronize and snapshot raw viewer timer records, exact counter field names and scene counts. "
             "Reading does not reset the accumulated measurement window.")
        .def("get_backward_allocation_stats", &PythonRenderer::get_backward_allocation_stats,
             "Report allocated backward gradient bytes, sensor adjoint bytes, and ray scratch state.")
        .def("set_direct_light_sampling", &PythonRenderer::set_direct_light_sampling,
             py::arg("samples_per_light"), py::arg("pass_offset") = 0,
             "Set the samples per emitter and the first direct-light pass for a resident scene.")
        .def("set_forward_path_sampling", &PythonRenderer::set_forward_path_sampling,
             py::arg("bounces"), py::arg("samples"), py::arg("sample_offset") = 0,
             "Set the bounce limit and independent sample range for subsequent forward path renders.")
        .def("render_forward", &PythonRenderer::render_forward, py::arg("camera_name") = "",
             py::arg("depth_provenance") = false,
             "Optional median_primitive_index identifies the hard surfel that selects the surface or slab. Missing and mesh owners return UINT32_MAX.")
        .def("upload_training_targets",
             &PythonRenderer::upload_training_targets,
             py::arg("target_images"))
        .def("evaluate_loss_from_current_forward", &PythonRenderer::evaluate_loss_from_current_forward,
             py::arg("camera_names"), py::arg("options") = py::dict(),
             "Evaluate RGB and masked alpha losses from the current RAW forward framebuffer without overwriting it.")
        .def("render_rgb_loss_backward",
             &PythonRenderer::render_rgb_loss_backward,
             py::arg("camera_names"),
             py::arg("options") = py::dict())
        .def("render_training_step", &PythonRenderer::render_training_step,
             py::arg("camera_names"), py::arg("options") = py::dict())
        .def("render_rgb_training_step",
             &PythonRenderer::render_rgb_training_step,
             py::arg("camera_names"),
             py::arg("options") = py::dict())
        .def("render_rgb_backward_from_current_forward",
             &PythonRenderer::render_rgb_backward_from_current_forward,
             py::arg("camera_names"),
             py::arg("options") = py::dict())
        .def("render_forward_surface_regularizer_loss_and_adjoint",
             &PythonRenderer::render_forward_surface_regularizer_loss_and_adjoint,
             py::arg("camera_names"),
             py::arg("options") = py::dict())
        .def("render_surface_regularizers_backward_from_current_adjoint",
             &PythonRenderer::render_surface_regularizers_backward_from_current_adjoint,
             py::arg("camera_names"),
             py::arg("return_gradients") = false)
        .def("apply_device_training_step",
             &PythonRenderer::apply_device_training_step,
             py::arg("options") = py::dict())
        .def("get_training_camera_names", &PythonRenderer::getTrainingCameras)
        .def("get_camera_names", &PythonRenderer::getCameraNames)
        .def("render_backward", &PythonRenderer::render_backward, py::arg("targetRgb32f"))
        .def("render_depth_distortion_backward",
             &PythonRenderer::render_depth_distortion_backward,
             py::arg("depthDistortionGrad32f"))
        .def("render_normal_consistency_backward",
             &PythonRenderer::render_normal_consistency_backward,
             py::arg("visibleNormalGrad32f"),
             py::arg("normalFromDepthGrad32f"))
        .def("get_emitter_amplitudes", &PythonRenderer::get_emitter_amplitudes)
        .def("get_point_parameters", &PythonRenderer::get_point_parameters)
        .def("get_surface_overlap_stats", &PythonRenderer::get_surface_overlap_stats,
             py::arg("camera_names") = std::vector<std::string>{},
             "Current full-footprint slab membership in canonical point order; empty camera list uses all scene cameras.")
        .def("get_densification_camera_sums", &PythonRenderer::get_densification_camera_sums)
        .def("get_densification_stats", &PythonRenderer::get_densification_stats)
        .def("reset_densification_stats", &PythonRenderer::reset_densification_stats)
        .def("upload_densification_stats", &PythonRenderer::upload_densification_stats, py::arg("state"))
        .def("get_primal_activity_stats",
             &PythonRenderer::get_primal_activity_stats)
        .def("sync_point_parameters_from_gpu", &PythonRenderer::sync_point_parameters_from_gpu)
        .def("capture_device_adam_state", &PythonRenderer::capture_device_adam_state)
        .def("upload_device_adam_state",
             &PythonRenderer::upload_device_adam_state,
             py::arg("state"))
        .def("apply_point_optimization", &PythonRenderer::apply_point_optimization, py::arg("parameters"))
        .def("add_points", &PythonRenderer::add_new_points, py::arg("parameters"))
        .def("remove_points", &PythonRenderer::remove_points, py::arg("parameters"))
        .def("rebuild_bvh", &PythonRenderer::rebuild_bvh)
        .def("set_point_properties",
             &PythonRenderer::set_point_properties,
             py::arg("translation3"), py::arg("rotation_quat4"),
             py::arg("scale3"), py::arg("albedo3"),
             py::arg("opacity"), py::arg("beta"),
             py::arg("index") = -1)
        .def("set_point_opacity", &PythonRenderer::set_point_opacity, py::arg("opacity"), py::arg("index"))
        .def("set_point_translation", &PythonRenderer::set_point_translation, py::arg("translation"),
             py::arg("axis"), py::arg("index"))
        .def("set_point_albedo", &PythonRenderer::set_point_albedo, py::arg("intensity"), py::arg("axis"),
             py::arg("index"))
        .def("set_point_rotation_degrees", &PythonRenderer::set_point_rotation_degrees, py::arg("rotation_deg"),
             py::arg("axis"), py::arg("index"))
        .def("set_point_scale", &PythonRenderer::set_point_scale, py::arg("scale"), py::arg("axis"),
             py::arg("index"))
        .def("set_point_beta", &PythonRenderer::set_point_beta, py::arg("beta"), py::arg("index")).def(
            "render_surface_regularizers_backward",
            &PythonRenderer::render_surface_regularizers_backward,
            py::arg("camera_names"),
            py::arg("depth_distortion_grad_images"),
            py::arg("visible_normal_grad_images"),
            py::arg("normal_from_depth_grad_images"),
            py::arg("intra_slab_depth_grad_images"))
        .def("render_surface_regularizers_backward_no_gradients",
             &PythonRenderer::render_surface_regularizers_backward_no_gradients,
             py::arg("camera_names"),
             py::arg("depth_distortion_grad_images"),
             py::arg("visible_normal_grad_images"),
             py::arg("normal_from_depth_grad_images"),
             py::arg("intra_slab_depth_grad_images"));
}
