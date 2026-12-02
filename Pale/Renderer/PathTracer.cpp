//
// Created by magnus-desktop on 8/28/25.
//
module;

#include <sycl/sycl.hpp>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include "Kernels/SyclBridge.h"
#include "Kernels/ForwardPathTracing.h"
#include "Kernels/KernelHelpers.h"
#include "AdjointKernelProgress.h"
#include "Core/ScopedTimer.h"

module Pale.Render.PathTracer;

import Pale.Utils.ImageIO;
import Pale.Utils.StringFormatting;
import Pale.Log;
import Pale.Render.BVH;

namespace Pale {
    static void logAllocationMemory(const char *groupName, const char *allocationName, std::size_t bytes,
                                    std::size_t totalBytes) {
        const double percentage = totalBytes > 0
                                      ? 100.0 * static_cast<double>(bytes) / static_cast<double>(totalBytes)
                                      : 0.0;
        Log::PA_INFO("{} memory: {} = {} ({:.2f}% of {})", groupName, allocationName, Utils::formatBytes(bytes),
                     percentage, Utils::formatBytes(totalBytes));
    }

    PathTracer::PathTracer(sycl::queue q, const PathTracerSettings &settings) : m_queue(q), m_settings(settings),
        m_sessionSeed(settings.random.seed) {
    }

    static PlanarLightGuide makeReflectedLightGuide(const SceneBuild::BuildProducts& bp) {
        PlanarLightGuide guide;
        if (bp.lights.empty()) return guide;
        // Rank finite reflectors by effective world area times their specular peak.
        // This keeps the per-bounce cost independent of the number of scene surfels.
        double best = 0.0;
        for (const auto& instance : bp.instances) {
            if (instance.geometryType != GeometryType::PointCloud) continue;
            const auto& range = bp.pointCloudRanges[instance.geometryIndex];
            const auto& tf = bp.transforms[instance.transformIndex];
            for (uint32_t j = 0; j < range.pointCount; ++j) {
                const auto& p = bp.points[range.firstPoint+j];
                if (p.metalness <= 0.f || p.opacity <= 0.f || p.isEmissive()) continue;
                const auto u = transformDisplacement(tf.objectToWorld, p.scale.x()*p.tanU);
                const auto v = transformDisplacement(tf.objectToWorld, p.scale.y()*p.tanV);
                const auto areaVector = cross(u,v);
                const float area = length(areaVector);
                const float exponent = 4.f*std::exp(p.beta);
                const float rough = std::max(p.roughness, kMinimumGgxRoughness);
                const float alpha = rough*rough;
                const float color = std::max({p.albedo.x(), p.albedo.y(), p.albedo.z()});
                const double score = double(area)*p.opacity*p.metalness*color*(1.f-alpha*alpha) /
                                     ((1.0+exponent)*alpha*alpha);
                if (!(score > best) || !std::isfinite(score)) continue;
                best = score;
                guide.center = toWorldPoint(p.position,tf);
                guide.normal = areaVector/area;
                guide.dualU = cross(v,guide.normal)/area;
                guide.dualV = cross(guide.normal,u)/area;
                guide.alpha = alpha;
                guide.opacity = p.opacity;
                guide.betaExponent = exponent;
            }
        }
        if (best == 0.0) return guide;
        for (const auto& light : bp.lights) {
            if (light.lightType != LightType::Surfel) continue;
            const auto& p = bp.points[light.primitiveIndex];
            const auto& tf = bp.transforms[light.transformIndex];
            const auto u = transformDisplacement(tf.objectToWorld, p.scale.x()*p.tanU);
            const auto v = transformDisplacement(tf.objectToWorld, p.scale.y()*p.tanV);
            const float area = length(cross(u,v));
            const float k = 4.f*std::exp(p.beta);
            const float power = area*p.opacity*(p.emission.x()+p.emission.y()+p.emission.z())/(1.f+k);
            if (!(power > 0.f) || !std::isfinite(power)) continue;
            uint32_t slot = guide.count;
            if (slot == PlanarLightGuide::maxLamps) {
                slot = 0;
                for (uint32_t i = 1; i < guide.count; ++i)
                    if (guide.lamps[i].power < guide.lamps[slot].power) slot = i;
                if (power <= guide.lamps[slot].power) continue;
            } else ++guide.count;
            auto& lamp = guide.lamps[slot];
            const auto center = toWorldPoint(p.position,tf);
            lamp.height = dot(center-guide.center,guide.normal);
            lamp.image = center-2.f*lamp.height*guide.normal;
            const auto normal = cross(u,v)/area;
            lamp.normal = normal-2.f*dot(normal,guide.normal)*guide.normal;
            lamp.rmsRadius = std::sqrt((dot(u,u)+dot(v,v))/(2.f*(k+2.f)));
            lamp.power = power;
        }
        return guide;
    }

    void PathTracer::setScene(const GPUSceneBuffers &scene, const SceneBuild::BuildProducts &bp) {
        m_sceneGPU = scene;
        m_reflectedLightGuide = makeReflectedLightGuide(bp);
        // Match tryGetSinglePointCloudInstance without reading device memory.
        m_singlePointCloudInstance = false;
        if (scene.triangleCount == 0u && scene.tlasNodeCount == 1u && bp.topLevelNodes.size() == 1u) {
            const auto &root = bp.topLevelNodes[0];
            m_singlePointCloudInstance = root.count == 1u && root.leftChild < bp.instances.size() &&
                bp.instances[root.leftChild].geometryType == GeometryType::PointCloud;
        }

        // Photon-map construction is currently disabled: the camera gather path
        // only uses direct lighting while the photon-grid build is inactive.
        freePhotonMap();
        freePhotonGridBuffers();
    }

    PathTracer::~PathTracer() {
        m_queue.wait();
        freeForwardPaths(m_queue, m_forwardPaths);
        freeIntermediates();
        freePhotonMap();
        freePhotonGridBuffers();
    }

    void PathTracer::ensureRayCapacity(uint32_t requiredRayQueueCapacity, bool adjoint) {
        if (requiredRayQueueCapacity > m_rayQueueCapacity) {
            uint32_t newCapacity = 1u;
            while (newCapacity < requiredRayQueueCapacity) {
                if (newCapacity > std::numeric_limits<uint32_t>::max() / 2u) {
                    throw std::runtime_error("Ray queue capacity exceeds the counter range");
                }
                newCapacity <<= 1u;
            }
            // Preserve an existing adjoint allocation when a forward queue grows.
            adjoint = adjoint || m_intermediates.gradientRecords != nullptr;
            m_queue.wait_and_throw();
            try {
                allocateIntermediates(newCapacity);
            } catch (...) {
                m_queue.wait();
                freeIntermediates();
                throw;
            }
        }
        if (adjoint && m_rayQueueCapacity != 0u && m_intermediates.gradientRecords == nullptr) {
            try {
                allocateAdjointIntermediates();
            } catch (...) {
                m_queue.wait();
                freeIntermediates();
                throw;
            }
        }
    }

    void PathTracer::ensureMeasurementTwoPointEventCapacity(uint32_t cameraRayCount) {
        if (!m_settings.enableAdjointDirectLight || m_settings.numShadowRays == 0) return;
        const uint64_t slabsAndLights = uint64_t(cameraRayCount) * m_sceneGPU.lightCount;
        const uint32_t samples = m_settings.numAdjointPathShadowRays;
        if (samples && slabsAndLights > std::numeric_limits<uint32_t>::max() / samples)
            throw std::runtime_error("Too many area-light samples for the adjoint event counter");
        const auto required = slabsAndLights * samples;
        if (required <= m_intermediates.maxMeasurementTwoPointEventCount) return;
        auto *events = sycl::malloc_device<MeasurementGradientEventXY>(
            static_cast<std::size_t>(required), m_queue);
        if (events == nullptr) {
            throw std::runtime_error("Unable to allocate the complete camera slab/light event buffer");
        }
        try {
            m_queue.wait_and_throw();
        } catch(...) {
            sycl::free(events,m_queue);
            throw;
        }
        sycl::free(m_intermediates.measurementTwoPointEvents, m_queue);
        m_intermediates.measurementTwoPointEvents = events;
        m_intermediates.maxMeasurementTwoPointEventCount = static_cast<uint32_t>(required);
        Log::PA_INFO("Adjoint slab/light event capacity: {}", required);
    }

    void PathTracer::ensureAdjointPrimarySlabCacheCapacity(uint32_t cameraRayCount) {
        if (!m_settings.adjointPrimarySlabCache || !m_singlePointCloudInstance ||
            m_settings.maxAdjointBounces != 1u || m_settings.adjointSamplesPerPixel <= 1u ||
            rendererDebugPointHitBatchSize(m_settings) <= 1u ||
            cameraRayCount <= m_intermediates.adjointPrimarySlabCacheCapacity) {
            return;
        }
        auto *cache = sycl::malloc_device<AdjointPrimarySlabCacheEntry>(cameraRayCount, m_queue);
        if (!cache) throw std::runtime_error("Unable to allocate the adjoint primary slab cache");
        try {
            m_queue.wait_and_throw();
        } catch (...) {
            sycl::free(cache, m_queue);
            throw;
        }
        sycl::free(m_intermediates.adjointPrimarySlabCache, m_queue);
        m_intermediates.adjointPrimarySlabCache = cache;
        m_intermediates.adjointPrimarySlabCacheCapacity = cameraRayCount;
        // No clear: spp0 writes every active pixel (including misses) before
        // another SPP reads it. Each camera/call overwrites its own whole image.
    }

    void PathTracer::allocateIntermediates(uint32_t newCapacity) {
        freeIntermediates();
        m_rayQueueCapacity = newCapacity;
        m_intermediates.maxRayQueueCapacity = m_rayQueueCapacity;
        // --- primary buffers ---
        const std::size_t sizePrimaryRaysBytes =
                sizeof(RayState) * m_rayQueueCapacity;
        m_intermediates.primaryRays =
                sycl::malloc_device<RayState>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated primaryRays: {}", Utils::formatBytes(sizePrimaryRaysBytes));

        const std::size_t sizeExtensionRaysBytes =
                sizeof(RayState) * m_rayQueueCapacity;
        m_intermediates.extensionRaysA =
                sycl::malloc_device<RayState>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated extensionRaysA: {}", Utils::formatBytes(sizeExtensionRaysBytes));

        const std::size_t sizeHitRecordsBytes =
                sizeof(WorldHit) * m_rayQueueCapacity;
        m_intermediates.hitRecords =
                sycl::malloc_device<WorldHit>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated hitRecords: {}", Utils::formatBytes(sizeHitRecordsBytes));

        const std::size_t sizeContributionRecordsBytes =
                sizeof(HitInfoContribution) * m_rayQueueCapacity;
        m_intermediates.hitContribution =
                sycl::malloc_device<HitInfoContribution>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated hitContribution records: {}", Utils::formatBytes(sizeContributionRecordsBytes));
        m_intermediates.maxHitContributionCount = m_rayQueueCapacity;

        m_intermediates.countPrimary = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countContributions = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countExtensionOut = sycl::malloc_device<uint32_t>(1, m_queue);
        if (!m_intermediates.primaryRays || !m_intermediates.extensionRaysA ||
            !m_intermediates.hitRecords || !m_intermediates.hitContribution ||
            !m_intermediates.countPrimary || !m_intermediates.countContributions ||
            !m_intermediates.countExtensionOut) {
            freeIntermediates();
            throw std::bad_alloc();
        }
        m_queue.fill(m_intermediates.countPrimary, 0u, 1);
        m_queue.fill(m_intermediates.countContributions, 0u, 1);
        m_queue.fill(m_intermediates.countExtensionOut, 0u, 1);
        m_queue.wait_and_throw();
        Log::PA_INFO("Ray queue capacity: {}, memory: {}", m_rayQueueCapacity,
                     Utils::formatBytes((2u * sizeof(RayState) + sizeof(WorldHit) +
                                         sizeof(HitInfoContribution)) * m_rayQueueCapacity +
                                        3u * sizeof(uint32_t)));
    }

    void PathTracer::allocateAdjointIntermediates() {
        // --- compact adjoint event buffers ---
        const std::size_t sizeMeasurementEventsBytes =
                sizeof(MeasurementGradientEvent) * m_rayQueueCapacity;
        m_intermediates.measurementEvents =
                sycl::malloc_device<MeasurementGradientEvent>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated sizeMeasurementEventsBytes: {}", Utils::formatBytes(sizeMeasurementEventsBytes));

        const uint32_t measurementTwoPointEventCapacity = m_rayQueueCapacity;
        const std::size_t sizeMeasurementEventsTwoPointBytes =
                sizeof(MeasurementGradientEventXY) * measurementTwoPointEventCapacity;
        m_intermediates.measurementTwoPointEvents = sycl::malloc_device<MeasurementGradientEventXY>(
            measurementTwoPointEventCapacity, m_queue);
        m_intermediates.maxMeasurementTwoPointEventCount = measurementTwoPointEventCapacity;
        const std::size_t cameraAttachedBridgeEventSize =
                sizeof(MaterialVertexGradientEvent) * m_rayQueueCapacity;
        m_intermediates.materialVertexEvents =
                sycl::malloc_device<MaterialVertexGradientEvent>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated projectionScatterEvents: {}", Utils::formatBytes(cameraAttachedBridgeEventSize));
        m_intermediates.maxMaterialVertexEventCount = m_rayQueueCapacity;

        const std::size_t materialEndEdgeEventsSize =
                sizeof(MaterialEdgeGradientEvent) * m_rayQueueCapacity;
        m_intermediates.materialEndEdgeEvents =
                sycl::malloc_device<MaterialEdgeGradientEvent>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated reflectScatterEvents: {}", Utils::formatBytes(materialEndEdgeEventsSize));
        m_intermediates.maxMaterialEndEdgeEventCount = m_rayQueueCapacity;

        const std::size_t materialStartEdgeEventsSize =
                sizeof(MaterialEdgeGradientEvent) * m_rayQueueCapacity;
        m_intermediates.materialStartEdgeEvents =
                sycl::malloc_device<MaterialEdgeGradientEvent>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated reflectScatterEvents: {}", Utils::formatBytes(materialStartEdgeEventsSize));
        m_intermediates.maxMaterialStartEdgeEventCount = m_rayQueueCapacity;

        // --- pending adjoint states ---
        const std::size_t sizePendingAdjointStatesXBytes =
                sizeof(PendingAdjointStageX) * m_rayQueueCapacity;
        m_intermediates.pendingStageX =
                sycl::malloc_device<PendingAdjointStageX>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated pendingStageX: {}", Utils::formatBytes(sizePendingAdjointStatesXBytes));

        m_intermediates.maxPendingAdjointStateCount = m_rayQueueCapacity;

        const std::size_t sizePendingCameraSegmentBytes =
                sizeof(PendingCameraSegment) * m_rayQueueCapacity;
        m_intermediates.pendingCameraSegments =
                sycl::malloc_device<PendingCameraSegment>(m_rayQueueCapacity, m_queue);
        Log::PA_TRACE("Allocated pendingStageXY: {}", Utils::formatBytes(sizePendingCameraSegmentBytes));
        m_intermediates.maxMeasurementEventCount = m_rayQueueCapacity;;

        // First-bounce target records use this scratch buffer. Camera and
        // area-light event kernels accumulate their gradients directly.
        const uint64_t requiredGradientRecords = std::max<uint64_t>(
            static_cast<uint64_t>(m_rayQueueCapacity) * 10u,
            kMaxLocalSurfelHits * (1u + kMaxSplatEventsPerRay * kMaxLocalSurfelHits));
        if (requiredGradientRecords > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Adjoint gradient scratch exceeds the counter range");
        }
        const uint32_t gradientRecordCapacity = static_cast<uint32_t>(requiredGradientRecords);
        // TODO depends on number of sensors
        const std::size_t sizeGradientRecordsBytes =
                sizeof(SurfelGradientRecord) * gradientRecordCapacity;
        m_intermediates.gradientRecords =
                sycl::malloc_device<SurfelGradientRecord>(gradientRecordCapacity, m_queue);
        m_intermediates.maxGradientRecordCount = gradientRecordCapacity;
        Log::PA_INFO("Allocated gradientRecords: QueueCapacity: {}, adjointSPP {}, adjointShadowSPP {}, {}",
                     m_rayQueueCapacity, m_settings.adjointSamplesPerPixel, m_settings.numAdjointPathShadowRays,
                     Utils::formatBytes(sizeGradientRecordsBytes));

        Log::PA_INFO("sizeof(SurfelGradientRecord) = {}, Count: {}", sizeof(SurfelGradientRecord),
                     gradientRecordCapacity);

        m_intermediates.countMaterialVertexEvents = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countMeasurementEvents = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countMeasurementTwoPointEvents = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countMaterialEndEdgeEvents = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countMaterialStartEdgeEvents = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.countGradientRecords = sycl::malloc_device<uint32_t>(1, m_queue);
        if (!m_intermediates.measurementEvents || !m_intermediates.measurementTwoPointEvents ||
            !m_intermediates.materialVertexEvents || !m_intermediates.materialEndEdgeEvents ||
            !m_intermediates.materialStartEdgeEvents || !m_intermediates.pendingStageX ||
            !m_intermediates.pendingCameraSegments || !m_intermediates.gradientRecords ||
            !m_intermediates.countMaterialVertexEvents || !m_intermediates.countMeasurementEvents ||
            !m_intermediates.countMeasurementTwoPointEvents || !m_intermediates.countMaterialEndEdgeEvents ||
            !m_intermediates.countMaterialStartEdgeEvents || !m_intermediates.countGradientRecords) {
            freeIntermediates();
            throw std::bad_alloc();
        }
        m_queue.fill(m_intermediates.countMaterialVertexEvents, 0u, 1);
        m_queue.fill(m_intermediates.countMeasurementEvents, 0u, 1);
        m_queue.fill(m_intermediates.countMeasurementTwoPointEvents, 0u, 1);
        m_queue.fill(m_intermediates.countMaterialEndEdgeEvents, 0u, 1);
        m_queue.fill(m_intermediates.countMaterialStartEdgeEvents, 0u, 1);
        m_queue.fill(m_intermediates.countGradientRecords, 0u, 1);
        m_queue.wait_and_throw();
        Log::PA_INFO("Adjoint scratch memory: {}", Utils::formatBytes(
            sizeMeasurementEventsBytes + sizeMeasurementEventsTwoPointBytes +
            cameraAttachedBridgeEventSize + materialEndEdgeEventsSize + materialStartEdgeEventsSize +
            sizePendingAdjointStatesXBytes + sizePendingCameraSegmentBytes + sizeGradientRecordsBytes +
            6u * sizeof(uint32_t)));
    }

    void PathTracer::allocatePhotonMap() {
        freePhotonMap();
        constexpr std::size_t maxPhotonBytes = 8ull * 1024ull * 1024ull * 1024ull; // 10GB
        std::size_t photonSize = sizeof(DevicePhotonSurface);
        // desired photon count
        std::size_t requestedPhotons = m_settings.photonsPerLaunch * static_cast<uint64_t>(
                                           m_settings.numForwardPasses * m_settings.maxBounces);
        // clamp to what fits
        std::size_t maxPhotons = maxPhotonBytes / photonSize;
        std::size_t finalPhotonCount = std::min(requestedPhotons, maxPhotons);
        m_intermediates.map.photons = sycl::malloc_device<DevicePhotonSurface>(
            finalPhotonCount, m_queue);
        m_intermediates.map.photonCountDevicePtr = sycl::malloc_device<uint32_t>(1, m_queue);
        m_intermediates.map.photonCapacity = static_cast<uint32_t>(finalPhotonCount);

        Log::PA_INFO(
            "Photon map max size: {}M photons (~{}). Launching {}M photons should require storage for {}M photons",
            maxPhotons / 1e6f,
            Utils::formatBytes(finalPhotonCount * photonSize),
            m_settings.numForwardPasses * m_settings.photonsPerLaunch / 1e6f,
            m_settings.numForwardPasses * m_settings.photonsPerLaunch * m_settings.maxBounces / 1e6f);

        Log::PA_INFO("Used Storage Capacity: {}%",
                     (m_settings.numForwardPasses * m_settings.photonsPerLaunch * m_settings.maxBounces / static_cast<
                          float>(maxPhotons)) * 100.0f);

        m_queue.memset(m_intermediates.map.photonCountDevicePtr, 0, sizeof(uint32_t));
        m_queue.memset(m_intermediates.map.photons, 0,
                       sizeof(DevicePhotonSurface) * m_intermediates.map.photonCapacity);
        m_queue.wait();

        const std::size_t photonStorageBytes = sizeof(DevicePhotonSurface) * finalPhotonCount;
        const std::size_t photonCounterBytes = sizeof(uint32_t);
        const std::size_t photonMapTotalBytes = photonStorageBytes + photonCounterBytes;
        Log::PA_INFO("Total photon map memory: {}", Utils::formatBytes(photonMapTotalBytes));
        logAllocationMemory("Photon map", "photons", photonStorageBytes, photonMapTotalBytes);
        logAllocationMemory("Photon map", "photonCountDevicePtr", photonCounterBytes, photonMapTotalBytes);
    }

    template<typename T>
    static void freeDevicePtr(T *&devicePointer, sycl::queue &queue) {
        if (devicePointer) {
            sycl::free(devicePointer, queue);
            devicePointer = nullptr;
        }
    }

    void PathTracer::freeIntermediates() {
        if (!m_rayQueueCapacity) {
            return;
        }

        freeDevicePtr(m_intermediates.primaryRays, m_queue);
        freeDevicePtr(m_intermediates.extensionRaysA, m_queue);
        freeDevicePtr(m_intermediates.hitRecords, m_queue);
        freeDevicePtr(m_intermediates.hitContribution, m_queue);

        freeDevicePtr(m_intermediates.measurementEvents, m_queue);
        freeDevicePtr(m_intermediates.measurementTwoPointEvents, m_queue);
        freeDevicePtr(m_intermediates.materialVertexEvents, m_queue);
        freeDevicePtr(m_intermediates.materialEndEdgeEvents, m_queue);
        freeDevicePtr(m_intermediates.materialStartEdgeEvents, m_queue);
        freeDevicePtr(m_intermediates.pendingCameraSegments, m_queue);
        freeDevicePtr(m_intermediates.countMeasurementEvents, m_queue);
        freeDevicePtr(m_intermediates.countMeasurementTwoPointEvents, m_queue);


        freeDevicePtr(m_intermediates.pendingStageX, m_queue);
        freeDevicePtr(m_intermediates.adjointPrimarySlabCache, m_queue);

        freeDevicePtr(m_intermediates.countPrimary, m_queue);
        freeDevicePtr(m_intermediates.countContributions, m_queue);
        freeDevicePtr(m_intermediates.countMaterialVertexEvents, m_queue);
        freeDevicePtr(m_intermediates.countMaterialEndEdgeEvents, m_queue);
        freeDevicePtr(m_intermediates.countMaterialStartEdgeEvents, m_queue);
        freeDevicePtr(m_intermediates.countExtensionOut, m_queue);
        freeDevicePtr(m_intermediates.gradientRecords, m_queue);
        freeDevicePtr(m_intermediates.countGradientRecords, m_queue);

        m_intermediates.primaryRays = nullptr;
        m_intermediates.extensionRaysA = nullptr;
        m_intermediates.hitRecords = nullptr;
        m_intermediates.hitContribution = nullptr;

        m_intermediates.measurementEvents = nullptr;
        m_intermediates.measurementTwoPointEvents = nullptr;
        m_intermediates.materialVertexEvents = nullptr;
        m_intermediates.materialEndEdgeEvents = nullptr;
        m_intermediates.materialStartEdgeEvents = nullptr;

        m_intermediates.pendingStageX = nullptr;

        m_intermediates.countPrimary = nullptr;
        m_intermediates.countContributions = nullptr;
        m_intermediates.countMaterialVertexEvents = nullptr;
        m_intermediates.countMaterialEndEdgeEvents = nullptr;
        m_intermediates.countMaterialStartEdgeEvents = nullptr;
        m_intermediates.countExtensionOut = nullptr;
        m_intermediates.pendingCameraSegments = nullptr;
        m_intermediates.countMeasurementEvents = nullptr;
        m_intermediates.countMeasurementTwoPointEvents = nullptr;
        m_intermediates.countGradientRecords = nullptr;

        m_intermediates.maxMaterialVertexEventCount = 0;
        m_intermediates.maxHitContributionCount = 0;
        m_intermediates.maxMeasurementEventCount = 0;
        m_intermediates.maxPendingAdjointStateCount = 0;
        m_intermediates.adjointPrimarySlabCacheCapacity = 0u;
        m_intermediates.gradientRecords = nullptr;
        m_intermediates.maxGradientRecordCount = 0;
        m_intermediates.maxMeasurementTwoPointEventCount = 0;
        m_intermediates.maxRayQueueCapacity = 0;
        m_intermediates.maxMaterialStartEdgeEventCount = 0;
        m_intermediates.maxMaterialEndEdgeEventCount = 0;

        m_rayQueueCapacity = 0;
    }

    void PathTracer::freePhotonMap() {
        freeDevicePtr(m_intermediates.map.photons, m_queue);
        freeDevicePtr(m_intermediates.map.photonCountDevicePtr, m_queue);

        m_intermediates.map.photons = nullptr;
        m_intermediates.map.photonCountDevicePtr = nullptr;
        m_intermediates.map.photonCapacity = 0;
    }

    void PathTracer::freePhotonGridBuffers() {
        auto &grid = m_intermediates.map;

        freeDevicePtr(grid.cellStart, m_queue);
        freeDevicePtr(grid.cellEnd, m_queue);
        freeDevicePtr(grid.cellCount, m_queue);
        freeDevicePtr(grid.cellWriteOffset, m_queue);

        freeDevicePtr(grid.photonCellId, m_queue);
        freeDevicePtr(grid.photonIndex, m_queue);
        freeDevicePtr(grid.sortedPhotonIndex, m_queue);

        freeDevicePtr(grid.blockSums, m_queue);
        freeDevicePtr(grid.blockPrefix, m_queue);

        grid.allocatedCellCount = 0;
        grid.allocatedPhotonCapacity = 0;
        grid.allocatedBlockCount = 0;
        grid.totalCellCount = 0;
    }

    void PathTracer::configurePhotonGrid(const AABB &sceneAabb) {
        auto &grid = m_intermediates.map;

        grid.minimumGatherRadiusWorld = 0.01f;
        grid.maximumGatherRadiusWorld = 0.04f;
        grid.gatherPadWorld = 0.04f;
        const float cellSizeWorld = 0.01f;

        grid.cellSizeWorld = float3{cellSizeWorld, cellSizeWorld, cellSizeWorld};

        const float3 pad = float3{grid.gatherPadWorld};
        grid.gridOriginWorld = (sceneAabb.minP - pad);
        const float3 gridMax = (sceneAabb.maxP + pad);

        const float3 extent = gridMax - grid.gridOriginWorld;

        auto cellCountAxis = [](float extentAxis, float cellSize) -> std::int32_t {
            const float safeCellSize = sycl::fmax(cellSize, 1e-6f);
            return static_cast<std::int32_t>(sycl::ceil(extentAxis / safeCellSize));
        };

        grid.gridResolution = sycl::int3{
            cellCountAxis(extent.x(), cellSizeWorld),
            cellCountAxis(extent.y(), cellSizeWorld),
            cellCountAxis(extent.z(), cellSizeWorld)
        };

        const std::uint64_t nx = static_cast<std::uint64_t>(grid.gridResolution.x());
        const std::uint64_t ny = static_cast<std::uint64_t>(grid.gridResolution.y());
        const std::uint64_t nz = static_cast<std::uint64_t>(grid.gridResolution.z());
        const std::uint64_t totalCells64 = nx * ny * nz;


        if (totalCells64 == 0 || totalCells64 > std::numeric_limits<std::uint32_t>::max()) {
            std::ostringstream errorStream;
            errorStream
                    << "Photon grid resolution too high; increase cell size or tighten AABB.\n"
                    << "sceneAabb.minP = (" << sceneAabb.minP.x() << ", " << sceneAabb.minP.y() << ", " << sceneAabb.
                    minP.
                    z() << ")\n"
                    << "sceneAabb.maxP = (" << sceneAabb.maxP.x() << ", " << sceneAabb.maxP.y() << ", " << sceneAabb.
                    maxP.
                    z() << ")\n"
                    << "gridOriginWorld = (" << grid.gridOriginWorld.x() << ", " << grid.gridOriginWorld.y() << ", " <<
                    grid
                    .gridOriginWorld.z() << ")\n"
                    << "gridMax = (" << gridMax.x() << ", " << gridMax.y() << ", " << gridMax.z() << ")\n"
                    << "extent = (" << extent.x() << ", " << extent.y() << ", " << extent.z() << ")\n"
                    << "cellSizeWorld = " << cellSizeWorld << "\n"
                    << "gridResolution = (" << grid.gridResolution.x() << ", " << grid.gridResolution.y() << ", " <<
                    grid.
                    gridResolution.z() << ")\n"
                    << "totalCells64 = " << totalCells64;

            throw std::runtime_error(errorStream.str());
        }
        grid.totalCellCount = static_cast<std::uint32_t>(totalCells64);

        ensurePhotonGridBuffersAllocatedAndInitialized(grid);
    }

    void PathTracer::ensurePhotonGridBuffersAllocatedAndInitialized(DeviceSurfacePhotonMapGrid &grid) {
        auto allocateU32 = [&](std::uint32_t *&devicePtr, std::size_t elementCount, const char *name) {
            devicePtr = sycl::malloc_device<std::uint32_t>(elementCount, m_queue);
            if (!devicePtr) throw std::runtime_error(std::string("Failed to allocate ") + name);
        };

        auto freeU32 = [&](std::uint32_t *&devicePtr) {
            if (devicePtr) {
                sycl::free(devicePtr, m_queue);
                devicePtr = nullptr;
            }
        };

        const std::uint32_t requiredCellCount = grid.totalCellCount;
        const std::uint32_t requiredPhotonCapacity = grid.photonCapacity;

        // Choose a scan block size (power of two)
        static constexpr std::uint32_t kScanBlockSize = 1024;
        const std::uint32_t requiredBlockCount =
                (requiredCellCount + kScanBlockSize - 1u) / kScanBlockSize;

        const bool needReallocCells = (grid.allocatedCellCount != requiredCellCount);
        const bool needReallocPhotons = (grid.allocatedPhotonCapacity != requiredPhotonCapacity);
        const bool needReallocBlocks = (grid.allocatedBlockCount != requiredBlockCount);

        // Reallocate per-cell buffers if cellCount changes
        if (needReallocCells) {
            freeU32(grid.cellStart);
            freeU32(grid.cellEnd);
            freeU32(grid.cellCount);
            freeU32(grid.cellWriteOffset);

            allocateU32(grid.cellStart, requiredCellCount, "cellStart");
            allocateU32(grid.cellEnd, requiredCellCount, "cellEnd");
            allocateU32(grid.cellCount, requiredCellCount, "cellCount");
            allocateU32(grid.cellWriteOffset, requiredCellCount, "cellWriteOffset");

            grid.allocatedCellCount = requiredCellCount;
        }

        // Reallocate per-photon buffers if capacity changes
        if (needReallocPhotons) {
            freeU32(grid.photonCellId);
            freeU32(grid.photonIndex);
            freeU32(grid.sortedPhotonIndex);

            allocateU32(grid.photonCellId, requiredPhotonCapacity, "photonCellId");
            allocateU32(grid.photonIndex, requiredPhotonCapacity, "photonIndex");
            allocateU32(grid.sortedPhotonIndex, requiredPhotonCapacity, "sortedPhotonIndex");

            grid.allocatedPhotonCapacity = requiredPhotonCapacity;
        }

        // Reallocate scan temporaries if block count changes
        if (needReallocBlocks) {
            freeU32(grid.blockSums);
            freeU32(grid.blockPrefix);

            allocateU32(grid.blockSums, requiredBlockCount, "blockSums");
            allocateU32(grid.blockPrefix, requiredBlockCount, "blockPrefix");

            grid.allocatedBlockCount = requiredBlockCount;
        }

        const std::size_t cellBufferBytes = sizeof(std::uint32_t) * grid.allocatedCellCount;
        const std::size_t photonIndexBufferBytes = sizeof(std::uint32_t) * grid.allocatedPhotonCapacity;
        const std::size_t blockBufferBytes = sizeof(std::uint32_t) * grid.allocatedBlockCount;
        const std::size_t photonGridTotalBytes =
                cellBufferBytes * 4u + photonIndexBufferBytes * 3u + blockBufferBytes * 2u;
        Log::PA_INFO("Total photon grid memory: {}", Utils::formatBytes(photonGridTotalBytes));
        logAllocationMemory("Photon grid", "cellStart", cellBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "cellEnd", cellBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "cellCount", cellBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "cellWriteOffset", cellBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "photonCellId", photonIndexBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "photonIndex", photonIndexBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "sortedPhotonIndex", photonIndexBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "blockSums", blockBufferBytes, photonGridTotalBytes);
        logAllocationMemory("Photon grid", "blockPrefix", blockBufferBytes, photonGridTotalBytes);
    }


    void PathTracer::renderForward(std::vector<SensorGPU> &sensor, bool waitForCompletion) {
        ScopedTimer forwardTimer("Rendering time", spdlog::level::debug);
        m_settings.rayGenMode = RayGenMode::Emitter;
        if (m_settings.integratorKind == IntegratorKind::lightTracing) {
            ensureRayCapacity(std::max(1u, m_settings.photonsPerLaunch));
        }

        if (m_primalActivityStats) {
            clearPrimalActivityStats(m_queue, *m_primalActivityStats);
        }

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .random.seed = m_sessionSeed,
            .scene = m_sceneGPU,
            .intermediates = m_intermediates,
            .gradients = {},
            .primalActivityStats = m_primalActivityStats
                ? *m_primalActivityStats
                : PrimalActivityStats{},
            .sensors = sensor,
            .debugImages = nullptr,
            .numSensors = static_cast<uint32_t>(sensor.size())
        };

        Log::PA_INFO("Rendering {} point(s)", renderPackage.scene.pointCount);

        switch (m_settings.integratorKind) {
            case IntegratorKind::hybrid:
            case IntegratorKind::pathTracing:
                submitForwardPaths(renderPackage, m_forwardPaths, m_reflectedLightGuide);
                break;
            case IntegratorKind::lightTracing:
            {
                ScopedTimer timer("Forward submit: light tracing", spdlog::level::debug);
                submitLightTracingKernel(renderPackage);
                break;
            }
            case IntegratorKind::lightTracingCylinderRay:
            {
                ScopedTimer timer("Forward submit: light tracing cylinder ray", spdlog::level::debug);
                submitLightTracingKernelCylinderRay(renderPackage);
                break;
            }
            case IntegratorKind::photonMapping:
            {
                ScopedTimer timer("Forward submit: photon mapping", spdlog::level::debug);
                submitPhotonMappingKernel(renderPackage);
                break;
            }
        }

        if (waitForCompletion) {
            ScopedTimer timer("Forward final queue wait", spdlog::level::debug);
            m_queue.wait();
        }
    }

    void PathTracer::renderBackward(std::vector<SensorGPU> &sensors, PointGradients &gradients,
                                    DebugImages *debugImages, bool waitForCompletion,
                                    bool computeCloneStatistics) {
        const bool replay = usesForwardPaths(m_settings.integratorKind);
        const AdjointKernelProgressScope kernelProgress(m_queue);
        if (!replay) {
            uint32_t maximumCameraRayCount = 0u;
            for (const auto &sensor: sensors) {
                const uint32_t requiredRayCapacity = sensor.width * sensor.height;
                maximumCameraRayCount = std::max(maximumCameraRayCount, requiredRayCapacity);
            }
            ensureRayCapacity(maximumCameraRayCount, true);
            ensureMeasurementTwoPointEventCapacity(maximumCameraRayCount);
            ensureAdjointPrimarySlabCacheCapacity(maximumCameraRayCount);
        }

        m_settings.rayGenMode = RayGenMode::Adjoint;
        Log::PA_DEBUG("Submitting Adjoint rendering pass");

        ScopedTimer adjointTimer("Adjoint pass total", spdlog::level::debug);

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .intermediates = m_intermediates,
            .gradients = gradients,
            .sensors = sensors,
            .debugImages = debugImages,
            .numSensors = static_cast<uint32_t>(sensors.size()),
        };
        renderPackage.singlePointCloudInstance = m_singlePointCloudInstance;
        submitAdjointKernel(renderPackage, computeCloneStatistics, replay ? &m_reflectedLightGuide : nullptr);
        if (waitForCompletion) m_queue.wait();
    }

    void PathTracer::renderDepthDistortionBackward(std::vector<SensorGPU> &sensors, PointGradients &gradients) {
        m_settings.rayGenMode = RayGenMode::Adjoint;
        Log::PA_DEBUG("Submitting Distortion loss kernel");

        ScopedTimer adjointTimer("Distortion pass total", spdlog::level::debug);

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .intermediates = m_intermediates,
            .gradients = gradients,
            .sensors = sensors,
            .numSensors = static_cast<uint32_t>(sensors.size()),
        };

        submitDepthDistortionKernel(renderPackage);

        m_queue.wait();
    }

    void PathTracer::renderNormalConsistencyBackward(std::vector<SensorGPU> &sensors, PointGradients &gradients) {
        m_settings.rayGenMode = RayGenMode::Adjoint;
        Log::PA_DEBUG("Submitting Distortion loss kernel");

        ScopedTimer adjointTimer("Distortion pass total", spdlog::level::debug);

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .intermediates = m_intermediates,
            .gradients = gradients,
            .sensors = sensors,
            .numSensors = static_cast<uint32_t>(sensors.size()),
        };

        submitNormalConsistencyKernel(renderPackage);

        m_queue.wait();
    }

    void PathTracer::renderSurfaceRegularizersBackward(
        std::vector<SensorGPU> &sensors,
        PointGradients &depthDistortionGradients,
        PointGradients &normalConsistencyGradients,
        PointGradients &intraSlabDepthGradients,
        DebugImages *debugImages, bool waitForCompletion) {
        const AdjointKernelProgressScope kernelProgress(m_queue);
        m_settings.rayGenMode = RayGenMode::Adjoint;
        Log::PA_DEBUG("Submitting surface regularizer backward pass");

        ScopedTimer regularizerTimer("Surface regularizer backward total", spdlog::level::debug);

        RenderPackage renderPackage{
            .queue = m_queue,
            .settings = m_settings,
            .scene = m_sceneGPU,
            .intermediates = m_intermediates,
            .gradients = depthDistortionGradients,
            .depthDistortionGradients = depthDistortionGradients,
            .normalConsistencyGradients = normalConsistencyGradients,
            .intraSlabDepthGradients = intraSlabDepthGradients,
            .sensors = sensors,
            .debugImages = debugImages,
            .numSensors = static_cast<uint32_t>(sensors.size()),
        };

        submitSurfaceRegularizersKernel(renderPackage);
        if (waitForCompletion) m_queue.wait();
    }

    void PathTracer::reset() {
    }
}
