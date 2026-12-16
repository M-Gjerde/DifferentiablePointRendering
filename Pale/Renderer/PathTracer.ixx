//
// Created by magnus-desktop on 8/28/25.
//
module;

#include <sycl/sycl.hpp>
#include "Kernels/SyclBridge.h"
#include "Kernels/ForwardPathTracing.h"
#include <filesystem>
export module Pale.Render.PathTracer;

import Pale.Render.Sensors;
import Pale.Render.SceneUpload;
import Pale.Render.BVH;
import Pale.Render.SceneBuild;

export namespace Pale {
    class PathTracer {
    public:
        explicit PathTracer(sycl::queue q, const PathTracerSettings &settings = {});

        ~PathTracer();
        PathTracer(const PathTracer&) = delete;
        PathTracer& operator=(const PathTracer&) = delete;

        void setScene(const GPUSceneBuffers &scene, const SceneBuild::BuildProducts &bp);


        void setPrimalActivityStats(PrimalActivityStats *stats) {
            m_primalActivityStats = stats;
        }

        // Borrowed by a paired backward submission only. Any subsequent render or
        // scene, camera or traversal-settings change invalidates the contents.
        PrimaryHitCache renderForward(std::vector<SensorGPU> &sensors, bool waitForCompletion = true);
        // Compute surface buffers and coverage alpha without sampling lighting.
        void renderCameraDiagnostics(const SensorGPU& sensor);
        void renderDenoiseGuides(const GPUSceneBuffers& scene, PathTracerSettings settings,
                                 CameraGPU camera, DenoiseGuides* output);

        void renderBackward(std::vector<SensorGPU> &sensor, PointGradients &gradients,
                            DebugImages *debugImages, bool waitForCompletion = true,
                            bool computeCloneStatistics = true, PrimaryHitCache primaryHits = {});

        void renderSurfaceRegularizersBackward(std::vector<SensorGPU> &sensors,
                                               PointGradients &depthDistortionGradients,
                                               PointGradients &normalConsistencyGradients,
                                               PointGradients &intraSlabDepthGradients,
                                               DebugImages *debugImages, bool waitForCompletion = true);


        PathTracerSettings &getSettings() { return m_settings; }

    private:
        sycl::queue m_queue;
        GPUSceneBuffers m_sceneGPU{};
        CameraGatherArguments* m_cameraArguments = nullptr;
        uint32_t* m_hasShadowRims = nullptr;
        ReplayLaunchArguments* m_replayArguments = nullptr;
        ForwardPathWorkspace m_forwardPaths{};
        ReplayWorkspace m_replayWorkspace{};
        PlanarLightGuide m_reflectedLightGuide{};
        PathTracerSettings m_settings{};
        PrimalActivityStats *m_primalActivityStats = nullptr;
    };
}
