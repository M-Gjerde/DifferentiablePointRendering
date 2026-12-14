#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    // Only the path integrator supplies its own primary radiance. Direct gather
    // callers still own that radiance even when their settings use path tracing.
    void launchCameraGatherKernel(RenderPackage& pkg, uint32_t cameraIndex, bool pathCoverage = false);
    void submitCameraDenoiseGuides(sycl::queue& queue, const GPUSceneBuffers& scene,
                                   PathTracerSettings settings, CameraGPU camera, DenoiseGuides* output,
                                   CameraGatherArguments* arguments);
}
