#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    // Paths and camera diagnostics request coverage without RGB lighting.
    // Direct gather callers still need radiance regardless of integrator settings.
    void launchCameraGatherKernel(RenderPackage& pkg, uint32_t cameraIndex, bool pathCoverage = false);
    void submitCameraDenoiseGuides(sycl::queue& queue, const GPUSceneBuffers& scene,
                                   PathTracerSettings settings, CameraGPU camera, DenoiseGuides* output,
                                   CameraGatherArguments* arguments);
}
