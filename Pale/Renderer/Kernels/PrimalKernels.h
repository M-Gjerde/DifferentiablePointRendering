#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    void launchCameraGatherKernel(RenderPackage& pkg, uint32_t cameraIndex);
    void submitCameraDenoiseGuides(sycl::queue& queue, const GPUSceneBuffers& scene,
                                   PathTracerSettings settings, CameraGPU camera, DenoiseGuides* output);
}
