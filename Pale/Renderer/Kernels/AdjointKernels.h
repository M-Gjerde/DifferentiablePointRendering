#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    void launchCameraCoverageBackwardKernel(RenderPackage& pkg, uint32_t cameraIndex);
    void computePerPrimitiveCloneSignalStats(RenderPackage& pkg);
    void launchNormalFromDepthAdjointKernel(RenderPackage& pkg, uint32_t cameraIndex);
    void launchSurfaceRegularizersBackwardKernel(RenderPackage& pkg, uint32_t cameraIndex);
}
