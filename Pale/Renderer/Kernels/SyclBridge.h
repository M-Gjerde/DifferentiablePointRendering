#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    struct PlanarLightGuide;
    void submitDirectLighting(RenderPackage& pkg);
    void submitAdjointKernel(RenderPackage& pkg, bool computeCloneStatistics, const PlanarLightGuide& replayGuide);
    void submitSurfaceRegularizersKernel(RenderPackage& pkg);
}
