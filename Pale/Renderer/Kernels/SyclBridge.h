#pragma once

#include "Renderer/RenderPackage.h"

namespace Pale {
    struct PlanarLightGuide;
    struct ReplayLaunchArguments;
    void submitDirectLighting(RenderPackage& pkg);
    void submitAdjointKernel(RenderPackage& pkg, bool computeCloneStatistics, const PlanarLightGuide& replayGuide,
                             ReplayLaunchArguments* arguments);
    void submitSurfaceRegularizersKernel(RenderPackage& pkg);
}
