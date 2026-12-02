// SyclWarmup.h (bridge, no modules)
#pragma once
#include <glm/glm.hpp>

#include "Renderer/GPUDataStructures.h"
#include "Renderer/RenderPackage.h"


namespace Pale {
    void warmup_kernel_submit(void* queue_ptr, std::size_t n);
    void submitPhotonMappingKernel(RenderPackage& renderPackage);
    void submitLightTracingKernel(RenderPackage& renderPackage);
    void submitLightTracingKernelCylinderRay(RenderPackage& renderPackage);
    struct PlanarLightGuide;
    void submitAdjointKernel(RenderPackage& renderPackage, bool computeCloneStatistics = true,
                             const PlanarLightGuide* replayGuide = nullptr);
    void submitDepthDistortionKernel(RenderPackage& renderPackage);
    void submitNormalConsistencyKernel(RenderPackage& renderPackage);
    void submitSurfaceRegularizersKernel(RenderPackage &pkg);
}
