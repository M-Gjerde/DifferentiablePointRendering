#pragma once
#include "Renderer/RenderPackage.h"

namespace Pale {
    struct ForwardPathRay;
    struct ForwardPathWorkspace {
        ForwardPathRay* rays[2]{};
        uint32_t* counts = nullptr;
        float3* samples = nullptr;
        uint32_t capacity = 0;
    };
    void freeForwardPaths(sycl::queue& queue, ForwardPathWorkspace& workspace);
    void submitForwardPaths(RenderPackage& pkg, ForwardPathWorkspace& workspace);
}
