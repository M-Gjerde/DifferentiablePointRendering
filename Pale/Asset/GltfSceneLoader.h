#pragma once

#include "PbrScene.h"
#include <filesystem>

namespace Pale::pbr {
    // Load the default glTF scene. All node transforms, cameras and lights are
    // in the renderer's Z-up coordinates and PALE scene units on return.
    Scene loadScene(const std::filesystem::path& path);
}
