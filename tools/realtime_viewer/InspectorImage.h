#pragma once

#include <array>
#include <cmath>
#include <filesystem>
#include <string_view>
#include <vector>

namespace viewer {
    // Top-left origin, row-major. Exposure and display encoding never modify these values.
    struct InspectorImage {
        unsigned width = 0, height = 0, pngBits = 0; // 0 for linear EXR, 8 or 16 for sRGB PNG.
        std::vector<std::array<float, 3>> rgb;
        std::vector<float> luminance;
    };

    std::vector<std::filesystem::path> listInspectorExrs(const std::filesystem::path& folder);
    std::filesystem::path findCameraExr(const std::filesystem::path& images, std::string_view cameraName);
    InspectorImage loadInspectorImage(const std::filesystem::path& path);

    inline bool inspectorMaskPixel(float luminance, float threshold) {
        return std::isfinite(luminance) && luminance >= threshold;
    }

    void saveInspectorMask(const std::filesystem::path& path, const InspectorImage& image, float threshold);
}
