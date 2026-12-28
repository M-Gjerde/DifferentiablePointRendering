#include "InspectorImage.h"
#include "LinearCompositing.h"
#include "MeshPaths.h"

#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfInputFile.h>
#include <stb_image.h>
#include <stb_image_write.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace viewer {
    namespace {
        InspectorImage readExr(const std::filesystem::path& path) {
            Imf::InputFile file(path.c_str());
            const auto& channels = file.header().channels();
            const bool rgb = channels.findChannel("R") && channels.findChannel("G") && channels.findChannel("B");
            if (!rgb && !channels.findChannel("Y"))
                throw std::runtime_error("Expected RGB or Y channels in " + path.string());

            const auto& window = file.header().dataWindow();
            const auto width = std::int64_t(window.max.x) - window.min.x + 1;
            const auto height = std::int64_t(window.max.y) - window.min.y + 1;
            if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() / height)
                throw std::runtime_error("Invalid or oversized EXR data window");
            InspectorImage image;
            image.width = static_cast<unsigned>(width);
            image.height = static_cast<unsigned>(height);
            image.rgb.resize(width * height);

            // Read into floats directly. RgbaInputFile would round through half, even for FLOAT inputs.
            Imf::FrameBuffer frame;
            const char* names[] = {"R", "G", "B"};
            for (int c = 0; c < (rgb ? 3 : 1); ++c)
                frame.insert(rgb ? names[c] : "Y", Imf::Slice::Make(Imf::FLOAT, &image.rgb.front()[c],
                             window, sizeof(image.rgb.front())));
            file.setFrameBuffer(frame);
            file.readPixels(window.min.y, window.max.y);
            if (!rgb)
                for (auto& pixel : image.rgb) pixel.fill(pixel[0]);
            return image;
        }

        InspectorImage readPng(const std::filesystem::path& path) {
            InspectorImage image;
            int width = 0, height = 0;
            const auto convert = [&](auto* data) {
                if (!data) throw std::runtime_error("Cannot load " + path.string() + ": " + stbi_failure_reason());
                const std::unique_ptr<void, decltype(&stbi_image_free)> owned(data, stbi_image_free);
                image.width = width;
                image.height = height;
                image.pngBits = sizeof(*data) * 8;
                image.rgb.resize(std::size_t(width) * height);
                const unsigned peak = (1u << image.pngBits) - 1;
                std::vector<float> linear(peak + 1);
                for (unsigned i = 0; i <= peak; ++i) linear[i] = decodeDisplay(float(i) / peak, {});
                for (auto& pixel : image.rgb)
                    for (auto& channel : pixel) channel = linear[*data++];
            };
            if (stbi_is_16_bit(path.c_str())) convert(stbi_load_16(path.c_str(), &width, &height, nullptr, 3));
            else convert(stbi_load(path.c_str(), &width, &height, nullptr, 3));
            return image;
        }
    }

    std::vector<std::filesystem::path> listInspectorExrs(const std::filesystem::path& folder) {
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(folder)) {
            std::error_code ec;
            if (sceneExtension(entry.path()) == ".exr" && entry.is_regular_file(ec))
                files.push_back(entry.path());
        }
        // Version order keeps frame2 before frame10 without parsing fixed-width numbers.
        std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
            return ::strverscmp(a.c_str(), b.c_str()) < 0;
        });
        return files;
    }

    std::filesystem::path findCameraExr(const std::filesystem::path& images, std::string_view cameraName) {
        for (const auto& folder : {images / "exposure_0ev", images}) {
            if (!std::filesystem::is_directory(folder)) continue;
            std::filesystem::path match;
            for (const auto& entry : std::filesystem::directory_iterator(folder)) {
                const auto& path = entry.path();
                if (path.stem() != cameraName || sceneExtension(path) != ".exr" || !entry.is_regular_file()) continue;
                if (!match.empty())
                    throw std::runtime_error("Multiple EXRs for " + std::string(cameraName) + " in " + folder.string());
                match = path;
            }
            if (!match.empty()) return match;
        }
        throw std::runtime_error("No EXR for " + std::string(cameraName) + " in " + images.string());
    }

    InspectorImage loadInspectorImage(const std::filesystem::path& path) {
        if (!isInspectorImage(path)) throw std::runtime_error("Expected an EXR or PNG image");
        auto image = sceneExtension(path) == ".exr" ? readExr(path) : readPng(path);
        image.luminance.reserve(image.rgb.size());
        for (const auto& [r, g, b] : image.rgb)
            image.luminance.push_back(static_cast<float>(0.2126 * r + 0.7152 * g + 0.0722 * b));
        return image;
    }

    void saveInspectorMask(const std::filesystem::path& path, const InspectorImage& image, float threshold) {
        if (sceneExtension(path) != ".png") throw std::runtime_error("Mask filename must end in .png");
        if (!std::isfinite(threshold)) throw std::runtime_error("Enter a finite mask threshold");
        if (!image.width || !image.height || std::size_t(image.width) * image.height != image.luminance.size() ||
            (std::size_t(image.width) + 1) * image.height > std::numeric_limits<int>::max())
            throw std::runtime_error("Invalid or oversized mask dimensions");

        std::vector<unsigned char> mask(image.luminance.size());
        for (std::size_t i = 0; i < mask.size(); ++i)
            mask[i] = inspectorMaskPixel(image.luminance[i], threshold) ? 255 : 0;

        // stb's filename API does not check for short writes or errors on close.
        std::ofstream output(path, std::ios::binary);
        const auto write = [](void* stream, void* data, int bytes) {
            static_cast<std::ofstream*>(stream)->write(static_cast<const char*>(data), bytes);
        };
        if (!output || !stbi_write_png_to_func(write, &output, image.width, image.height, 1, mask.data(), image.width))
            throw std::runtime_error("Cannot save mask to " + path.string());
        output.close();
        if (!output) throw std::runtime_error("Failed to write mask to " + path.string());
    }
}
