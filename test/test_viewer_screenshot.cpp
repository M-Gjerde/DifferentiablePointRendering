#include "tools/realtime_viewer/ViewportScreenshot.h"
#include <stb_image.h>
#include <stb_image_write.h>
#include <cassert>
#include <algorithm>
#include <vector>

int main() {
    // Transparent colored background, partially covered edge, opaque surface.
    const std::vector<uint8_t> rendered{80,90,100,0, 100,120,140,96, 200,210,220,255};
    auto rgba = viewer::transparentScreenshotPixels(rendered, rendered, 3, 1);
    assert((rgba == std::vector<uint8_t>{0,0,0,0, 100,120,140,96, 200,210,220,255}));
    const std::vector<uint8_t> diagnostic{255,0,0,255, 0,255,0,255, 0,0,255,255};
    auto debug = viewer::transparentScreenshotPixels(diagnostic, rendered, 3, 1);
    assert((debug == std::vector<uint8_t>{0,0,0,0, 0,255,0,96, 0,0,255,255}));
    bool rejected = false;
    try { viewer::transparentScreenshotPixels(rendered, rendered, 2, 2); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    // Round trip PNG without losing alpha or swapping channels/row ordering.
    std::vector<unsigned char> png;
    auto append = [](void* context, void* bytes, int length) {
        auto& buffer = *static_cast<std::vector<unsigned char>*>(context);
        auto* begin = static_cast<unsigned char*>(bytes);
        buffer.insert(buffer.end(), begin, begin + length);
    };
    assert(stbi_write_png_to_func(append, &png, 1, 3, 4, rgba.data(), 4));
    int width, height, channels;
    auto* decoded = stbi_load_from_memory(png.data(), static_cast<int>(png.size()),
                                          &width, &height, &channels, 4);
    assert(decoded && width == 1 && height == 3 && channels == 4);
    assert(std::equal(rgba.begin(), rgba.end(), decoded));
    stbi_image_free(decoded);
}
