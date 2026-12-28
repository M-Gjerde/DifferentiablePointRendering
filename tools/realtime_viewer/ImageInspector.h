#pragma once

#include "InspectorImage.h"
#include "NativeFileDialog.h"
#include "ViewportLayout.h"
#include "ViewportTexture.h"

#include <future>
#include <optional>

namespace viewer {
    // The comparison shares the viewport's image placement and exposure in
    // stops. The standalone editor owns both settings.
    class ImageInspector {
        struct Histogram {
            std::array<unsigned, 160> bins{};
            float lowEV = 0, highEV = 0, peak = 0;
            unsigned invalid = 0;
            void build(const InspectorImage& image);
        };
    public:
        struct Document {
            std::filesystem::path path;
            std::vector<std::filesystem::path> files;
            std::size_t index = 0;
            InspectorImage image;
            Histogram histogram;
        };

        void open(std::filesystem::path path);
        bool drawOpenMenu(bool enabled = true);
        void update();
        void draw();
        void destroy() { texture.destroy(); }

        // Decode on the worker, then publish only if the camera still matches.
        static Document loadCameraExr(const std::filesystem::path& images, std::string_view cameraName,
                                      unsigned width, unsigned height);
        void setReference(Document next, float exposureEV);
        bool drawReference(const ViewportCanvas& canvas, CameraImageView& sharedView, float& exposureEV, bool interactive);
        void drawReferenceProperties(float& exposureEV);
        void zoomAt(CameraImageView& camera, const ViewportCanvas& canvas, ImVec2 mouse, float wheel) const;

    private:
        Document document;
        std::future<Document> loading;
        std::filesystem::path requested;
        // Key repeats advance from the latest request, even while a frame is decoding.
        std::optional<std::size_t> frameTarget;
        NativeFileDialog picker;
        std::optional<float> savingThreshold;
        std::string message;
        bool failed = false;

        CameraImageView view;
        Texture2D texture;
        std::vector<std::uint8_t> pixels;
        float standaloneEV = 0, threshold = 1;
        bool previewMask = false, pixelLabels = true;
        std::optional<std::size_t> hovered;
        std::size_t selected = 0;
        struct Preview {
            bool mask;
            float value;
            bool operator==(const Preview&) const = default;
        };
        Preview displayed{false, 0};

        void browse(bool folder);
        void poll();
        void display(Document next, bool keepSettings, float exposureEV);
        void drawMessage();
        void drawNavigation();
        void drawCanvas();
        float drawImage(const ViewportCanvas& canvas, CameraImageView& camera, float& exposureEV, bool interactive);
        void drawProperties(float& exposureEV, bool standalone);
        void drawHistogram(float& exposureEV);
        void drawPixels(CameraImageView::Placement image, ImVec2 min, ImVec2 max) const;
        void updatePreview(float& exposureEV);
        void setThreshold(float value);
    };
}
