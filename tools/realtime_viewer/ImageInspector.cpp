#include "ImageInspector.h"
#include "LinearCompositing.h"
#include "WorkspaceUi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

namespace viewer {
    namespace {
        constexpr float labelScale = 96.f;
        constexpr ImU32 channels[] = {IM_COL32(255, 142, 135, 255), IM_COL32(151, 227, 155, 255),
                                      IM_COL32(139, 192, 255, 255)};

        void zoomBy(CameraImageView& camera, const ViewportCanvas& canvas, const InspectorImage& image,
                    ImVec2 focus, float factor) {
            const float fitScale = std::min(canvas.size.x / image.width, canvas.size.y / image.height);
            const float next = std::clamp(camera.zoom * factor, std::min(.1f, 1.f / fitScale),
                                         std::max(1.f, 512.f / fitScale));
            camera.zoomTo(focus, canvas.min, canvas.size, next);
        }

        void scrollExposure(float& exposureEV, float wheel) {
            exposureEV = std::clamp(exposureEV + wheel * .25f, -maxExposureEV, maxExposureEV);
        }

        // Report original PNG code values and unexposed EXR samples.
        void sampleText(char (&text)[32], const InspectorImage& image, std::size_t i, int c, bool compact) {
            const float value = image.rgb[i][c];
            if (image.pngBits)
                std::snprintf(text, sizeof(text), "%ld", std::lround(encodeDisplay(value, {}) * ((1u << image.pngBits) - 1)));
            else std::snprintf(text, sizeof(text), compact ? "%.5g" : "%.9g", value);
        }

        // Cache the display transfer curve so changing EV never runs pow per pixel.
        void makePreview(const InspectorImage& image, std::vector<std::uint8_t>& pixels,
                         float exposureEV, bool previewMask, float threshold) {
            static const auto srgb = [] {
                std::array<std::uint8_t, 65536> table{};
                for (std::size_t i = 0; i < table.size(); ++i)
                    table[i] = displayByte(encodeDisplay(i / 65535.f, {}));
                return table;
            }();
            const auto gain = exposureGain(exposureEV);
            pixels.resize(4 * image.rgb.size(), 255);
            #pragma omp parallel for if(image.rgb.size() > 262144)
            for (std::size_t i = 0; i < image.rgb.size(); ++i) {
                auto* out = pixels.data() + 4 * i;
                if (previewMask) {
                    out[0] = out[1] = out[2] = inspectorMaskPixel(image.luminance[i], threshold) ? 255 : 0;
                } else if (!std::isfinite(image.luminance[i])) {
                    out[0] = out[2] = 255;
                    out[1] = 0;
                } else {
                    for (int c = 0; c < 3; ++c) {
                        const float value = std::clamp(image.rgb[i][c] * gain, 0.f, 1.f);
                        out[c] = srgb[static_cast<unsigned>(value * 65535.f + .5f)];
                    }
                }
            }
        }
    }

    void ImageInspector::Histogram::build(const InspectorImage& image) {
        float lowest = std::numeric_limits<float>::max();
        for (const float y : image.luminance) {
            if (!std::isfinite(y)) ++invalid;
            else if (y > 0) {
                lowest = std::min(lowest, y);
                peak = std::max(peak, y);
            }
        }
        highEV = peak > 0 ? std::ceil(std::log2(peak)) + 1 : 1;
        lowEV = peak > 0 ? std::min(highEV - 10, std::floor(std::log2(lowest)) - 1) : -9;
        for (const float y : image.luminance) {
            if (!std::isfinite(y)) continue;
            const float fraction = y > 0 ? (std::log2(y) - lowEV) / (highEV - lowEV) : 0;
            ++bins[std::min(bins.size() - 1, std::size_t(fraction * bins.size()))];
        }
    }

    void ImageInspector::open(std::filesystem::path path) {
        picker.cancel();
        requested = std::move(path);
        frameTarget.reset();
        message.clear();
    }

    ImageInspector::Document ImageInspector::loadCameraExr(const std::filesystem::path& images,
            std::string_view cameraName, unsigned width, unsigned height) {
        Document next;
        next.path = findCameraExr(images, cameraName);
        next.image = loadInspectorImage(next.path);
        if (next.image.width != width || next.image.height != height)
            throw std::runtime_error("EXR dimensions disagree with scene camera: " + next.path.string());
        next.histogram.build(next.image);
        return next;
    }

    void ImageInspector::setReference(Document next, float exposureEV) {
        const bool sameDataset = next.path.parent_path() == document.path.parent_path();
        display(std::move(next), sameDataset, exposureEV);
        // A save dialog belongs to the source frame that opened it.
        picker.cancel();
        message.clear();
    }

    void ImageInspector::display(Document next, bool keepSettings, float exposureEV) {
        // Upload before replacing the document so a failed open leaves the last image usable.
        makePreview(next.image, pixels, exposureEV, keepSettings && previewMask, threshold);
        texture.update(pixels, next.image.width, next.image.height);
        if (!keepSettings || next.image.width != document.image.width || next.image.height != document.image.height)
            view.reset();
        if (keepSettings) {
            next.files = std::move(document.files);
        } else {
            previewMask = false;
            threshold = next.histogram.peak > 0 ? next.histogram.peak * .5f : 1.f;
        }
        document = std::move(next);
        hovered.reset();
        displayed = {previewMask, previewMask ? threshold : exposureEV};
        setThreshold(threshold);
    }

    bool ImageInspector::drawOpenMenu(bool enabled) {
        enabled = enabled && !picker.active();
        const bool file = ImGui::MenuItem("Open image...", nullptr, false, enabled);
        const bool folder = ImGui::MenuItem("Open EXR folder...", nullptr, false, enabled);
        if (file || folder) browse(folder);
        return file || folder;
    }

    void ImageInspector::browse(bool folder) {
        if (picker.active()) return;
        try {
            savingThreshold.reset();
            if (folder) picker.open(document.path.parent_path(), "Open EXR folder");
            else picker.open(document.path.parent_path(), "Open image", "Images | *.exr *.EXR *.png *.PNG");
        } catch (const std::exception& e) {
            failed = true;
            message = e.what();
        }
    }

    void ImageInspector::poll() {
        if (auto path = picker.poll()) {
            if (!savingThreshold) open(*path);
            else {
                if (!path->has_extension()) {
                    *path += ".png";
                    if (std::filesystem::exists(*path))
                        throw std::runtime_error("File exists. Select the full .png filename to confirm replacement.");
                }
                if (std::filesystem::exists(*path) && std::filesystem::equivalent(*path, document.path))
                    throw std::runtime_error("Choose a different filename to keep the source image.");
                saveInspectorMask(*path, document.image, *savingThreshold);
                failed = false;
                message = "Saved " + path->string();
            }
        }
        if (loading.valid()) {
            if (loading.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
            if (requested.empty()) {
                auto next = loading.get();
                const bool cycling = frameTarget.has_value();
                if (cycling) next.index = *frameTarget;
                display(std::move(next), cycling, cycling ? standaloneEV : 0.f);
                if (!cycling) standaloneEV = 0.f;
                frameTarget.reset();
                failed = !cycling && document.index != 0;
                message = failed ? "Skipped unreadable EXRs before " + document.path.filename().string() : "";
            }
        }
        if (!requested.empty()) {
            // Only decode the latest pending frame. Keep the directory list, never the full image stack.
            loading = std::async(std::launch::async, [path = std::exchange(requested, {}), cycling = frameTarget.has_value()] {
                Document next;
                if (!cycling && std::filesystem::is_directory(path)) {
                    next.files = listInspectorExrs(path);
                    if (next.files.empty()) throw std::runtime_error("No EXR files in " + path.string());
                }
                for (;;) {
                    next.path = next.files.empty() ? path : next.files[next.index];
                    try {
                        next.image = loadInspectorImage(next.path);
                        break;
                    } catch (const std::exception&) {
                        // A damaged first file should not prevent opening the rest of the folder.
                        if (++next.index >= next.files.size()) throw;
                    }
                }
                next.histogram.build(next.image);
                return next;
            });
        }
    }

    void ImageInspector::setThreshold(float value) {
        if (!std::isfinite(value)) return;
        threshold = std::max(0.f, value);
        const auto& luminance = document.image.luminance;
        selected = std::count_if(luminance.begin(), luminance.end(),
            [&](float y) { return inspectorMaskPixel(y, threshold); });
    }

    void ImageInspector::updatePreview(float& exposureEV) {
        const Preview next{previewMask, previewMask ? threshold : exposureEV};
        if (displayed == next) return;
        try {
            const auto& image = document.image;
            makePreview(image, pixels, exposureEV, previewMask, threshold);
            texture.update(pixels, image.width, image.height);
            displayed = next;
        } catch (const std::exception& e) {
            failed = true;
            message = e.what();
            previewMask = displayed.mask;
            if (displayed.mask) setThreshold(displayed.value);
            else exposureEV = displayed.value;
        }
    }

    void ImageInspector::drawPixels(CameraImageView::Placement rect, ImVec2 min, ImVec2 max) const {
        const auto& image = document.image;
        const float scale = rect.size.x / image.width;
        if (scale < labelScale || !pixelLabels || previewMask) return;

        // Only visit cells intersecting the canvas, even when a pixel fills the window.
        auto* draw = ImGui::GetWindowDrawList();
        const int x0 = std::max(0, int(std::floor((min.x - rect.min.x) / scale)));
        const int y0 = std::max(0, int(std::floor((min.y - rect.min.y) / scale)));
        const int x1 = std::min(int(image.width), int(std::ceil((max.x - rect.min.x) / scale)));
        const int y1 = std::min(int(image.height), int(std::ceil((max.y - rect.min.y) / scale)));
        const float line = ImGui::GetTextLineHeight() + 2;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const auto i = std::size_t(y) * image.width + x;
                const ImVec2 start(rect.min.x + x * scale, rect.min.y + y * scale);
                const ImVec2 center(start.x + scale * .5f, start.y + scale * .5f);
                draw->AddRect(start, {start.x + scale, start.y + scale},
                              hovered == i ? ImGui::GetColorU32(ui::accent) : IM_COL32(0, 0, 0, 70));
                char values[3][32];
                float halfWidth = 0;
                for (int c = 0; c < 3; ++c) {
                    sampleText(values[c], image, i, c, true);
                    halfWidth = std::max(halfWidth, ImGui::CalcTextSize(values[c]).x * .5f);
                }
                halfWidth += 5;
                draw->AddRectFilled({center.x - halfWidth, center.y - 1.5f * line - 2},
                                    {center.x + halfWidth, center.y + 1.5f * line + 2}, IM_COL32(8, 10, 14, 204), 4);
                for (int c = 0; c < 3; ++c)
                    draw->AddText({center.x - ImGui::CalcTextSize(values[c]).x * .5f, center.y + (c - 1.5f) * line},
                                  channels[c], values[c]);
            }
        }
    }

    void ImageInspector::drawNavigation() {
        const auto count = document.files.size();
        if (!count) return;
        const bool enabled = count > 1 && !picker.active() &&
            (frameTarget || (!loading.valid() && requested.empty()));
        bool previous = false, next = false;
        if (enabled && !ImGui::GetIO().WantTextInput && !ImGui::IsAnyItemActive() &&
            !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) {
            // Let held keys show each frame even when decoding takes longer than the
            // repeat interval. Separate taps can still queue a new target immediately.
            const auto flags = ImGuiInputFlags_RouteGlobal | (loading.valid() ? 0 : ImGuiInputFlags_Repeat);
            previous = ImGui::Shortcut(ImGuiKey_LeftArrow, flags);
            next = ImGui::Shortcut(ImGuiKey_RightArrow, flags);
        }
        ImGui::BeginDisabled(!enabled);
        previous |= ImGui::ArrowButton("##PreviousEXR", ImGuiDir_Left);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Previous EXR (Left arrow)");
        ImGui::SameLine();
        ImGui::Text("%zu / %zu", document.index + 1, count);
        ImGui::SameLine();
        next |= ImGui::ArrowButton("##NextEXR", ImGuiDir_Right);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Next EXR (Right arrow)");
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (previous != next) {
            const auto from = frameTarget.value_or(document.index);
            frameTarget = (from + (previous ? count - 1 : 1)) % count;
            requested = document.files[*frameTarget];
            message.clear();
        }
    }

    void ImageInspector::drawCanvas() {
        const auto& image = document.image;
        drawNavigation();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(document.path.filename().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", document.path.c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("%u × %u", image.width, image.height);
        if (previewMask) {
            ImGui::SameLine();
            ImGui::TextColored(ui::accent, "Binary mask");
        }
        const float tools = ImGui::GetWindowWidth() - 222;
        if (ImGui::GetItemRectMax().x + 8 < ImGui::GetWindowPos().x + tools) ImGui::SameLine(tools);
        const bool fit = ImGui::Button("Fit");
        ImGui::SameLine();
        const bool native = ImGui::Button("1:1");
        ImGui::SameLine();
        const bool smaller = ImGui::Button("-", {26, 0});
        ImGui::SameLine();
        const bool larger = ImGui::Button("+", {26, 0});
        ImGui::SameLine();
        const auto zoomLabel = ImGui::GetCursorScreenPos();
        ImGui::NewLine();

        auto size = ImGui::GetContentRegionAvail();
        size.x = std::max(1.f, size.x);
        size.y = std::max(1.f, size.y - ImGui::GetTextLineHeightWithSpacing());
        const auto min = ImGui::GetCursorScreenPos();
        const ViewportCanvas canvas{min, size};
        if (fit || native) view.reset();
        if (native) view.zoom = 1.f / std::min(size.x / image.width, size.y / image.height);
        if (smaller || larger)
            zoomBy(view, canvas, image, {min.x + size.x * .5f, min.y + size.y * .5f}, smaller ? .5f : 2.f);
        const float scale = drawImage(canvas, view, standaloneEV, true);
        char label[32];
        std::snprintf(label, sizeof(label), "%.1f%%", scale * 100);
        ImGui::GetWindowDrawList()->AddText({zoomLabel.x, zoomLabel.y + ImGui::GetStyle().FramePadding.y},
                                            ImGui::GetColorU32(ui::muted), label);
        if (frameTarget && (loading.valid() || !requested.empty()))
            ImGui::TextDisabled("Opening %s...", document.files[*frameTarget].filename().c_str());
        else
            ImGui::TextDisabled("%s%sCtrl+wheel zoom  ·  Drag pan  ·  Double-click fit",
                document.files.size() > 1 ? "Left/right arrows cycle EXRs  ·  " : "",
                previewMask ? "" : "Wheel exposure  ·  ");
    }

    void ImageInspector::zoomAt(CameraImageView& camera, const ViewportCanvas& canvas, ImVec2 mouse, float wheel) const {
        zoomBy(camera, canvas, document.image, mouse, std::exp2(wheel * .35f));
    }

    float ImageInspector::drawImage(const ViewportCanvas& canvas, CameraImageView& camera, float& exposureEV, bool interactive) {
        const auto& image = document.image;
        const auto [min, size] = canvas;
        const ImVec2 max(min.x + size.x, min.y + size.y);
        if (interactive) ImGui::InvisibleButton("##ImageCanvas", size,
            ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle | ImGuiButtonFlags_MouseButtonRight);
        else ImGui::Dummy(size);
        const auto& io = ImGui::GetIO();
        const bool over = interactive && ImGui::IsItemHovered();
        if (over && ImGui::IsMouseDoubleClicked(0)) camera.reset();
        if (interactive && ImGui::IsItemActive() &&
            (ImGui::IsMouseDragging(0) || ImGui::IsMouseDragging(1) || ImGui::IsMouseDragging(2))) {
            camera.drag(io.MouseDelta);
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        }
        const float wheel = over ? io.MouseWheel : 0.f;
        if (wheel && !io.KeyCtrl && !previewMask) scrollExposure(exposureEV, wheel);
        if (wheel && io.KeyCtrl) zoomAt(camera, canvas, io.MousePos, wheel);

        auto rect = camera.placement(min, size, image.width, image.height);
        const float scale = rect.size.x / image.width;
        const bool magnified = scale >= .99999f;
        if (magnified) rect.min = {std::round(rect.min.x), std::round(rect.min.y)};
        hovered.reset();
        if (over) {
            const float x = (io.MousePos.x - rect.min.x) / scale;
            const float y = (io.MousePos.y - rect.min.y) / scale;
            if (x >= 0 && x < image.width && y >= 0 && y < image.height)
                hovered = std::size_t(y) * image.width + std::size_t(x);
        }
        auto* draw = ImGui::GetWindowDrawList();
        draw->PushClipRect(min, max, true);
        draw->AddRectFilled(min, max, ImGui::GetColorU32(ui::canvas));
        const auto& backend = ImGui::GetPlatformIO();
        const bool nearest = (previewMask || magnified) && backend.DrawCallback_SetSamplerNearest;
        if (nearest) draw->AddCallback(backend.DrawCallback_SetSamplerNearest, nullptr);
        draw->AddImage((ImTextureID)(std::uintptr_t)texture.id, rect.min, {rect.min.x + rect.size.x, rect.min.y + rect.size.y});
        if (nearest) draw->AddCallback(backend.DrawCallback_SetSamplerLinear, nullptr);
        drawPixels(rect, min, max);
        draw->PopClipRect();
        return scale;
    }

    bool ImageInspector::drawReference(const ViewportCanvas& canvas, CameraImageView& sharedView, float& exposureEV, bool interactive) {
        const auto cursor = ImGui::GetCursorScreenPos();
        ImGui::SetCursorScreenPos(canvas.min);
        drawImage(canvas, sharedView, exposureEV, interactive);
        const bool active = ImGui::IsItemActive();
        ImGui::SetCursorScreenPos(cursor);
        updatePreview(exposureEV);

        auto* draw = ImGui::GetWindowDrawList();
        const auto [min, size] = canvas;
        draw->PushClipRect(min, {min.x + size.x, min.y + size.y}, true);
        char label[80];
        if (previewMask) std::snprintf(label, sizeof(label), "Ground truth  ·  Mask");
        else std::snprintf(label, sizeof(label), "Ground truth  ·  EXR  %+.2f EV", exposureEV);
        const auto textSize = ImGui::CalcTextSize(label);
        draw->AddRectFilled({min.x + 8, min.y + 7}, {min.x + 16 + textSize.x, min.y + 11 + textSize.y},
                            ImGui::GetColorU32(ui::panel), 3);
        draw->AddText({min.x + 12, min.y + 9}, ImGui::GetColorU32(ui::text), label);
        draw->PopClipRect();
        return active;
    }

    void ImageInspector::drawHistogram(float& exposureEV) {
        const auto& h = document.histogram;
        const auto min = ImGui::GetCursorScreenPos();
        const ImVec2 size(std::max(1.f, ImGui::GetContentRegionAvail().x), 112);
        const ImVec2 max(min.x + size.x, min.y + size.y);
        ImGui::InvisibleButton("##Histogram", size);
        ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
        if (ImGui::IsItemHovered() || ImGui::IsItemActive()) {
            const auto& io = ImGui::GetIO();
            const auto fraction = std::clamp((io.MousePos.x - min.x) / size.x, 0.f, 1.f);
            const auto bin = std::min(h.bins.size() - 1, std::size_t(fraction * h.bins.size()));
            const float y = bin == 0 ? 0.f : float(std::min<double>(std::numeric_limits<float>::max(),
                std::exp2(double(h.lowEV + fraction * (h.highEV - h.lowEV)))));
            if (ImGui::IsItemActive() && ImGui::IsMouseDown(0) && threshold != y) setThreshold(y);
            if (io.MouseWheel && !previewMask) scrollExposure(exposureEV, io.MouseWheel);
            ImGui::SetTooltip("Y %.6g   ·   %u pixels in bin\nDrag to set the mask threshold", y, h.bins[bin]);
        }

        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(min, max, IM_COL32(17, 20, 24, 255), 3);
        auto position = [&](float ev) {
            return min.x + size.x * std::clamp((ev - h.lowEV) / (h.highEV - h.lowEV), 0.f, 1.f);
        };
        const float white = position(-exposureEV);
        draw->AddRectFilled({white, min.y}, max, IM_COL32(122, 161, 220, 32));
        // Label the log axis in source units so a cutoff can be read directly.
        ImGui::Dummy({size.x, ImGui::GetTextLineHeight()});
        const float baseline = ImGui::GetItemRectMin().y;
        const auto muted = ImGui::GetColorU32(ui::muted);
        draw->AddText({min.x, baseline}, muted, "0");
        float right = min.x + 12;
        const float decade = std::log2(10.f);
        for (int n = int(std::ceil(h.lowEV / decade)); n * decade <= h.highEV; ++n) {
            const float x = position(n * decade);
            char label[24];
            std::snprintf(label, sizeof(label), "%.2g", std::pow(10., n));
            const float halfWidth = ImGui::CalcTextSize(label).x * .5f;
            if (x - halfWidth < right || x + halfWidth > max.x) continue;
            draw->AddLine({x, min.y}, {x, max.y}, IM_COL32(138, 158, 176, 55));
            draw->AddText({x - halfWidth, baseline}, muted, label);
            right = x + halfWidth + 10;
        }
        const float peak = std::max(1.f, std::log1p(float(*std::max_element(h.bins.begin(), h.bins.end()))));
        for (std::size_t i = 0; i < h.bins.size(); ++i) {
            const float height = (size.y - 7) * std::log1p(float(h.bins[i])) / peak;
            if (height > 0) draw->AddRectFilled({min.x + i * size.x / h.bins.size(), max.y - height},
                {min.x + (i + 1) * size.x / h.bins.size(), max.y}, muted);
        }
        draw->AddLine({white, min.y}, {white, max.y}, ImGui::GetColorU32(ui::blue), 2);
        const float cutoff = threshold > 0 ? position(std::log2(threshold)) : min.x;
        draw->AddLine({cutoff, min.y}, {cutoff, max.y}, ImGui::GetColorU32(ui::accent), 2);
        draw->AddTriangleFilled({cutoff - 5, min.y}, {cutoff + 5, min.y}, {cutoff, min.y + 7}, ImGui::GetColorU32(ui::accent));
        ImGui::TextColored(ui::blue, "Display white %.3g", exposureGain(-exposureEV));
        ImGui::SameLine(0, 16);
        ImGui::TextColored(ui::accent, "Threshold %.4g", threshold);
    }

    void ImageInspector::drawReferenceProperties(float& exposureEV) {
        ImGui::PushID("GroundTruth");
        ImGui::TextUnformatted(document.path.filename().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", document.path.c_str());
        drawMessage();
        drawProperties(exposureEV, false);
        ImGui::PopID();
    }

    void ImageInspector::drawProperties(float& exposureEV, bool standalone) {
        const auto& image = document.image;
        const auto& histogram = document.histogram;
        ImGui::SeparatorText("Exposure");
        ImGui::BeginDisabled(previewMask);
        ImGui::SetNextItemWidth(-68);
        ImGui::SliderFloat("##Exposure", &exposureEV, -maxExposureEV, maxExposureEV, "%+.2f EV", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SameLine();
        if (ImGui::Button("Reset", {-1, 0})) exposureEV = 0;
        ImGui::EndDisabled();
        ImGui::TextDisabled("Display gain  %.4g×", exposureGain(exposureEV));

        ImGui::SeparatorText("Luminance histogram");
        drawHistogram(exposureEV);
        ImGui::TextDisabled("Log scale  ·  Peak Y %.6g", histogram.peak);
        if (histogram.invalid) ImGui::TextColored(ui::accent, "%u non-finite pixels excluded", histogram.invalid);

        ImGui::SeparatorText("Radiance mask");
        ImGui::TextDisabled("Drag on the histogram or enter a cutoff.");
        float value = threshold;
        if (ui::property("Linear Y >=", [&] {
            return ImGui::InputFloat("##Threshold", &value, 0, 0, "%.9g", ImGuiInputTextFlags_CharsScientific);
        })) setThreshold(value);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Linear Rec. 709 luminance\nY = 0.2126 R + 0.7152 G + 0.0722 B\nExposure has no effect on the mask.");
        ImGui::Checkbox(standalone ? "Preview binary mask  (M)" : "Preview binary mask", &previewMask);
        ImGui::TextDisabled("%zu pixels selected  ·  %.3f%%", selected, 100.0 * selected / image.rgb.size());
        ImGui::BeginDisabled(picker.active() || loading.valid() || !requested.empty());
        if (ImGui::Button("Save mask as PNG...", {-1, 0})) {
            try {
                savingThreshold = threshold;
                picker.save(document.path.parent_path() / (document.path.stem().string() + "_mask.png"),
                            "Save binary mask", "PNG | *.png *.PNG");
            } catch (const std::exception& e) {
                failed = true;
                message = e.what();
            }
        }
        ImGui::EndDisabled();

        ImGui::SeparatorText("Source pixel");
        if (image.pngBits) ImGui::TextDisabled("PNG  ·  %u-bit sRGB", image.pngBits);
        else ImGui::TextDisabled("EXR  ·  Linear RGB");
        ImGui::BeginDisabled(previewMask);
        ImGui::Checkbox("Show RGB when zoomed in", &pixelLabels);
        ImGui::EndDisabled();
        if (!hovered) {
            ImGui::TextDisabled("Hover over a pixel to inspect it.");
            return;
        }
        const auto i = *hovered;
        ImGui::Text("X  %zu     Y  %zu", i % image.width, i / image.width);
        for (int c = 0; c < 3; ++c) {
            char sample[32];
            sampleText(sample, image, i, c, false);
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(channels[c]), "%c", "RGB"[c]);
            ImGui::SameLine(42);
            ImGui::TextUnformatted(sample);
            if (image.pngBits) {
                ImGui::SameLine(112);
                ImGui::TextDisabled("%.7g linear", image.rgb[i][c]);
            }
        }
        ImGui::Text("Luminance  %.9g", image.luminance[i]);
        ImGui::SameLine();
        ImGui::TextColored(ui::accent, "Mask %d", inspectorMaskPixel(image.luminance[i], threshold) ? 1 : 0);
    }

    void ImageInspector::update() {
        try {
            poll();
        } catch (const std::exception& e) {
            failed = true;
            message = e.what();
        }
    }

    void ImageInspector::drawMessage() {
        if (loading.valid() && !frameTarget) {
            const auto p = ImGui::GetCursorScreenPos();
            ui::drawSpinner({p.x + 7, p.y + 8}, 6);
            ImGui::Dummy({14, 14});
            ImGui::SameLine();
            ImGui::TextDisabled("Opening image...");
        } else if (!message.empty()) {
            if (ImGui::SmallButton("Dismiss")) message.clear();
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text, failed ? ui::accent : ui::green);
            ImGui::TextWrapped("%s", message.c_str());
            ImGui::PopStyleColor();
        }
    }

    void ImageInspector::draw() {
        const auto* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(viewport->WorkSize);
        constexpr auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollWithMouse;
        ImGui::Begin("Image Inspector", nullptr, flags);
        drawMessage();
        const auto space = ImGui::GetContentRegionAvail();
        if (!texture.id) {
            const char* hint = "Drop an EXR, PNG or EXR folder here";
            const auto pos = ImGui::GetCursorPos();
            ImGui::SetCursorPos({pos.x + (space.x - ImGui::CalcTextSize(hint).x) * .5f, pos.y + space.y * .45f});
            ImGui::TextUnformatted(hint);
            ImGui::SetCursorPosX(pos.x + (space.x - 292 - ImGui::GetStyle().ItemSpacing.x) * .5f);
            if (ImGui::Button("Open image...", {146, 0})) browse(false);
            ImGui::SameLine();
            if (ImGui::Button("Open EXR folder...", {146, 0})) browse(true);
        } else {
            if (!ImGui::GetIO().WantTextInput && !ImGui::GetIO().KeyMods &&
                !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) && ImGui::IsKeyPressed(ImGuiKey_M, false))
                previewMask = !previewMask;
            const float sidebar = std::min(space.x * .5f, std::clamp(space.x * .24f, 290.f, 380.f));
            ImGui::BeginChild("Canvas", {-sidebar - ImGui::GetStyle().ItemSpacing.x, 0}, 0,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
            drawCanvas();
            ImGui::EndChild();
            ImGui::SameLine();
            ImGui::BeginChild("Image properties");
            drawProperties(standaloneEV, true);
            ImGui::EndChild();
            // The draw list references the existing texture. Apply controls before it is submitted.
            updatePreview(standaloneEV);
        }
        ImGui::End();
    }
}
