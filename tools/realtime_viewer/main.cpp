#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <unordered_set>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <ImGuizmo.h>

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <set>
#include <sycl/sycl.hpp>
#include <stb_image.h>
#include <yaml-cpp/yaml.h>
#include "TrainingDebugDefaults.h"
#include "AdjointTarget.h"
#include "OptimizationSnapshots.h"
#include "MeshPaths.h"
#include "MeshSelection.h"
#include "MeshCenter.h"
#include "NativeFileDialog.h"
#include "ImageInspector.h"
#include "TargetLossProjection.h"
#include "TransportScores.h"

#include "Renderer/GPUDataStructures.h"
#include "Renderer/RenderPackage.h"
#include "Renderer/Kernels/PrimalKernels.h"
#include "Renderer/AdjointKernelProgress.h"
#include "Renderer/Kernels/IntersectionKernels.h"
#include "Core/ScopedTimer.h"
#include "Core/DeviceAllocation.h"
#include "SurfelDensity.h"
#include "NormalLossView.h"
#include "QuadraticMlsView.h"
#include "TerminalTransmittance.h"
#include "SurfaceOverlap.h"
#include "Renderer/SurfaceOverlapScene.h"
#include "ResponsiveWork.h"
#include "OrbitVideo.h"
#include "ViewportScreenshot.h"
#include "ViewportTexture.h"
#include "ViewportPathFilm.h"
#include "RenderQuality.h"
#include "LinearCompositing.h"
#include "ViewportPicking.h"
#include "SurfelOutline.h"
#include "SurfelEmitterEditing.h"
#include "SurfelHistory.h"
#include "EditHistory.h"
#include "CameraGizmos.h"
#include "EditorCameras.h"
#include "ViewportGrid.h"
#include "NavigationGizmo.h"
#include "TrainingControls.h"
#include "ViewerConsole.h"
#include "MeshExportControls.h"
#include "SurfelFdControls.h"
#include "SceneTree.h"
#include "ViewportControls.h"
#include "ViewportLayout.h"
#include "ViewportShortcuts.h"
#include "ViewportOverlayCache.h"
#include "InspectorInputHandoff.h"
#include "LivePacketLease.h"
#include "spdlog/spdlog.h"

import Pale.Assets;
import Pale.Assets.Core;
import Pale.DeviceSelector;
import Pale.Log;
import Pale.Render.PathTracer;
import Pale.Render.SceneBuild;
import Pale.Render.SceneUpload;
import Pale.Render.Sensors;
import Pale.Scene;
import Pale.Scene.Components;
import Pale.SceneSerializer;
import Pale.Utils.ImageIO;

#include "GltfView.h"
#include "EntityHistory.h"
#include "GltfInspector.h"
#include "GltfControls.h"

#ifndef PALE_DEFAULT_ASSET_DIR
#define PALE_DEFAULT_ASSET_DIR "../Assets"
#endif

namespace {
    using viewer::PointCloudSnapshot;
    using viewer::eraseSurfels;
    using viewer::isPlyPath;
    using viewer::ViewImageMode;
    using viewer::GeometryView;
    using viewer::listOptimizationPointCloudSnapshots;
    using viewer::findLatestOptimizationPointCloud;

    // Walk mode drains input each frame instead of replaying old key states.
    // Preserve one-shot actions even when a press and release both arrived
    // during a slow render and the final held state is already released.
    bool viewerKeyPressed(ImGuiKey key) {
        if (ImGui::IsKeyPressed(key, false)) {
            return true;
        }
        if (!ImGui::GetIO().ConfigInputTrickleEventQueue) {
            for (const ImGuiInputEvent& event : ImGui::GetCurrentContext()->InputEventsTrail) {
                if (event.Type == ImGuiInputEventType_Key && event.Key.Key == key && event.Key.Down) {
                    return true;
                }
            }
        }
        return false;
    }

    bool walkMouseClicked(ImGuiMouseButton button) {
        if (ImGui::IsMouseClicked(button)) {
            return true;
        }
        if (!ImGui::GetIO().ConfigInputTrickleEventQueue) {
            for (const ImGuiInputEvent& event : ImGui::GetCurrentContext()->InputEventsTrail) {
                if (event.Type == ImGuiInputEventType_MouseButton &&
                    event.MouseButton.Button == button && event.MouseButton.Down) {
                    return true;
                }
            }
        }
        return false;
    }

    const glm::vec3 kWorldUp{0.0f, 0.0f, 1.0f};
    const glm::vec3 kDefaultLookAt{0.0f, 0.0f, 0.2f};
    constexpr ImVec4 kBlenderViewportBackground = viewer::ui::canvas;
    constexpr uint32_t kDefaultViewportImageExtent = 500u;
    constexpr float kSidebarDockFraction = 0.22f;
    constexpr ImVec4 kUiAccent = viewer::ui::accent;
    // The universal end handles stay pickable when an ellipse tangent is
    // perpendicular to the viewing direction (e.g. a front-facing surfel).
    const ImGuizmo::OPERATION kSurfelScale =
        ImGuizmo::SCALE_X | ImGuizmo::SCALE_Y | ImGuizmo::SCALE_XU | ImGuizmo::SCALE_YU;

    glm::vec2 gizmoEllipseRadii(const glm::mat4& local) {
        return {glm::length(glm::vec3(local[0])), glm::length(glm::vec3(local[1]))};
    }

    // Collapsing headers do not indent their contents automatically. Keep each
    // section's controls and nested headers one level below its heading.
    struct ScopedSectionIndent {
        ScopedSectionIndent() {
            ImGui::Indent(14.0f);
            ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.52f);
        }
        ~ScopedSectionIndent() {
            ImGui::PopItemWidth();
            ImGui::Unindent(14.0f);
        }
        ScopedSectionIndent(const ScopedSectionIndent&) = delete;
        ScopedSectionIndent& operator=(const ScopedSectionIndent&) = delete;
    };

    constexpr std::size_t kFrameTimeHistoryCapacity = 240u;
    constexpr uint64_t kSnapshotIterationStep = 1000u;
    constexpr int kResetToOutput = 4;

    struct AppArgs {
        std::filesystem::path assetsDir = PALE_DEFAULT_ASSET_DIR;
        std::filesystem::path pointCloudPath = "OptimizerTests/initial_points.ply";
        std::filesystem::path scenePath = "OptimizerTests/scene.xml";
        std::filesystem::path renderPreset;
        std::filesystem::path renderPng, gltf, comparePng, environment, image;
        std::string cameraName;
        bool explicitScene = false, explicitCloud = false;
        bool denoiseCapture = false;
        uint32_t width = 0;
        uint32_t height = 0;
        bool sharedSlabs = false;
        bool sceneInputSpecified = false;
    };

    struct SceneBounds {
        glm::vec3 center{0.0f};
        float radius = 1.0f;
    };

    struct OrbitFramingBounds {
        SceneBounds model;
        SceneBounds withoutEmitters;
    };

    struct OrbitVideoSettings {
        enum LookAt { ModelCenter, WorldOrigin, Custom };

        int fps = 30;
        int seconds = 6;
        int resolution = 1;
        int qualityChoice = 0; // 0 uses the viewport settings, followed by kRenderQualityPresets.
        bool denoise = false;
        float elevation = 20.0f;
        int lookAt = ModelCenter;
        glm::vec3 customLookAt{0.0f};
        std::optional<float> distance = 5.0f;
        bool excludeEmitters = false;
        static constexpr std::array<std::array<int, 2>, 4> sizes{{
            {854, 480}, {1280, 720}, {1920, 1080}, {3840, 2160}
        }};

        [[nodiscard]] glm::vec3 lookAtPoint(glm::vec3 modelCenter) const {
            if (lookAt == ModelCenter) return modelCenter;
            return lookAt == Custom ? customLookAt : glm::vec3(0.0f);
        }
    };

    enum class CameraSource {
        Viewport,
        SceneXml,
    };

    [[nodiscard]] bool requiresVisibleSlabSearch(ViewImageMode mode) {
        // Per-primitive maps use the dominant member of the visible slab.
        return mode == ViewImageMode::DensificationOrigin ||
               mode == ViewImageMode::PrimitiveAge;
    }


    enum class ScalarColorMap {
        Viridis,
        Jet,
    };

    using RawFrame = std::shared_ptr<const std::vector<float>>;

    struct DebugDisplayBuffers {
        uint32_t width = 0;
        uint32_t height = 0;
        bool terminalTransmittanceValid = false;
        std::vector<float> terminalTransmittance;
        bool meanDepthValid = false;
        bool frontDepthValid = false;
        bool visibleNormalValid = false;
        bool depthNormalValid = false;
        bool depthDistortionValid = false;
        bool intraSlabDepthValid = false;
        float slabLossColorMaximum = 0.0f;
        double slabPlaneLossMean = 0.0;
        double slabRayLossMean = 0.0;
        bool positionPrimitiveScoreValid = false;
        bool surfelDensityValid = false;
        viewer::SurfelDensity surfelDensity{64};
        bool surfaceOverlapValid = false;
        std::vector<float> surfaceOverlap;
        std::vector<float> targetLoss;
        std::shared_ptr<const viewer::QuadraticMlsView> quadraticMls;
        bool positionPrimitiveIndicesValid = false;
        bool densificationOriginValid = false;
        bool primitiveAgeValid = false;
        bool visiblePrimitiveIndicesValid = false;
        std::vector<float> meanDepth;
        RawFrame medianDepth;
        std::vector<float> frontDepth;
        std::vector<float> visibleNormal;
        std::vector<float> depthNormal;
        std::optional<viewer::NormalLossView> normalLoss;
        std::vector<float> depthDistortion;
        std::vector<float> intraSlabDepth;
        std::vector<float> intraSlabRayDepth;
        std::vector<float> positionPrimitiveScore;
        std::vector<float> positionObservedPrimitiveScores;
        std::vector<uint32_t> positionPrimitiveIndices;
        std::vector<uint32_t> positionInstanceIndices;
        std::vector<std::uint8_t> densificationOrigin;
        std::vector<std::uint32_t> primitiveAge;
        std::vector<uint32_t> visiblePrimitiveIndices;
        std::vector<uint32_t> meshInstances;
        std::size_t positionObservedPrimitiveCount = 0u;
        std::size_t positionUnsampledPrimitiveCount = 0u;
        float positionPrimitiveScoreMax = 0.0f;
        float positionPrimitiveSplitThreshold = 0.0f;
        bool positionPrimitiveMetadataAvailable = false;

        void invalidate() {
            width = 0;
            height = 0;
            terminalTransmittanceValid = false;
            meanDepthValid = false;
            frontDepthValid = false;
            visibleNormalValid = false;
            depthNormalValid = false;
            depthDistortionValid = false;
            intraSlabDepthValid = false;
            slabLossColorMaximum = 0.0f;
            slabPlaneLossMean = 0.0;
            slabRayLossMean = 0.0;
            positionPrimitiveScoreValid = false;
            surfelDensityValid = false;
            surfaceOverlapValid = false;
            surfaceOverlap.clear();
            targetLoss.clear();
            quadraticMls.reset();
            positionPrimitiveIndicesValid = false;
            densificationOriginValid = false;
            primitiveAgeValid = false;
            visiblePrimitiveIndicesValid = false;
            meanDepth.clear();
            medianDepth.reset();
            frontDepth.clear();
            visibleNormal.clear();
            depthNormal.clear();
            normalLoss.reset();
            depthDistortion.clear();
            intraSlabDepth.clear();
            intraSlabRayDepth.clear();
            positionPrimitiveScore.clear();
            positionObservedPrimitiveScores.clear();
            positionPrimitiveIndices.clear();
            positionInstanceIndices.clear();
            densificationOrigin.clear();
            primitiveAge.clear();
            visiblePrimitiveIndices.clear();
            meshInstances.clear();
            positionObservedPrimitiveCount = 0u;
            positionUnsampledPrimitiveCount = 0u;
            positionPrimitiveScoreMax = 0.0f;
            positionPrimitiveSplitThreshold = 0.0f;
            positionPrimitiveMetadataAvailable = false;
        }

        void prepareFor(uint32_t nextWidth, uint32_t nextHeight) {
            if (width == nextWidth && height == nextHeight) {
                return;
            }

            invalidate();
            width = nextWidth;
            height = nextHeight;
        }

    };


    struct OrbitCamera {
        glm::vec3 target{0.0f};
        float distance = 3.0f;
        // Camera-to-world rotation. The camera looks along local -Z.
        glm::quat orientation{0.5f, 0.5f, 0.5f, 0.5f};
        float fovyDegrees = 30.0f;
        float nearClip = 0.01f;
        float farClip = 1000.0f;
        float orthographicHalfHeight = 0.0f;
        bool orbitRestoresPerspective = false;

        [[nodiscard]] glm::vec3 forward() const {
            return orientation * glm::vec3(0.0f, 0.0f, -1.0f);
        }

        [[nodiscard]] glm::vec3 position() const {
            return target - distance * forward();
        }

        [[nodiscard]] glm::mat4 viewMatrix() const {
            return glm::translate(glm::mat4_cast(glm::conjugate(orientation)), -position());
        }

        void lookAlong(glm::vec3 direction) {
            direction = glm::normalize(direction);
            const auto up = std::abs(glm::dot(direction, kWorldUp)) > 0.9999f
                ? glm::vec3(0.0f, 1.0f, 0.0f) : kWorldUp;
            orientation = glm::normalize(glm::quatLookAtRH(direction, up));
        }

        [[nodiscard]] bool isOrthographic() const {
            return orthographicHalfHeight > 0.0f;
        }

        void setOrthographic(bool enabled) {
            if (enabled == isOrthographic()) return;
            if (enabled) {
                orthographicHalfHeight = distance * tanHalfFov();
            } else {
                distance = std::clamp(orthographicHalfHeight / tanHalfFov(), minDistance, maxDistance);
                orthographicHalfHeight = 0.0f;
            }
            orbitRestoresPerspective = false;
        }

        void snapToAxis(const glm::vec3& eyeAxis) {
            const bool autoPerspective = !isOrthographic() || orbitRestoresPerspective;
            setOrthographic(true);
            orbitRestoresPerspective = autoPerspective;
            const auto up = eyeAxis.z == 0.0f ? kWorldUp : glm::vec3(0.0f, eyeAxis.z, 0.0f);
            orientation = glm::normalize(glm::quatLookAtRH(-eyeAxis, up));
        }

        [[nodiscard]] glm::mat4 projectionMatrix(uint32_t width, uint32_t height) const {
            const float h = static_cast<float>(std::max(width, 1u));
            const float v = static_cast<float>(std::max(height, 1u));
            if (isOrthographic()) {
                const float halfWidth = orthographicHalfHeight * h / v;
                return glm::orthoRH_ZO(-halfWidth, halfWidth, -orthographicHalfHeight,
                                       orthographicHalfHeight, nearClip, farClip);
            }
            const float fy = 0.5f * v / tanHalfFov();
            const float fx = fy;
            const float cx = 0.5f * h;
            const float cy = 0.5f * v;

            const float left = -cx * nearClip / fx;
            const float right = (h - cx) * nearClip / fx;
            const float top = cy * nearClip / fy;
            const float bottom = -(v - cy) * nearClip / fy;
            return perspectiveOffCenterRhZo(left, right, bottom, top, nearClip, farClip);
        }

        void orbit(const ImVec2 delta) {
            if (orbitRestoresPerspective) setOrthographic(false);
            rotateView(delta, kLookSensitivity);
        }

        void lookAround(const ImVec2 delta) {
            const glm::vec3 eye = position();
            rotateView(delta, 0.5f * kLookSensitivity);
            target = eye + distance * forward();
        }

        void walk(const glm::vec3& localDirection, float travelDistance) {
            const glm::vec3 right = orientation * glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 direction =
                right * localDirection.x + forward() * localDirection.y + kWorldUp * localDirection.z;
            const float lengthSquared = glm::dot(direction, direction);
            if (lengthSquared > 1.0e-12f) {
                target += direction * (travelDistance / std::sqrt(lengthSquared));
            }
        }

        void pan(const ImVec2 delta) {
            const float framingDistance = isOrthographic() ? orthographicHalfHeight / tanHalfFov() : distance;
            const float scale = framingDistance * 0.0015f;
            target += orientation * glm::vec3(-delta.x * scale, delta.y * scale, 0.0f);
        }

        void zoom(float wheelDelta) {
            const float factor = std::exp(-wheelDelta * 0.12f);
            if (isOrthographic()) {
                const float halfFov = tanHalfFov();
                orthographicHalfHeight = std::clamp(orthographicHalfHeight * factor,
                                                    minDistance * halfFov, maxDistance * halfFov);
            } else {
                distance = std::clamp(distance * factor, minDistance, maxDistance);
            }
        }

        [[nodiscard]] Pale::CameraGPU makeGpuCamera(uint32_t width, uint32_t height) const {
            Pale::CameraGPU camera{};
            const glm::vec3 pos = position();
            glm::mat4 worldFromCamera = glm::mat4_cast(orientation);
            worldFromCamera[3] = glm::vec4(pos, 1.0f);

            const float h = static_cast<float>(std::max(width, 1u));
            const float v = static_cast<float>(std::max(height, 1u));
            const float fy = 0.5f * v / tanHalfFov();
            const float fx = fy;
            const float cx = 0.5f * h;
            const float cy = 0.5f * v;

            const glm::mat4 proj = projectionMatrix(width, height);

            camera.view = Pale::glm2sycl(viewMatrix());
            camera.proj = Pale::glm2sycl(proj);
            camera.invView = Pale::glm2sycl(worldFromCamera);
            camera.invProj = Pale::glm2sycl(glm::inverse(proj));
            camera.pos = Pale::float3{pos.x, pos.y, pos.z};

            camera.forward = Pale::glm2sycl(forward());
            camera.width = width;
            camera.height = height;
            camera.fovy = fovyDegrees;
            camera.fx = fx;
            camera.fy = fy;
            camera.cx = cx;
            camera.cy = cy;
            camera.hasPinholeIntrinsics = !isOrthographic();
            camera.useForAdjointPass = 1u;
            camera.orthographic = isOrthographic();
            Pale::copyName(camera.name, "RealtimeCamera");
            return camera;
        }

    private:
        static constexpr float kLookSensitivity = 0.005f;
        static constexpr float minDistance = 0.001f;
        static constexpr float maxDistance = 10000.0f;

        void rotateView(ImVec2 delta, float sensitivity) {
            const auto yaw = glm::angleAxis(-delta.x * sensitivity, kWorldUp);
            const auto pitch = glm::angleAxis(-delta.y * sensitivity, glm::vec3(1.0f, 0.0f, 0.0f));
            // World-space yaw multiplies on the left, and camera-local pitch on the right.
            orientation = glm::normalize(yaw * orientation * pitch);
        }

        [[nodiscard]] float tanHalfFov() const {
            return std::tan(0.5f * glm::radians(fovyDegrees));
        }

        static glm::mat4 perspectiveOffCenterRhZo(
            float left,
            float right,
            float bottom,
            float top,
            float nearClip,
            float farClip) {
            glm::mat4 m(0.0f);
            m[0][0] = 2.0f * nearClip / (right - left);
            m[1][1] = 2.0f * nearClip / (top - bottom);
            m[2][0] = (right + left) / (right - left);
            m[2][1] = (top + bottom) / (top - bottom);
            m[2][2] = farClip / (nearClip - farClip);
            m[2][3] = -1.0f;
            m[3][2] = (farClip * nearClip) / (nearClip - farClip);
            return m;
        }
    };

    using Texture2D = viewer::Texture2D;

    struct TimerAggregate {
        std::string name;
        uint32_t count = 0u;
        double totalMs = 0.0;
        double lastMs = 0.0;
        double maxMs = 0.0;
    };

    [[nodiscard]] double averageTimerMs(const TimerAggregate& aggregate) {
        return aggregate.count > 0u
                   ? aggregate.totalMs / static_cast<double>(aggregate.count)
                   : 0.0;
    }

    [[nodiscard]] double renderTimeShare(double timerMs, double lastRenderMs) {
        return lastRenderMs > 0.0 ? 100.0 * timerMs / lastRenderMs : 0.0;
    }

    [[nodiscard]] bool isOuterTimerRow(const std::string& name) {
        return name == "Rendering time" || name == "Forward direct lighting";
    }

    [[nodiscard]] const TimerAggregate* firstDetailedTimer(
        const std::vector<TimerAggregate>& timerAggregates) {
        const auto iterator = std::find_if(
            timerAggregates.begin(),
            timerAggregates.end(),
            [](const TimerAggregate& aggregate) {
                return !isOuterTimerRow(aggregate.name);
            });
        return iterator != timerAggregates.end() ? &*iterator : nullptr;
    }

    [[nodiscard]] std::vector<TimerAggregate> aggregateTimerRecords(
        const std::vector<Pale::ScopedTimerRecord>& records) {
        std::vector<TimerAggregate> aggregates;
        aggregates.reserve(records.size());
        for (const Pale::ScopedTimerRecord& record : records) {
            auto aggregateIterator = std::find_if(
                aggregates.begin(),
                aggregates.end(),
                [&](const TimerAggregate& aggregate) {
                    return aggregate.name == record.name;
                });
            if (aggregateIterator == aggregates.end()) {
                TimerAggregate aggregate{};
                aggregate.name = record.name;
                aggregate.count = 1u;
                aggregate.totalMs = record.durationMs;
                aggregate.lastMs = record.durationMs;
                aggregate.maxMs = record.durationMs;
                aggregates.push_back(std::move(aggregate));
            } else {
                aggregateIterator->count += 1u;
                aggregateIterator->totalMs += record.durationMs;
                aggregateIterator->lastMs = record.durationMs;
                aggregateIterator->maxMs = std::max(aggregateIterator->maxMs, record.durationMs);
            }
        }

        std::sort(aggregates.begin(), aggregates.end(), [](const TimerAggregate& lhs, const TimerAggregate& rhs) {
            return lhs.totalMs > rhs.totalMs;
        });
        return aggregates;
    }

    [[nodiscard]] double percent(uint64_t numerator, uint64_t denominator) {
        if (denominator == 0u) {
            return 0.0;
        }
        return 100.0 * static_cast<double>(numerator) / static_cast<double>(denominator);
    }

    void drawCounterRow(const char* label, uint64_t value, double pixelCount) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(label);
        ImGui::TableNextColumn();
        ImGui::Text("%llu", static_cast<unsigned long long>(value));
        ImGui::TableNextColumn();
        const double perPixel = pixelCount > 0.0 ? static_cast<double>(value) / pixelCount : 0.0;
        ImGui::Text("%.3f", perPixel);
    }

    void appendCounterTextRow(
        std::ostringstream& stream,
        const char* label,
        uint64_t value,
        double pixelCount) {
        const double perPixel = pixelCount > 0.0 ? static_cast<double>(value) / pixelCount : 0.0;
        stream << label << '\t' << value << '\t' << perPixel << '\n';
    }

    [[nodiscard]] std::string buildTimerProfilingText(
        double lastRenderMs,
        uint32_t renderWidth,
        uint32_t renderHeight,
        const Pale::GPUSceneBuffers& sceneGpu,
        const std::vector<Pale::ScopedTimerRecord>& timerRecords) {
        std::ostringstream stream;
        stream << std::fixed << std::setprecision(3);
        const double renderFps = lastRenderMs > 0.0 ? 1000.0 / lastRenderMs : 0.0;

        stream << "Render timing summary\n";
        stream << "Last render ms\t" << lastRenderMs << '\n';
        stream << "Last render FPS\t" << renderFps << '\n';
        stream << "Resolution\t" << renderWidth << 'x' << renderHeight << '\n';
        stream << "Surfels\t" << sceneGpu.pointCount << '\n';
        stream << "Triangles\t" << sceneGpu.triangleCount << '\n';
        stream << "BLAS nodes\t" << sceneGpu.blasNodeCount << '\n';
        stream << "TLAS nodes\t" << sceneGpu.tlasNodeCount << "\n\n";

        stream << "Render stages\n";
        stream << "Stage\tCount\tTotal ms\tAvg ms\tLast ms\tMax ms\t% render\n";
        for (const TimerAggregate& aggregate : aggregateTimerRecords(timerRecords)) {
            stream << aggregate.name << '\t'
                   << aggregate.count << '\t'
                   << aggregate.totalMs << '\t'
                   << averageTimerMs(aggregate) << '\t'
                   << aggregate.lastMs << '\t'
                   << aggregate.maxMs << '\t'
                   << renderTimeShare(aggregate.totalMs, lastRenderMs) << '\n';
        }

        stream << "\nRaw timer events\n";
        stream << "Sequence\tName\tms\n";
        for (const Pale::ScopedTimerRecord& record : timerRecords) {
            stream << record.sequence << '\t'
                   << record.name << '\t'
                   << record.durationMs << '\n';
        }
        return stream.str();
    }

    [[nodiscard]] std::string buildBvhCounterProfilingText(
        uint32_t renderWidth,
        uint32_t renderHeight,
        const Pale::RenderProfilingCounters& counters) {
        std::ostringstream stream;
        stream << std::fixed << std::setprecision(3);
        const double pixelCount = static_cast<double>(renderWidth) * static_cast<double>(renderHeight);

        stream << "BVH and primitive tests\n";
        stream << "Counter\tTotal\tPer pixel\n";
        appendCounterTextRow(stream, "Scene ray queries", counters.sceneRayQueries, pixelCount);
        appendCounterTextRow(stream, "TLAS AABB tests", counters.tlasNodeTests, pixelCount);
        appendCounterTextRow(stream, "TLAS AABB hits", counters.tlasNodeHits, pixelCount);
        appendCounterTextRow(stream, "TLAS leaf instances", counters.tlasLeafInstances, pixelCount);
        appendCounterTextRow(stream, "Point BLAS AABB tests", counters.blasPointNodeTests, pixelCount);
        appendCounterTextRow(stream, "Point BLAS AABB hits", counters.blasPointNodeHits, pixelCount);
        appendCounterTextRow(stream, "Point leaf primitive tests", counters.pointLeafPrimitiveTests, pixelCount);
        appendCounterTextRow(stream, "Surfel plane tests", counters.surfelPlaneTests, pixelCount);
        appendCounterTextRow(stream, "Surfel profile tests", counters.surfelProfileTests, pixelCount);
        appendCounterTextRow(stream, "Accepted surfel candidates", counters.surfelAcceptedHits, pixelCount);
        appendCounterTextRow(stream, "Mesh BLAS AABB tests", counters.blasMeshNodeTests, pixelCount);
        appendCounterTextRow(stream, "Mesh BLAS AABB hits", counters.blasMeshNodeHits, pixelCount);
        appendCounterTextRow(stream, "Triangle tests", counters.triangleTests, pixelCount);
        appendCounterTextRow(stream, "Triangle hits", counters.triangleHits, pixelCount);

        stream << "\nRates\n";
        stream << "Metric\tPercent\n";
        stream << "TLAS hit rate\t" << percent(counters.tlasNodeHits, counters.tlasNodeTests) << '\n';
        stream << "Point BLAS hit rate\t"
               << percent(counters.blasPointNodeHits, counters.blasPointNodeTests) << '\n';
        stream << "Point primitive acceptance\t"
               << percent(counters.surfelAcceptedHits, counters.pointLeafPrimitiveTests) << '\n';

        stream << "\nForward gather work\n";
        stream << "Counter\tTotal\tPer pixel\n";
        appendCounterTextRow(stream, "Pixels", counters.forwardGatherPixels, pixelCount);
        appendCounterTextRow(stream, "Point-hit queries", counters.forwardGatherPointHitQueries, pixelCount);
        appendCounterTextRow(stream, "Point-hit candidates", counters.forwardGatherPointHitCandidates, pixelCount);
        appendCounterTextRow(stream, "Local layers", counters.forwardGatherLocalLayers, pixelCount);
        appendCounterTextRow(stream, "Local layer hits", counters.forwardGatherLocalLayerHits, pixelCount);
        appendCounterTextRow(stream, "Layers at hit limit", counters.forwardGatherFullLocalLayers, pixelCount);
        appendCounterTextRow(stream, "Object-profile local hits", counters.forwardGatherObjectProfileHits, pixelCount);
        appendCounterTextRow(stream, "Regularizer hits", counters.forwardGatherRegularizerHits, pixelCount);
        appendCounterTextRow(stream, "Direct-light calls", counters.forwardGatherDirectLightCalls, pixelCount);
        appendCounterTextRow(stream, "Direct-light light visits", counters.forwardGatherDirectLightLightVisits, pixelCount);
        appendCounterTextRow(stream, "Depth-pair iterations", counters.forwardGatherDepthPairIterations, pixelCount);
        appendCounterTextRow(stream, "Mesh hits", counters.forwardGatherMeshHits, pixelCount);
        appendCounterTextRow(stream, "No-hit terminations", counters.forwardGatherNoHitTerminations, pixelCount);
        appendCounterTextRow(stream, "Opacity terminations", counters.forwardGatherOpacityTerminations, pixelCount);
        appendCounterTextRow(stream, "Max-splat terminations", counters.forwardGatherMaxSplatTerminations, pixelCount);

        stream << "\nForward gather rates\n";
        stream << "Metric\tValue\n";
        stream << "Candidates per point-hit query\t"
               << (counters.forwardGatherPointHitQueries > 0u
                       ? static_cast<double>(counters.forwardGatherPointHitCandidates) /
                         static_cast<double>(counters.forwardGatherPointHitQueries)
                       : 0.0) << '\n';
        stream << "Hits per local layer\t"
               << (counters.forwardGatherLocalLayers > 0u
                       ? static_cast<double>(counters.forwardGatherLocalLayerHits) /
                         static_cast<double>(counters.forwardGatherLocalLayers)
                       : 0.0) << '\n';
        return stream.str();
    }

    [[nodiscard]] std::string buildProfilingClipboardText(
        double lastRenderMs,
        uint32_t renderWidth,
        uint32_t renderHeight,
        const Pale::GPUSceneBuffers& sceneGpu,
        const Pale::RenderProfilingCounters& counters,
        const std::vector<Pale::ScopedTimerRecord>& timerRecords) {
        return buildTimerProfilingText(lastRenderMs, renderWidth, renderHeight, sceneGpu, timerRecords) +
               "\n" +
               buildBvhCounterProfilingText(renderWidth, renderHeight, counters);
    }

    bool drawProfilingWindow(
        viewer::TrainingControls& training,
        bool& open,
        bool& timerProfilingEnabled,
        bool& gpuCounterProfilingEnabled,
        double lastRenderMs,
        const std::vector<float>& frameTimeHistory,
        uint32_t renderWidth,
        uint32_t renderHeight,
        const Pale::GPUSceneBuffers& sceneGpu,
        const Pale::RenderProfilingCounters& counters,
        const std::vector<Pale::ScopedTimerRecord>& timerRecords) {
        if (!open) {
            return false;
        }

        bool settingsChanged = false;
        if (ImGui::Begin(
                "Profiling",
                &open,
                ImGuiWindowFlags_NoCollapse)) {
            training.drawIterationProfile();
            ImGui::SeparatorText("Viewport");
            settingsChanged |= ImGui::Checkbox("Timers", &timerProfilingEnabled);
            ImGui::SameLine();
            settingsChanged |= ImGui::Checkbox("GPU counters", &gpuCounterProfilingEnabled);
            ImGui::Separator();

            const double renderFps = lastRenderMs > 0.0 ? 1000.0 / lastRenderMs : 0.0;
            ImGui::Text("Last render: %.3f ms  %.2f FPS", lastRenderMs, renderFps);
            ImGui::Text("Viewer frame: %.2f FPS", static_cast<double>(ImGui::GetIO().Framerate));
            ImGui::Text("Resolution: %u x %u", renderWidth, renderHeight);
            ImGui::Text(
                "Scene: %u surfels, %u triangles, %u BLAS nodes, %u TLAS nodes",
                sceneGpu.pointCount,
                sceneGpu.triangleCount,
                sceneGpu.blasNodeCount,
                sceneGpu.tlasNodeCount);

            if (!frameTimeHistory.empty()) {
                float maxFrameTimeMs = 1.0f;
                float totalFrameTimeMs = 0.0f;
                for (const float frameTimeMs : frameTimeHistory) {
                    maxFrameTimeMs = std::max(maxFrameTimeMs, frameTimeMs);
                    totalFrameTimeMs += frameTimeMs;
                }
                const float averageFrameTimeMs =
                    totalFrameTimeMs / static_cast<float>(frameTimeHistory.size());
                ImGui::Text(
                    "Total render time history: avg %.3f ms  max %.3f ms",
                    averageFrameTimeMs,
                    maxFrameTimeMs);
                ImGui::PlotLines(
                    "##TotalRenderTimeHistory",
                    frameTimeHistory.data(),
                    static_cast<int>(frameTimeHistory.size()),
                    0,
                    nullptr,
                    0.0f,
                    maxFrameTimeMs * 1.05f,
                    ImVec2(-1.0f, 96.0f));
            }

            if (ImGui::Button("Copy timers")) {
                const std::string text =
                    buildTimerProfilingText(lastRenderMs, renderWidth, renderHeight, sceneGpu, timerRecords);
                ImGui::SetClipboardText(text.c_str());
            }
            ImGui::SameLine();
            if (ImGui::Button("Copy BVH tests")) {
                const std::string text =
                    buildBvhCounterProfilingText(renderWidth, renderHeight, counters);
                ImGui::SetClipboardText(text.c_str());
            }
            ImGui::SameLine();
            if (ImGui::Button("Copy all")) {
                const std::string text =
                    buildProfilingClipboardText(
                        lastRenderMs,
                        renderWidth,
                        renderHeight,
                        sceneGpu,
                        counters,
                        timerRecords);
                ImGui::SetClipboardText(text.c_str());
            }

            ImGui::Separator();
            if (ImGui::CollapsingHeader("Render stages", ImGuiTreeNodeFlags_DefaultOpen)) {
                const std::vector<TimerAggregate> timerAggregates = aggregateTimerRecords(timerRecords);
                if (timerAggregates.empty()) {
                    ImGui::TextUnformatted("No timer data for the last render");
                } else if (const TimerAggregate* topTimer = firstDetailedTimer(timerAggregates)) {
                    ImGui::Text(
                        "Top detailed timer: %s  %.3f ms total  %.3f ms avg",
                        topTimer->name.c_str(),
                        topTimer->totalMs,
                        averageTimerMs(*topTimer));
                }

                if (!timerAggregates.empty() && ImGui::BeginTable(
                        "TimerAggregateTable",
                        7,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable)) {
                    ImGui::TableSetupColumn("Stage");
                    ImGui::TableSetupColumn("Count", ImGuiTableColumnFlags_WidthFixed, 56.0f);
                    ImGui::TableSetupColumn("Total ms", ImGuiTableColumnFlags_WidthFixed, 86.0f);
                    ImGui::TableSetupColumn("Avg ms", ImGuiTableColumnFlags_WidthFixed, 86.0f);
                    ImGui::TableSetupColumn("Last ms", ImGuiTableColumnFlags_WidthFixed, 86.0f);
                    ImGui::TableSetupColumn("Max ms", ImGuiTableColumnFlags_WidthFixed, 86.0f);
                    ImGui::TableSetupColumn("% render", ImGuiTableColumnFlags_WidthFixed, 78.0f);
                    ImGui::TableHeadersRow();

                    for (const TimerAggregate& aggregate : timerAggregates) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(aggregate.name.c_str());
                        ImGui::TableNextColumn();
                        ImGui::Text("%u", aggregate.count);
                        ImGui::TableNextColumn();
                        ImGui::Text("%.3f", aggregate.totalMs);
                        ImGui::TableNextColumn();
                        ImGui::Text("%.3f", averageTimerMs(aggregate));
                        ImGui::TableNextColumn();
                        ImGui::Text("%.3f", aggregate.lastMs);
                        ImGui::TableNextColumn();
                        ImGui::Text("%.3f", aggregate.maxMs);
                        ImGui::TableNextColumn();
                        ImGui::Text("%.1f%%", renderTimeShare(aggregate.totalMs, lastRenderMs));
                    }
                    ImGui::EndTable();
                }
            }

            if (ImGui::CollapsingHeader("BVH and primitive tests", ImGuiTreeNodeFlags_DefaultOpen)) {
                const double pixelCount =
                    static_cast<double>(renderWidth) * static_cast<double>(renderHeight);
                if (ImGui::BeginTable(
                        "BvhCounterTable",
                        3,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable)) {
                    ImGui::TableSetupColumn("Counter");
                    ImGui::TableSetupColumn("Total", ImGuiTableColumnFlags_WidthFixed, 132.0f);
                    ImGui::TableSetupColumn("Per pixel", ImGuiTableColumnFlags_WidthFixed, 92.0f);
                    ImGui::TableHeadersRow();
                    drawCounterRow("Scene ray queries", counters.sceneRayQueries, pixelCount);
                    drawCounterRow("TLAS AABB tests", counters.tlasNodeTests, pixelCount);
                    drawCounterRow("TLAS AABB hits", counters.tlasNodeHits, pixelCount);
                    drawCounterRow("TLAS leaf instances", counters.tlasLeafInstances, pixelCount);
                    drawCounterRow("Point BLAS AABB tests", counters.blasPointNodeTests, pixelCount);
                    drawCounterRow("Point BLAS AABB hits", counters.blasPointNodeHits, pixelCount);
                    drawCounterRow("Point leaf primitive tests", counters.pointLeafPrimitiveTests, pixelCount);
                    drawCounterRow("Surfel plane tests", counters.surfelPlaneTests, pixelCount);
                    drawCounterRow("Surfel profile tests", counters.surfelProfileTests, pixelCount);
                    drawCounterRow("Accepted surfel candidates", counters.surfelAcceptedHits, pixelCount);
                    drawCounterRow("Mesh BLAS AABB tests", counters.blasMeshNodeTests, pixelCount);
                    drawCounterRow("Mesh BLAS AABB hits", counters.blasMeshNodeHits, pixelCount);
                    drawCounterRow("Triangle tests", counters.triangleTests, pixelCount);
                    drawCounterRow("Triangle hits", counters.triangleHits, pixelCount);
                    ImGui::EndTable();
                }

                ImGui::Text(
                    "TLAS hit rate: %.2f%%",
                    percent(counters.tlasNodeHits, counters.tlasNodeTests));
                ImGui::Text(
                    "Point BLAS hit rate: %.2f%%",
                    percent(counters.blasPointNodeHits, counters.blasPointNodeTests));
                ImGui::Text(
                    "Point primitive acceptance: %.2f%%",
                    percent(counters.surfelAcceptedHits, counters.pointLeafPrimitiveTests));
            }

            if (ImGui::CollapsingHeader("Forward gather work", ImGuiTreeNodeFlags_DefaultOpen)) {
                const double pixelCount =
                    static_cast<double>(renderWidth) * static_cast<double>(renderHeight);
                if (ImGui::BeginTable(
                        "ForwardGatherCounterTable",
                        3,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable)) {
                    ImGui::TableSetupColumn("Counter");
                    ImGui::TableSetupColumn("Total", ImGuiTableColumnFlags_WidthFixed, 132.0f);
                    ImGui::TableSetupColumn("Per pixel", ImGuiTableColumnFlags_WidthFixed, 92.0f);
                    ImGui::TableHeadersRow();
                    drawCounterRow("Pixels", counters.forwardGatherPixels, pixelCount);
                    drawCounterRow("Point-hit queries", counters.forwardGatherPointHitQueries, pixelCount);
                    drawCounterRow("Point-hit candidates", counters.forwardGatherPointHitCandidates, pixelCount);
                    drawCounterRow("Local layers", counters.forwardGatherLocalLayers, pixelCount);
                    drawCounterRow("Local layer hits", counters.forwardGatherLocalLayerHits, pixelCount);
                    drawCounterRow("Layers at hit limit", counters.forwardGatherFullLocalLayers, pixelCount);
                    drawCounterRow("Object-profile local hits", counters.forwardGatherObjectProfileHits, pixelCount);
                    drawCounterRow("Regularizer hits", counters.forwardGatherRegularizerHits, pixelCount);
                    drawCounterRow("Direct-light calls", counters.forwardGatherDirectLightCalls, pixelCount);
                    drawCounterRow("Direct-light light visits", counters.forwardGatherDirectLightLightVisits, pixelCount);
                    drawCounterRow("Depth-pair iterations", counters.forwardGatherDepthPairIterations, pixelCount);
                    drawCounterRow("Mesh hits", counters.forwardGatherMeshHits, pixelCount);
                    drawCounterRow("No-hit terminations", counters.forwardGatherNoHitTerminations, pixelCount);
                    drawCounterRow("Opacity terminations", counters.forwardGatherOpacityTerminations, pixelCount);
                    drawCounterRow("Max-splat terminations", counters.forwardGatherMaxSplatTerminations, pixelCount);
                    ImGui::EndTable();
                }

                const double candidatesPerQuery =
                    counters.forwardGatherPointHitQueries > 0u
                        ? static_cast<double>(counters.forwardGatherPointHitCandidates) /
                          static_cast<double>(counters.forwardGatherPointHitQueries)
                        : 0.0;
                const double hitsPerLayer =
                    counters.forwardGatherLocalLayers > 0u
                        ? static_cast<double>(counters.forwardGatherLocalLayerHits) /
                          static_cast<double>(counters.forwardGatherLocalLayers)
                        : 0.0;
                ImGui::Text("Candidates/query: %.3f", candidatesPerQuery);
                ImGui::Text("Hits/layer: %.3f", hitsPerLayer);
            }

            if (ImGui::CollapsingHeader("Raw timer events")) {
                if (timerRecords.empty()) {
                    ImGui::TextUnformatted("No timer events");
                } else if (ImGui::BeginTable(
                               "TimerEventTable",
                               3,
                               ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable)) {
                    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 44.0f);
                    ImGui::TableSetupColumn("Name");
                    ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed, 86.0f);
                    ImGui::TableHeadersRow();

                    for (const Pale::ScopedTimerRecord& record : timerRecords) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::Text("%llu", static_cast<unsigned long long>(record.sequence));
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(record.name.c_str());
                        ImGui::TableNextColumn();
                        ImGui::Text("%.3f", record.durationMs);
                    }
                    ImGui::EndTable();
                }
            }
        }
        ImGui::End();

        return settingsChanged;
    }

    template<std::size_t N>
    void copyPathToBuffer(const std::filesystem::path& path, std::array<char, N>& buffer) {
        std::snprintf(buffer.data(), buffer.size(), "%s", path.string().c_str());
    }

    [[nodiscard]] Pale::AssetMeta makeAssetMeta(
        const std::filesystem::path& path,
        Pale::AssetType assetType) {
        Pale::AssetMeta meta{};
        meta.type = assetType;
        meta.path = path;
        std::error_code error;
        if (std::filesystem::exists(path, error) && !error) {
            meta.lastWrite = std::filesystem::last_write_time(path, error);
        }
        return meta;
    }

    [[nodiscard]] Pale::AssetHandle importPathAsType(
        Pale::AssetRegistry& registry,
        const std::filesystem::path& path,
        Pale::AssetType assetType) {
        if (const std::optional<Pale::AssetHandle> existing = registry.findByPath(path)) {
            const Pale::AssetMeta* meta = registry.meta(*existing);
            if (meta && meta->type == assetType) {
                return *existing;
            }
        }
        return registry.import(path, assetType);
    }

    [[nodiscard]] glm::quat normalizeQuaternionOrIdentity(glm::quat quaternion);

    [[nodiscard]] std::size_t countSurfels(const Pale::PointAsset& pointAsset) {
        std::size_t surfelCount = 0;
        for (const Pale::PointGeometry& pointGeometry : pointAsset.points) {
            surfelCount += pointGeometry.positions.size();
        }
        return surfelCount;
    }

    [[nodiscard]] std::filesystem::path savedViewerDefaultPath(
        const std::filesystem::path& originalPath) {
        return originalPath.parent_path() /
               (originalPath.stem().string() + ".viewer_default" + originalPath.extension().string());
    }

    [[nodiscard]] bool writePointCloudPly(
        const Pale::PointAsset& pointAsset,
        const std::filesystem::path& destination,
        std::string& reason) {
        const std::size_t pointCount = countSurfels(pointAsset);
        for (const Pale::PointGeometry& geometry : pointAsset.points) {
            const std::size_t count = geometry.positions.size();
            if (geometry.quat.size() != count || geometry.scales.size() != count ||
                geometry.albedos.size() != count || geometry.opacities.size() != count ||
                geometry.betas.size() != count ||
                geometry.powers.size() != count || geometry.emission.size() != count) {
                reason = "a point block has inconsistent attribute counts";
                return false;
            }
        }

        std::filesystem::path temporary = destination;
        temporary += ".tmp";
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) {
            reason = "could not open " + temporary.string();
            return false;
        }

        output << "ply\n"
               << "format binary_little_endian 1.0\n"
               << "comment Saved by PBdR\n";
        std::size_t groupOffset = 0;
        for (const auto& geometry : pointAsset.points) {
            for (const auto index : geometry.areaNormalizedEmitters)
                output << "comment normalize_emitter_area " << groupOffset + index << '\n';
            for (const auto& group : geometry.groups)
                output << "comment group " << groupOffset + group.first << ' ' << group.count << ' ' << group.name << '\n';
            groupOffset += geometry.positions.size();
        }
        output << "element vertex " << pointCount << "\n"
               << "property float x\nproperty float y\nproperty float z\n"
               << "property float rot_w\nproperty float rot_x\nproperty float rot_y\nproperty float rot_z\n"
               << "property float su\nproperty float sv\n"
               << "property float albedo_r\nproperty float albedo_g\nproperty float albedo_b\n"
               << "property float opacity\nproperty float beta\nproperty float power\n"
               << "property float emission_r\nproperty float emission_g\nproperty float emission_b\n"
               << "property float emission_cone_deg\n"
               << "property float roughness\nproperty float metalness\n"
               << "property float transmission\nproperty float diffuse_transmission\nproperty float ior\n"
               << "property float densification_origin\nproperty float primitive_age\n"
               << "property float densification_position_signal\nproperty float densification_position_sample_count\nproperty float densification_position_threshold\n"
               << "end_header\n";
        std::vector<float> block;
        block.reserve(8192*29);
        const auto flush=[&] {
            output.write(reinterpret_cast<const char*>(block.data()),static_cast<std::streamsize>(block.size()*sizeof(float)));
            block.clear();
        };
        for (const Pale::PointGeometry& geometry : pointAsset.points) {
            for (std::size_t index = 0u; index < geometry.positions.size(); ++index) {
                const glm::vec3& position = geometry.positions[index];
                const glm::quat rotation = normalizeQuaternionOrIdentity(geometry.quat[index]);
                const glm::vec2& scale = geometry.scales[index];
                const glm::vec3& albedo = geometry.albedos[index];
                block.insert(block.end(),{position.x,position.y,position.z,rotation.w,rotation.x,rotation.y,rotation.z,
                    scale.x,scale.y,albedo.r,albedo.g,albedo.b,geometry.opacities[index],geometry.betas[index],geometry.powers[index],
                    geometry.emission[index].x,geometry.emission[index].y,geometry.emission[index].z,
                    index<geometry.emissionConeDegrees.size()?geometry.emissionConeDegrees[index]:180.f,
                    index<geometry.roughnesses.size()?geometry.roughnesses[index]:Pale::kDefaultSurfelRoughness,
                    index<geometry.metalnesses.size()?geometry.metalnesses[index]:Pale::kDefaultSurfelMetalness,
                    index<geometry.transmissions.size()?geometry.transmissions[index]:0.f,
                    index<geometry.diffuseTransmissions.size()?geometry.diffuseTransmissions[index]:0.f,
                    index<geometry.indicesOfRefraction.size()?geometry.indicesOfRefraction[index]:1.5f,
                    index<geometry.densificationOrigins.size()?static_cast<float>(geometry.densificationOrigins[index]):0.f,
                    index<geometry.primitiveAges.size()?static_cast<float>(geometry.primitiveAges[index]):0.f,
                    index<geometry.densificationPositionSignals.size()?geometry.densificationPositionSignals[index]:0.f,
                    index<geometry.densificationPositionSampleCounts.size()?static_cast<float>(geometry.densificationPositionSampleCounts[index]):0.f,
                    index<geometry.densificationPositionThresholds.size()?geometry.densificationPositionThresholds[index]:0.f});
                if(block.size()>=8192*29)flush();
            }
        }
        if(!block.empty())flush();
        output.close();
        if (!output) {
            reason = "writing " + temporary.string() + " failed";
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            return false;
        }

        std::error_code error;
        std::filesystem::rename(temporary, destination, error);
        if (error) {
            error.clear();
            std::filesystem::copy_file(
                temporary,
                destination,
                std::filesystem::copy_options::overwrite_existing,
                error);
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
        }
        if (error) {
            reason = "could not replace " + destination.string() + ": " + error.message();
            return false;
        }
        return true;
    }

    [[nodiscard]] std::size_t countMeshTriangles(const Pale::Mesh& mesh) {
        std::size_t triangleCount = 0;
        for (const Pale::Submesh& submesh : mesh.submeshes) {
            triangleCount += submesh.indices.size() / 3u;
        }
        return triangleCount;
    }

    [[nodiscard]] std::shared_ptr<Pale::Mesh> loadMeshPlyForValidation(
        const std::filesystem::path& path) {
        Pale::AssimpMeshLoader loader;
        return loader.load(Pale::AssetHandle{}, makeAssetMeta(path, Pale::AssetType::Mesh));
    }

    struct PlyFileSnapshot {
        std::uintmax_t size = 0u;
        std::filesystem::file_time_type writeTime = std::filesystem::file_time_type::min();
    };

    [[nodiscard]] std::optional<PlyFileSnapshot> readPlyFileSnapshot(
        const std::filesystem::path& path) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            return std::nullopt;
        }
        const std::uintmax_t size = std::filesystem::file_size(path, error);
        if (error) {
            return std::nullopt;
        }
        const std::filesystem::file_time_type writeTime =
            std::filesystem::last_write_time(path, error);
        if (error) {
            return std::nullopt;
        }
        return PlyFileSnapshot{.size = size, .writeTime = writeTime};
    }

    [[nodiscard]] bool samePlyFileSnapshot(
        const PlyFileSnapshot& lhs,
        const PlyFileSnapshot& rhs) {
        return lhs.size == rhs.size && lhs.writeTime == rhs.writeTime;
    }

    [[nodiscard]] bool validatePlyReadyForLoad(
        const std::filesystem::path& path,
        PlyFileSnapshot& validatedSnapshot,
        std::string& reason) {
        const std::optional<PlyFileSnapshot> before = readPlyFileSnapshot(path);
        if (!before || before->size == 0u) {
            reason = "file is missing or empty";
            return false;
        }

        std::ifstream input(path, std::ios::binary);
        if (!input) {
            reason = "file could not be opened";
            return false;
        }

        std::string line;
        if (!std::getline(input, line) || (line != "ply" && line != "ply\r")) {
            reason = "PLY header is incomplete";
            return false;
        }

        bool isAscii = false;
        bool foundFormat = false;
        bool foundEndHeader = false;
        bool inVertexElement = false;
        bool foundVertexElement = false;
        std::uint64_t vertexCount = 0u;
        std::size_t vertexPropertyCount = 0u;

        while (std::getline(input, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            std::istringstream tokens(line);
            std::string keyword;
            tokens >> keyword;
            if (keyword == "format") {
                std::string format;
                tokens >> format;
                foundFormat = !format.empty();
                isAscii = format == "ascii";
            } else if (keyword == "element") {
                std::string elementName;
                std::uint64_t elementCount = 0u;
                if (!(tokens >> elementName >> elementCount)) {
                    reason = "PLY element declaration is incomplete";
                    return false;
                }
                inVertexElement = elementName == "vertex";
                if (inVertexElement) {
                    foundVertexElement = true;
                    vertexCount = elementCount;
                    vertexPropertyCount = 0u;
                }
            } else if (keyword == "property" && inVertexElement) {
                ++vertexPropertyCount;
            } else if (keyword == "end_header") {
                foundEndHeader = true;
                break;
            }
        }

        if (!foundFormat || !foundVertexElement || vertexPropertyCount == 0u || !foundEndHeader) {
            reason = "PLY header is incomplete";
            return false;
        }

        // Optimization snapshots are ASCII. Count and minimally validate every
        // declared vertex before tinyply sees the file; an in-progress writer
        // otherwise exposes the final filename after only the header exists.
        if (isAscii) {
            for (std::uint64_t vertexIndex = 0u; vertexIndex < vertexCount; ++vertexIndex) {
                if (!std::getline(input, line)) {
                    reason =
                        "only " + std::to_string(vertexIndex) + " of " +
                        std::to_string(vertexCount) + " declared vertices are present";
                    return false;
                }
                std::istringstream vertexTokens(line);
                std::string token;
                std::size_t tokenCount = 0u;
                while (vertexTokens >> token) {
                    ++tokenCount;
                }
                if (tokenCount < vertexPropertyCount) {
                    reason =
                        "vertex " + std::to_string(vertexIndex) + " is incomplete";
                    return false;
                }
            }
        }

        input.close();
        const std::optional<PlyFileSnapshot> after = readPlyFileSnapshot(path);
        if (!after || !samePlyFileSnapshot(*before, *after)) {
            reason = "file changed while it was being validated";
            return false;
        }

        validatedSnapshot = *after;
        return true;
    }

    [[nodiscard]] bool equivalentPaths(const std::filesystem::path& lhs, const std::filesystem::path& rhs) {
        std::error_code error;
        if (std::filesystem::equivalent(lhs, rhs, error) && !error) {
            return true;
        }
        return std::filesystem::absolute(lhs).lexically_normal() ==
               std::filesystem::absolute(rhs).lexically_normal();
    }

    [[nodiscard]] std::optional<std::filesystem::path> sceneXmlForOptimizationPointCloud(
        const std::filesystem::path& pointCloudPath) {
        const std::filesystem::path pointsDirectory = pointCloudPath.parent_path();
        if (pointsDirectory.empty() || pointsDirectory.filename() != "points") {
            return std::nullopt;
        }

        const std::filesystem::path runDirectory = pointsDirectory.parent_path();
        if (runDirectory.empty()) {
            return std::nullopt;
        }

        const std::filesystem::path scenePath = runDirectory / "scene.xml";
        std::error_code error;
        if (!std::filesystem::is_regular_file(scenePath, error) || error) {
            return std::nullopt;
        }
        return scenePath;
    }

    [[nodiscard]] std::vector<Pale::Entity> collectAreaLights(const std::shared_ptr<Pale::Scene>& scene) {
        std::vector<Pale::Entity> lights;
        for (auto [entityHandle, areaLight] : scene->getAllEntitiesWith<Pale::AreaLightComponent>().each()) {
            (void)areaLight;
            lights.emplace_back(entityHandle, scene.get());
        }
        return lights;
    }

    [[nodiscard]] std::string entityName(Pale::Entity entity) {
        if (!entity || !entity.hasComponent<Pale::TagComponent>()) {
            return "Entity";
        }
        return entity.getName();
    }

    bool meshVisible(Pale::Entity entity) {
        return entity && entity.hasComponent<Pale::MeshComponent>() && entity.getComponent<Pale::MeshComponent>().visible;
    }

    // Match SceneBuild::collectCameras so tree indices resolve to source entities,
    // including sensors whose XML IDs exceed the GPU camera name buffer.
    std::vector<Pale::Entity> sceneCameraEntities(const std::shared_ptr<Pale::Scene>& scene) {
        std::vector<Pale::Entity> cameras;
        for (auto id : scene->getAllEntitiesWith<Pale::TagComponent, Pale::CameraComponent, Pale::TransformComponent>())
            cameras.emplace_back(id, scene.get());
        return cameras;
    }

    [[nodiscard]] std::optional<Pale::AssetHandle> firstPointCloudHandle(
        const std::shared_ptr<Pale::Scene>& scene) {
        for (auto [entityHandle, pointCloud] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) {
            (void)entityHandle;
            if (!pointCloud.emittersOnly) return pointCloud.pointCloudID;
        }
        return std::nullopt;
    }

    [[nodiscard]] Pale::Entity firstPointCloudEntity(const std::shared_ptr<Pale::Scene>& scene) {
        for (auto [entityHandle, pointCloud] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) {
            if (!pointCloud.emittersOnly) return Pale::Entity(entityHandle, scene.get());
        }
        return {};
    }

    [[nodiscard]] std::string surfelEmitterName(const std::vector<Pale::SurfelGroup>& groups, std::size_t index) {
        const auto group = std::find_if(groups.begin(), groups.end(),
            [&](const auto& entry) { return entry.first == index && entry.count == 1; });
        return group != groups.end() ? group->name : "Emitter surfel " + std::to_string(index);
    }

    bool drawAdjointTarget(viewer::AdjointTarget& target, const std::vector<Pale::SurfelGroup>& groups,
                           int selectedGroup, std::optional<viewer::AdjointRange> picked) {
        using Target = viewer::AdjointTarget;
        const auto groupLabel = [](int id, const std::string& name) {
            return "#" + std::to_string(id) + "  " + name;
        };
        constexpr const char* labels[] = {"All surfels", "Scene hierarchy", "Surfel ID", "Surfel ID range"};
        const std::string preview = target.kind == Target::Group
            ? groupLabel(target.groupId, target.groupName) : labels[target.kind];
        bool changed = false;
        ImGui::TextDisabled("Differentiate with respect to");
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##AdjointTarget", preview.c_str())) {
            for (auto kind : {Target::All, Target::Surfel, Target::Range}) {
                if (ImGui::Selectable(labels[kind], kind == target.kind)) {
                    target.kind = kind;
                    if (kind == Target::Range) target.lastId = std::max(target.firstId, target.lastId);
                    changed = true;
                }
            }
            ImGui::SeparatorText(labels[Target::Group]);
            if (groups.empty()) ImGui::TextDisabled("No named surfel groups");
            for (int i = 0; i < static_cast<int>(groups.size()); ++i) {
                const bool selected = target.kind == Target::Group && target.groupId == i &&
                                      target.groupName == groups[i].name;
                if (ImGui::Selectable(groupLabel(i, groups[i].name).c_str(), selected)) {
                    target.selectGroup(i, groups[i].name);
                    changed = true;
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        if (target.kind == Target::Surfel || target.kind == Target::Range) {
            changed |= viewer::ui::property(target.kind == Target::Surfel ? "Global surfel ID" : "First ID", [&] {
                return ImGui::InputInt("##first", &target.firstId);
            });
            if (target.kind == Target::Range)
                changed |= viewer::ui::property("Last ID (inclusive)", [&] {
                    return ImGui::InputInt("##last", &target.lastId);
                });
        }
        if (selectedGroup >= 0 && selectedGroup < static_cast<int>(groups.size())) {
            if (ImGui::Button("Use selected group")) {
                target.selectGroup(selectedGroup, groups[selectedGroup].name);
                changed = true;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", groups[selectedGroup].name.c_str());
        } else if (picked || target.kind == Target::Surfel) {
            ImGui::BeginDisabled(!picked);
            if (ImGui::Button("Use picked surfel") && picked) {
                target.kind = Target::Surfel;
                target.firstId = static_cast<int>(picked->first);
                changed = true;
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("Pick a surfel in the viewport to use its global ID.");
        }
        return changed;
    }

    // A few large Monte Carlo contributions can wash out the entire map.
    // Ignore unaffected pixels so even a single surfel gets a useful scale.
    float adjointColorScale(const std::vector<float>& image) {
        std::vector<float> magnitudes;
        for (float g : image)
            if (std::isfinite(g) && g != 0.0f) magnitudes.push_back(std::abs(g));
        if (magnitudes.empty()) return 1.0f;
        const auto p98 = magnitudes.end() - 1 - magnitudes.size() / 50;
        std::nth_element(magnitudes.begin(), p98, magnitudes.end());
        return std::max(1.0e-10f, *p98);
    }

    [[nodiscard]] glm::quat normalizeQuaternionOrIdentity(glm::quat quaternion);

    using viewer::PickRay;

    struct PickResult {
        int surfelIndex = -1;
        float t = std::numeric_limits<float>::infinity();
    };

    struct EditableSurfelRef {
        Pale::PointGeometry* pointGeometry = nullptr;
        std::size_t localIndex = 0u;

        [[nodiscard]] bool hasFootprint() const {
            return pointGeometry && localIndex < pointGeometry->quat.size() && localIndex < pointGeometry->scales.size();
        }
    };

    [[nodiscard]] glm::mat4 syclMatrixToGlm(const Pale::float4x4& matrix) {
        glm::mat4 result{1.0f};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                result[c][r] = matrix.row[r][c];
            }
        }
        return result;
    }

    [[nodiscard]] Pale::SurfaceFootprint surfelFootprint(const glm::mat4& objectToWorld,
            glm::vec3 center, glm::quat orientation, glm::vec2 radii) {
        const glm::mat3 rotation = glm::mat3_cast(normalizeQuaternionOrIdentity(orientation));
        const glm::vec3 u = glm::normalize(rotation[0]);
        const glm::vec3 v = glm::normalize(rotation[1] - u * glm::dot(rotation[1], u));
        radii = glm::max(radii, glm::vec2(1.0e-8f));
        return Pale::SurfaceFootprint{center, u * radii.x, v * radii.y}.transformed(objectToWorld);
    }

    [[nodiscard]] bool intersectSurfelForPick(
        const PickRay& ray,
        const glm::mat4& pointCloudTransform,
        const Pale::PointGeometry& pointGeometry,
        std::size_t localIndex,
        int editorIndex,
        PickResult& bestHit) {
        if (localIndex >= pointGeometry.positions.size() || localIndex >= pointGeometry.quat.size() || localIndex >= pointGeometry.scales.size()) {
            return false;
        }
        if (localIndex < pointGeometry.opacities.size() && pointGeometry.opacities[localIndex] <= 0.0f) {
            return false;
        }

        const auto footprint = surfelFootprint(pointCloudTransform, pointGeometry.positions[localIndex],
            pointGeometry.quat[localIndex], pointGeometry.scales[localIndex]);
        const auto& surfelCenter = footprint.center;
        const auto& basisU = footprint.u;
        const auto& basisV = footprint.v;
        const glm::vec3 normal = glm::cross(basisU, basisV);
        const float normalLengthSquared = glm::dot(normal, normal);
        if (normalLengthSquared <= 1.0e-20f || !std::isfinite(normalLengthSquared)) {
            return false;
        }

        const glm::vec3 unitNormal = normal / std::sqrt(normalLengthSquared);
        const float denom = glm::dot(unitNormal, ray.direction);
        if (std::abs(denom) <= 1.0e-8f) {
            return false;
        }
        const float t = glm::dot(unitNormal, surfelCenter - ray.origin) / denom;
        if (t <= 0.0f || t >= bestHit.t) {
            return false;
        }

        const glm::vec3 rel = ray.origin + ray.direction * t - surfelCenter;
        const float a = glm::dot(basisU, basisU);
        const float b = glm::dot(basisU, basisV);
        const float c = glm::dot(basisV, basisV);
        const float d = glm::dot(rel, basisU);
        const float e = glm::dot(rel, basisV);
        const float determinant = a * c - b * b;
        if (std::abs(determinant) <= 1.0e-20f) {
            return false;
        }

        const float u = (d * c - e * b) / determinant;
        const float v = (a * e - b * d) / determinant;
        if (u * u + v * v > 1.0f) {
            return false;
        }

        bestHit = {.surfelIndex = editorIndex, .t = t};
        return true;
    }

    [[nodiscard]] std::optional<PickResult> pickEditableSurfel(
        const std::shared_ptr<Pale::Scene>& scene,
        Pale::AssetAccessFromManager& assetAccessor,
        const PickRay& ray) {
        const std::optional<Pale::AssetHandle> pointCloudHandle = firstPointCloudHandle(scene);
        const std::shared_ptr<Pale::PointAsset> pointCloudAsset =
            pointCloudHandle ? assetAccessor.getPointCloud(*pointCloudHandle) : nullptr;
        if (!pointCloudAsset || countSurfels(*pointCloudAsset) == 0u) {
            return std::nullopt;
        }

        Pale::Entity pointCloudEntity = firstPointCloudEntity(scene);
        if (!pointCloudEntity || !pointCloudEntity.getComponent<Pale::PointCloudComponent>().visible)
            return std::nullopt;
        glm::mat4 pointCloudTransform{1.0f};
        if (pointCloudEntity && pointCloudEntity.hasComponent<Pale::TransformComponent>()) {
            pointCloudTransform = pointCloudEntity.getComponent<Pale::TransformComponent>().getTransform();
        }

        PickResult bestHit;
        int editorIndex = 0;
        for (const Pale::PointGeometry& pointGeometry : pointCloudAsset->points) {
            for (std::size_t localIndex = 0; localIndex < pointGeometry.positions.size(); ++localIndex) {
                if (viewer::surfelVisible(pointGeometry, localIndex))
                    (void)intersectSurfelForPick(ray, pointCloudTransform, pointGeometry, localIndex, editorIndex, bestHit);
                ++editorIndex;
            }
        }
        return bestHit.surfelIndex >= 0 ? std::optional<PickResult>{bestHit} : std::nullopt;
    }

    [[nodiscard]] std::optional<EditableSurfelRef> resolveEditableSurfel(
        Pale::PointAsset& pointAsset,
        int editorIndex) {
        if (editorIndex < 0) {
            return std::nullopt;
        }

        std::size_t localIndex = static_cast<std::size_t>(editorIndex);
        for (Pale::PointGeometry& pointGeometry : pointAsset.points) {
            if (localIndex < pointGeometry.positions.size()) {
                return EditableSurfelRef{.pointGeometry = &pointGeometry, .localIndex = localIndex};
            }
            localIndex -= pointGeometry.positions.size();
        }
        return std::nullopt;
    }

    [[nodiscard]] glm::quat normalizeQuaternionOrIdentity(glm::quat quaternion) {
        const float lengthSquared = glm::dot(quaternion, quaternion);
        if (lengthSquared <= 1.0e-20f || !std::isfinite(lengthSquared)) {
            return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        }
        quaternion = glm::normalize(quaternion);
        return quaternion.w < 0.0f ? -quaternion : quaternion;
    }

    [[nodiscard]] glm::quat extractRotationQuaternion(const glm::mat4& transform) {
        glm::vec3 tangentU = glm::vec3(transform[0]);
        glm::vec3 tangentV = glm::vec3(transform[1]);

        if (glm::dot(tangentU, tangentU) <= 1.0e-20f || glm::dot(tangentV, tangentV) <= 1.0e-20f) {
            return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        }

        tangentU = glm::normalize(tangentU);
        tangentV = tangentV - glm::dot(tangentV, tangentU) * tangentU;

        if (glm::dot(tangentV, tangentV) <= 1.0e-20f) {
            const glm::vec3 fallback =
                glm::abs(tangentU.y) < 0.9f
                    ? glm::vec3(0.0f, 1.0f, 0.0f)
                    : glm::vec3(1.0f, 0.0f, 0.0f);
            tangentV = fallback - glm::dot(fallback, tangentU) * tangentU;
        }

        tangentV = glm::normalize(tangentV);
        const glm::vec3 normal = glm::normalize(glm::cross(tangentU, tangentV));
        return normalizeQuaternionOrIdentity(glm::quat_cast(glm::mat3(tangentU, tangentV, normal)));
    }

    [[nodiscard]] std::vector<Pale::Entity> collectRuntimeMeshEntities(
        const std::shared_ptr<Pale::Scene>& scene) {
        std::vector<Pale::Entity> meshes;
        for (auto [entityHandle, meshComponent, tagComponent] :
             scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each()) {
            (void)meshComponent;
            if (tagComponent.tag.rfind("RuntimeMesh", 0u) == 0u) {
                meshes.emplace_back(entityHandle, scene.get());
            }
        }
        return meshes;
    }

    AppArgs parseArgs(int argc, char** argv) {
        AppArgs args;
        std::vector<std::string> positional;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto requireValue = [&](const char* option) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error(std::string("Missing value for ") + option);
                }
                return argv[++i];
            };

            if (arg == "--gltf") {
                args.gltf = std::filesystem::absolute(requireValue("--gltf"));
                args.sceneInputSpecified = true;
            } else if (arg == "--compare-png") {
                args.comparePng = std::filesystem::absolute(requireValue("--compare-png"));
            } else if (arg == "--camera") {
                args.cameraName = requireValue("--camera");
            } else if (arg == "--environment") {
                args.environment = std::filesystem::absolute(requireValue("--environment"));
            } else if (arg == "--render-preset") {
                args.renderPreset = std::filesystem::absolute(requireValue("--render-preset"));
            } else if (arg == "--render-png") {
                args.renderPng = std::filesystem::absolute(requireValue("--render-png"));
            } else if (arg == "--denoise") {
                args.denoiseCapture = true;
            } else if (arg == "--assets") {
                args.assetsDir = requireValue("--assets");
            } else if (arg == "--pointcloud") {
                args.pointCloudPath = requireValue("--pointcloud");
                args.explicitCloud = true;
                args.sceneInputSpecified = true;
            } else if (arg == "--scene") {
                args.scenePath = requireValue("--scene");
                args.explicitScene = true;
                args.sceneInputSpecified = true;
            } else if (arg == "--width") {
                args.width = static_cast<uint32_t>(std::max(1, std::stoi(requireValue("--width"))));
            } else if (arg == "--height") {
                args.height = static_cast<uint32_t>(std::max(1, std::stoi(requireValue("--height"))));
            } else if (arg == "--shared-slabs") {
                args.sharedSlabs = true;
            } else {
                positional.push_back(arg);
            }
        }

        if (positional.size() == 1 &&
            (viewer::isInspectorImage(positional.front()) || viewer::isExrFolder(positional.front()))) {
            args.image = std::filesystem::absolute(positional.front());
        } else if (!positional.empty()) {
            if (const auto file = viewer::gltfPath(positional[0]); !file.empty())
                args.gltf = std::filesystem::absolute(file);
            else { args.pointCloudPath = positional[0]; args.explicitCloud = true; }
            args.sceneInputSpecified = true;
        }
        if (positional.size() > 1) {
            args.scenePath = positional[1];
            args.explicitScene = true;
        }
        if (viewer::isGltf(args.scenePath)) {
            args.gltf = std::filesystem::absolute(args.scenePath);
            args.explicitScene = false;
        }
        if (!args.comparePng.empty() && (args.renderPng.empty() || args.gltf.empty() || args.comparePng == args.renderPng))
            throw std::runtime_error("--compare-png requires --gltf and a different --render-png output");
        if (!args.scenePath.has_extension()) {
            args.scenePath.replace_extension(".xml");
        }

        return args;
    }

    SceneBounds computeSceneBounds(const Pale::SceneBuild::BuildProducts& buildProducts) {
        if (buildProducts.topLevelNodes.empty()) {
            return {};
        }

        const Pale::TLASNode& root = buildProducts.topLevelNodes.front();
        const glm::vec3 minP = Pale::sycl2glm(root.aabbMin);
        const glm::vec3 maxP = Pale::sycl2glm(root.aabbMax);
        const glm::vec3 center = 0.5f * (minP + maxP);
        const float radius = std::max(glm::length(maxP - minP) * 0.5f, 0.001f);
        return {.center = center, .radius = radius};
    }

    OrbitFramingBounds orbitModelBounds(const Pale::SceneBuild::BuildProducts& buildProducts, SceneBounds fallback) {
        // Each TLAS leaf contains one instance's world-space bounds.
        const float infinity = std::numeric_limits<float>::infinity();
        glm::vec3 low(infinity);
        glm::vec3 high(-infinity);
        const auto accumulatedBounds = [&](SceneBounds emptyBounds) -> SceneBounds {
            if (!std::isfinite(low.x)) return emptyBounds;
            return {0.5f * (low + high), std::max(0.5f * glm::length(high - low), 0.001f)};
        };
        for (const auto& node : buildProducts.topLevelNodes) {
            if (!node.count || buildProducts.instances[node.leftChild].geometryType != Pale::GeometryType::PointCloud)
                continue;
            low = glm::min(low, Pale::sycl2glm(node.aabbMin));
            high = glm::max(high, Pale::sycl2glm(node.aabbMax));
        }
        const SceneBounds model = accumulatedBounds(fallback);
        if (std::none_of(buildProducts.lights.begin(), buildProducts.lights.end(),
                         [](const auto& light) { return light.lightType == Pale::LightType::Surfel; })) {
            return {model, model};
        }

        low = glm::vec3(infinity);
        high = glm::vec3(-infinity);
        for (const auto& instance : buildProducts.instances) {
            if (instance.geometryType != Pale::GeometryType::PointCloud) continue;
            const auto& range = buildProducts.pointCloudRanges[instance.geometryIndex];
            const auto transform = syclMatrixToGlm(buildProducts.transforms[instance.transformIndex].objectToWorld);
            const glm::mat3 linear(transform);
            for (uint32_t slot = 0; slot < range.visibleCount(); ++slot) {
                const auto& point = buildProducts.points[range.firstPoint + range.localIndex(slot)];
                if (point.isEmissive()) continue;
                const glm::vec3 center(transform * glm::vec4(Pale::sycl2glm(point.position), 1.0f));
                const glm::vec3 u = linear * (point.scale.x() * Pale::sycl2glm(point.tanU));
                const glm::vec3 v = linear * (point.scale.y() * Pale::sycl2glm(point.tanV));
                // Axis-aligned extent of the world-space support ellipse.
                const glm::vec3 extent = glm::sqrt(u * u + v * v);
                low = glm::min(low, center - extent);
                high = glm::max(high, center + extent);
            }
        }
        return {model, accumulatedBounds(model)};
    }

    OrbitCamera makeInitialOrbitCamera(
        const Pale::SceneBuild::BuildProducts& buildProducts,
        const SceneBounds& bounds) {
        OrbitCamera orbit;
        orbit.target = kDefaultLookAt;
        orbit.distance = bounds.radius * 2.5f;
        orbit.farClip = std::max(1000.0f, bounds.radius * 20.0f);

        if (!buildProducts.cameraGPUs.empty()) {
            const Pale::CameraGPU& firstCamera = buildProducts.cameraGPUs.front();
            const glm::vec3 direction = orbit.target - Pale::sycl2glm(firstCamera.pos);
            const float distance = glm::length(direction);
            if (std::isfinite(distance) && distance > 1.0e-10f) {
                orbit.distance = std::max(distance, bounds.radius * 0.5f);
                orbit.lookAlong(direction);
            }
            // Keep the viewport's default FOV when borrowing the scene camera position.
        }
        return orbit;
    }

    OrbitCamera fittedMeshOrbit(const SceneBounds& bounds, uint32_t width, uint32_t height) {
        OrbitCamera camera;
        camera.target = bounds.center;
        camera.lookAlong({-.55f, 1.f, -.45f});
        const float aspect = width && height ? float(width) / height : 1.f;
        const float vertical = .5f * glm::radians(camera.fovyDegrees);
        const float horizontal = std::atan(std::tan(vertical) * aspect);
        camera.distance = 1.04f * bounds.radius / std::sin(std::min(vertical, horizontal));
        camera.nearClip = std::min(camera.nearClip, bounds.radius * .05f);
        camera.farClip = std::max(camera.farClip, camera.distance + 2.f * bounds.radius);
        return camera;
    }

    OrbitCamera makeOrbitCameraFromSceneCamera(
        const Pale::CameraGPU& camera,
        const SceneBounds& bounds,
        const OrbitCamera& fallback) {
        OrbitCamera orbit = fallback;
        orbit.setOrthographic(false);
        const glm::vec3 cameraPosition = Pale::sycl2glm(camera.pos + camera.forward * camera.primaryNearClip);
        const glm::vec3 cameraForward = Pale::sycl2glm(camera.forward);
        const float forwardLengthSquared = glm::dot(cameraForward, cameraForward);
        if (std::isfinite(forwardLengthSquared) && forwardLengthSquared > 1.0e-20f) {
            orbit.orientation = extractRotationQuaternion(syclMatrixToGlm(camera.invView));
        } else {
            const glm::vec3 centerDirection = bounds.center - cameraPosition;
            orbit.lookAlong(glm::dot(centerDirection, centerDirection) > 1.0e-20f
                ? centerDirection : glm::vec3(0.0f, 0.0f, -1.0f));
        }

        const glm::vec3 forward = orbit.forward();
        float targetDistance = glm::dot(bounds.center - cameraPosition, forward);
        if (!std::isfinite(targetDistance) || targetDistance <= 0.001f) {
            targetDistance = std::max(bounds.radius * 2.5f, 0.001f);
        }

        orbit.target = cameraPosition + forward * targetDistance;
        orbit.distance = targetDistance;
        orbit.farClip = std::max(orbit.farClip, bounds.radius * 20.0f);
        if (camera.hasPinholeIntrinsics != 0u && camera.fy > 0.0f && camera.height > 0) {
            orbit.fovyDegrees = glm::degrees(
                2.0f * std::atan(static_cast<float>(camera.height) / (2.0f * camera.fy)));
        } else if (camera.fovy > 0.0f) {
            orbit.fovyDegrees = camera.fovy;
        }
        if (camera.orthographic && camera.proj.row[1][1] > 0.f)
            orbit.orthographicHalfHeight = 1.f / camera.proj.row[1][1];
        return orbit;
    }

    OrbitCamera presetOrbitCamera(const Pale::SceneBuild::BuildProducts& products,
                                  const SceneBounds& bounds, const YAML::Node& preset) {
        auto orbit = makeInitialOrbitCamera(products, bounds);
        if (const auto eye = preset["orbit_eye"]) {
            const auto v = eye.as<std::array<float, 3>>();
            orbit.target = bounds.center;
            const auto direction = orbit.target - glm::vec3(v[0], v[1], v[2]);
            orbit.distance = glm::length(direction);
            if (!std::isfinite(orbit.distance) || orbit.distance <= 0.f)
                throw std::runtime_error("Orbit eye and target must specify a finite viewing direction");
            orbit.lookAlong(direction);
        } else if (preset["frame_from_scene_camera"].as<bool>(preset["scene_camera"].as<bool>(false)) &&
                   !products.cameraGPUs.empty()) {
            orbit = makeOrbitCameraFromSceneCamera(products.cameraGPUs.front(), bounds, orbit);
        }
        return orbit;
    }

    void registerAssetLoaders(Pale::AssetManager& assetManager) {
        assetManager.enableHotReload(true);
        assetManager.registerLoader<Pale::Mesh>(
            Pale::AssetType::Mesh,
            std::make_shared<Pale::AssimpMeshLoader>());
        assetManager.registerLoader<Pale::Material>(
            Pale::AssetType::Material,
            std::make_shared<Pale::YamlMaterialLoader>());
        assetManager.registerLoader<Pale::PointAsset>(
            Pale::AssetType::PointCloud,
            std::make_shared<Pale::PLYPointLoader>());
    }

    std::shared_ptr<Pale::Scene> loadSceneWithPointCloud(
        Pale::AssetManager& assetManager,
        const std::filesystem::path& scenePath,
        const std::filesystem::path& pointCloudPath) {
        PlyFileSnapshot validatedSnapshot{};
        std::string readinessFailure;
        if (!validatePlyReadyForLoad(pointCloudPath, validatedSnapshot, readinessFailure)) {
            throw std::runtime_error(
                "Point cloud is not ready to load (" + readinessFailure + "): " +
                pointCloudPath.string());
        }

        assetManager.registry().load("asset_registry.yaml");

        auto scene = std::make_shared<Pale::Scene>();
        Pale::AssetIndexFromRegistry assetIndexer(assetManager.registry());
        Pale::SceneSerializer serializer(scene, assetIndexer);
        if (!serializer.deserialize(scenePath)) {
            throw std::runtime_error("Failed to load scene XML: " + scenePath.string());
        }

        const Pale::AssetHandle pointCloudAssetHandle =
            importPathAsType(assetManager.registry(), pointCloudPath, Pale::AssetType::PointCloud);
        Pale::Entity pointCloudEntity = scene->createEntity("RealtimePointCloud");
        pointCloudEntity.addComponent<Pale::PointCloudComponent>().pointCloudID = pointCloudAssetHandle;

        Pale::AssetAccessFromManager assetAccessor(assetManager);
        assetManager.invalidate(pointCloudAssetHandle);
        const auto pointCloudAsset = assetAccessor.getPointCloud(pointCloudAssetHandle);
        if (!pointCloudAsset || pointCloudAsset->points.empty()) {
            throw std::runtime_error("Point cloud failed to load or contains no point blocks: " + pointCloudPath.string());
        }
        const std::optional<PlyFileSnapshot> loadedSnapshot = readPlyFileSnapshot(pointCloudPath);
        if (!loadedSnapshot || !samePlyFileSnapshot(validatedSnapshot, *loadedSnapshot)) {
            assetManager.invalidate(pointCloudAssetHandle);
            throw std::runtime_error(
                "Point cloud changed while it was being loaded; retry after the writer finishes: " +
                pointCloudPath.string());
        }

        Pale::Log::PA_INFO(
            "Loaded point cloud with {} surfels",
            pointCloudAsset->points.front().positions.size());
        return scene;
    }

    struct OpenedScene {
        viewer::GltfView view;
        std::shared_ptr<Pale::Scene> scene;
        std::filesystem::path xml, cloud;
    };

    OpenedScene openMesh(Pale::AssetManager& assets, const std::filesystem::path& input,
                         std::filesystem::path xml = {}, std::filesystem::path cloud = {}, bool finalMesh = false,
                         GeometryView target = GeometryView::Combined) {
        const auto file = finalMesh ? input : viewer::gltfPath(input);
        if (file.empty()) throw std::runtime_error("No unique glTF scene at " + input.string() +
                                                   ". Choose a .glb or .gltf file directly.");
        auto view = viewer::GltfView::read(std::filesystem::absolute(file).lexically_normal());
        const bool explicitXml = !finalMesh && !xml.empty(), explicitCloud = !cloud.empty();
        if ((finalMesh || view.model.paleExport) && (!explicitXml || !explicitCloud)) {
            const auto companions = viewer::meshCompanions(view.path);
            // Prefer a saved run's own copy, even if the original dataset has moved.
            if (!explicitXml && !companions.xml.empty()) xml = companions.xml;
            if (!explicitCloud) cloud = companions.cloud;
        }
        auto scene = std::make_shared<Pale::Scene>();
        if (!xml.empty()) {
            try {
                Pale::AssetIndexFromRegistry index(assets.registry());
                Pale::SceneSerializer serializer(scene, index);
                if (!serializer.deserialize(xml)) throw std::runtime_error("Failed to load " + xml.string());
            } catch (const std::exception& e) {
                if (explicitXml) throw;
                Pale::Log::PA_WARN("Ignoring unavailable companion scene: {}", e.what());
                scene = std::make_shared<Pale::Scene>();
                xml.clear();
            }
        }
        Pale::AssetAccessFromManager access(assets);
        if (!cloud.empty()) {
            try {
                const auto handle = importPathAsType(assets.registry(), cloud, Pale::AssetType::PointCloud);
                assets.invalidate(handle);
                const auto points = access.getPointCloud(handle);
                if (!points || points->points.empty() || points->points.front().positions.empty())
                    throw std::runtime_error("Empty or invalid point cloud " + cloud.string());
                scene->createEntity("RealtimePointCloud").addComponent<Pale::PointCloudComponent>().pointCloudID = handle;
            } catch (const std::exception& e) {
                if (explicitCloud) throw;
                Pale::Log::PA_WARN("Ignoring unavailable companion PLY: {}", e.what());
                cloud.clear();
            }
        }
        if (finalMesh) view.channel = Pale::pbr::Display::Clay;
        view.attach(scene, access, /*comparing=*/finalMesh, target);
        if (finalMesh) viewer::GltfView::hideSurfels(scene);
        if (target == GeometryView::Combined) {
            // New surfels can be added directly to a standalone mesh.
            viewer::GltfView::ensureCloud(scene, [&] {
                const auto empty = std::filesystem::path(PALE_DEFAULT_ASSET_DIR) / "EmptyScene/points.ply";
                const auto handle = importPathAsType(assets.registry(), empty, Pale::AssetType::PointCloud);
                assets.invalidate(handle);
                const auto points = access.getPointCloud(handle);
                if (!points || points->points.empty()) throw std::runtime_error("Cannot initialize the empty surfel workspace");
                return handle;
            });
        }
        return {std::move(view), std::move(scene), xml, cloud};
    }

    Pale::SensorGPU createSensor(sycl::queue queue, const Pale::CameraGPU& camera) {
        Pale::SensorGPU sensor{};
        sensor.camera = camera;
        sensor.width = camera.width;
        sensor.height = camera.height;
        sensor.cameraSlotIndex = 0u;
        Pale::copyName(sensor.name, "RealtimeCamera");

        const std::size_t pixelCount =
            static_cast<std::size_t>(sensor.width) * static_cast<std::size_t>(sensor.height);
        if(pixelCount == 0 || pixelCount > std::numeric_limits<std::size_t>::max()/sizeof(Pale::float4))
            throw std::runtime_error("Invalid realtime sensor resolution");
        const auto release=[&](void* pointer) { sycl::free(pointer, queue); };
        Pale::detail::AllocationBatch<13, decltype(release)> pending(release);
        const auto allocate=[&](auto*& pointer, std::size_t count) {
            using Element=std::remove_pointer_t<std::remove_reference_t<decltype(pointer)>>;
            pointer=pending.add(sycl::malloc_device<Element>(count, queue));
        };
        allocate(sensor.framebuffer, pixelCount);
        allocate(sensor.outputFramebuffer, pixelCount);
        allocate(sensor.ldrFramebuffer, pixelCount * 4u);
        allocate(sensor.depthDistortionBuffer, pixelCount);
        allocate(sensor.intraSlabDepthBuffer, pixelCount);
        allocate(sensor.intraSlabRayDepthBuffer, pixelCount);
        allocate(sensor.intraSlabDepthActiveSlabCountBuffer, pixelCount);
        allocate(sensor.visiblePrimitiveIndexBuffer, pixelCount);
        allocate(sensor.medianDepthBuffer, pixelCount);
        allocate(sensor.meanDepthBuffer, pixelCount);
        allocate(sensor.medianWorldPositionBuffer, pixelCount);
        allocate(sensor.visibleNormalBuffer, pixelCount);
        allocate(sensor.normalFromDepthBuffer, pixelCount);
        pending.commit();
        return sensor;
    }

    void clearSensor(sycl::queue queue, Pale::SensorGPU& sensor) {
        const std::size_t pixelCount =
            static_cast<std::size_t>(sensor.width) * static_cast<std::size_t>(sensor.height);
        queue.fill(sensor.framebuffer, Pale::float4{0.0f}, pixelCount);
        queue.memset(sensor.outputFramebuffer, 0, pixelCount * sizeof(sycl::uchar4));
        queue.memset(sensor.ldrFramebuffer, 0, pixelCount * 4u * sizeof(float));
        queue.memset(sensor.depthDistortionBuffer, 0, pixelCount * sizeof(float));
        queue.memset(sensor.intraSlabDepthBuffer, 0, pixelCount * sizeof(float));
        queue.memset(sensor.intraSlabRayDepthBuffer, 0, pixelCount * sizeof(float));
        queue.memset(sensor.intraSlabDepthActiveSlabCountBuffer, 0, pixelCount * sizeof(std::uint32_t));
        queue.fill(sensor.visiblePrimitiveIndexBuffer, UINT32_MAX, pixelCount);
        if (sensor.meshInstanceIndexBuffer) queue.fill(sensor.meshInstanceIndexBuffer, UINT32_MAX, pixelCount);
        queue.memset(sensor.medianDepthBuffer, 0, pixelCount * sizeof(float));
        if (sensor.frontDepthBuffer) queue.memset(sensor.frontDepthBuffer, 0, pixelCount * sizeof(float));
        queue.memset(sensor.meanDepthBuffer, 0, pixelCount * sizeof(float));
        queue.memset(sensor.medianWorldPositionBuffer, 0, pixelCount * 4u * sizeof(float));
        queue.memset(sensor.visibleNormalBuffer, 0, pixelCount * 4u * sizeof(float));
        queue.memset(sensor.normalFromDepthBuffer, 0, pixelCount * 4u * sizeof(float));
        queue.wait();
    }

    template<typename T>
    void freeDevicePtr(sycl::queue queue, T*& ptr) {
        if (ptr) {
            sycl::free(ptr, queue);
            ptr = nullptr;
        }
    }

    int effectiveAaGrid(const Pale::CameraGPU& camera, const Pale::PathTracerSettings& settings, int grid) {
        return !camera.orthographic && !settings.sharedHeightEnabled ? grid : 1;
    }

    template<class Visit>
    void forEachSubpixel(Pale::CameraGPU camera, int grid, Visit visit) {
        if (grid == 1) {
            visit(camera, 0);
            return;
        }
        if (!camera.hasPinholeIntrinsics) {
            camera.fx = camera.fy = .5f * camera.height / std::tan(.5f * glm::radians(camera.fovy));
            camera.cx = .5f * camera.width;
            camera.cy = .5f * camera.height;
            camera.hasPinholeIntrinsics = 1;
        }
        const float cx = camera.cx, cy = camera.cy;
        for (int y = 0; y < grid; ++y) {
            for (int x = 0; x < grid; ++x) {
                camera.cx = cx - ((x + .5f) / grid - .5f);
                camera.cy = cy - ((y + .5f) / grid - .5f);
                visit(camera, y * grid + x);
            }
        }
    }

    std::vector<float> renderSurfelAa(Pale::PathTracer& tracer, sycl::queue queue,
                                      const Pale::SensorGPU& sensor, int grid) {
        if (effectiveAaGrid(sensor.camera, tracer.getSettings(), grid) == 1) return {};
        std::vector<Pale::SensorGPU> samples{sensor};
        auto& sample = samples.front();
        sample.meshInstanceIndexBuffer = nullptr; // The following center pass supplies picking.
        std::vector<float> sum(size_t(sensor.width) * sensor.height * 4u, 0.f);
        forEachSubpixel(sensor.camera, grid, [&](const auto& camera, int) {
            sample.camera = camera;
            clearSensor(queue, sample);
            tracer.renderForward(samples);
            const auto rgba = Pale::downloadSensorRGBARAW(queue, sample);
            for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += rgba[i];
        });
        const float weight = 1.f / (grid * grid);
        for (float& value : sum) value *= weight;
        return sum;
    }

    void renderPathFilmBatch(Pale::PathTracer& tracer, sycl::queue& queue, const Pale::SensorGPU& sensor,
                             int grid, uint32_t previousSpp, viewer::ViewportPathFilm& film,
                             bool captureGuides, bool needCenterDiagnostics) {
        std::vector<Pale::SensorGPU> samples{sensor};
        auto& sample = samples.front();
        const int subpixels = grid * grid;
        sample.denoiseGuides = captureGuides ? film.guideTarget(subpixels) : nullptr;
        if (grid > 1 || !needCenterDiagnostics) sample.meshInstanceIndexBuffer = nullptr;
        tracer.getSettings().computeSurfaceDiagnostics = grid == 1 && needCenterDiagnostics;
        forEachSubpixel(sensor.camera, grid, [&](const auto& camera, int i) {
            sample.camera = camera;
            clearSensor(queue, sample);
            tracer.renderForward(samples);
            film.accumulate(sample.framebuffer, previousSpp, tracer.getSettings().pathSamples, i, subpixels);
            if (captureGuides) film.accumulateGuides(i, subpixels);
        });
        if (grid > 1 && needCenterDiagnostics) {
            // Picking and the floor grid use the original center ray.
            sample = sensor;
            tracer.getSettings().computeSurfaceDiagnostics = true;
            clearSensor(queue, sample);
            tracer.renderForward(samples);
        }
    }

    std::vector<float> renderDenoisedFrame(Pale::PathTracer& tracer, sycl::queue& queue,
                                           const Pale::SensorGPU& sensor, int grid, viewer::ViewportPathFilm& film) {
        grid = effectiveAaGrid(sensor.camera, tracer.getSettings(), grid);
        film.resize(sensor.width, sensor.height);
        film.prepareDenoiser(grid * grid);
        renderPathFilmBatch(tracer, queue, sensor, grid, 0, film, true, false);
        return film.denoise();
    }

    std::vector<float> renderDisplayFrame(Pale::PathTracer& tracer, sycl::queue queue,
                                          Pale::SensorGPU& sensor, int grid) {
        // Match the studio views' center ray. Even a single renderForward
        // call would compile the full direct-lighting kernel for the orbit.
        if (Pale::pbr::usesStudioShading(tracer.getSettings().meshDisplay)) {
            tracer.renderCameraDiagnostics(sensor);
            return Pale::downloadSensorRGBARAW(queue, sensor);
        }
        auto rgb = renderSurfelAa(tracer, queue, sensor, grid);
        if (!rgb.empty()) return rgb;
        clearSensor(queue, sensor);
        std::vector<Pale::SensorGPU> sensors{sensor};
        tracer.renderForward(sensors);
        return Pale::downloadSensorRGBARAW(queue, sensor);
    }

    void destroySensor(sycl::queue queue, Pale::SensorGPU& sensor) {
        freeDevicePtr(queue, sensor.framebuffer);
        freeDevicePtr(queue, sensor.outputFramebuffer);
        freeDevicePtr(queue, sensor.ldrFramebuffer);
        freeDevicePtr(queue, sensor.depthDistortionBuffer);
        freeDevicePtr(queue, sensor.intraSlabDepthBuffer);
        freeDevicePtr(queue, sensor.intraSlabRayDepthBuffer);
        freeDevicePtr(queue, sensor.intraSlabDepthActiveSlabCountBuffer);
        freeDevicePtr(queue, sensor.visiblePrimitiveIndexBuffer);
        freeDevicePtr(queue, sensor.meshInstanceIndexBuffer);
        freeDevicePtr(queue, sensor.medianDepthBuffer);
        freeDevicePtr(queue, sensor.frontDepthBuffer);
        freeDevicePtr(queue, sensor.meanDepthBuffer);
        freeDevicePtr(queue, sensor.medianWorldPositionBuffer);
        freeDevicePtr(queue, sensor.visibleNormalBuffer);
        freeDevicePtr(queue, sensor.normalFromDepthBuffer);
        sensor = Pale::SensorGPU{};
        queue.wait();
    }

    void prepareRealtimeViewerRgbLossAdjointSource(
        sycl::queue queue,
        const Pale::SensorGPU& sensor,
        float& lossOut) {
        if (!sensor.framebuffer) {
            throw std::runtime_error("prepareRealtimeViewerRgbLossAdjointSource: missing framebuffer");
        }

        const std::size_t pixelCount =
            static_cast<std::size_t>(sensor.width) * static_cast<std::size_t>(sensor.height);
        const float invElementCount =
            pixelCount > 0u ? 1.0f / (static_cast<float>(pixelCount) * 3.0f) : 0.0f;

        std::vector<float> framebuffer = Pale::downloadSensorRGBARAW(queue, sensor);
        lossOut = 0.0f;
        for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
            const std::size_t rgbaIndex = pixelIndex * 4u;
            const float diffR = framebuffer[rgbaIndex + 0u];
            const float diffG = framebuffer[rgbaIndex + 1u];
            const float diffB = framebuffer[rgbaIndex + 2u];
            lossOut += 0.5f * (diffR * diffR + diffG * diffG + diffB * diffB) * invElementCount;

            framebuffer[rgbaIndex + 0u] = diffR * invElementCount;
            framebuffer[rgbaIndex + 1u] = diffG * invElementCount;
            framebuffer[rgbaIndex + 2u] = diffB * invElementCount;
            framebuffer[rgbaIndex + 3u] = 0.0f;
        }
        Pale::uploadSensorRGBA(queue, sensor, std::move(framebuffer));
    }

    std::string toLower(std::string value) {
        for (auto& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return value;
    }

    std::vector<std::filesystem::path> findCameraTargets(const std::filesystem::path& images,
            std::string_view cameraName) {
        std::vector<std::filesystem::path> matches;
        const auto primary = images / "exposure_0ev";
        const auto& directory = std::filesystem::is_directory(primary) ? primary : images;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            if (entry.path().stem() != cameraName || !entry.is_regular_file()) continue;
            const auto suffix = toLower(entry.path().extension().string());
            if (suffix == ".exr" || suffix == ".hdr" || suffix == ".png" || suffix == ".jpg" ||
                suffix == ".jpeg" || suffix == ".bmp" || suffix == ".tga" || suffix == ".tif" || suffix == ".tiff")
                matches.push_back(entry.path());
        }
        return matches;
    }

    std::filesystem::path runDatasetPath(const YAML::Node& config,
            const std::filesystem::path& runDirectory, const std::filesystem::path& repositoryRoot) {
        if (!config["dataset_path"]) return {};
        std::filesystem::path dataset = config["dataset_path"].as<std::string>();
        if (!dataset.empty() && dataset.is_relative()) {
            // Training normally resolves paths; also accept older configs.
            for (const auto& base : {repositoryRoot / "python", runDirectory, repositoryRoot}) {
                if (std::filesystem::is_directory(base / dataset)) return base / dataset;
            }
        }
        return dataset;
    }

    std::vector<float> loadDebugTarget(const std::filesystem::path& path,
            uint32_t expectedWidth, uint32_t expectedHeight, bool srgb) {
        std::vector<float> rgba;
        uint32_t width = 0, height = 0;
        if (toLower(path.extension().string()) == ".exr") {
            Pale::Utils::loadEXRAsRGBAFloat(path, rgba, width, height);
        } else {
            int w = 0, h = 0, channels = 0;
            const auto filename = path.string();
            auto copy = [&](auto* data, float scale) {
                if (!data) throw std::runtime_error("Cannot load target " + filename + ": " + stbi_failure_reason());
                const std::unique_ptr<void, decltype(&stbi_image_free)> owned(data, stbi_image_free);
                rgba.resize(static_cast<std::size_t>(w) * h * 4);
                for (std::size_t i = 0; i < rgba.size(); ++i) rgba[i] = float(data[i]) * scale;
                width = static_cast<uint32_t>(w);
                height = static_cast<uint32_t>(h);
            };
            if (stbi_is_hdr(filename.c_str())) copy(stbi_loadf(filename.c_str(), &w, &h, &channels, 4), 1.0f);
            else if (stbi_is_16_bit(filename.c_str())) copy(stbi_load_16(filename.c_str(), &w, &h, &channels, 4), 1.0f / 65535.0f);
            else copy(stbi_load(filename.c_str(), &w, &h, &channels, 4), 1.0f / 255.0f);
        }
        if (width != expectedWidth || height != expectedHeight)
            throw std::runtime_error("Target dimensions disagree with scene camera: " + path.string());
        if (srgb) {
            for (std::size_t i = 0; i < rgba.size(); ++i) {
                if (i % 4 == 3) continue; // Training ignores alpha.
                const float value = rgba[i];
                rgba[i] = value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
            }
        }
        return rgba;
    }

    struct DatasetReferenceRequest {
        std::filesystem::path scene;
        std::filesystem::path runConfig;
        std::string cameraName;
        uint32_t width, height;
        bool operator==(const DatasetReferenceRequest&) const = default;
    };

    viewer::ImageInspector::Document loadDatasetReference(const DatasetReferenceRequest& request,
            const std::filesystem::path& repositoryRoot) {
        auto dataset = viewer::isGltf(request.scene) ? viewer::meshRunDirectory(request.scene)
                                                      : request.scene.parent_path();
        const auto configPath = request.runConfig.empty() ? viewer::findRunConfig(dataset) : request.runConfig;
        if (std::filesystem::is_regular_file(configPath)) {
            const auto config = YAML::LoadFile(configPath.string());
            if (const auto path = runDatasetPath(config, configPath.parent_path(), repositoryRoot);
                !path.empty() && std::filesystem::is_directory(path / "images")) dataset = path;
        }

        auto images = dataset / "images";
        if (!std::filesystem::is_directory(images)) images = request.scene.parent_path() / "images";
        return viewer::ImageInspector::loadCameraExr(images, request.cameraName, request.width, request.height);
    }

    Pale::spectrum::Response reconstructionEmitterResponse(const YAML::Node& saved) {
        if (!saved || !saved.IsMap() || !saved["emitter_response_matrix"])
            return Pale::spectrum::relativeResponse();
        const auto matrix = saved["emitter_response_matrix"].as<Pale::spectrum::Response>();
        for (const auto& row : matrix)
            for (float value : row)
                if (!std::isfinite(value) || value < 0) throw std::runtime_error("Invalid emitter_response_matrix");
        return matrix;
    }

    Pale::PathTracerSettings makeDefaultSettings() {
        Pale::PathTracerSettings settings{};
        settings.integratorKind = Pale::IntegratorKind::pathTracing;
        settings.surfelBrdfKind = Pale::SurfelBrdfKind::Ggx;
        viewer::kRenderQualityPresets.front().forIntegrator(settings.integratorKind).apply(settings);
        settings.renderDebugGradientImages = false;
        settings.depthDistortionWorldSpace = true;
        settings.medianDepthRetainLastHit = false;
        return settings;
    }

    YAML::Node loadRenderPreset(const std::filesystem::path& path) {
        // Workspace snapshots and saved runs contain other state. Validate only render presets.
        static constexpr std::string_view keys[] = {
            "scene", "pointcloud", "name", "scene_camera", "frame_from_scene_camera", "orbit_target",
            "show_grid", "blender_agx_lut", "exposure", "aa_grid", "viewport_denoise", "denoise_start_sample",
            "bvh_max_leaf_points", "surfel_bsdf", "integrator", "quality_preset", "adjoint_quality_preset",
            "renderer_seed", "emitter_response_matrix", "emitter_samples", "path_bounces", "path_samples",
            "path_light_samples", "path_roulette_start", "max_splat_events_per_ray", "point_hit_batch_size",
            "point_hit_batch_lookahead", "max_local_surfel_hits", "local_layer_depth_epsilon",
            "local_layer_normal_cosine_threshold", "local_layer_depth_mode", "local_layer_min_view_cosine",
            "share_local_layer_direct_lighting",
            "median_depth_retain_last_hit", "orbit_eye", "path_scattering_order", "stable_ggx", "ggx_slab_shading_normal"
        };
        const auto preset = YAML::LoadFile(path.string());
        if (!preset.IsMap()) throw std::runtime_error("Expected a render preset mapping in " + path.string());
        for (const auto& entry : preset) {
            const auto key = entry.first.as<std::string>();
            if (std::find(std::begin(keys), std::end(keys), key) == std::end(keys))
                throw std::runtime_error("Unknown render preset setting '" + key + "' in " + path.string());
        }
        const float gain = preset["exposure"].as<float>(1.f);
        if (!std::isfinite(gain) || gain <= 0.f)
            throw std::runtime_error("Render preset needs positive exposure");
        return preset;
    }

    void applyRenderPreset(Pale::PathTracerSettings& settings, const YAML::Node& preset) {
        if (const auto option=preset["integrator"]) {
            const auto name=option.as<std::string>();
            if (name == "direct") settings.integratorKind = Pale::IntegratorKind::direct;
            else if (name == "path_tracing") settings.integratorKind = Pale::IntegratorKind::pathTracing;
            else if (name == "hybrid") settings.integratorKind = Pale::IntegratorKind::hybrid;
            else throw std::runtime_error("Unknown render integrator: "+name);
        }
        if (const auto option = preset["quality_preset"]; option && Pale::usesForwardPaths(settings.integratorKind)) {
            const auto name = option.as<std::string>();
            const auto& presets = viewer::kRenderQualityPresets;
            const auto selected = std::find_if(presets.begin(), presets.end(), [&](const auto& quality) {
                return quality.key == name;
            });
            if (selected == presets.end()) throw std::runtime_error("Unknown render quality preset: " + name);
            selected->forIntegrator(settings.integratorKind).apply(settings);
        }
        settings.pathBounces=std::clamp(preset["path_bounces"].as<uint32_t>(settings.pathBounces),1u,12u);
        settings.pathScatteringOrder = preset["path_scattering_order"].as<int>(settings.pathScatteringOrder);
        settings.stableGgx = preset["stable_ggx"].as<bool>(settings.stableGgx);
        if (const auto blend = preset["ggx_slab_shading_normal"]) {
            settings.ggxSlabShadingNormal = blend.as<bool>();
        }
        settings.pathSamples=std::clamp(preset["path_samples"].as<uint32_t>(settings.pathSamples),1u,65536u);
        settings.pathLightSamples=std::clamp(preset["path_light_samples"].as<uint32_t>(settings.pathLightSamples),0u,256u);
        settings.pathRouletteStart=std::clamp(preset["path_roulette_start"].as<uint32_t>(settings.pathRouletteStart),1u,13u);
        if (preset["emitter_response_matrix"])
            settings.emitterResponse = reconstructionEmitterResponse(preset);
        if (const auto bsdf = preset["surfel_bsdf"]) {
            const auto name = bsdf.as<std::string>();
            if (name != "ggx" && name != "lambertian") throw std::runtime_error("Unknown preset surfel_bsdf: " + name);
            settings.surfelBrdfKind = name == "ggx" ? Pale::SurfelBrdfKind::Ggx : Pale::SurfelBrdfKind::Lambertian;
        }
        settings.emitterSamples = preset["emitter_samples"].as<uint32_t>(settings.emitterSamples);
        settings.rendererDebugMaxSplatEventsPerRay = preset["max_splat_events_per_ray"].as<uint32_t>(settings.rendererDebugMaxSplatEventsPerRay);
        settings.rendererDebugPointHitBatchSize = preset["point_hit_batch_size"].as<uint32_t>(settings.rendererDebugPointHitBatchSize);
        settings.rendererDebugPointHitBatchLookahead = preset["point_hit_batch_lookahead"].as<bool>(settings.rendererDebugPointHitBatchLookahead);
        settings.rendererDebugMaxLocalSurfelHits = preset["max_local_surfel_hits"].as<uint32_t>(settings.rendererDebugMaxLocalSurfelHits);
        settings.rendererDebugMaxSplatEventsPerRay = Pale::rendererDebugMaxSplatEventsPerRay(settings);
        settings.rendererDebugMaxLocalSurfelHits = Pale::rendererDebugMaxLocalSurfelHits(settings);
        settings.rendererDebugLocalLayerDepthEpsilon = preset["local_layer_depth_epsilon"].as<float>(settings.rendererDebugLocalLayerDepthEpsilon);
        auto& depth = settings.rendererDebugLocalLayerDepth;
        if (const auto option = preset["local_layer_min_view_cosine"]) {
            depth.minViewCosine = option.as<float>();
            if (!depth.valid()) throw std::runtime_error("local_layer_min_view_cosine must be in [1e-6, 1]");
        }
        settings.rendererDebugLocalLayerNormalCosineThreshold = preset["local_layer_normal_cosine_threshold"].as<float>(settings.rendererDebugLocalLayerNormalCosineThreshold);
        settings.rendererDebugShareLocalLayerDirectLighting = preset["share_local_layer_direct_lighting"].as<bool>(settings.rendererDebugShareLocalLayerDirectLighting);
        if (const auto option = preset["local_layer_depth_mode"]) {
            const auto mode = option.as<std::string>();
            if (mode == "normal_distance") depth.mode = Pale::LocalLayerDepthMode::NormalDistance;
            else if (mode == "symmetric_ray_depth") depth.mode = Pale::LocalLayerDepthMode::SymmetricRayDepth;
            else throw std::runtime_error("Unknown local layer depth mode: " + mode);
        }
        settings.medianDepthRetainLastHit = preset["median_depth_retain_last_hit"].as<bool>(settings.medianDepthRetainLastHit);
        settings.seed = preset["renderer_seed"].as<uint32_t>(settings.seed);
    }

    void applyReconstructionLighting(Pale::PathTracerSettings& settings, const YAML::Node& config) {
        // Old runs predate selectable integrators and BSDFs.
        YAML::Node preset;
        preset["integrator"] = "direct";
        preset["surfel_bsdf"] = "lambertian";
        preset["ggx_slab_shading_normal"] = false;
        preset["share_local_layer_direct_lighting"] = false;
        preset["local_layer_min_view_cosine"] = Pale::LocalLayerDepth{}.minViewCosine;
        for (const char* key : {"integrator", "surfel_bsdf", "ggx_slab_shading_normal", "path_bounces", "path_samples",
                                "path_light_samples", "path_roulette_start", "emitter_samples", "renderer_seed",
                                "local_layer_depth_epsilon", "local_layer_normal_cosine_threshold", "local_layer_depth_mode",
                                "local_layer_min_view_cosine",
                                "max_splat_events_per_ray", "max_local_surfel_hits", "point_hit_batch_size",
                                "point_hit_batch_lookahead", "share_local_layer_direct_lighting", "median_depth_retain_last_hit"}) {
            const auto value = viewer::reconstructionRendererSetting(config, key);
            if (value.IsScalar()) preset[key] = value;
        }
        settings.sharedHeightEnabled = false;
        applyRenderPreset(settings, preset);
        settings.stableGgx = viewer::reconstructionRendererSetting(config, "stable_ggx").as<bool>(false);
        settings.adjointShadowFootprintSamples =
            viewer::reconstructionRendererSetting(config, "adjoint_shadow_footprint_samples").as<uint32_t>(1);
        settings.emitterResponse = reconstructionEmitterResponse(config["renderer_settings"]);
    }

    bool canBlendGgxNormals(const Pale::PathTracerSettings& settings, ViewImageMode mode) {
        return (mode == ViewImageMode::Rendered || mode == ViewImageMode::AdjointDerivative ||
                mode == ViewImageMode::TargetLoss) && !settings.sharedHeightEnabled &&
               settings.integratorKind == Pale::IntegratorKind::pathTracing &&
               settings.surfelBrdfKind == Pale::SurfelBrdfKind::Ggx;
    }

    Pale::PathTracerSettings makeViewerDebugSettings(
        Pale::PathTracerSettings settings, ViewImageMode mode, bool normalLossUseMeanDepth = false) {
        // Surface previews need the ordinary camera gather even when a
        // shared-height lighting experiment is selected for Rendered.
        if (settings.meshDisplay != Pale::pbr::Display::Rendered) settings.sharedHeightEnabled = false;
        if (settings.sharedHeightEnabled || settings.meshDisplay != Pale::pbr::Display::Rendered) {
            settings.integratorKind = Pale::IntegratorKind::direct;
        }
        // Keep the checkbox preference when switching views.
        settings.ggxSlabShadingNormal &= canBlendGgxNormals(settings, mode);
        settings.computeVisiblePrimitiveDiagnostics = requiresVisibleSlabSearch(mode);
        settings.computeSurfaceDiagnostics =
            viewer::isDepthOrNormalView(mode) || settings.computeVisiblePrimitiveDiagnostics;
        settings.computeDepthNormalDiagnostics =
            mode == ViewImageMode::MedianDepthNormal ||
            mode == ViewImageMode::MeanDepthNormal ||
            mode == ViewImageMode::NormalLoss;
        if (settings.computeDepthNormalDiagnostics) {
            settings.normalFromDepthUseMeanDepth = mode == ViewImageMode::MeanDepthNormal ||
                (mode == ViewImageMode::NormalLoss && normalLossUseMeanDepth);
        }
        return settings;
    }

    [[nodiscard]] uint32_t renderExtentFromAvailable(float available) {
        return static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::floor(std::max(available, 1.0f))),
            16,
            4096));
    }

    [[nodiscard]] std::array<int, 2> initialViewerWindowSize(
        uint32_t targetRenderWidth,
        uint32_t targetRenderHeight) {
        constexpr float renderDockFraction = 1.0f - kSidebarDockFraction;
        constexpr float renderDockHorizontalChrome = 17.0f;
        constexpr int renderDockVerticalChrome = 54;
        const int windowWidth = static_cast<int>(std::ceil(
            (static_cast<float>(targetRenderWidth) + renderDockHorizontalChrome) /
            renderDockFraction));
        const int windowHeight =
            static_cast<int>(targetRenderHeight) + renderDockVerticalChrome;
        return {
            std::clamp(windowWidth, 1120, 1920),
            std::clamp(windowHeight, 720, 1200),
        };
    }

    using viewer::channelToByte;

    void composeViewportPixels(
        const std::vector<float>& rawRenderPixels,
        const viewer::DisplayTransform& displayTransform,
        const OrbitCamera& orbit,
        const Pale::CameraGPU& displayedCamera,
        const SceneBounds& bounds,
        uint32_t renderWidth,
        uint32_t renderHeight,
        bool showViewportGrid,
        bool forceRenderOpacity,
        const ImVec4& backgroundColor,
        viewer::ViewportBackgroundCache& backgroundCache,
        std::vector<uint8_t>& displayPixels,
        const std::vector<float>* surfaceDepth = nullptr) {
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        if (rawRenderPixels.size() != pixelCount * 4u) return;
        const bool intrinsics=displayedCamera.hasPinholeIntrinsics && displayedCamera.fx>0 && displayedCamera.fy>0;
        const float focal=0.5f*displayedCamera.height/std::tan(0.5f*glm::radians(displayedCamera.fovy));
        viewer::GridProjection projection{syclMatrixToGlm(displayedCamera.invView),
            intrinsics?displayedCamera.fx:focal,intrinsics?displayedCamera.fy:focal,
            intrinsics?displayedCamera.cx:0.5f*displayedCamera.width,
            intrinsics?displayedCamera.cy:0.5f*displayedCamera.height};
        if (displayedCamera.orthographic) {
            projection.orthographic = true;
            projection.fx = 0.5f * displayedCamera.width * displayedCamera.proj.row[0][0];
            projection.fy = 0.5f * displayedCamera.height * displayedCamera.proj.row[1][1];
            projection.cx = 0.5f * displayedCamera.width * (1.0f + displayedCamera.proj.row[0][3]);
            projection.cy = 0.5f * displayedCamera.height * (1.0f - displayedCamera.proj.row[1][3]);
        }
        displayPixels = backgroundCache.get(orbit, bounds, renderWidth, renderHeight,
                                            showViewportGrid, backgroundColor, projection);
        if (showViewportGrid && surfaceDepth)
            backgroundCache.prepareGround(displayPixels, *surfaceDepth);
        viewer::compositeLinearOverBackground(rawRenderPixels, displayPixels,
                                             displayTransform, forceRenderOpacity);
        if (showViewportGrid && surfaceDepth)
            backgroundCache.compositeGround(displayPixels, *surfaceDepth);
    }

    [[nodiscard]] glm::vec3 lerpColor(const glm::vec3& a, const glm::vec3& b, float t) {
        return a * (1.0f - t) + b * t;
    }

    [[nodiscard]] glm::vec3 viridisColor(float value) {
        const float t = std::clamp(value, 0.0f, 1.0f);

        static const std::array<glm::vec3, 6> stops{{
            {0.267004f, 0.004874f, 0.329415f},
            {0.253935f, 0.265254f, 0.529983f},
            {0.163625f, 0.471133f, 0.558148f},
            {0.134692f, 0.658636f, 0.517649f},
            {0.477504f, 0.821444f, 0.318195f},
            {0.993248f, 0.906157f, 0.143936f},
        }};
        const float scaled = t * static_cast<float>(stops.size() - 1u);
        const std::size_t lowerIndex =
            std::min(static_cast<std::size_t>(scaled), stops.size() - 2u);
        const float localT = scaled - static_cast<float>(lowerIndex);
        return lerpColor(stops[lowerIndex], stops[lowerIndex + 1u], localT);
    }

    [[nodiscard]] glm::vec3 jetColor(float value) {
        const float t = std::clamp(value, 0.0f, 1.0f);
        return {
            std::clamp(1.5f - std::abs(4.0f * t - 3.0f), 0.0f, 1.0f),
            std::clamp(1.5f - std::abs(4.0f * t - 2.0f), 0.0f, 1.0f),
            std::clamp(1.5f - std::abs(4.0f * t - 1.0f), 0.0f, 1.0f),
        };
    }

    [[nodiscard]] glm::vec3 scalarColor(float value, ScalarColorMap colorMap) {
        switch (colorMap) {
            case ScalarColorMap::Viridis:
                return viridisColor(value);
            case ScalarColorMap::Jet:
                return jetColor(value);
        }
        return viridisColor(value);
    }

    void colorizeScalarBuffer(
        const std::vector<float>& values,
        uint32_t renderWidth,
        uint32_t renderHeight,
        bool invert,
        bool logScale,
        ScalarColorMap colorMap,
        std::vector<uint8_t>& displayPixels,
        float sharedMaximum = 0.0f,
        bool includeZero = false) {
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        displayPixels.assign(pixelCount * 4u, 0u);
        if (values.size() < pixelCount) {
            return;
        }

        float minValue = 0.0f;
        float maxValue = 0.0f;
        bool hasValue = false;
        for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
            const float value = values[pixelIndex];
            if (!std::isfinite(value) || value < 0.0f || (!includeZero && value == 0.0f)) {
                continue;
            }

            const float mappedValue = logScale ? std::log1p(value) : value;
            if (!hasValue) {
                minValue = mappedValue;
                maxValue = mappedValue;
                hasValue = true;
            } else {
                minValue = std::min(minValue, mappedValue);
                maxValue = std::max(maxValue, mappedValue);
            }
        }

        if (sharedMaximum > 0.0f && std::isfinite(sharedMaximum)) {
            minValue = 0.0f;
            maxValue = logScale ? std::log1p(sharedMaximum) : sharedMaximum;
            hasValue = true;
        }
        if (!hasValue) {
            for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
                displayPixels[pixelIndex * 4u + 3u] = 255u;
            }
            return;
        }

        const float range = maxValue - minValue;
        const float inverseRange = range > 1.0e-12f ? 1.0f / range : 0.0f;
        for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
            const std::size_t baseIndex = pixelIndex * 4u;
            const float value = values[pixelIndex];
            displayPixels[baseIndex + 3u] = 255u;
            if (!std::isfinite(value) || value < 0.0f || (!includeZero && value == 0.0f)) {
                continue;
            }

            const float mappedValue = logScale ? std::log1p(value) : value;
            float normalized = range > 1.0e-12f ? (mappedValue - minValue) * inverseRange : 1.0f;
            normalized = std::clamp(normalized, 0.0f, 1.0f);
            if (invert) {
                normalized = 1.0f - normalized;
            }

            const glm::vec3 color = scalarColor(normalized, colorMap);
            displayPixels[baseIndex + 0u] = channelToByte(color.r);
            displayPixels[baseIndex + 1u] = channelToByte(color.g);
            displayPixels[baseIndex + 2u] = channelToByte(color.b);
        }
    }

    void colorizeScalarBufferFixedRange(
        const std::vector<float>& values,
        uint32_t renderWidth,
        uint32_t renderHeight,
        float displayMinimum,
        float displayMaximum,
        ScalarColorMap colorMap,
        std::vector<uint8_t>& displayPixels) {
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        displayPixels.assign(pixelCount * 4u, 0u);
        if (values.size() < pixelCount) {
            return;
        }

        const float inverseRange =
            1.0f / std::max(displayMaximum - displayMinimum, 1.0e-12f);
        for (std::size_t pixelIndex = 0u; pixelIndex < pixelCount; ++pixelIndex) {
            const std::size_t baseIndex = pixelIndex * 4u;
            displayPixels[baseIndex + 3u] = 255u;
            if (!std::isfinite(values[pixelIndex])) {
                continue;
            }
            const float normalized = std::clamp(
                (values[pixelIndex] - displayMinimum) * inverseRange, 0.0f, 1.0f);
            const glm::vec3 color = scalarColor(normalized, colorMap);
            displayPixels[baseIndex + 0u] = channelToByte(color.r);
            displayPixels[baseIndex + 1u] = channelToByte(color.g);
            displayPixels[baseIndex + 2u] = channelToByte(color.b);
        }
    }

    [[nodiscard]] float linearToSrgb(float value) {
        const float clamped = std::clamp(value, 0.0f, 1.0f);
        return clamped <= 0.0031308f
                   ? 12.92f * clamped
                   : 1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f;
    }


    void colorizeThresholdedPrimitiveScores(
        const std::vector<float>& values,
        uint32_t renderWidth,
        uint32_t renderHeight,
        float splitThreshold,
        ScalarColorMap colorMap,
        std::vector<uint8_t>& displayPixels,
        bool showMissingSamples = false) {
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        displayPixels.assign(pixelCount * 4u, 0u);
        if (values.size() < pixelCount) {
            return;
        }

        const bool thresholdEnabled = std::isfinite(splitThreshold) && splitThreshold > 0.0f;
        float safeThreshold = thresholdEnabled ? splitThreshold : 1.0f;
        if (!thresholdEnabled) {
            // Disabled densification still shows scores, without marking split candidates.
            for (const float value : values) {
                if (std::isfinite(value)) {
                    safeThreshold = std::max(safeThreshold, value);
                }
            }
        }
        safeThreshold = std::max(safeThreshold, 1.0e-12f);
        constexpr glm::vec3 kThresholdCrossedColor{1.0f, 0.0f, 1.0f};
        for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
            const std::size_t baseIndex = pixelIndex * 4u;
            displayPixels[baseIndex + 3u] = 255u;
            const float value = values[pixelIndex];
            if (showMissingSamples && value == -2.0f) {
                // A visible primitive without interval samples is distinct
                // from the background (-1) and a measured zero score (0).
                displayPixels[baseIndex + 0u] = 128u;
                displayPixels[baseIndex + 1u] = 128u;
                displayPixels[baseIndex + 2u] = 128u;
                continue;
            }
            if (!std::isfinite(value) || value < 0.0f) {
                continue;
            }
            const float normalized = std::clamp(value / safeThreshold, 0.0f, 1.0f);
            const glm::vec3 color = thresholdEnabled && value >= safeThreshold
                ? kThresholdCrossedColor
                : scalarColor(normalized, colorMap);
            displayPixels[baseIndex + 0u] = channelToByte(color.r);
            displayPixels[baseIndex + 1u] = channelToByte(color.g);
            displayPixels[baseIndex + 2u] = channelToByte(color.b);
        }
    }

    void colorizeDensificationOrigins(
        const std::vector<std::uint8_t>& origins,
        uint32_t renderWidth,
        uint32_t renderHeight,
        std::vector<uint8_t>& displayPixels) {
        constexpr std::uint8_t kNoVisibleSurfel = 255u;
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        displayPixels.assign(pixelCount * 4u, 0u);
        if (origins.size() < pixelCount) {
            return;
        }

        for (std::size_t pixelIndex = 0u; pixelIndex < pixelCount; ++pixelIndex) {
            const std::uint8_t origin = origins[pixelIndex];
            if (origin == kNoVisibleSurfel) {
                continue;
            }

            // Provenance is categorical: 0=initial/unknown, 1=clone,
            // 2=position-gradient split; historical origin 3 is shown as a split.
            glm::vec3 color{0.40f};
            if (origin == 1u) {
                color = glm::vec3(0.15f, 0.78f, 0.30f);
            } else if (origin == 2u || origin == 3u) {
                color = glm::vec3(0.18f, 0.48f, 1.00f);

            }

            const std::size_t baseIndex = pixelIndex * 4u;
            displayPixels[baseIndex + 0u] = channelToByte(color.r);
            displayPixels[baseIndex + 1u] = channelToByte(color.g);
            displayPixels[baseIndex + 2u] = channelToByte(color.b);
            displayPixels[baseIndex + 3u] = 255u;
        }
    }

    void colorizePrimitiveAges(
        const std::vector<std::uint32_t>& ages,
        uint32_t renderWidth,
        uint32_t renderHeight,
        std::uint32_t coldAfterIterations,
        std::vector<uint8_t>& displayPixels) {
        constexpr std::uint32_t kNoVisibleSurfel =
            std::numeric_limits<std::uint32_t>::max();
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        displayPixels.assign(pixelCount * 4u, 0u);
        if (ages.size() < pixelCount) {
            return;
        }

        const float safeRange = static_cast<float>(std::max(coldAfterIterations, 1u));
        for (std::size_t pixelIndex = 0u; pixelIndex < pixelCount; ++pixelIndex) {
            const std::uint32_t age = ages[pixelIndex];
            if (age == kNoVisibleSurfel) {
                continue;
            }

            // Age zero is hot/red. Primitives at or beyond the selected range
            // are cold/blue; Jet makes this convention visually explicit.
            const float hotness = 1.0f - std::clamp(
                static_cast<float>(age) / safeRange, 0.0f, 1.0f);
            const glm::vec3 color = scalarColor(hotness, ScalarColorMap::Jet);
            const std::size_t baseIndex = pixelIndex * 4u;
            displayPixels[baseIndex + 0u] = channelToByte(color.r);
            displayPixels[baseIndex + 1u] = channelToByte(color.g);
            displayPixels[baseIndex + 2u] = channelToByte(color.b);
            displayPixels[baseIndex + 3u] = 255u;
        }
    }

    void colorizeNormalBuffer(
        const std::vector<float>& values,
        uint32_t renderWidth,
        uint32_t renderHeight,
        std::vector<uint8_t>& displayPixels) {
        const std::size_t pixelCount =
            static_cast<std::size_t>(renderWidth) * static_cast<std::size_t>(renderHeight);
        displayPixels.assign(pixelCount * 4u, 0u);
        if (values.size() < pixelCount * 4u) {
            return;
        }

        for (std::size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
            const std::size_t normalIndex = pixelIndex * 4u;
            const std::size_t baseIndex = pixelIndex * 4u;
            const float nx = values[normalIndex + 0u];
            const float ny = values[normalIndex + 1u];
            const float nz = values[normalIndex + 2u];
            const float validity = values[normalIndex + 3u];
            displayPixels[baseIndex + 3u] = 255u;
            if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
                !std::isfinite(validity) || validity <= 0.0f) {
                continue;
            }

            const float lengthSquared = nx * nx + ny * ny + nz * nz;
            if (lengthSquared <= 1.0e-12f) {
                continue;
            }

            const float inverseLength = 1.0f / std::sqrt(lengthSquared);
            displayPixels[baseIndex + 0u] = channelToByte(nx * inverseLength * 0.5f + 0.5f);
            displayPixels[baseIndex + 1u] = channelToByte(ny * inverseLength * 0.5f + 0.5f);
            displayPixels[baseIndex + 2u] = channelToByte(nz * inverseLength * 0.5f + 0.5f);
        }
    }

    void glfwErrorCallback(int error, const char* description) {
        Pale::Log::PA_ERROR("GLFW error {}: {}", error, description);
    }

    void glfwDropCallback(GLFWwindow* window, int count, const char** paths) {
        if (auto* drop = static_cast<viewer::DropState*>(glfwGetWindowUserPointer(window)))
            drop->receive(count, paths);
    }

    ImTextureID toImTextureId(GLuint textureId) {
        return (ImTextureID)(std::uintptr_t)textureId;
    }
}

int main(int argc, char** argv) {
    try {
        AppArgs args = parseArgs(argc, argv);
        const bool openingStarter = !args.sceneInputSpecified && args.renderPreset.empty();
        const auto starterPresetPath = std::filesystem::path(PALE_DEFAULT_ASSET_DIR) / "Starter" / "viewer.yaml";
        if (openingStarter) args.renderPreset = starterPresetPath;
        YAML::Node preset(YAML::NodeType::Map);
        const auto loadBlenderAgx = [](const YAML::Node& scenePreset, const std::filesystem::path& directory)
            -> std::shared_ptr<const viewer::BlenderAgx> {
            const auto lut = scenePreset["blender_agx_lut"];
            return lut ? std::make_shared<const viewer::BlenderAgx>(directory / lut.as<std::string>()) : nullptr;
        };
        std::shared_ptr<const viewer::BlenderAgx> blenderAgx;
        if (!args.renderPreset.empty()) {
            preset = loadRenderPreset(args.renderPreset);
            const auto base = args.renderPreset.parent_path();
            if (!args.sceneInputSpecified) {
                args.scenePath = base / preset["scene"].as<std::string>();
                args.pointCloudPath = base / preset["pointcloud"].as<std::string>();
                args.sceneInputSpecified = true;
            }
            blenderAgx = loadBlenderAgx(preset, base);
        }
        const float presetGain = preset["exposure"].as<float>(1.f);
        int aaGrid = preset["aa_grid"].as<int>(1);
        if (aaGrid != 1 && aaGrid != 2 && aaGrid != 4)
            throw std::runtime_error("Render preset needs an AA grid of 1, 2 or 4");
        bool useBlenderAgx = static_cast<bool>(blenderAgx);
        const std::filesystem::path assetsDirectory =
            std::filesystem::absolute(args.assetsDir).lexically_normal();
        const std::filesystem::path repositoryRoot = std::filesystem::path(PALE_DEFAULT_ASSET_DIR).parent_path();
        viewer::TrainingControls training(repositoryRoot);
        viewer::SurfelFdControls surfelChecks(repositoryRoot, training);
        viewer::MeshExportControls meshExport(repositoryRoot);
        bool meshExportRequested = false;
        YAML::Node displayedExportMetadata;
        std::filesystem::path displayedExportRunConfig;
        // The remembered dataset is a training choice, independent of the opening scene.
        training.datasetChanged = false;
        const std::filesystem::path optimizationOutputDirectory =
            repositoryRoot / "python" / "OptimizationOutput";
        std::filesystem::current_path(assetsDirectory);

        const std::filesystem::path originalInitialPointCloudPath =
            std::filesystem::absolute(args.pointCloudPath).lexically_normal();
        const std::filesystem::path savedInitialPointCloudPath =
            savedViewerDefaultPath(originalInitialPointCloudPath);

        auto viewerConsole = std::make_shared<viewer::ViewerConsole>();
        Pale::Log::init(spdlog::level::info, viewerConsole);
        Pale::enableAdjointKernelProgress(true);
        glfwSetErrorCallback(glfwErrorCallback);

        Pale::AssetManager assetManager{256};
        registerAssetLoaders(assetManager);

        std::filesystem::path startupPointCloudPath = originalInitialPointCloudPath;
        PlyFileSnapshot savedDefaultSnapshot{};
        std::string savedDefaultFailure;
        if (args.gltf.empty() && args.renderPreset.empty() && validatePlyReadyForLoad(
                savedInitialPointCloudPath,
                savedDefaultSnapshot,
                savedDefaultFailure)) {
            startupPointCloudPath = savedInitialPointCloudPath;
            Pale::Log::PA_INFO(
                "Using saved viewer default point cloud: {}",
                startupPointCloudPath.string());
        }

        std::shared_ptr<Pale::Scene> scene;
        viewer::GltfView gltf;
        viewer::GltfToolbar busyGltf;
        if (!args.gltf.empty()) {
            // Only headless captures can isolate a mesh from its companion cloud.
            const bool isolate = !args.comparePng.empty() || (!args.renderPng.empty() && !args.explicitCloud);
            auto opened = openMesh(assetManager, args.gltf, args.explicitScene ? args.scenePath : std::filesystem::path{},
                                   args.explicitCloud ? startupPointCloudPath : std::filesystem::path{}, false,
                                   isolate ? GeometryView::Mesh : GeometryView::Combined);
            gltf = std::move(opened.view);
            scene = std::move(opened.scene);
            startupPointCloudPath = opened.cloud;
            args.scenePath = opened.xml.empty() ? gltf.path : opened.xml;
            if (!args.environment.empty()) gltf.setEnvironment(scene, Pale::pbr::loadEnvironment(args.environment), 1.f);
        } else {
            scene = loadSceneWithPointCloud(assetManager, args.scenePath, startupPointCloudPath);
        }

        Pale::DeviceSelector deviceSelector;
        sycl::queue queue = deviceSelector.getQueue();
        Pale::AssetAccessFromManager assetAccessor(assetManager);

        Pale::SceneBuild::BuildOptions buildOptions{};
        buildOptions.bvhMaxLeafPoints = preset["bvh_max_leaf_points"].as<uint32_t>(4u);
        if (buildOptions.bvhMaxLeafPoints == 0u) throw std::runtime_error("BVH leaves must hold at least one point");
        buildOptions.pointBvhUseBinnedSah = true;

        Pale::SceneBuild::BuildProducts buildProducts =
            Pale::SceneBuild::build(scene, assetAccessor, buildOptions);
        Pale::GPUSceneBuffers sceneGpu =
            Pale::SceneUpload::allocateAndUpload(buildProducts, queue);

        auto presetScenePath = args.scenePath;
        const auto viewBounds = [&](const std::filesystem::path& scenePath) {
            if ((gltf.meshOnly() || buildProducts.points.empty()) && !gltf.model.instances.empty()) return SceneBounds{gltf.center, gltf.radius};
            auto result = computeSceneBounds(buildProducts);
            if (scenePath == presetScenePath && preset["orbit_target"]) {
                const auto target = preset["orbit_target"].as<std::array<float, 3>>();
                result.center = {target[0], target[1], target[2]};
            }
            return result;
        };
        SceneBounds bounds = viewBounds(args.scenePath);
        OrbitFramingBounds sceneOrbitBounds = orbitModelBounds(buildProducts, bounds);
        OrbitCamera orbit = presetOrbitCamera(buildProducts, bounds, preset);
        if (!gltf.path.empty() && (gltf.meshOnly() || buildProducts.points.empty()) && !preset["orbit_eye"] && buildProducts.cameraGPUs.empty())
            orbit = fittedMeshOrbit(bounds, args.width, args.height);
        OrbitCamera initialOrbit = orbit;
        std::filesystem::path currentScenePath = args.scenePath;
        const auto surfelScenePath = [&] {
            return viewer::isGltf(currentScenePath) ? std::filesystem::path(PALE_DEFAULT_ASSET_DIR) / "EmptyScene/scene.xml"
                                                    : std::filesystem::absolute(currentScenePath);
        };
        const auto sceneTreeName = [&] {
            return currentScenePath == presetScenePath && preset["name"]
                ? preset["name"].as<std::string>() : currentScenePath.stem().string();
        };
        std::filesystem::path currentPointCloudPath = startupPointCloudPath;
        std::array<char, 1024> pointCloudPathBuffer{};
        copyPathToBuffer(currentPointCloudPath, pointCloudPathBuffer);
        std::string pointCloudStatus =
            "Loaded " + std::to_string(buildProducts.points.size()) + " surfels";
        viewer::OptimizationFolderAnchor optimizationFolderAnchor;
        bool latestOptimizationMode = false;
        std::filesystem::path latestOptimizationPointsDirectory;
        std::vector<PointCloudSnapshot> latestOptimizationSnapshots;
        std::size_t latestOptimizationSnapshotIndex = 0u;
        const auto clearOptimizationFolder = [&] {
            optimizationFolderAnchor.clear();
            latestOptimizationMode = false;
            latestOptimizationPointsDirectory.clear();
            latestOptimizationSnapshots.clear();
            latestOptimizationSnapshotIndex = 0u;
        };
        std::filesystem::path plyBrowserDirectory =
            currentPointCloudPath.has_parent_path() ? currentPointCloudPath.parent_path()
                                                    : std::filesystem::current_path();
        std::filesystem::path currentRuntimeMeshPath;
        std::array<char, 1024> meshPathBuffer{};
        copyPathToBuffer(gltf.path, meshPathBuffer);
        std::string meshStatus = "Drop a .glb, .gltf or triangle .ply into the viewport";
        std::filesystem::path requestedGltf, requestedExport, exportedCloud;
        bool loadPairedMesh = false;
        std::optional<Pale::pbr::Display> requestedMap;
        std::array<char, 1024> environmentPath{};
        copyPathToBuffer(args.environment, environmentPath);
        auto discoveredMesh = gltf.path.empty() ? viewer::pairedMesh(currentPointCloudPath) : gltf.path;
        auto lastMeshCheck = std::chrono::steady_clock::now();
        auto meshBrowserDirectory = discoveredMesh.empty() ? plyBrowserDirectory : discoveredMesh.parent_path();
        viewer::NativeFileDialog sceneBrowser;
        enum class SceneSelection { MeshFile, MeshFolder, PointCloud };
        auto sceneSelection = SceneSelection::MeshFile;
        const auto reportBrowserError = [&](const std::exception& error) {
            (sceneSelection == SceneSelection::PointCloud ? pointCloudStatus : meshStatus) = error.what();
            Pale::Log::PA_ERROR("Could not select scene: {}", error.what());
        };
        const auto browseScene = [&](SceneSelection selection) {
            if (sceneBrowser.active()) return;
            sceneSelection = selection;
            try {
                if (selection == SceneSelection::MeshFolder)
                    sceneBrowser.open(meshBrowserDirectory, "Open mesh folder");
                else if (selection == SceneSelection::PointCloud)
                    sceneBrowser.open(plyBrowserDirectory, "Open point cloud", "Point clouds | *.ply *.PLY");
                else
                    sceneBrowser.open(meshBrowserDirectory, "Open mesh file",
                                      "Mesh files | *.glb *.gltf *.ply *.GLB *.GLTF *.PLY");
            } catch (const std::exception& error) { reportBrowserError(error); }
        };
        viewer::DropState dropState{{}, args.image};
        viewer::ImageInspector imageInspector;
        bool showImageInspector = false;
        std::filesystem::path workingDirectory, workingSourceScene;
        uint64_t workingIteration = 0;
        bool hasWorkingSnapshot = false;
        auto workingView = viewer::TrainingView::Snapshot;
        auto modelReadOnly = [&]() { return training.hasRun() && !training.viewingEditableScene(); };
        auto useFileShortcuts = [&]() { return !training.hasRun() || training.view == viewer::TrainingView::SceneFiles; };
        std::optional<int> viewportCheckpointShortcut;

        uint32_t renderWidth = args.width;
        uint32_t renderHeight = args.height;
        const bool useDefaultRenderSize = args.width == 0 && args.height == 0;
        if (renderWidth == 0 || renderHeight == 0) {
            if (useDefaultRenderSize) {
                renderWidth = kDefaultViewportImageExtent;
                renderHeight = kDefaultViewportImageExtent;
            } else if (!buildProducts.cameraGPUs.empty()) {
                renderWidth = buildProducts.cameraGPUs.front().width;
                renderHeight = buildProducts.cameraGPUs.front().height;
            } else {
                renderWidth = args.width == 0 ? kDefaultViewportImageExtent : args.width;
                renderHeight = args.height == 0 ? kDefaultViewportImageExtent : args.height;
            }
        }

        Pale::PathTracerSettings settings = makeDefaultSettings();
        auto normalLossMode = Pale::NormalConsistencyMode::Pgsr;
        bool normalLossUseMeanDepth = false;
        float normalLossColorMaximum = 0.1f;
        const auto applyRunPreviewSettings = [&](const YAML::Node& config) {
            applyReconstructionLighting(settings, config);
            normalLossMode = viewer::reconstructionRendererSetting(config, "normal_consistency_mode")
                .as<std::string>("pgsr") == "2dgs" ? Pale::NormalConsistencyMode::TwoDgs : Pale::NormalConsistencyMode::Pgsr;
            normalLossUseMeanDepth =
                viewer::reconstructionRendererSetting(config, "normal_from_depth_use_mean_depth").as<bool>(false);
            settings.medianDepthThreshold =
                viewer::reconstructionRendererSetting(config, "median_depth_threshold").as<float>(0.5f);
        };
        const auto loadPointCloudShading = [&](const std::filesystem::path& cloud) {
            const auto directory = viewer::reconstructionDirectory(std::filesystem::absolute(cloud).parent_path());
            const auto config = viewer::readJson(viewer::findRunConfig(directory));
            settings.emitterResponse = Pale::spectrum::relativeResponse();
            settings.surfelBrdfKind = Pale::SurfelBrdfKind::Ggx;
            if (config.IsMap()) {
                applyRunPreviewSettings(config);
            }
        };
        if (!startupPointCloudPath.empty()) loadPointCloudShading(startupPointCloudPath);
        applyRenderPreset(settings, preset);
        if (args.sharedSlabs && !buildProducts.triangles.empty()) throw std::runtime_error("Shared slabs require a surfel scene");
        if (args.sharedSlabs) {
            settings.integratorKind = Pale::IntegratorKind::direct;
            settings.sharedHeightEnabled = true;
            settings.sharedHeightTwoSlabs = true;
            settings.sharedHeightShading = 2;
        }
        Pale::PathTracer tracer(queue, settings);
        int selectedSceneCameraIndex = 0;
        if (!args.cameraName.empty()) {
            const auto& cameras = buildProducts.cameraGPUs;
            auto it = std::find_if(cameras.begin(), cameras.end(), [&](const auto& c) { return args.cameraName == c.name; });
            if (it == cameras.end()) throw std::runtime_error("Camera not found: " + args.cameraName);
            selectedSceneCameraIndex = static_cast<int>(it - cameras.begin());
        }
        if (!args.renderPng.empty()) {
            if (!args.comparePng.empty() && !gltf.paired) throw std::runtime_error("No paired surfels found. Supply --pointcloud.");
            const auto fixedCamera = buildProducts.cameraGPUs.empty() ? orbit.makeGpuCamera(renderWidth, renderHeight)
                : buildProducts.cameraGPUs.at(selectedSceneCameraIndex);
            auto capture = createSensor(queue, fixedCamera);
            const auto captureFrame = [&](const std::filesystem::path& path) {
                buildProducts.cameraGPUs = {fixedCamera};
                tracer.setScene(sceneGpu, buildProducts);
                Pale::Log::PA_INFO("Rendering {} with camera {}, {} area lights, {} punctual lights, exposure {}",
                    path.string(), fixedCamera.name, buildProducts.lights.size(), buildProducts.pbrLights.size(), presetGain);
                std::vector<float> raw;
                if (args.denoiseCapture) {
                    if (!Pale::usesForwardPaths(settings.integratorKind) || settings.sharedHeightEnabled)
                        throw std::runtime_error("--denoise needs a path-tracing or hybrid preset");
                    viewer::ViewportPathFilm film(queue);
                    raw = renderDenoisedFrame(tracer, queue, capture, aaGrid, film);
                    Pale::Log::PA_INFO("OIDN {} denoised {} samples per pixel", film.backend(), settings.pathSamples);
                } else {
                    raw = renderDisplayFrame(tracer, queue, capture, aaGrid);
                }
                const viewer::DisplayTransform display{presetGain, 1.f, true, useBlenderAgx ? blenderAgx : nullptr};
                const auto png = viewer::straightAlphaScreenshot(raw, display);
                if (!Pale::Utils::savePNG(path, png, capture.width, capture.height))
                    throw std::runtime_error("Failed to save " + path.string());
            };
            try {
                captureFrame(args.renderPng);
                if (!args.comparePng.empty()) {
                    gltf.select(scene, GeometryView::Surfels);
                    buildProducts = Pale::SceneBuild::build(scene, assetAccessor, buildOptions);
                    Pale::SceneUpload::uploadOrReallocate(buildProducts, sceneGpu, queue);
                    clearSensor(queue, capture);
                    captureFrame(args.comparePng);
                }
            } catch (...) {
                destroySensor(queue, capture);
                Pale::SceneUpload::freeBuffers(sceneGpu, queue);
                throw;
            }
            destroySensor(queue, capture);
            Pale::SceneUpload::freeBuffers(sceneGpu, queue);
            return 0;
        }
        auto renderBuildProducts = std::make_shared<Pale::SceneBuild::BuildProducts>(buildProducts);
        renderBuildProducts->cameraGPUs.clear();
        Pale::SensorGPU sensor{};
        bool hasSensor = false;
        bool cameraDirty = true;
        bool tracerDirty = true;
        bool autoRender = true;
        bool renderRequested = true;
        CameraSource cameraSource = (preset["scene_camera"].as<bool>(!gltf.path.empty()) || !args.cameraName.empty()) && !buildProducts.cameraGPUs.empty()
            ? CameraSource::SceneXml : CameraSource::Viewport;
        bool walkNavigationActive = false;
        OrbitCamera orbitBeforeWalk = orbit;
        CameraSource cameraSourceBeforeWalk = cameraSource;
        float walkSpeed = 0.5f;
        double walkCursorX = 0.0;
        double walkCursorY = 0.0;
        bool forceRenderOpacity = false;
        bool showViewportGrid = preset["show_grid"].as<bool>(true);
        ImVec4 viewportBackgroundColor = kBlenderViewportBackground;
        ViewImageMode viewImageMode = ViewImageMode::Rendered;
        ViewImageMode viewBeforeTrainingMesh = ViewImageMode::Rendered;
        bool sharedHeightBeforeTrainingMesh = false;
        ScalarColorMap scalarColorMap = ScalarColorMap::Viridis;
        int densityGridSize = 64;
        float densityColorMaximum = 100.0f;
        bool densityLogScale = true;
        Pale::Mls::Options mlsPreviewOptions;
        std::shared_ptr<const viewer::QuadraticMlsView> mlsCache;
        float mlsColorMaximum = 0.05f;
        bool mlsLogColors = false;
        viewer::SurfaceOverlapSettings surfaceOverlapSettings;
        std::vector<viewer::SurfaceOverlapView> surfaceOverlapViews;
        bool surfaceOverlapScoresValid = false;
        std::vector<viewer::SurfaceOverlapScore> surfaceOverlapScores;
        std::vector<std::size_t> surfaceOverlapInstanceOffsets;
        constexpr int kMeanSlabMembersMetric = 0;
        constexpr int kSlabOverflowMetric = 1;
        int surfaceOverlapMetric = kMeanSlabMembersMetric;
        float surfaceOverlapColorMaximum = 4.0f;
        double surfaceOverlapComputeMs = 0.0;
        float surfaceOverlapPeak = 0.0f;
        std::size_t surfaceOverlapEligibleCount = 0u;
        // Training debug defaults mirror python/config.py (OptimizationConfig).
        constexpr float kPositionDefaultThreshold = viewer::defaults::positionThreshold;
        float positionWhatIfDisplayThreshold = kPositionDefaultThreshold;
        float positionWhatIfReferenceThreshold = 0.0f;
        std::filesystem::path positionWhatIfThresholdPointCloudPath;
        std::array<char, 2048> targetDatasetBuffer{};
        bool targetDatasetManual = false;
        int targetColorSpace = std::string(viewer::defaults::targetColorSpace) == "srgb" ? 1 : 0;
        bool transportDirty = true;
        bool transportUseSavedSettings = true;
        bool transportXray = true;
        float transportThreshold = viewer::defaults::transportMinScore;
        int transportSource = -1; // -1 training cameras; otherwise one saved camera
        int transportComponent = 0; // combined, camera, shadow
        std::vector<viewer::TransportCameraScores> transportViews;
        std::vector<double> transportScores;
        std::vector<std::size_t> transportAffected;
        std::string transportStatus = "Enable contribution scores to analyze the loaded scene cameras.";
        struct TransportMarker { glm::vec3 center; std::size_t primitive; int editableIndex; };
        std::vector<TransportMarker> transportMarkers;
        auto refreshTransportSelection = [&]() {
            transportScores = viewer::selectTransportScores(transportViews, transportSource, transportComponent);
            transportAffected.clear();
            for (std::size_t i = 0; i < transportScores.size(); ++i)
                if (!buildProducts.points[i].isEmissive() && transportScores[i] < transportThreshold)
                    transportAffected.push_back(i);
        };
        bool targetLossDirty = true;
        std::vector<viewer::ProjectedTargetLoss> targetLossViews;
        std::vector<std::size_t> targetLossInstanceOffsets;
        std::vector<float> targetLossMean, targetLossWorst;
        int targetLossCamera = -1; // -1: all target cameras
        int targetLossAggregation = 0;
        float targetLossColorMaximum = 0.01f;
        bool targetLossLogColors = true;
        double targetLossComputeMs = 0;
        std::string targetLossStatus = "Select Target RGB loss to compute the projection";
        int primitiveAgeColdAfterIterations = 1000;
        int selectedLightIndex = 0;
        bool showLightGizmo = true;
        bool showMeshGizmo = true;
        bool gizmosEnabled = true;
        bool showNavigationGizmo = true;
        viewer::NavigationGizmo navigationGizmo;
        int viewportTool = 1;
        bool showLightMarkers = true;
        bool showCameraGizmos = false;
        std::optional<int> pressedCameraMarker;
        viewer::ViewportClick viewportContextClick, geometryPickClick;
        enum class ViewportAction { Add, AddLight, Deselect, Delete, SelectCamera, ToggleCamera, CameraAtOrigin, CameraFromView,
                                    DeselectMesh, FrameMesh };
        struct ViewportEdit {
            ViewportAction action{};
            uint64_t revision = 0;
            int surfel = -1, camera = -1;
            Pale::CameraGPU view{};
            glm::vec3 focus{};
            std::optional<PickRay> ray;
            uint32_t mesh = UINT32_MAX;
        };
        std::optional<ViewportEdit> pendingViewportEdit;
        ViewportEdit contextTarget;
        uint64_t sceneRevision = 0, displayedRevision = 0;
        std::vector<viewer::CameraGizmo> displayedCameraGizmos;
        std::vector<Pale::CameraGPU> addedCameras;
        std::set<std::string> removedSensors, removedShapes;
        int displayedViewingCamera = -1, busySelectedCameraIndex = 0;
        bool openLightControls = false;
        bool openSurfelControls = false;
        std::vector<glm::vec3> lightLocalCenters;
        struct SurfelLightMarker { glm::vec3 worldCenter; int editorIndex; };
        std::vector<SurfelLightMarker> surfelLightMarkers;
        bool lightMarkersDirty = true;
        struct LightMarkerSelection {
            int areaIndex = -1;
            int surfelIndex = -1;
            bool operator==(const LightMarkerSelection&) const = default;
        };
        std::optional<LightMarkerSelection> pressedLightMarker;
        ImGuizmo::OPERATION objectGizmoOperation = ImGuizmo::TRANSLATE;
        ImGuizmo::MODE objectGizmoMode = ImGuizmo::WORLD;
        std::vector<glm::vec3> brightnessColors;
        int brightnessSurfel = -1;
        std::weak_ptr<Pale::PointAsset> brightnessAsset;
        int selectedSurfelEditorIndex = -1;
        bool showSurfelGizmo = true;
        ImGuizmo::OPERATION surfelGizmoOperation = ImGuizmo::TRANSLATE;
        ImGuizmo::MODE surfelGizmoMode = ImGuizmo::WORLD;
        bool viewportGizmoMouseCapture = false;
        bool viewportPickArmed = false;
        std::string surfelEditorStatus;
        float exposureEV = std::log2(presetGain);
        float gamma = 1.0f;
        bool useSrgbEncoding = true;
        double lastRenderMs = 0.0;
        std::vector<float> renderFrameTimeHistory;
        renderFrameTimeHistory.reserve(kFrameTimeHistoryCapacity);
        bool runAdjointEveryRender = false;
        bool runAdjointNextRender = false;
        int viewerAdjointSamplesPerPixel = 1;
        if (const auto option = preset["adjoint_quality_preset"]) {
            const auto name = option.as<std::string>();
            const auto& presets = viewer::kAdjointQualityPresets;
            const auto selected = std::find_if(presets.begin(), presets.end(),
                [&](const auto& quality) { return quality.key == name; });
            if (selected == presets.end()) throw std::runtime_error("Unknown adjoint quality preset: " + name);
            viewerAdjointSamplesPerPixel = selected->samples;
        }
        int viewerAdjointBounces = 1;
        bool viewerAdjointMatchPathDepth = true;
        viewer::AdjointTarget viewerAdjointTarget;
        int viewerAdjointProperty = 8;
        int viewerAdjointSeed = 42;
        float viewerAdjointColorMaximum = 1.0f;
        float viewerAdjointPeak = 0.0f;
        bool fitAdjointOnNextImage = true;
        bool revealAdjointControls = false;
        std::vector<float> viewerAdjointImage;
        bool viewerAdjointImageValid = false;
        constexpr const char* adjointProperties[] = {
            "Position X", "Position Y", "Position Z",
            "Local rotation X", "Local rotation Y", "Local rotation Z",
            "Scale U", "Scale V", "Opacity", "Albedo R", "Beta"};
        double lastViewerAdjointMs = 0.0;
        float lastViewerAdjointLoss = 0.0f;
        std::string viewerAdjointStatus = "Adjoint profiling is off";
        std::vector<uint8_t> renderPixels;
        RawFrame rawRenderPixels;
        struct FilteredFrame {
            RawFrame rgba;
            RawFrame input;
            uint64_t generation = 0;
            uint32_t samples = 0;
            double milliseconds = 0;
        };
        FilteredFrame filtered;
#ifdef PALE_VIEWER_OIDN
        bool viewportDenoise = preset["viewport_denoise"].as<bool>(true);
#else
        bool viewportDenoise = false;
#endif
        int denoiseStartSample = std::clamp(preset["denoise_start_sample"].as<int>(1), 1, 512);
        bool compareFilterInput = false, pathGuidesReady = false;
        uint64_t pathGeneration = 0, displayedPathGeneration = 0;
        uint64_t viewportDenoiseRevision = 0;
        std::string denoiseError;
        std::chrono::steady_clock::time_point lastDenoise{};
        viewer::ViewportPathFilm pathFilm(queue);
        const char* viewportDenoiserBackend = "Unavailable";
        bool liveViewportWork = false;
        viewer::IntegratorRenderQuality integratorQuality;
        viewer::DisplayTransform displayedTransform;
        std::vector<uint8_t> pixels;
        viewer::ViewportBackgroundCache viewportBackgroundCache;
        std::vector<uint8_t> screenshotPixels;
        std::string screenshotStatus;
        uint64_t screenshotSequence = 0;
        OrbitVideoSettings orbitVideoSettings;
        OrbitFramingBounds orbitVideoBounds = sceneOrbitBounds;
        bool orbitVideoRequested = false, orbitVideoActive = false;
        std::atomic<bool> cancelOrbitVideo{false};
        std::atomic<int> orbitVideoFrames{0};
        std::filesystem::path orbitVideoDirectory;
        std::string orbitVideoStatus;
        DebugDisplayBuffers debugDisplayBuffers;
        float terminalTargetAttenuation = 0.9f;
        OrbitCamera displayedOrbit = orbit;
        SceneBounds displayedBounds = bounds;
        CameraSource displayedCameraSource = cameraSource;
        Pale::CameraGPU displayedCamera = orbit.makeGpuCamera(renderWidth, renderHeight);
        uint32_t displayedRenderWidth = renderWidth;
        uint32_t displayedRenderHeight = renderHeight;
        struct PublishedPreviewState {
            std::vector<uint8_t> render,pixels,screenshot;
            RawFrame raw;
            std::vector<float> adjoint;
            bool adjointValid;
            float adjointPeak, adjointColorMaximum;
            bool adjointFitPending;
            DebugDisplayBuffers debug;
            viewer::DisplayTransform transform;
            OrbitCamera orbit;
            SceneBounds bounds;
            CameraSource source;
            Pale::CameraGPU camera;
            uint32_t width,height;
            uint64_t pathGeneration;
        };
        viewer::PreviewPublication<PublishedPreviewState> previewPublication;
        const auto restorePublishedPreview=[&](PublishedPreviewState prior) {
            renderPixels=std::move(prior.render);
            pixels=std::move(prior.pixels);screenshotPixels=std::move(prior.screenshot);
            rawRenderPixels=std::move(prior.raw);viewerAdjointImage=std::move(prior.adjoint);viewerAdjointImageValid=prior.adjointValid;
            viewerAdjointPeak = prior.adjointPeak;
            viewerAdjointColorMaximum = prior.adjointColorMaximum;
            fitAdjointOnNextImage = prior.adjointFitPending;
            debugDisplayBuffers=std::move(prior.debug);
            displayedTransform=prior.transform;displayedOrbit=prior.orbit;displayedBounds=prior.bounds;
            displayedCameraSource=prior.source;displayedCamera=prior.camera;
            displayedRenderWidth=prior.width;displayedRenderHeight=prior.height;
            displayedPathGeneration=prior.pathGeneration;
        };
        Texture2D texture;
        viewer::MeshSelectionMap displayedMeshes;
        const auto countMeshTrianglesInView = [&] {
            std::size_t count = 0;
            for (std::size_t i = 0; i < buildProducts.meshInstanceNames.size(); ++i) {
                if (buildProducts.meshInstanceNames[i].empty()) continue; // Area light
                count += buildProducts.meshRanges[buildProducts.instances[i].geometryIndex].triCount;
            }
            return count;
        };
        auto visibleMeshTriangles = countMeshTrianglesInView();
        const auto useSelectionMap = [&] { return visibleMeshTriangles != 0; };
        std::unordered_set<std::string> displayedMeshMaterials;
        Texture2D meshOutline;
        uint32_t outlinedInstance = UINT32_MAX;
        viewer::ImageInspector datasetReference;
        bool showDatasetReference = true;
        std::optional<DatasetReferenceRequest> pendingDatasetReference, resolvedDatasetReference;
        std::future<viewer::ImageInspector::Document> datasetReferenceWork;
        std::string datasetReferenceError;
        bool showTrainingProgress = true;
        bool showConsole = true;
        std::optional<viewer::ui::ReconstructionTab> requestedReconstructionTab;
        bool showSceneTree = true;
        std::optional<viewer::TrainingLaunch> launchTrainingRequested;
        viewer::ui::Inspector inspectorPage = openingStarter ? viewer::ui::Inspector::Engine : viewer::ui::Inspector::Reconstruction;
        viewer::SceneTree sceneTree;
        viewer::SceneItemKind sceneSelectionKind = viewer::SceneItemKind::Geometry;
        std::string selectedTreeEntity;
        const auto meshByName = [&](const std::string& name) -> Pale::Entity {
            if (!name.empty()) {
                for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each())
                    if (tag.tag == name) return Pale::Entity(id, scene.get());
            }
            return {};
        };
        const auto hasMeshMaterial = [](Pale::Entity entity) {
            if (!entity) return false;
            const auto& mesh = entity.getComponent<Pale::MeshComponent>();
            return (mesh.primitive && mesh.primitive->material) || entity.hasComponent<Pale::MaterialComponent>();
        };
        std::optional<std::string> requestedMeshMaterial;
        std::string centeredMesh, centerStatus;
        int selectedSurfelGroup = -1;
        glm::vec3 groupTranslation{0.f}, groupRotation{0.f};
        float groupScale = 1.f;
        std::vector<Pale::SurfelGroup> sceneTreeGroups;
        const auto selectedViewportSurfel = [&] {
            using Kind = viewer::SceneItemKind;
            if (sceneSelectionKind == Kind::Geometry || sceneSelectionKind == Kind::SurfelEmitter)
                return selectedSurfelEditorIndex;
            if (sceneSelectionKind == Kind::SurfelGroup && selectedSurfelGroup >= 0 &&
                static_cast<std::size_t>(selectedSurfelGroup) < sceneTreeGroups.size()) {
                const auto& group = sceneTreeGroups[selectedSurfelGroup];
                if (group.count == 1 && group.name == selectedTreeEntity) return static_cast<int>(group.first);
            }
            return -1;
        };
        bool sceneTreeDirty = true;
        bool sceneUploadPending = false;
        bool uploadTransformsOnly = false;
        viewer::CameraImageView cameraImageView;
        std::string cameraImageKey;
        viewer::InteractionPreview interactionPreview;
        using PreviewEdit = viewer::InteractionPreview::Edit;
        bool interactivePreview=false,lastPreviewInteractive=false;
        int movingPathBounces = 2, movingSurfelLayers = 2;
        uint32_t accumulatedPathSamples = 0;
        bool continuePathPreview = false;
        viewer::PreviewWork previewWork;
        viewer::PreviewRecovery previewRecovery;
        viewer::WorkProgressTimer previewWatchdog;
        // The worker publishes string literals so the UI can read the stage during a device call.
        std::atomic<const char*> previewStage{nullptr};
        const auto previewDiagnosticsLog=repositoryRoot/"output"/"viewer_diagnostics"/
            ("preview_"+std::to_string(std::chrono::system_clock::now().time_since_epoch().count())+".jsonl");
        std::function<void()> previewCompletion;
        std::function<void(std::function<void()>,std::function<void()>,const char*)> startPreviewJob;
        std::vector<viewer::SceneTreeGroup> cachedSceneGroups;
        uint64_t cachedTreeRevision = 0;
        std::optional<std::pair<viewer::SceneTreeItem, uint64_t>> queuedScenePick;
        std::string cachedSceneName,previewActivity;
        const bool previewUsesGpu = queue.get_device().is_gpu();
        std::filesystem::path previewJobScene,previewJobPointCloud;
        std::string previewJobView;
        OrbitCamera queuedOrbit=orbit;
        SceneBounds busyBounds=bounds;
        Pale::CameraGPU busyCamera=displayedCamera;
        CameraSource busyCameraSource=cameraSource;
        CameraSource busyNavigationSource=cameraSource;
        std::optional<Pale::CameraGPU> busySceneCamera;
        bool queuedOrbitChanged=false,queuedRefresh=false,followLaunchAfterPreview=false;
        bool busyHasWorkspace=false;
        std::filesystem::path loadedTrainingSceneRun;
        std::optional<ViewImageMode> queuedView;
        viewer::ViewportModeShortcuts viewportModeShortcuts;
        std::optional<viewer::TrainingView> queuedSceneSource;
        bool editLatestRequested=false,returnToEditsRequested=false;
        std::optional<CameraSource> queuedCameraSource;
        struct TrainingPreview {
            std::filesystem::path run;
            uint64_t iteration;
            uint64_t generation;
        };
        std::optional<TrainingPreview> pendingTrainingPreview, displayedTrainingPreview;
        std::optional<bool> queuedWalkFinish;
        uint32_t busyPointCount=0;
        double busyRenderMs=0;
        std::vector<std::string> busyCameraNames;
        std::string busySelectionName;
        glm::vec3 busySelectionPosition{},busySelectionColor{};
        bool busyHasSelection=false, busyHasMeshMaterial=false, queuedSelectionChanged=false;
        viewer::SceneItemKind busySelectionKind=viewer::SceneItemKind::Geometry;
        int busySelectionIndex=-1;
        glm::vec3 busySelectionRotation{},busySelectionScale{1},busyLightCenter{};
        glm::mat4 busyPointCloudTransform{1};
        float busySelectionPower=0;
        struct DisplayedLightMarker {
            glm::vec3 center;
            LightMarkerSelection selection;
            std::string name;
            std::size_t count = 1;
        };
        std::vector<DisplayedLightMarker> displayedLightMarkers;
        std::filesystem::path displayedOverlayPointCloud,displayedOverlayScene;
        viewer::LivePacketLeaseCache livePacketLeases;
        std::shared_ptr<const viewer::LivePacketLease> loadedLivePacket,displayedLivePacket;
        viewer::ViewportOverlayCache displayedSelectedHandles;
        bool busyOverlayMatchesScene=false;
        int busySelectedLightIndex=0;
        std::optional<std::pair<LightMarkerSelection,std::filesystem::path>> queuedLightMarkerPick;
        struct InspectorBodyCache {
            viewer::ViewportOverlayCache geometry;
            ImVec2 position{},size{};float scroll=0,contentHeight=0;
            std::string key;bool valid=false;
        };
        std::array<InspectorBodyCache, static_cast<size_t>(viewer::ui::Inspector::Count)> inspectorBodies;
        viewer::InspectorInputHandoff inspectorInput;
        bool holdPreviewForInspector=false;
        bool inspectorEditActive = false;
        int inspectorHandoffFrames=0;
        viewer::EmitterHierarchy emitterHierarchy;
        const auto& sceneTreeEmitterIndices = emitterHierarchy.emitters;
        std::size_t sceneTreeSurfelCount = 0;
        bool showProfilingWindow = false;
        bool timerProfilingEnabled = true;
        bool gpuCounterProfilingEnabled = false;
        bool dockLayoutInitialized = false;
        Pale::RenderProfilingCounters lastProfilingCounters{};
        std::vector<Pale::ScopedTimerRecord> lastTimerRecords;
        Pale::GPUSceneBuffers busyProfilingScene{};
        Pale::RenderProfilingCounters busyProfilingCounters{};
        std::vector<Pale::ScopedTimerRecord> busyTimerRecords;
        std::vector<float> busyFrameTimes;
        bool busyTimerProfilingEnabled=true,busyGpuCounterProfilingEnabled=false,queuedProfilingSettings=false;
        Pale::RenderProfilingCounters* deviceProfilingCounters =
            sycl::malloc_device<Pale::RenderProfilingCounters>(1, queue);
        if (deviceProfilingCounters == nullptr) {
            throw std::runtime_error("Failed to allocate render profiling counters");
        }
        queue.memset(deviceProfilingCounters, 0, sizeof(Pale::RenderProfilingCounters)).wait();
        Pale::PointGradients viewerAdjointGradients{};
        Pale::DebugImages viewerAdjointDebugImages{};

        if (!glfwInit()) {
            throw std::runtime_error("Failed to initialize GLFW");
        }
#if GLFW_VERSION_MAJOR > 3 || (GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 4)
        Pale::Log::PA_INFO("Viewer window backend: {}",
            glfwGetPlatform() == GLFW_PLATFORM_WAYLAND ? "Wayland" :
            glfwGetPlatform() == GLFW_PLATFORM_X11 ? "X11" : "other");
#else
        // GLFW before 3.4 exposes build information instead of a platform query.
        Pale::Log::PA_INFO("Viewer GLFW build: {}", glfwGetVersionString());
#endif

        const char* glslVersion = "#version 130";
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
        const auto initialWindowSize = useDefaultRenderSize
            ? std::array{1600, 900}
            : initialViewerWindowSize(renderWidth, renderHeight);
        GLFWwindow* window = glfwCreateWindow(
            initialWindowSize[0],
            initialWindowSize[1],
            viewer::ui::appName,
            nullptr,
            nullptr);
        if (!window) {
            glfwTerminate();
            throw std::runtime_error("Failed to create GLFW window");
        }
        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);
        glfwSetWindowUserPointer(window, &dropState);
        glfwSetDropCallback(window, glfwDropCallback);
        glfwSetWindowCloseCallback(window, [](GLFWwindow*) {
            Pale::Log::PA_WARN("Viewer received a window-system close request (user close or display disconnect)");
        });

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        viewer::ui::applyStyle();
        viewer::ui::loadFont();
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init(glslVersion);

        Texture2D starterPreview;
        if (openingStarter && !args.sharedSlabs) {
            const auto path = args.renderPreset.parent_path() / "preview.png";
            int width = 0, height = 0, channels = 0;
            std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
                stbi_load(path.string().c_str(), &width, &height, &channels, 4), stbi_image_free);
            if (rgba)
                starterPreview.update(std::vector<uint8_t>(rgba.get(), rgba.get() + std::size_t(width)*height*4), width, height);
        }
        const auto drawStarterPreview = [&](const viewer::ViewportCanvas& canvas) {
            const auto image = viewer::viewportImagePlacement(canvas, true, cameraImageView, starterPreview.width, starterPreview.height);
            const ImVec2 end(image.min.x + image.size.x, image.min.y + image.size.y);
            auto* draw = ImGui::GetWindowDrawList();
            draw->PushClipRect(canvas.min, ImVec2(canvas.min.x + canvas.size.x, canvas.min.y + canvas.size.y), true);
            draw->AddImage(toImTextureId(starterPreview.id), image.min, end);
            draw->AddText(ImVec2(image.min.x+12, image.min.y+10), IM_COL32(240,240,240,255), "Starter preview · preparing live render");
            draw->PopClipRect();
        };

        bool workspaceEdited = false;
        viewer::EditHistory history;
        // The loader may run on the preview worker. Only the UI thread touches
        // history, and only consumes this flag once it owns the scene again.
        bool historyResetPending = false;
        const auto syncHistory = [&] {
            if (std::exchange(historyResetPending, false)) history.clear();
        };
        bool sceneRebuildPending = false;
        std::string meshTransformPending;
        const auto requestSceneRebuild = [&](const std::string& movedMesh = {}) {
            // Coalesce drags, falling back to a full build for mixed edits.
            if (!sceneRebuildPending) meshTransformPending = movedMesh;
            else if (meshTransformPending != movedMesh) meshTransformPending.clear();
            sceneRebuildPending = true;
            renderRequested = true;
        };
        const auto updateMeshTransform = [&] {
            auto entity = meshByName(meshTransformPending);
            if (!entity) return false;
            const auto& mesh = entity.getComponent<Pale::MeshComponent>();
            auto world = entity.getComponent<Pale::TransformComponent>().getTransform();
            world *= mesh.primitiveTransform;
            Pale::Transform transform{};
            transform.objectToWorld = Pale::glm2sycl(world);
            transform.worldToObject = Pale::glm2sycl(glm::inverse(world));
            if (!Pale::SceneBuild::updateMeshTransform(buildProducts, buildOptions, meshTransformPending, transform))
                return false;
            renderBuildProducts->transforms = buildProducts.transforms;
            renderBuildProducts->topLevelNodes = buildProducts.topLevelNodes;
            renderBuildProducts->diffuseSurfaceArea = buildProducts.diffuseSurfaceArea;
            return true;
        };
        auto rebuildSceneGpu = [&](Pale::SceneBuild::BuildProducts* prepared = nullptr, bool transformOnly = false) {
            ++sceneRevision;
            pressedCameraMarker.reset();
            if (!transformOnly) {
                sceneTreeDirty = true;
                lightLocalCenters.clear();
                surfelLightMarkers.clear();
                lightMarkersDirty = true;
            }
            pressedLightMarker.reset();
            transportDirty = true;
            transportViews.clear();
            transportScores.clear();
            transportAffected.clear();
            transportMarkers.clear();
            targetLossDirty = true;
            surfaceOverlapScoresValid = false;
            debugDisplayBuffers.surfaceOverlapValid = false;
            debugDisplayBuffers.quadraticMls.reset();
            if (!transformOnly) mlsCache.reset();
            if (!transformOnly) {
                buildProducts = prepared ? std::move(*prepared) : Pale::SceneBuild::build(scene, assetAccessor, buildOptions);
                visibleMeshTriangles = countMeshTrianglesInView();
                if (!visibleMeshTriangles && Pale::pbr::requiresMesh(settings.meshDisplay))
                    settings.meshDisplay = Pale::pbr::Display::Rendered;
                renderBuildProducts = std::make_shared<Pale::SceneBuild::BuildProducts>(buildProducts);
                renderBuildProducts->cameraGPUs.clear();
            }
            // The preview worker owns GPU uploads. A full upload always takes precedence.
            uploadTransformsOnly = transformOnly && (!sceneUploadPending || uploadTransformsOnly);
            sceneUploadPending = true;
            meshTransformPending.clear();
            bounds = viewBounds(currentScenePath);
            sceneOrbitBounds = orbitModelBounds(buildProducts, bounds);
            orbit.farClip = std::max(1000.0f, bounds.radius * 20.0f);
            tracerDirty = true;
            renderRequested = true;
            sceneRebuildPending = false;
        };

        auto replacePointCloud = [&](const std::filesystem::path& requestedPath, bool keepLatestOptimizationMode = false,
                                     bool sameTrainingRun = false) -> bool {
            if (requestedPath.empty()) {
                pointCloudStatus = "No PLY path selected";
                return false;
            }
            if (!isPlyPath(requestedPath)) {
                pointCloudStatus = "Selected file is not a .ply file";
                return false;
            }

            std::error_code error;
            if (!std::filesystem::exists(requestedPath, error) || error) {
                pointCloudStatus = "PLY file does not exist: " + requestedPath.string();
                return false;
            }

            PlyFileSnapshot validatedSnapshot{};
            std::string readinessFailure;
            if (!validatePlyReadyForLoad(requestedPath, validatedSnapshot, readinessFailure)) {
                pointCloudStatus =
                    "PLY is not ready yet (" + readinessFailure + "): " + requestedPath.string();
                return false;
            }

            Pale::AssetHandle pointCloudAssetHandle{};
            Pale::AssetPtr<Pale::PointAsset> pointCloudAsset;
            try {
                pointCloudAssetHandle =
                    importPathAsType(assetManager.registry(), requestedPath, Pale::AssetType::PointCloud);
                assetManager.invalidate(pointCloudAssetHandle);
                pointCloudAsset = assetAccessor.getPointCloud(pointCloudAssetHandle);
            } catch (const std::exception& exception) {
                pointCloudStatus =
                    "Failed to load PLY without replacing the current scene: " +
                    std::string(exception.what());
                return false;
            }
            if (!pointCloudAsset) {
                pointCloudStatus = "Failed to load PLY: " + requestedPath.string();
                return false;
            }

            const std::optional<PlyFileSnapshot> loadedSnapshot = readPlyFileSnapshot(requestedPath);
            if (!loadedSnapshot || !samePlyFileSnapshot(validatedSnapshot, *loadedSnapshot)) {
                assetManager.invalidate(pointCloudAssetHandle);
                pointCloudStatus =
                    "PLY changed while it was loading; kept the current scene. Try again: " +
                    requestedPath.string();
                return false;
            }

            const std::size_t surfelCount = countSurfels(*pointCloudAsset);
            if (surfelCount == 0) {
                pointCloudStatus = "PLY contained no surfels: " + requestedPath.string();
                return false;
            }
            if(selectedSurfelEditorIndex>=0&&static_cast<std::size_t>(selectedSurfelEditorIndex)>=surfelCount)selectedSurfelEditorIndex=-1;

            historyResetPending = true;
            // A manually opened cloud can augment a standalone model. A checkpoint
            // change must still release its previous reconstruction and lights.
            const bool keepModel = !keepLatestOptimizationMode && viewer::isGltf(gltf.path) &&
                                   !gltf.model.paleExport && !gltf.beforeTrainingMesh;
            const bool keepCloudVisibility = sameTrainingRun && gltf.path.empty();
            if (keepModel) gltf.paired = true;
            else gltf.detach(scene);
            discoveredMesh = keepModel ? gltf.path : viewer::pairedMesh(requestedPath);
            std::vector<Pale::Entity> pointCloudEntities;
            const auto previousPointCloudHandle=firstPointCloudHandle(scene);
            bool showCloud = true;
            for (auto [entityHandle, pointCloudComponent] :
                 scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) {
                if (keepCloudVisibility && !pointCloudComponent.emittersOnly) showCloud = pointCloudComponent.visible;
                pointCloudEntities.emplace_back(entityHandle, scene.get());
            }
            for (Pale::Entity entity : pointCloudEntities) {
                scene->destroyEntity(entity);
            }

            Pale::Entity pointCloudEntity = scene->createEntity("RealtimePointCloud");
            auto& replacement = pointCloudEntity.addComponent<Pale::PointCloudComponent>();
            replacement.pointCloudID = pointCloudAssetHandle;
            replacement.visible = showCloud;

            rebuildSceneGpu();
            // Live generations have distinct immutable paths. Do not let the
            // asset LRU retain hundreds of full historical point-cloud arrays.
            if(previousPointCloudHandle && *previousPointCloudHandle!=pointCloudAssetHandle)
                assetManager.invalidate(*previousPointCloudHandle);
            currentPointCloudPath = requestedPath;
            copyPathToBuffer(currentPointCloudPath, pointCloudPathBuffer);
            if (currentPointCloudPath.has_parent_path()) {
                plyBrowserDirectory = currentPointCloudPath.parent_path();
            }

            pointCloudStatus = "Loaded " + std::to_string(surfelCount) + " surfels";
            cameraDirty = true;
            if (!keepLatestOptimizationMode) {
                loadPointCloudShading(requestedPath);
                clearOptimizationFolder();
            }
            return true;
        };

        auto replaceSceneAndPointCloud = [&](
            const std::filesystem::path& requestedScenePath,
            const std::filesystem::path& requestedPointCloudPath,
            bool keepLatestOptimizationMode = false, const YAML::Node* replacementPreset = nullptr) -> bool {
            if (requestedScenePath.empty()) {
                pointCloudStatus = "No scene XML path selected";
                return false;
            }
            if (requestedPointCloudPath.empty()) {
                pointCloudStatus = "No PLY path selected";
                return false;
            }
            if (!isPlyPath(requestedPointCloudPath)) {
                pointCloudStatus = "Selected file is not a .ply file";
                return false;
            }

            std::error_code error;
            if (!std::filesystem::is_regular_file(requestedScenePath, error) || error) {
                pointCloudStatus = "Scene XML does not exist: " + requestedScenePath.string();
                return false;
            }
            error.clear();
            if (!std::filesystem::exists(requestedPointCloudPath, error) || error) {
                pointCloudStatus = "PLY file does not exist: " + requestedPointCloudPath.string();
                return false;
            }

            std::shared_ptr<Pale::Scene> nextScene;
            try {
                nextScene = loadSceneWithPointCloud(assetManager, requestedScenePath, requestedPointCloudPath);
            } catch (const std::exception& exception) {
                pointCloudStatus = "Failed to load optimization scene: " + std::string(exception.what());
                return false;
            }

            OrbitCamera preservedOrbit = orbit;
            CameraSource preservedCameraSource = cameraSource;
            if (cameraSource == CameraSource::SceneXml && !buildProducts.cameraGPUs.empty()) {
                const int cameraIndex = std::clamp(
                    selectedSceneCameraIndex,
                    0,
                    static_cast<int>(buildProducts.cameraGPUs.size() - 1u));
                preservedOrbit = makeOrbitCameraFromSceneCamera(
                    buildProducts.cameraGPUs[static_cast<std::size_t>(cameraIndex)],
                    bounds,
                    orbit);
                preservedCameraSource = CameraSource::Viewport;
            }

            const auto previousPointCloudHandle=firstPointCloudHandle(scene);
            historyResetPending = true;
            scene = std::move(nextScene);
            gltf = {};
            discoveredMesh = viewer::pairedMesh(requestedPointCloudPath);
            currentScenePath = requestedScenePath;
            addedCameras.clear();
            removedSensors.clear();
            removedShapes.clear();
            workspaceEdited = false;
            if (replacementPreset) {
                preset = *replacementPreset;
                presetScenePath = currentScenePath;
                buildOptions.bvhMaxLeafPoints = preset["bvh_max_leaf_points"].as<uint32_t>(4);
                buildOptions.pointBvhUseBinnedSah = true;
            }
            currentPointCloudPath = requestedPointCloudPath;
            copyPathToBuffer(currentPointCloudPath, pointCloudPathBuffer);
            if (currentPointCloudPath.has_parent_path()) {
                plyBrowserDirectory = currentPointCloudPath.parent_path();
            }

            selectedSceneCameraIndex = 0;
            selectedLightIndex = 0;
            selectedSurfelEditorIndex = -1;
            surfelEditorStatus.clear();
            rebuildSceneGpu();
            if(previousPointCloudHandle && previousPointCloudHandle!=firstPointCloudHandle(scene))
                assetManager.invalidate(*previousPointCloudHandle);
            initialOrbit = makeInitialOrbitCamera(buildProducts, bounds);
            orbit = preservedOrbit;
            orbit.farClip = std::max(orbit.farClip, std::max(1000.0f, bounds.radius * 20.0f));
            cameraSource = preservedCameraSource;
            cameraDirty = true;

            if (!keepLatestOptimizationMode) clearOptimizationFolder();

            pointCloudStatus =
                "Loaded optimization scene " + currentScenePath.filename().string() +
                " with " + std::to_string(buildProducts.points.size()) + " surfels";
            return true;
        };

        auto replaceOptimizationPointCloud = [&](
            const std::filesystem::path& requestedPath,
            bool keepLatestOptimizationMode = false) -> bool {
            if (const std::optional<std::filesystem::path> optimizationScenePath =
                    sceneXmlForOptimizationPointCloud(requestedPath)) {
                return replaceSceneAndPointCloud(*optimizationScenePath, requestedPath, keepLatestOptimizationMode);
            }

            const bool loaded = replacePointCloud(requestedPath, keepLatestOptimizationMode);
            if (loaded) {
                pointCloudStatus += "; no scene.xml found beside optimization run";
            }
            return loaded;
        };

        std::weak_ptr<Pale::PointAsset> materialControlAsset;
        float globalSurfelRoughness = Pale::kDefaultSurfelRoughness;
        float globalSurfelMetalness = Pale::kDefaultSurfelMetalness;
        bool snapshotEditPending=false;
        auto beginSnapshotEdit=[&] {
            workspaceEdited = true;
            const bool emitter=sceneSelectionKind==viewer::SceneItemKind::Emitter||sceneSelectionKind==viewer::SceneItemKind::SurfelEmitter;
            interactionPreview.record(emitter ? PreviewEdit::Emitter : PreviewEdit::Surfel);
            followLaunchAfterPreview=false;
            if(!modelReadOnly())return;
            training.view=viewer::TrainingView::Snapshot;
            displayedTrainingPreview.reset();
            workingDirectory.clear();workingSourceScene=std::filesystem::absolute(currentScenePath);
            workingIteration=training.viewedIteration;hasWorkingSnapshot=false;snapshotEditPending=true;
            training.message="Editing a private copy of iteration "+std::to_string(workingIteration);
        };
        using Change = viewer::EditHistory::Change;
        enum class EditScope { Snapshot, Local };
        constexpr ImGuiID gizmoGesture = ~ImGuiID{0};
        const auto recordEdit = [&](const char* label, const std::function<Change()>& capture,
                                    EditScope scope = EditScope::Snapshot, ImGuiID gesture = 0, std::size_t bytes = 0) {
            syncHistory();
            history.record(label, [&] {
                auto selection = viewer::rememberValues(sceneSelectionKind, selectedTreeEntity,
                    selectedSurfelEditorIndex, selectedSurfelGroup, selectedLightIndex);
                return [&, change = capture(), selection = std::move(selection), scope]() mutable {
                    change();
                    selection();
                    if (scope == EditScope::Snapshot) workspaceEdited = true;
                };
            }, gesture, bytes);
            if (scope == EditScope::Snapshot) beginSnapshotEdit();
        };
        // Account for large operations without traversing the asset on each
        // frame. A vertex with every optional attribute takes about 110 bytes.
        constexpr std::size_t surfelBytes = 112;
        const auto recordSurfels = [&](const char* label, const std::shared_ptr<Pale::PointAsset>& cloud,
                                       Pale::PointGeometry& geometry, viewer::SurfelEditRange range, ImGuiID gesture) {
            recordEdit(label, [&] { return viewer::rememberSurfels(cloud, geometry, range); },
                       EditScope::Snapshot, gesture, range.count * surfelBytes);
        };
        const auto recordPose = [&](Pale::Entity entity, ImGuiID gesture, const char* label = "Transform mesh") {
            recordEdit(label, [&] { return viewer::rememberPose(gltf, entity); }, EditScope::Local, gesture);
        };
        const auto recordLight = [&](Pale::Entity light, ImGuiID gesture) {
            recordEdit("Edit area light", [&] {
                const auto material = light.hasComponent<Pale::MaterialComponent>()
                    ? assetManager.get<Pale::Material>(light.getComponent<Pale::MaterialComponent>().materialID) : nullptr;
                return viewer::rememberAreaLight(light, material);
            }, EditScope::Snapshot, gesture);
        };
        const auto recordCameras = [&](const char* label) {
            recordEdit(label, [&] {
                auto metadata = viewer::rememberValues(addedCameras, removedSensors, selectedSceneCameraIndex, cameraSource);
                return [cameras = viewer::rememberCameras(*scene), metadata = std::move(metadata)]() mutable {
                    cameras();
                    metadata();
                };
            }, EditScope::Snapshot);
        };
        const auto recordRemoval = [&](const char* label, const std::vector<Pale::Entity>& meshes,
                                       const std::shared_ptr<Pale::PointAsset>& cloud = nullptr, bool clear = false) {
            recordEdit(label, [&] {
                Change runtime;
                if (std::any_of(meshes.begin(), meshes.end(), [](auto entity) {
                        return entityName(entity).starts_with("RuntimeMesh: ");
                    })) {
                    runtime = viewer::rememberValues(currentRuntimeMeshPath, meshPathBuffer, meshStatus);
                }
                std::vector<Pale::PointGeometry> blocks;
                if (cloud) {
                    if (clear) blocks.swap(cloud->points);
                    else blocks = cloud->points;
                }
                return [&, cloud, blocks = std::move(blocks), runtime = std::move(runtime), shapes = removedShapes,
                        entities = viewer::rememberRemovedMeshes(gltf, meshes)]() mutable {
                    if (cloud) cloud->points.swap(blocks);
                    shapes.swap(removedShapes);
                    entities();
                    if (runtime) runtime();
                };
            }, EditScope::Snapshot, 0, cloud ? countSurfels(*cloud) * surfelBytes : 0);
        };
        const auto applyHistory = [&] {
            syncHistory();
            if (!history.apply()) return;
            // Drop transient input and cached editor values referring to the
            // previous topology. Rebuild once even for a multi-step jump.
            queuedScenePick.reset();
            queuedLightMarkerPick.reset();
            openLightControls = openSurfelControls = false;
            centeredMesh.clear();
            brightnessSurfel = -1;
            brightnessColors.clear();
            materialControlAsset.reset();
            surfelEditorStatus.clear();
            groupTranslation = groupRotation = glm::vec3(0);
            groupScale = 1.f;
            rebuildSceneGpu();
            if (sceneSelectionKind == viewer::SceneItemKind::Emitter) {
                const auto lights = collectAreaLights(scene);
                for (std::size_t i = 0; i < lights.size(); ++i)
                    if (entityName(lights[i]) == selectedTreeEntity) selectedLightIndex = static_cast<int>(i);
            }
            if (static_cast<std::size_t>(selectedSceneCameraIndex) >= buildProducts.cameraGPUs.size()) {
                cameraSource = CameraSource::Viewport;
                selectedSceneCameraIndex = 0;
            }
            cameraDirty = true;
            previewRecovery.manualRetry();
        };
        const auto addSurfel = [&](glm::vec3 worldPosition, float worldRadius, bool emits = false) {
            const auto handle = firstPointCloudHandle(scene);
            const auto cloud = handle ? assetAccessor.getPointCloud(*handle) : nullptr;
            if (!cloud) return;
            recordEdit(emits ? "Add light" : "Add surfel", [&] { return viewer::rememberSurfelAppend(cloud); });
            sceneSelectionKind = emits ? viewer::SceneItemKind::SurfelEmitter : viewer::SceneItemKind::Geometry;
            selectedSurfelEditorIndex = static_cast<int>(countSurfels(*cloud));
            if (cloud->points.empty()) cloud->points.emplace_back();
            auto& pointGeometry = cloud->points.back();
            const auto previousBlockCount = pointGeometry.positions.size();
            auto entity = firstPointCloudEntity(scene);
            const auto localFromWorld = glm::inverse(entity.getComponent<Pale::TransformComponent>().getTransform());
            pointGeometry.positions.push_back(glm::vec3(localFromWorld * glm::vec4(worldPosition,1.f)));
            // Express the world XY tangent plane in point-cloud coordinates.
            auto orientation = extractRotationQuaternion(localFromWorld);
            // A half turn around tangent U points the emitter normal down world Z.
            if (emits) orientation *= glm::quat(0.f, 1.f, 0.f, 0.f);
            pointGeometry.quat.push_back(orientation);
            pointGeometry.scales.emplace_back(worldRadius*glm::length(glm::vec3(localFromWorld[0])),
                                               worldRadius*glm::length(glm::vec3(localFromWorld[1])));
            pointGeometry.albedos.emplace_back(0.8f, 0.8f, 0.8f);
            pointGeometry.roughnesses.resize(previousBlockCount, Pale::kDefaultSurfelRoughness);
            pointGeometry.metalnesses.resize(previousBlockCount, Pale::kDefaultSurfelMetalness);
            const float roughness = previousBlockCount
                ? pointGeometry.roughnesses.front() : Pale::kDefaultSurfelRoughness;
            const float metalness = previousBlockCount
                ? pointGeometry.metalnesses.front() : Pale::kDefaultSurfelMetalness;
            pointGeometry.roughnesses.push_back(roughness);
            pointGeometry.metalnesses.push_back(metalness);
            if (!pointGeometry.transmissions.empty()) pointGeometry.transmissions.push_back(0.f);
            if (!pointGeometry.diffuseTransmissions.empty()) pointGeometry.diffuseTransmissions.push_back(0.f);
            if (!pointGeometry.indicesOfRefraction.empty()) pointGeometry.indicesOfRefraction.push_back(1.5f);
            pointGeometry.opacities.push_back(1.0f);
            pointGeometry.betas.push_back(emits ? -100.0f : -1.0f);
            const float power = emits ? 100.0f : 0.0f;
            pointGeometry.powers.push_back(power);
            pointGeometry.emission.emplace_back(power);

            const auto appendOptionalMetadata =
                [previousBlockCount]<typename T>(std::vector<T>& values, T defaultValue) {
                    if (!values.empty()) {
                        values.resize(previousBlockCount, defaultValue);
                        values.push_back(defaultValue);
                    }
                };
            appendOptionalMetadata(pointGeometry.densificationOrigins, std::uint8_t{0u});
            appendOptionalMetadata(pointGeometry.hidden, std::uint8_t{0u});
            appendOptionalMetadata(pointGeometry.emissionConeDegrees, 180.f);
            appendOptionalMetadata(pointGeometry.primitiveAges, std::uint32_t{0u});
            appendOptionalMetadata(pointGeometry.densificationPositionSignals, 0.0f);
            appendOptionalMetadata(
                pointGeometry.densificationPositionSampleCounts,
                std::uint32_t{0u});
            appendOptionalMetadata(pointGeometry.densificationPositionThresholds, 0.0f);

            surfelEditorStatus = (emits ? "Added light " : "Added surfel ") + std::to_string(selectedSurfelEditorIndex);
            selectedTreeEntity = emits ? surfelEmitterName(sceneTreeGroups, selectedSurfelEditorIndex) : "Surfels";
            selectedSurfelGroup = -1;
            openSurfelControls = !emits;
            openLightControls = emits;
            inspectorPage = viewer::ui::Inspector::Selection;
            requestSceneRebuild();
        };
        const auto deselectSurfel = [&] {
            selectedSurfelEditorIndex = -1;
            surfelEditorStatus.clear();
            if (sceneSelectionKind == viewer::SceneItemKind::Geometry || sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter ||
                sceneSelectionKind == viewer::SceneItemKind::SurfelGroup) {
                sceneSelectionKind = viewer::SceneItemKind::Geometry;
                selectedTreeEntity.clear();
                selectedSurfelGroup = -1;
                openLightControls = openSurfelControls = false;
            }
        };
        const auto clearDeletedSelection = [&] {
            selectedSurfelGroup = selectedSurfelEditorIndex = brightnessSurfel = -1;
            selectedTreeEntity.clear();
            openLightControls = openSurfelControls = false;
            sceneSelectionKind = viewer::SceneItemKind::Geometry;
            queuedScenePick.reset();
            queuedLightMarkerPick.reset();
        };
        const auto deleteSurfel = [&](int editorIndex) {
            const auto handle = firstPointCloudHandle(scene);
            const auto cloud = handle ? assetAccessor.getPointCloud(*handle) : nullptr;
            const auto point = cloud ? resolveEditableSurfel(*cloud, editorIndex) : std::nullopt;
            if (!point) return;
            recordEdit("Delete surfel", [&] {
                return viewer::rememberSurfelErase(cloud, *point->pointGeometry, {point->localIndex, 1});
            });
            eraseSurfels(*point->pointGeometry, [&](std::size_t i) { return i == point->localIndex; });
            clearDeletedSelection();
            openSurfelControls = true;
            surfelEditorStatus = "Deleted surfel " + std::to_string(editorIndex);
            requestSceneRebuild();
        };
        const auto writeMeshPose = [](YAML::Node& item, const Pale::MeshComponent& mesh, const Pale::TransformComponent& pose) {
            // External renderers consume the full translation. Keep the local
            // offset separately so the editor can restore its pivot as well.
            const auto offset = glm::vec3(mesh.primitiveTransform[3]);
            const auto translation = glm::vec3(pose.getTransform() * mesh.primitiveTransform[3]);
            for (int axis = 0; axis < 3; ++axis) {
                item["translation"].push_back(viewer::jsonNumber(translation[axis]));
                item["scale"].push_back(viewer::jsonNumber(pose.scale[axis]));
                if (offset != glm::vec3(0)) item["mesh_offset"].push_back(viewer::jsonNumber(offset[axis]));
            }
            for (float value : {pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w})
                item["rotation_xyzw"].push_back(viewer::jsonNumber(value));
        };
        auto saveWorkingSnapshot = [&]() -> bool {
            if (modelReadOnly()) return hasWorkingSnapshot;
            const auto handle = firstPointCloudHandle(scene);
            const auto points = handle ? assetAccessor.getPointCloud(*handle) : nullptr;
            if (!points) { training.message = "No editable point cloud to save"; return false; }
            try {
                if (workingDirectory.empty()) workingDirectory = viewer::reserveDirectory(repositoryRoot / "output/viewer_snapshots", "snapshot_");
                if (workingSourceScene.empty() || training.view == viewer::TrainingView::SceneFiles)
                    workingSourceScene = surfelScenePath();
                std::string failure;
                bool written=false;
                viewer::runWithEventPump([&] { written=writePointCloudPly(*points, workingDirectory / "points.ply", failure); },[] { glfwPollEvents(); });
                if (!written) throw std::runtime_error(failure);
                YAML::Node state;
                auto snapshotScene = workingSourceScene;
                if (!addedCameras.empty() || !removedSensors.empty() || !removedShapes.empty()) {
                    snapshotScene = workingDirectory / "scene.xml";
                    viewer::writeEditedScene(workingSourceScene, assetsDirectory, snapshotScene, addedCameras, removedSensors, removedShapes);
                }
                state["source_scene"] = snapshotScene.string();
                state["pointcloud"] = (workingDirectory / "points.ply").string();
                state["asset_root"] = assetsDirectory.string();
                state["iteration"] = viewer::jsonNumber(workingIteration);
                state["surfel_bsdf"] = settings.surfelBrdfKind == Pale::SurfelBrdfKind::Ggx ? "ggx" : "lambertian";
                if (settings.integratorKind == Pale::IntegratorKind::hybrid)
                    state["integrator"] = "hybrid";
                else
                    state["integrator"] = settings.integratorKind == Pale::IntegratorKind::pathTracing ? "path_tracing" : "direct";
                state["renderer_seed"] = viewer::jsonNumber(settings.seed);
                state["emitter_samples"] = viewer::jsonNumber(settings.emitterSamples);
                state["path_bounces"] = viewer::jsonNumber(Pale::usesForwardPaths(settings.integratorKind)
                    ? settings.pathBounces : 1u);
                state["path_samples"] = viewer::jsonNumber(settings.pathSamples);
                state["path_light_samples"] = viewer::jsonNumber(settings.pathLightSamples);
                state["path_roulette_start"] = viewer::jsonNumber(settings.pathRouletteStart);
                state["max_splat_events_per_ray"] = viewer::jsonNumber(settings.rendererDebugMaxSplatEventsPerRay);
                state["max_local_surfel_hits"] = viewer::jsonNumber(settings.rendererDebugMaxLocalSurfelHits);
                state["point_hit_batch_size"] = viewer::jsonNumber(settings.rendererDebugPointHitBatchSize);
                state["point_hit_batch_lookahead"] = settings.rendererDebugPointHitBatchLookahead;
                state["point_hit_batch_lookahead"].SetTag("?");
                for (const auto& channel : settings.emitterResponse) {
                    YAML::Node row(YAML::NodeType::Sequence);
                    for (float value : channel) row.push_back(viewer::jsonNumber(value));
                    state["emitter_response_matrix"].push_back(row);
                }
                for (auto [id, mesh, transform, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TransformComponent, Pale::TagComponent>().each()) {
                    if (mesh.primitive) continue;
                    Pale::Entity entity(id, scene.get());
                    YAML::Node item;
                    item["name"] = tag.tag;
                    writeMeshPose(item, mesh, transform);
                    if (auto meta = assetManager.registry().meta(mesh.meshID)) item["mesh_file"] = std::filesystem::absolute(meta->path).string();
                    if (entity.hasComponent<Pale::AreaLightComponent>()) {
                        auto& light = entity.getComponent<Pale::AreaLightComponent>();
                        glm::vec3 color = light.radiance; float power = light.flux;
                        if (entity.hasComponent<Pale::MaterialComponent>()) {
                            if (auto material = assetManager.get<Pale::Material>(entity.getComponent<Pale::MaterialComponent>().materialID)) {
                                color = material->baseColor; power = material->power;
                            }
                        }
                        for (int axis = 0; axis < 3; ++axis) item["emitter"]["color"].push_back(viewer::jsonNumber(color[axis]));
                        item["emitter"]["power"] = viewer::jsonNumber(power);
                    }
                    state["entities"].push_back(item);
                }
                if (!state["entities"]) state["entities"] = YAML::Node(YAML::NodeType::Sequence);
                viewer::writeJsonAtomic(workingDirectory / "workspace.json", state);
                hasWorkingSnapshot = true;
                workingView = training.view;
                workspaceEdited = false;
                training.message = "Saved working copy in " + workingDirectory.string();
                return true;
            } catch (const std::exception& error) { training.message = error.what(); return false; }
        };
        const auto preserveWorkingSnapshot = [&] {
            return (currentPointCloudPath.empty() && !workspaceEdited) || modelReadOnly() || saveWorkingSnapshot();
        };
        const auto captureExportMetadata=[&] {
            YAML::Node state;
            if (currentPointCloudPath.empty()) return state;
            state["source_scene"] = (training.view == viewer::TrainingView::Initializer
                ? workingSourceScene : surfelScenePath()).string();
            state["asset_root"]=assetsDirectory.string();
            state["pointcloud"]=std::filesystem::absolute(currentPointCloudPath).string();
            state["entities"]=YAML::Node(YAML::NodeType::Sequence);
            for(auto [id,mesh,transform,tag]:scene->getAllEntitiesWith<Pale::MeshComponent,Pale::TransformComponent,Pale::TagComponent>().each()) {
                if (mesh.primitive) continue;
                Pale::Entity entity(id,scene.get());YAML::Node item;
                item["name"]=tag.tag;
                writeMeshPose(item, mesh, transform);
                if(auto meta=assetManager.registry().meta(mesh.meshID))item["mesh_file"]=std::filesystem::absolute(meta->path).string();
                if(entity.hasComponent<Pale::AreaLightComponent>()) {
                    const auto& light=entity.getComponent<Pale::AreaLightComponent>();
                    auto color=light.radiance;float power=light.flux;
                    if(entity.hasComponent<Pale::MaterialComponent>())
                        if(auto material=assetManager.get<Pale::Material>(entity.getComponent<Pale::MaterialComponent>().materialID)) {color=material->baseColor;power=material->power;}
                    for(int axis=0;axis<3;++axis)item["emitter"]["color"].push_back(viewer::jsonNumber(color[axis]));
                    item["emitter"]["power"]=viewer::jsonNumber(power);
                }
                state["entities"].push_back(item);
            }
            return state;
        };
        const auto launchMeshExport=[&](bool busy) {
            if(!meshExportRequested||meshExport.process.active()||(busy&&!modelReadOnly()))return;
            meshExportRequested=false;
            try {
                std::filesystem::path workspace,runConfig=displayedExportRunConfig;
                if(modelReadOnly()) {
                    if(!displayedExportMetadata.IsMap())throw std::runtime_error("Wait for the first scene preview before exporting");
                    const auto input=viewer::reserveDirectory(repositoryRoot/"output/viewer_snapshots","export_");
                    workspace=input/"workspace.json";
                    viewer::writeJsonAtomic(workspace,displayedExportMetadata);
                } else {
                    if(!saveWorkingSnapshot())throw std::runtime_error(training.message);
                    workspace=workingDirectory/"workspace.json";
                }
                const char* surfelBsdf = settings.surfelBrdfKind == Pale::SurfelBrdfKind::Ggx ? "ggx" : "lambertian";
                meshExport.launch(training,workspace,surfelBsdf,runConfig);
                exportedCloud = modelReadOnly() ? displayedOverlayPointCloud : currentPointCloudPath;
            } catch(const std::exception& error) {meshExport.message=error.what();}
        };
        auto invalidateSceneMaterials = [&]() {
            for (auto [id, material] : scene->getAllEntitiesWith<Pale::MaterialComponent>().each()) {
                (void)id; assetManager.invalidate(material.materialID);
            }
        };
        auto restoreWorkingSnapshot = [&]() -> bool {
            if (!hasWorkingSnapshot) return false;
            const auto state = viewer::readJson(workingDirectory / "workspace.json");
            if (!state.IsMap()) return false;
            invalidateSceneMaterials();
            if (!replaceSceneAndPointCloud(state["source_scene"].as<std::string>(), state["pointcloud"].as<std::string>(), true)) return false;
            workingSourceScene = currentScenePath;
            for (const auto& item : state["entities"]) {
                Pale::Entity entity;
                for (auto [id, tag] : scene->getAllEntitiesWith<Pale::TagComponent>().each()) {
                    if (tag.tag == item["name"].as<std::string>()) { entity = Pale::Entity(id, scene.get()); break; }
                }
                if (!entity && item["mesh_file"]) {
                    entity = scene->createEntity(item["name"].as<std::string>());
                    entity.addComponent<Pale::MeshComponent>().meshID = importPathAsType(assetManager.registry(), item["mesh_file"].as<std::string>(), Pale::AssetType::Mesh);
                }
                if (!entity) continue;
                auto& transform = entity.getComponent<Pale::TransformComponent>();
                for (int axis = 0; axis < 3; ++axis) {
                    transform.translation[axis] = item["translation"][axis].as<float>();
                    transform.scale[axis] = item["scale"][axis].as<float>();
                }
                transform.setRotationQuaternion(glm::quat(item["rotation_xyzw"][3].as<float>(), item["rotation_xyzw"][0].as<float>(), item["rotation_xyzw"][1].as<float>(), item["rotation_xyzw"][2].as<float>()));
                if (item["mesh_offset"] && entity.hasComponent<Pale::MeshComponent>()) {
                    auto& offset = entity.getComponent<Pale::MeshComponent>().primitiveTransform[3];
                    for (int axis = 0; axis < 3; ++axis) offset[axis] = item["mesh_offset"][axis].as<float>();
                    transform.translation -= glm::mat3(transform.getTransform()) * glm::vec3(offset);
                }
                if (item["emitter"] && entity.hasComponent<Pale::AreaLightComponent>()) {
                    auto& light = entity.getComponent<Pale::AreaLightComponent>();
                    for (int axis = 0; axis < 3; ++axis) light.radiance[axis] = item["emitter"]["color"][axis].as<float>();
                    light.flux = item["emitter"]["power"].as<float>();
                    if (entity.hasComponent<Pale::MaterialComponent>()) if (auto material = assetManager.get<Pale::Material>(entity.getComponent<Pale::MaterialComponent>().materialID)) {
                        material->baseColor = light.radiance; material->power = light.flux;
                    }
                }
            }
            applyRenderPreset(settings, state);
            rebuildSceneGpu();
            training.view = workingView;
            training.viewedIteration = workingIteration;
            displayedTrainingPreview.reset();
            return true;
        };
        std::chrono::steady_clock::time_point lastTrainingViewPoll{};
        const auto sceneMatchesDisplayedPreview = [&] {
            return currentPointCloudPath == displayedOverlayPointCloud && currentScenePath == displayedOverlayScene;
        };
        const auto canFreezeTrainingPreview = [&] {
            return displayedTrainingPreview && displayedTrainingPreview->run == training.runIdentity();
        };
        auto enterTrainingView = [&](viewer::TrainingView view) {
            if (!training.hasRun()) return;
            if (view == viewer::TrainingView::Frozen) {
                if (!canFreezeTrainingPreview()) return;
                if (!sceneMatchesDisplayedPreview()) {
                    // Restore the displayed cloud if a newer generation is
                    // already loaded. The next render or edit uses this cloud.
                    bool restored = false;
                    try {
                        viewer::runWithEventPump([&] {
                            restored = currentScenePath == displayedOverlayScene
                                ? replacePointCloud(displayedOverlayPointCloud, true)
                                : replaceSceneAndPointCloud(displayedOverlayScene, displayedOverlayPointCloud, true);
                        }, [] { glfwPollEvents(); });
                    } catch (const std::exception& error) {
                        training.message = error.what();
                        return;
                    }
                    if (!restored) {
                        training.message = pointCloudStatus;
                        return;
                    }
                    loadedLivePacket = displayedLivePacket;
                }
                training.view = view;
                training.loadedGeneration = displayedTrainingPreview->generation;
                training.viewedIteration = displayedTrainingPreview->iteration;
                pendingTrainingPreview.reset();
                return;
            }
            const bool stoppedPreview=training.stopRequested&&training.live.IsMap();
            if(view==viewer::TrainingView::Live&&(training.openedReconstruction||(!training.process.active()&&!stoppedPreview)))view=viewer::TrainingView::Saved;
            if (!modelReadOnly()) {
                if(!preserveWorkingSnapshot())return;
                loadedTrainingSceneRun.clear();
            }
            invalidateSceneMaterials();
            // Keep the published image and its iteration until the requested
            // scene has actually rendered. Loading a checkpoint is not an empty
            // viewport state.
            training.view = view; training.loadedGeneration = 0;
            lastTrainingViewPoll = {};
            sceneBrowser.cancel();
        };
        auto editLatestSavedSnapshot = [&]() {
            if (!training.hasRun()) return;
            const auto snapshot = training.latestSavedSnapshot();
            if (!snapshot) { training.message = "Waiting for the first saved snapshot"; return; }
            if (!preserveWorkingSnapshot()) return;
            const auto latest = *snapshot;
            if (!training.status["scene"].IsScalar()) return;
            invalidateSceneMaterials();
            if (!replaceSceneAndPointCloud(training.status["scene"].as<std::string>(), latest.path, true)) return;
            if (loadedTrainingSceneRun != training.runIdentity()) loadPointCloudShading(latest.path);
            training.view = viewer::TrainingView::Snapshot;
            workingDirectory.clear(); workingSourceScene = std::filesystem::absolute(currentScenePath);
            workingIteration = latest.iteration; training.viewedIteration = workingIteration;
            hasWorkingSnapshot = false;
            if (saveWorkingSnapshot()) restoreWorkingSnapshot();
        };
        const auto navigateCheckpoints=[&] {
            const auto direction=training.checkpointNavigation;
            const auto selection=training.checkpointSelection;
            training.checkpointNavigation.reset();training.checkpointSelection.reset();
            if(direction && (*direction==0 || *direction==kResetToOutput)) {
                if(training.process.active())enterTrainingView(viewer::TrainingView::Live);
                else try {
                    const auto folder = training.hasRun() ? std::filesystem::path{} : optimizationFolderAnchor.runDirectory();
                    training.requestLatestReconstruction(folder, *direction == kResetToOutput);
                }
                catch(const std::exception& error) {training.message=error.what();}
                return;
            }
            if(!training.hasRun())return;
            const auto saved=training.checkpoints();
            if(saved.empty()) {training.message="Waiting for the first saved checkpoint";return;}
            const uint64_t current=training.view==viewer::TrainingView::History?training.historyIteration:training.viewedIteration;
            std::size_t index=0;
            if(selection)index=std::min(*selection,saved.size()-1);
            else if(direction)index=viewer::checkpointNavigationIndex(saved,current,*direction);
            else return;
            enterTrainingView(viewer::TrainingView::History);
            training.historyPath=saved[index].path;training.historyIteration=saved[index].iteration;
        };
        std::filesystem::path previewSettingsRun, framedTrainingRun;
        auto pollTrainingScene = [&]() {
            if ((!gltf.path.empty() && training.loadedGeneration != 0) ||
                !modelReadOnly() || training.view == viewer::TrainingView::Frozen) return;
            const auto& savedRun = training.recordedConfig();
            if (previewSettingsRun != training.runIdentity() && savedRun.IsMap()) {
                const auto shading = settings.meshDisplay;
                settings = Pale::PathTracerSettings{};
                settings.meshDisplay = shading;
                applyRunPreviewSettings(savedRun);
                const int maxDepth = Pale::usesForwardPaths(settings.integratorKind) ? int(settings.pathBounces) : 1;
                viewerAdjointSamplesPerPixel = std::clamp(
                    viewer::reconstructionRendererSetting(savedRun, "adjoint_spp").as<int>(1), 1, 256);
                viewerAdjointBounces = std::clamp(
                    viewer::reconstructionRendererSetting(savedRun, "adjoint_bounces").as<int>(maxDepth), 1, maxDepth);
                viewerAdjointMatchPathDepth = viewerAdjointBounces == maxDepth;
                previewSettingsRun = training.runIdentity();
                tracerDirty = renderRequested = true;
            }
            // Do not replace the model beneath a transform gesture that began
            // against the displayed snapshot. The first real edit forks it.
            if(ImGuizmo::IsUsingAny()||viewportGizmoMouseCapture)return;
            const auto now = std::chrono::steady_clock::now();
            if (now - lastTrainingViewPoll < std::chrono::milliseconds(500)) return;
            lastTrainingViewPoll = now;
            try {
                std::filesystem::path path, scenePath;
                uint64_t generation = 0, step = 0;
                if (training.view == viewer::TrainingView::Live && training.live.IsMap()) {
                    generation = training.live["generation"].as<uint64_t>();
                    step = training.live["iteration"].as<uint64_t>();
                    path = training.live["pointcloud"].as<std::string>(); scenePath = training.live["scene"].as<std::string>();
                } else if (training.view == viewer::TrainingView::Saved && training.status["scene"].IsScalar()) {
                    const auto latest = training.latestSavedSnapshot();
                    if (!latest) return;
                    step = latest->iteration; generation = step + 1;
                    path = latest->path; scenePath = training.status["scene"].as<std::string>();
                }
                if(training.view==viewer::TrainingView::History&&!training.historyPath.empty()&&training.status["scene"].IsScalar()) {
                    path=training.historyPath;step=training.historyIteration;generation=step+1;scenePath=training.status["scene"].as<std::string>();
                }
                if (path.empty() || generation == training.loadedGeneration) return;
                const auto run=training.runIdentity();
                std::shared_ptr<const viewer::LivePacketLease> packetLease;
                if(training.view==viewer::TrainingView::Live) {
                    // Pin the owned immutable packet before slow scene loading.
                    // The publisher may remove its original name meanwhile.
                    packetLease=livePacketLeases.acquire(path,run);
                    path=packetLease->path();
                }
                // Checkpoint navigation invalidates the requested generation,
                // not the run's scene/camera. Reload XML only when the run or an
                // editable workspace changes, and otherwise replace its PLY.
                const bool onlyPoints=currentScenePath==scenePath && loadedTrainingSceneRun==run;
                auto loaded=std::make_shared<bool>(false);
                startPreviewJob([&,loaded,path,scenePath,onlyPoints,run,packetLease] {
                    *loaded=onlyPoints?replacePointCloud(path,true,true):replaceSceneAndPointCloud(scenePath,path,true);
                    if(*loaded && framedTrainingRun!=run) {
                        orbit=makeInitialOrbitCamera(buildProducts,bounds);initialOrbit=orbit;
                        cameraSource=CameraSource::Viewport;cameraDirty=true;framedTrainingRun=run;
                    }
                },[&,loaded,generation,step,run,packetLease] {
                    if(*loaded)loadedLivePacket=packetLease;
                    if(training.runIdentity()!=run)return;
                    if (!*loaded) throw std::runtime_error("Scene update failed: " + pointCloudStatus);
                    // Returning from an editable cloud can re-enter the same training run.
                    if (loadedTrainingSceneRun != run && training.recordedConfig().IsMap()) {
                        applyRunPreviewSettings(training.recordedConfig());
                    }
                    loadedTrainingSceneRun = run;
                    training.loadedGeneration = generation;
                    pendingTrainingPreview = TrainingPreview{run, step, generation};
                },"Updating training scene");
            } catch (const std::exception& error) { training.message = error.what(); }
        };

        auto selectFileSnapshot = [&](std::vector<PointCloudSnapshot> snapshots, std::size_t index) {
            const auto pointsDirectory = snapshots[index].path.parent_path();
            if (!latestOptimizationMode || pointsDirectory != latestOptimizationPointsDirectory ||
                training.view != viewer::TrainingView::SceneFiles)
                loadPointCloudShading(snapshots[index].path);
            latestOptimizationMode = true;
            latestOptimizationPointsDirectory = pointsDirectory;
            if (training.view == viewer::TrainingView::SceneFiles)
                workingIteration = training.viewedIteration = snapshots[index].iteration;
            latestOptimizationSnapshots = std::move(snapshots);
            latestOptimizationSnapshotIndex = index;
        };
        auto refreshLatestOptimizationPointCloud = [&](viewer::OptimizationFolderAnchor& anchor) {
            std::optional<std::filesystem::path> latestPointCloud;
            if (anchor.active()) {
                if (const auto pointsDirectory = anchor.resolve()) {
                    const auto snapshots = listOptimizationPointCloudSnapshots(*pointsDirectory);
                    if (!snapshots.empty()) latestPointCloud = snapshots.back().path;
                }
            } else {
                latestPointCloud = findLatestOptimizationPointCloud(optimizationOutputDirectory);
            }
            if (!latestPointCloud) {
                const auto searchDirectory = anchor.active()
                    ? anchor.pointsDirectory.value_or(anchor.folder)
                    : optimizationOutputDirectory;
                pointCloudStatus = "No optimization point snapshot found in " + searchDirectory.string();
                return false;
            }

            std::filesystem::path pointsDirectory = latestPointCloud->parent_path();
            std::vector<PointCloudSnapshot> snapshots = listOptimizationPointCloudSnapshots(pointsDirectory);
            const auto snapshotIterator = std::find_if(
                snapshots.begin(),
                snapshots.end(),
                [&](const PointCloudSnapshot& snapshot) {
                    return equivalentPaths(snapshot.path, *latestPointCloud);
                });
            if (snapshotIterator == snapshots.end()) {
                pointCloudStatus = "Latest optimization snapshot disappeared: " + latestPointCloud->string();
                return false;
            }
            const std::size_t latestSnapshotIndex =
                static_cast<std::size_t>(std::distance(snapshots.begin(), snapshotIterator));

            if (replaceOptimizationPointCloud(*latestPointCloud, true)) {
                selectFileSnapshot(std::move(snapshots), latestSnapshotIndex);
                pointCloudStatus =
                    "Latest optimization snapshot " +
                    std::to_string(latestOptimizationSnapshotIndex + 1u) + "/" +
                    std::to_string(latestOptimizationSnapshots.size()) + ": " +
                    latestPointCloud->filename().string();
                return true;
            }
            return false;
        };

        auto stepLatestOptimizationSnapshot = [&](int offset, std::optional<uint64_t> iterationStep = std::nullopt) {
            if (offset == 0) {
                return;
            }
            const int direction = offset < 0 ? -1 : 1;
            const std::size_t stepCount =
                offset < 0 ? static_cast<std::size_t>(-offset) : static_cast<std::size_t>(offset);

            if (!latestOptimizationMode || latestOptimizationPointsDirectory.empty()) {
                if (optimizationFolderAnchor.active()) {
                    refreshLatestOptimizationPointCloud(optimizationFolderAnchor);
                } else {
                    pointCloudStatus = "Press R, drop a training folder, or Load latest run PLY before using snapshot navigation";
                }
                return;
            }

            // Refresh only this run so newly written snapshots remain visible.
            // Folder anchors stay in their selected run until explicitly reset.
            std::vector<PointCloudSnapshot> snapshots =
                listOptimizationPointCloudSnapshots(latestOptimizationPointsDirectory);
            if (snapshots.empty()) {
                pointCloudStatus = "No optimization snapshots found in " + latestOptimizationPointsDirectory.string();
                return;
            }

            auto currentIterator = std::find_if(
                snapshots.begin(),
                snapshots.end(),
                [&](const PointCloudSnapshot& snapshot) {
                    return equivalentPaths(snapshot.path, currentPointCloudPath);
                });
            std::size_t currentIndex = currentIterator == snapshots.end()
                                           ? std::min(
                                               latestOptimizationSnapshotIndex,
                                               snapshots.size() - 1u)
                                           : static_cast<std::size_t>(std::distance(snapshots.begin(), currentIterator));

            if (direction < 0 && currentIndex == 0u) {
                latestOptimizationSnapshots = std::move(snapshots);
                latestOptimizationSnapshotIndex = 0u;
                pointCloudStatus = "Already at earliest optimization snapshot";
                return;
            }
            if (direction > 0 && currentIndex + 1u >= snapshots.size()) {
                latestOptimizationSnapshotIndex = snapshots.size() - 1u;
                latestOptimizationSnapshots = std::move(snapshots);
                pointCloudStatus = "Already at latest optimization snapshot";
                return;
            }

            std::size_t nextIndex = currentIndex;
            if (iterationStep.has_value() && *iterationStep > 0u) {
                const uint64_t currentIteration = snapshots[currentIndex].iteration;
                uint64_t targetIteration = currentIteration;
                if (direction < 0) {
                    targetIteration = currentIteration - (currentIteration % *iterationStep);
                    if (targetIteration == currentIteration && targetIteration >= *iterationStep) {
                        targetIteration -= *iterationStep;
                    }
                } else {
                    targetIteration =
                        ((currentIteration / *iterationStep) + 1u) * *iterationStep;
                }

                const auto nextIterator = std::lower_bound(
                    snapshots.begin(),
                    snapshots.end(),
                    targetIteration,
                    [](const PointCloudSnapshot& snapshot, uint64_t target) {
                        return snapshot.iteration < target;
                    });
                if (nextIterator == snapshots.begin()) {
                    nextIndex = 0u;
                } else if (nextIterator == snapshots.end()) {
                    nextIndex = snapshots.size() - 1u;
                } else {
                    const std::size_t afterIndex =
                        static_cast<std::size_t>(std::distance(snapshots.begin(), nextIterator));
                    const std::size_t beforeIndex = afterIndex - 1u;
                    const uint64_t beforeDelta = targetIteration - snapshots[beforeIndex].iteration;
                    const uint64_t afterDelta = snapshots[afterIndex].iteration - targetIteration;
                    nextIndex = beforeDelta <= afterDelta ? beforeIndex : afterIndex;
                }

                if (nextIndex == currentIndex) {
                    nextIndex = direction < 0
                                    ? (currentIndex > 0u ? currentIndex - 1u : 0u)
                                    : std::min(currentIndex + 1u, snapshots.size() - 1u);
                }
            } else {
                nextIndex = direction < 0
                                ? (currentIndex > stepCount ? currentIndex - stepCount : 0u)
                                : std::min(currentIndex + stepCount, snapshots.size() - 1u);
            }
            const std::filesystem::path nextPath = snapshots[nextIndex].path;
            if (replacePointCloud(nextPath, true)) {
                selectFileSnapshot(std::move(snapshots), nextIndex);
                pointCloudStatus =
                    "Optimization snapshot " +
                    std::to_string(latestOptimizationSnapshotIndex + 1u) + "/" +
                    std::to_string(latestOptimizationSnapshots.size()) + ": " +
                    nextPath.filename().string();
            }
        };

        auto jumpToOptimizationSnapshotBoundary = [&](bool latestSnapshot) {
            std::filesystem::path pointsDirectory;
            if (optimizationFolderAnchor.active()) {
                pointsDirectory = optimizationFolderAnchor.resolve().value_or(std::filesystem::path{});
                if (pointsDirectory.empty()) {
                    pointCloudStatus = "No optimization snapshots found in " + optimizationFolderAnchor.folder.string();
                    return;
                }
            } else if (latestOptimizationMode && !latestOptimizationPointsDirectory.empty()) {
                pointsDirectory = latestOptimizationPointsDirectory;
            } else if (currentPointCloudPath.has_parent_path()) {
                const std::filesystem::path candidateDirectory = currentPointCloudPath.parent_path();
                if (!listOptimizationPointCloudSnapshots(candidateDirectory).empty()) {
                    pointsDirectory = candidateDirectory;
                }
            }

            if (pointsDirectory.empty()) {
                pointCloudStatus =
                    "Press R, Load latest run PLY, or load an iter_*_points.ply from an optimization points folder first";
                return;
            }

            std::vector<PointCloudSnapshot> snapshots = listOptimizationPointCloudSnapshots(pointsDirectory);
            if (snapshots.empty()) {
                pointCloudStatus = "No optimization snapshots found in " + pointsDirectory.string();
                return;
            }

            const std::size_t targetIndex = latestSnapshot ? snapshots.size() - 1u : 0u;
            const std::filesystem::path targetPath = snapshots[targetIndex].path;
            if (replaceOptimizationPointCloud(targetPath, true)) {
                selectFileSnapshot(std::move(snapshots), targetIndex);
                pointCloudStatus =
                    std::string(latestSnapshot ? "Latest" : "Earliest") +
                    " optimization snapshot " +
                    std::to_string(latestOptimizationSnapshotIndex + 1u) + "/" +
                    std::to_string(latestOptimizationSnapshots.size()) + ": " +
                    targetPath.filename().string();
            }
        };

        const auto rebuildRuntimeMeshes = [&] {
            if (sceneSelectionKind == viewer::SceneItemKind::Mesh && !meshByName(selectedTreeEntity)) clearDeletedSelection();
            rebuildSceneGpu();
        };
        auto removeRuntimeMeshes = [&]() {
            const std::vector<Pale::Entity> runtimeMeshes = collectRuntimeMeshEntities(scene);
            if (!runtimeMeshes.empty()) recordRemoval("Remove mesh", runtimeMeshes);
            for (Pale::Entity entity : runtimeMeshes) {
                scene->destroyEntity(entity);
            }
            if (!runtimeMeshes.empty()) {
                rebuildRuntimeMeshes();
                currentRuntimeMeshPath.clear();
                meshPathBuffer.fill('\0');
                meshStatus = "Removed runtime mesh";
                cameraDirty = true;
            }
        };

        auto loadRuntimeMesh = [&](const std::filesystem::path& requestedPath) -> bool {
            if (requestedPath.empty()) {
                meshStatus = "No mesh PLY path selected";
                return false;
            }
            if (!isPlyPath(requestedPath)) {
                meshStatus = "Selected mesh file is not a .ply file";
                return false;
            }

            std::error_code error;
            if (!std::filesystem::exists(requestedPath, error) || error) {
                meshStatus = "Mesh PLY file does not exist: " + requestedPath.string();
                return false;
            }

            const std::shared_ptr<Pale::Mesh> validationMesh = loadMeshPlyForValidation(requestedPath);
            if (!validationMesh) {
                meshStatus = "Failed to load mesh PLY: " + requestedPath.string();
                return false;
            }
            const std::size_t triangleCount = countMeshTriangles(*validationMesh);
            if (triangleCount == 0) {
                meshStatus = "PLY contains no triangles: " + requestedPath.string();
                return false;
            }

            const Pale::AssetHandle meshAssetHandle =
                importPathAsType(assetManager.registry(), requestedPath, Pale::AssetType::Mesh);
            const auto meshAsset = assetAccessor.getMesh(meshAssetHandle);
            if (!meshAsset || countMeshTriangles(*meshAsset) == 0) {
                meshStatus = "Imported mesh asset contains no triangles: " + requestedPath.string();
                return false;
            }

            historyResetPending = true;
            for (Pale::Entity entity : collectRuntimeMeshEntities(scene)) {
                scene->destroyEntity(entity);
            }

            Pale::Entity meshEntity =
                scene->createEntity("RuntimeMesh: " + requestedPath.filename().string());
            centeredMesh.clear();
            meshEntity.addComponent<Pale::MeshComponent>().meshID = meshAssetHandle;
            settings.sharedHeightEnabled = false;

            rebuildRuntimeMeshes();
            currentRuntimeMeshPath = requestedPath;
            copyPathToBuffer(currentRuntimeMeshPath, meshPathBuffer);
            if (currentRuntimeMeshPath.has_parent_path()) {
                meshBrowserDirectory = currentRuntimeMeshPath.parent_path();
            }

            meshStatus = "Loaded mesh with " + std::to_string(triangleCount) + " triangles";
            cameraDirty = true;
            return true;
        };

        auto handleDroppedPly = [&](const std::filesystem::path& droppedPath) {
            std::error_code error;
            if (!std::filesystem::exists(droppedPath, error) || error) {
                meshStatus = "Dropped PLY file does not exist: " + droppedPath.string();
                return false;
            }

            const std::shared_ptr<Pale::Mesh> validationMesh = loadMeshPlyForValidation(droppedPath);
            if (validationMesh && countMeshTriangles(*validationMesh) > 0) {
                return loadRuntimeMesh(droppedPath);
            }

            return replacePointCloud(droppedPath);
        };

        auto computeTargetLoss = [&]() {
            targetLossDirty = false;
            targetLossViews.clear();
            targetLossMean.clear();
            targetLossWorst.clear();
            const auto start = std::chrono::steady_clock::now();
            try {
                if (settings.sharedHeightEnabled || settings.integratorKind != Pale::IntegratorKind::direct)
                    throw std::runtime_error("Target projection requires Direct lighting with Shared surface experiment off");
                if (buildProducts.cameraGPUs.empty()) throw std::runtime_error("No scene cameras to match to target images");
                if (!targetDatasetManual) {
                    std::filesystem::path dataset;
                    auto directory = currentPointCloudPath.parent_path();
                    for (int level = 0; level < 3 && !directory.empty(); ++level, directory = directory.parent_path()) {
                        const auto configPath = viewer::findRunConfig(directory);
                        if (configPath.empty()) continue;
                        const auto config = YAML::LoadFile(configPath.string());
                        dataset = runDatasetPath(config, directory, repositoryRoot);
                        if (!dataset.empty()) copyPathToBuffer(dataset, targetDatasetBuffer);
                        const auto optimization = config["optimization_config"];
                        if (optimization && optimization["target_color_space"]) {
                            const auto space = optimization["target_color_space"].as<std::string>();
                            if (space != "linear" && space != "srgb")
                                throw std::runtime_error("Saved target color space is auto; choose an explicit Linear or sRGB interpretation and Apply targets");
                            targetColorSpace = space == "srgb" ? 1 : 0;
                        }
                        break;
                    }
                    if (dataset.empty()) {
                        auto scenePath = currentScenePath;
                        if (scenePath.is_relative()) scenePath = assetsDirectory / scenePath;
                        dataset = scenePath.parent_path();
                    }
                    copyPathToBuffer(dataset, targetDatasetBuffer);
                }
                std::filesystem::path images = targetDatasetBuffer.data();
                if (std::filesystem::is_directory(images / "images")) images /= "images";
                if (!std::filesystem::is_directory(images)) throw std::runtime_error("Set the target dataset or images directory, then Apply targets");
                const auto footprints = Pale::surfaceOverlapFootprints(buildProducts, targetLossInstanceOffsets);
                const auto count = footprints.size();
                if (count == 0) throw std::runtime_error("No surfels to project onto");
                std::vector<viewer::LossInstanceRange> lossRanges(buildProducts.instances.size());
                for (std::size_t i = 0; i < buildProducts.instances.size(); ++i) {
                    const auto& instance = buildProducts.instances[i];
                    if (instance.geometryType == Pale::GeometryType::PointCloud)
                        lossRanges[i] = {targetLossInstanceOffsets[i], buildProducts.pointCloudRanges.at(instance.geometryIndex).firstPoint};
                }
                std::vector<double> totalLoss(count, 0), totalWeight(count, 0);
                targetLossWorst.assign(count, std::numeric_limits<float>::quiet_NaN());
                auto lossSettings = makeViewerDebugSettings(settings, ViewImageMode::TargetLoss);
                Pale::PathTracer lossTracer(queue, lossSettings);
                std::size_t missing = 0;
                for (const auto& camera : buildProducts.cameraGPUs) {
                    const auto matches = findCameraTargets(images, camera.name);
                    if (matches.empty()) { ++missing; continue; }
                    if (matches.size() != 1) throw std::runtime_error("Ambiguous target files for camera " + std::string(camera.name));
                    const auto target = loadDebugTarget(matches.front(), camera.width, camera.height, targetColorSpace == 1);
                    auto lossBuild = buildProducts;
                    lossBuild.cameraGPUs = {camera};
                    lossTracer.setScene(sceneGpu, lossBuild);
                    auto lossSensor = createSensor(queue, camera);
                    std::vector<float> losses;
                    try {
                        clearSensor(queue, lossSensor);
                        std::vector<Pale::SensorGPU> sensors{lossSensor};
                        lossTracer.renderForward(sensors);
                        losses = viewer::rgbHalfSquaredError(Pale::downloadSensorRGBARAW(queue, lossSensor), target);
                    } catch (...) { queue.wait(); destroySensor(queue, lossSensor); throw; }
                    destroySensor(queue, lossSensor);
                    const auto projected = viewer::projectTargetLoss(queue, camera, sceneGpu, lossSettings,
                        lossRanges, count, losses);
                    viewer::ProjectedTargetLoss view;
                    view.cameraName = camera.name;
                    view.pixelCount = losses.size();
                    view.mean.assign(count, std::numeric_limits<float>::quiet_NaN());
                    for (std::size_t i = 0; i < count; ++i) {
                        const auto sum = projected.sums[i];
                        if (sum.y() <= 0) continue;
                        view.mean[i] = sum.x() / sum.y();
                        totalLoss[i] += double(sum.x()) / losses.size();
                        totalWeight[i] += double(sum.y()) / losses.size();
                        targetLossWorst[i] = std::isfinite(targetLossWorst[i])
                            ? std::max(targetLossWorst[i], view.mean[i]) : view.mean[i];
                    }
                    for (std::size_t p = 0; p < losses.size(); ++p) {
                        view.imageMean += double(losses[p]) / losses.size();
                        if (projected.coverage[p] <= 0) {
                            ++view.unassignedPixels;
                            view.unassignedMean += double(losses[p]) / losses.size();
                        }
                    }
                    targetLossViews.push_back(std::move(view));
                }
                if (targetLossViews.empty()) throw std::runtime_error("No target image filenames match the scene camera names in " + images.string());
                targetLossMean.assign(count, std::numeric_limits<float>::quiet_NaN());
                for (std::size_t i = 0; i < count; ++i)
                    if (totalWeight[i] > 0) targetLossMean[i] = static_cast<float>(totalLoss[i] / totalWeight[i]);
                targetLossCamera = std::clamp(targetLossCamera, -1, static_cast<int>(targetLossViews.size()) - 1);
                targetLossStatus = "Projected " + std::to_string(targetLossViews.size()) + " target images; " +
                    std::to_string(missing) + " scene cameras without targets. Uses current renderer settings.";
            } catch (const std::exception& exception) {
                targetLossViews.clear();
                targetLossMean.clear();
                targetLossWorst.clear();
                targetLossStatus = exception.what();
            }
            targetLossComputeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };

        auto computeTransportScores = [&]() {
            transportDirty = false;
            transportViews.clear();
            transportScores.clear();
            transportAffected.clear();
            transportMarkers.clear();
            const auto start = std::chrono::steady_clock::now();
            try {
                if (buildProducts.cameraGPUs.empty()) throw std::runtime_error("No saved scene cameras; load an optimization snapshot with R first.");
                auto scoreSettings = makeViewerDebugSettings(settings, ViewImageMode::TransportScore);
                if (transportUseSavedSettings) {
                    YAML::Node saved;
                    auto directory = currentPointCloudPath.parent_path();
                    for (int level = 0; level < 3 && !directory.empty(); ++level, directory = directory.parent_path()) {
                        const auto path = viewer::findRunConfig(directory);
                        if (!path.empty()) { saved = YAML::LoadFile(path.string()); break; }
                    }
                    if (!saved || !saved.IsMap()) throw std::runtime_error("No saved renderer settings found. Load a run with R, or disable Use saved run settings.");
                    // Start from the same native defaults as the Python renderer.
                    scoreSettings = makeViewerDebugSettings(Pale::PathTracerSettings{}, ViewImageMode::TransportScore);
                    applyReconstructionLighting(scoreSettings, saved);
                }
                if (scoreSettings.sharedHeightEnabled) throw std::runtime_error("Contribution analysis requires Shared surface experiment off.");
                // Analyze one primary gather, without multiplying support by the path budget.
                scoreSettings.pathSamples = 1;
                scoreSettings.integratorKind = Pale::IntegratorKind::direct;

                Pale::PathTracer scoreTracer(queue, scoreSettings);
                auto activity = Pale::makePrimalActivityStatsForScene(queue, buildProducts);
                scoreTracer.setPrimalActivityStats(&activity);
                try {
                    for (const auto& camera : buildProducts.cameraGPUs) {
                        auto scoreBuild = buildProducts;
                        scoreBuild.cameraGPUs = {camera};
                        auto scoreScene = sceneGpu;
                        scoreScene.profileCounters = nullptr;
                        scoreTracer.setScene(scoreScene, scoreBuild);
                        auto scoreSensor = createSensor(queue, camera);
                        viewer::TransportCameraScores view;
                        view.name = camera.name;
                        view.training = camera.useForAdjointPass;
                        view.camera.resize(activity.numPoints);
                        view.shadow.resize(activity.numPoints);
                        try {
                            clearSensor(queue, scoreSensor);
                            std::vector<Pale::SensorGPU> sensors{scoreSensor};
                            scoreTracer.renderForward(sensors);
                            if (activity.numPoints) {
                                queue.memcpy(view.camera.data(), activity.cameraSurfaceScore, activity.numPoints * sizeof(float)).wait_and_throw();
                                queue.memcpy(view.shadow.data(), activity.shadowOccluderScore, activity.numPoints * sizeof(float)).wait_and_throw();
                            }
                        } catch (...) { queue.wait(); destroySensor(queue, scoreSensor); throw; }
                        destroySensor(queue, scoreSensor);
                        transportViews.push_back(std::move(view));
                    }
                } catch (...) {
                    queue.wait(); scoreTracer.setPrimalActivityStats(nullptr);
                    Pale::freePrimalActivityStats(queue, activity); throw;
                }
                scoreTracer.setPrimalActivityStats(nullptr);
                Pale::freePrimalActivityStats(queue, activity);
                transportSource = std::clamp(transportSource, -1, int(transportViews.size()) - 1);
                refreshTransportSelection();
                std::vector<std::size_t> offsets;
                const auto footprints = Pale::surfaceOverlapFootprints(buildProducts, offsets);
                const auto editableHandle = firstPointCloudHandle(scene);
                const auto editable = editableHandle ? buildProducts.pointCloudIndexById.find(*editableHandle) : buildProducts.pointCloudIndexById.end();
                for (std::size_t instanceIndex = 0; instanceIndex < buildProducts.instances.size(); ++instanceIndex) {
                    const auto& instance = buildProducts.instances[instanceIndex];
                    if (instance.geometryType != Pale::GeometryType::PointCloud) continue;
                    const auto& range = buildProducts.pointCloudRanges.at(instance.geometryIndex);
                    for (uint32_t slot = 0; slot < range.visibleCount(); ++slot) {
                        const auto i = range.localIndex(slot);
                        const auto primitive = range.firstPoint + i;
                        if (!buildProducts.points[primitive].isEmissive())
                            transportMarkers.push_back({footprints[offsets[instanceIndex] + i].center, primitive, editable != buildProducts.pointCloudIndexById.end() && editable->second == instance.geometryIndex ? static_cast<int>(i) : -1});
                    }
                }
                const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                transportStatus = "Computed " + std::to_string(transportViews.size()) + " cameras at native resolution in " +
                    std::to_string(seconds) + " s. " + (transportUseSavedSettings ? "Saved run traversal settings." : "Current viewer traversal settings.");
            } catch (const std::exception& error) {
                transportViews.clear(); transportScores.clear(); transportAffected.clear(); transportMarkers.clear();
                transportStatus = error.what();
            }
        };

        auto ensureDebugDisplayBuffer = [&](ViewImageMode mode, bool prepare) -> bool {
            if (!hasSensor || displayedRenderWidth == 0u || displayedRenderHeight == 0u) {
                return false;
            }
            if (sensor.width != displayedRenderWidth || sensor.height != displayedRenderHeight) {
                return false;
            }

            debugDisplayBuffers.prepareFor(displayedRenderWidth, displayedRenderHeight);
            const std::size_t pixelCount =
                static_cast<std::size_t>(displayedRenderWidth) * static_cast<std::size_t>(displayedRenderHeight);

            // UI recoloring may reuse host data, but a missing map must never
            // compile a diagnostic kernel or download device memory here.
            if (!prepare) {
                bool ready = false;
                switch (mode) {
                    case ViewImageMode::Rendered: ready = true; break;
                    // An unavailable target/integrator stays unavailable until a
                    // setting changes. Do not schedule an endless render loop.
                    case ViewImageMode::AdjointDerivative:
                        return viewerAdjointImageValid && viewerAdjointImage.size() == pixelCount;
                    case ViewImageMode::TransportScore:
                    case ViewImageMode::TargetLoss: ready = debugDisplayBuffers.positionPrimitiveIndicesValid; break;
                    case ViewImageMode::QuadraticMls:
                        ready = debugDisplayBuffers.positionPrimitiveIndicesValid && debugDisplayBuffers.quadraticMls;
                        break;
                    case ViewImageMode::SurfaceOverlap: ready = debugDisplayBuffers.surfaceOverlapValid; break;
                    case ViewImageMode::TerminalTransmittance: ready = debugDisplayBuffers.terminalTransmittanceValid; break;
                    case ViewImageMode::SurfelDensity: ready = debugDisplayBuffers.surfelDensityValid; break;
                    case ViewImageMode::MeanDepth: ready = debugDisplayBuffers.meanDepthValid; break;
                    case ViewImageMode::MedianDepth: ready = bool(debugDisplayBuffers.medianDepth); break;
                    case ViewImageMode::FrontDepth: ready = debugDisplayBuffers.frontDepthValid; break;
                    case ViewImageMode::VisibleNormal: ready = debugDisplayBuffers.visibleNormalValid; break;
                    case ViewImageMode::MedianDepthNormal:
                    case ViewImageMode::MeanDepthNormal: ready = debugDisplayBuffers.depthNormalValid; break;
                    case ViewImageMode::NormalLoss: ready = debugDisplayBuffers.normalLoss.has_value(); break;
                    case ViewImageMode::DepthDistortion: ready = debugDisplayBuffers.depthDistortionValid; break;
                    case ViewImageMode::IntraSlabDepth:
                    case ViewImageMode::IntraSlabRayDepth: ready = debugDisplayBuffers.intraSlabDepthValid; break;
                    case ViewImageMode::PositionPrimitiveScore: ready = debugDisplayBuffers.positionPrimitiveScoreValid; break;
                    case ViewImageMode::DensificationOrigin: ready = debugDisplayBuffers.densificationOriginValid; break;
                    case ViewImageMode::PrimitiveAge: ready = debugDisplayBuffers.primitiveAgeValid; break;
                }
                if (!ready) { renderRequested = true; return false; }
                // Target loss can change its aggregation without retracing.
                if (mode != ViewImageMode::TargetLoss) return true;
            }

            const auto ensureVisiblePrimitiveIndices = [&]() -> bool {
                if (!sensor.visiblePrimitiveIndexBuffer) {
                    return false;
                }
                if (!debugDisplayBuffers.visiblePrimitiveIndicesValid) {
                    debugDisplayBuffers.visiblePrimitiveIndices =
                        Pale::downloadUint32Buffer(
                            queue, sensor.visiblePrimitiveIndexBuffer, pixelCount);
                    debugDisplayBuffers.visiblePrimitiveIndicesValid = true;
                }
                return true;
            };

            const auto ensurePositionPrimitiveIndices = [&]() {
                if (debugDisplayBuffers.positionPrimitiveIndicesValid) {
                    return;
                }
                // The position score is defined per primitive, independently
                // of neighboring depth/normal validity. Trace the frontmost
                // surfel directly instead of borrowing the visible-slab map.
                const auto camera = sensor.camera;
                auto previewScene = sceneGpu;
                previewScene.profileCounters = nullptr;
                auto& hostIndices = debugDisplayBuffers.positionPrimitiveIndices;
                hostIndices.resize(pixelCount);
                auto& hostInstances = debugDisplayBuffers.positionInstanceIndices;
                hostInstances.resize(pixelCount);
                std::vector<sycl::uint2> hits(pixelCount);
                sycl::uint2* output = sycl::malloc_device<sycl::uint2>(pixelCount, queue);
                if (!output) {
                    throw std::runtime_error("Failed to allocate position preview primitive indices");
                }
                try {
                    queue.parallel_for(sycl::range<1>(pixelCount), [=](sycl::id<1> id) {
                        const uint32_t pixel = static_cast<uint32_t>(id[0]);
                        const auto ray = Pale::makePrimaryRayFromPixelJitteredFov(
                            camera, static_cast<float>(pixel % camera.width),
                            static_cast<float>(pixel / camera.width), 0.0f, 0.0f);
                        Pale::WorldHit hit{};
                        Pale::intersectScene(ray, &hit, previewScene);
                        output[id[0]] = hit.hit &&
                            previewScene.instances[hit.instanceIndex].geometryType == Pale::GeometryType::PointCloud
                            ? sycl::uint2{hit.primitiveIndex, hit.instanceIndex}
                            : sycl::uint2{UINT32_MAX, UINT32_MAX};
                    }).wait_and_throw();
                    queue.memcpy(hits.data(), output, pixelCount * sizeof(sycl::uint2)).wait_and_throw();
                    for (std::size_t i = 0; i < pixelCount; ++i) {
                        hostIndices[i] = hits[i].x();
                        hostInstances[i] = hits[i].y();
                    }
                } catch (...) {
                    // Complete any submitted work before releasing its storage.
                    queue.wait();
                    sycl::free(output, queue);
                    throw;
                }
                sycl::free(output, queue);
                debugDisplayBuffers.positionPrimitiveIndicesValid = true;
            };

            const auto makeDensificationOriginMap = [&]() {
                constexpr std::uint8_t kNoVisibleSurfel = 255u;
                std::vector<std::uint8_t> map(pixelCount, kNoVisibleSurfel);
                if (!ensureVisiblePrimitiveIndices()) {
                    return map;
                }

                const std::optional<Pale::AssetHandle> pointCloudHandle =
                    firstPointCloudHandle(scene);
                const std::shared_ptr<Pale::PointAsset> pointCloudAsset =
                    pointCloudHandle ? assetAccessor.getPointCloud(*pointCloudHandle) : nullptr;
                if (!pointCloudAsset) {
                    return map;
                }

                std::vector<std::uint8_t> primitiveOrigins;
                primitiveOrigins.reserve(sceneGpu.pointCount);
                for (const Pale::PointGeometry& geometry : pointCloudAsset->points) {
                    if (geometry.densificationOrigins.size() == geometry.positions.size()) {
                        primitiveOrigins.insert(
                            primitiveOrigins.end(),
                            geometry.densificationOrigins.begin(),
                            geometry.densificationOrigins.end());
                    } else {
                        // PLYs predating this field are intentionally shown as initial/unknown.
                        primitiveOrigins.insert(
                            primitiveOrigins.end(), geometry.positions.size(), 0u);
                    }
                }

                // Visible primitive indices are scene-GPU indices.  Only color when this
                // point asset is exactly the rendered point stream.
                if (primitiveOrigins.size() != sceneGpu.pointCount) {
                    return map;
                }
                for (std::size_t pixelIndex = 0u; pixelIndex < pixelCount; ++pixelIndex) {
                    const uint32_t primitiveIndex =
                        debugDisplayBuffers.visiblePrimitiveIndices[pixelIndex];
                    if (primitiveIndex < primitiveOrigins.size()) {
                        map[pixelIndex] = primitiveOrigins[primitiveIndex];
                    }
                }
                return map;
            };

            const auto makePrimitiveAgeMap = [&]() {
                constexpr std::uint32_t kNoVisibleSurfel =
                    std::numeric_limits<std::uint32_t>::max();
                constexpr std::uint32_t kUnknownAge = kNoVisibleSurfel - 1u;
                std::vector<std::uint32_t> map(pixelCount, kNoVisibleSurfel);
                if (!ensureVisiblePrimitiveIndices()) {
                    return map;
                }

                const std::optional<Pale::AssetHandle> pointCloudHandle =
                    firstPointCloudHandle(scene);
                const std::shared_ptr<Pale::PointAsset> pointCloudAsset =
                    pointCloudHandle ? assetAccessor.getPointCloud(*pointCloudHandle) : nullptr;
                if (!pointCloudAsset) {
                    return map;
                }

                std::vector<std::uint32_t> primitiveAges;
                primitiveAges.reserve(sceneGpu.pointCount);
                for (const Pale::PointGeometry& geometry : pointCloudAsset->points) {
                    if (geometry.primitiveAges.size() == geometry.positions.size()) {
                        primitiveAges.insert(
                            primitiveAges.end(),
                            geometry.primitiveAges.begin(),
                            geometry.primitiveAges.end());
                    } else {
                        // A PLY predating primitive_age is treated as fully cold.
                        primitiveAges.insert(
                            primitiveAges.end(), geometry.positions.size(), kUnknownAge);
                    }
                }

                if (primitiveAges.size() != sceneGpu.pointCount) {
                    return map;
                }
                for (std::size_t pixelIndex = 0u; pixelIndex < pixelCount; ++pixelIndex) {
                    const std::uint32_t primitiveIndex =
                        debugDisplayBuffers.visiblePrimitiveIndices[pixelIndex];
                    if (primitiveIndex < primitiveAges.size()) {
                        map[pixelIndex] = primitiveAges[primitiveIndex];
                    }
                }
                return map;
            };

            switch (mode) {
                case ViewImageMode::AdjointDerivative:
                    return viewerAdjointImageValid && viewerAdjointImage.size() == pixelCount;
                case ViewImageMode::TransportScore:
                    ensurePositionPrimitiveIndices();
                    return true;
                case ViewImageMode::QuadraticMls:
                    ensurePositionPrimitiveIndices();
                    if (!mlsCache) {
                        mlsCache = std::make_shared<viewer::QuadraticMlsView>(
                            viewer::evaluateQuadraticMls(buildProducts, mlsPreviewOptions));
                    }
                    debugDisplayBuffers.quadraticMls = mlsCache;
                    return true;
                case ViewImageMode::TargetLoss: {
                    ensurePositionPrimitiveIndices();
                    auto& map = debugDisplayBuffers.targetLoss;
                    map.assign(pixelCount, -1.0f);
                    const auto& scores = targetLossCamera >= 0 && targetLossCamera < int(targetLossViews.size())
                        ? targetLossViews[targetLossCamera].mean
                        : (targetLossAggregation == 0 ? targetLossMean : targetLossWorst);
                    for (std::size_t p = 0; p < pixelCount; ++p) {
                        const auto instanceIndex = debugDisplayBuffers.positionInstanceIndices[p];
                        if (instanceIndex >= buildProducts.instances.size()) continue;
                        const auto& instance = buildProducts.instances[instanceIndex];
                        const auto& range = buildProducts.pointCloudRanges.at(instance.geometryIndex);
                        const auto primitive = debugDisplayBuffers.positionPrimitiveIndices[p];
                        if (primitive < range.firstPoint || primitive - range.firstPoint >= range.pointCount) continue;
                        map[p] = -2.0f;
                        if (instanceIndex >= targetLossInstanceOffsets.size()) continue;
                        const auto index = targetLossInstanceOffsets[instanceIndex] + primitive - range.firstPoint;
                        if (index < scores.size() && std::isfinite(scores[index])) map[p] = scores[index];
                    }
                    return true;
                }
                case ViewImageMode::SurfaceOverlap: {
                    const auto inherited = Pale::surfaceOverlapSettings(settings);
                    std::vector<viewer::SurfaceOverlapView> views;
                    const auto addView = [&](const Pale::CameraGPU& camera) {
                        views.push_back(Pale::surfaceOverlapView(camera));
                    };
                    for (const auto& camera : buildProducts.cameraGPUs) addView(camera);
                    if (views.empty()) addView(sensor.camera);
                    if (inherited != surfaceOverlapSettings || views != surfaceOverlapViews) {
                        surfaceOverlapSettings = inherited;
                        surfaceOverlapViews = std::move(views);
                        surfaceOverlapScoresValid = false;
                        debugDisplayBuffers.surfaceOverlapValid = false;
                    }
                    if (!surfaceOverlapScoresValid) {
                        const auto start = std::chrono::steady_clock::now();
                        const auto footprints = Pale::surfaceOverlapFootprints(buildProducts, surfaceOverlapInstanceOffsets);
                        surfaceOverlapScores = viewer::SurfaceOverlap(footprints, surfaceOverlapSettings).evaluate(surfaceOverlapViews);
                        surfaceOverlapPeak = 0.0f;
                        surfaceOverlapEligibleCount = 0u;
                        for (const auto& score : surfaceOverlapScores) {
                            if (!std::isfinite(score.meanMembers)) continue;
                            ++surfaceOverlapEligibleCount;
                            surfaceOverlapPeak = std::max(surfaceOverlapPeak, score.meanMembers);
                        }
                        surfaceOverlapComputeMs = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start).count();
                        surfaceOverlapScoresValid = true;
                    }
                    if (!debugDisplayBuffers.surfaceOverlapValid) {
                        ensurePositionPrimitiveIndices();
                        auto& map = debugDisplayBuffers.surfaceOverlap;
                        map.assign(pixelCount, std::numeric_limits<float>::quiet_NaN());
                        for (std::size_t pixel = 0; pixel < pixelCount; ++pixel) {
                            const auto instanceIndex = debugDisplayBuffers.positionInstanceIndices[pixel];
                            if (instanceIndex >= buildProducts.instances.size()) continue;
                            const auto& instance = buildProducts.instances[instanceIndex];
                            if (instance.geometryType != Pale::GeometryType::PointCloud) continue;
                            const auto& range = buildProducts.pointCloudRanges.at(instance.geometryIndex);
                            const auto primitive = debugDisplayBuffers.positionPrimitiveIndices[pixel];
                            if (primitive < range.firstPoint || primitive - range.firstPoint >= range.pointCount) continue;
                            const auto index = surfaceOverlapInstanceOffsets[instanceIndex] + primitive - range.firstPoint;
                            const auto& score = surfaceOverlapScores.at(index);
                            map[pixel] = surfaceOverlapMetric == kMeanSlabMembersMetric ? score.meanMembers
                                : (surfaceOverlapMetric == kSlabOverflowMetric ? score.crowdedPercent : score.centerMembers);
                        }
                        debugDisplayBuffers.surfaceOverlapValid = true;
                    }
                    return true;
                }
                case ViewImageMode::TerminalTransmittance:
                    if (!debugDisplayBuffers.terminalTransmittanceValid) {
                        const auto camera = sensor.camera;
                        auto previewScene = sceneGpu;
                        previewScene.profileCounters = nullptr;
                        const auto previewSettings = settings;
                        const float target = terminalTargetAttenuation;
                        auto& values = debugDisplayBuffers.terminalTransmittance;
                        values.resize(pixelCount);
                        float* output = sycl::malloc_device<float>(pixelCount, queue);
                        if (!output) throw std::runtime_error("Failed to allocate transmittance preview");
                        try {
                                queue.parallel_for(sycl::range<1>(pixelCount), [=](sycl::id<1> id) {
                                    const auto pixel = static_cast<uint32_t>(id[0]);
                                    const auto ray = Pale::makePrimaryRayFromPixelJitteredFov(
                                        camera, static_cast<float>(pixel % camera.width),
                                        static_cast<float>(pixel / camera.width), 0.0f, 0.0f);
                                    output[id[0]] = viewer::traceTerminalTransmittanceLoss(
                                        ray, previewScene, previewSettings, target);
                                }).wait_and_throw();
                                queue.memcpy(values.data(), output, pixelCount * sizeof(float)).wait_and_throw();
                        } catch (...) {
                            queue.wait();
                            sycl::free(output, queue);
                            throw;
                        }
                        sycl::free(output, queue);
                        debugDisplayBuffers.terminalTransmittanceValid = true;
                    }
                    return true;
                case ViewImageMode::SurfelDensity:
                    if (!debugDisplayBuffers.surfelDensityValid) {
                        auto& density = debugDisplayBuffers.surfelDensity;
                        density = viewer::SurfelDensity(densityGridSize);
                        const auto& camera = sensor.camera;
                        const bool intrinsics = camera.hasPinholeIntrinsics != 0u &&
                            camera.fx > 0.0f && camera.fy > 0.0f;
                        const float focal = 0.5f * camera.height /
                            std::tan(0.5f * glm::radians(camera.fovy));
                        const float fx = intrinsics ? camera.fx : focal;
                        const float fy = intrinsics ? camera.fy : focal;
                        const float cx = intrinsics ? camera.cx : 0.5f * camera.width;
                        const float cy = intrinsics ? camera.cy : 0.5f * camera.height;
                        // Scene rebuilds keep these host points and instance transforms
                        // synchronized with viewer edits. Count each placed instance.
                        for (const auto& instance : buildProducts.instances) {
                            if (instance.geometryType != Pale::GeometryType::PointCloud) continue;
                            const auto& range = buildProducts.pointCloudRanges.at(instance.geometryIndex);
                            const auto& transform = buildProducts.transforms.at(instance.transformIndex);
                            for (uint32_t slot = 0; slot < range.visibleCount(); ++slot) {
                                const auto& point = buildProducts.points.at(range.firstPoint + range.localIndex(slot));
                                if (point.isEmissive()) continue;
                                const auto world = Pale::transformPoint(transform.objectToWorld, point.position);
                                const auto local = Pale::transformPoint(camera.view, world);
                                density.addCameraCenter(local.x(), local.y(), local.z(),
                                                        fx, fy, cx, cy, camera.width, camera.height);
                            }
                        }
                        debugDisplayBuffers.surfelDensityValid = true;
                    }
                    return true;
                case ViewImageMode::MeanDepth:
                    if (!debugDisplayBuffers.meanDepthValid) {
                        debugDisplayBuffers.meanDepth =
                            Pale::downloadFloatBuffer(queue, sensor.meanDepthBuffer, pixelCount);
                        debugDisplayBuffers.meanDepthValid = true;
                    }
                    return true;
                case ViewImageMode::MedianDepth:
                    if (!debugDisplayBuffers.medianDepth)
                        debugDisplayBuffers.medianDepth = std::make_shared<std::vector<float>>(
                            Pale::downloadFloatBuffer(queue, sensor.medianDepthBuffer, pixelCount));
                    return true;
                case ViewImageMode::FrontDepth:
                    if (!debugDisplayBuffers.frontDepthValid) {
                        debugDisplayBuffers.frontDepth =
                            Pale::downloadFloatBuffer(queue, sensor.frontDepthBuffer, pixelCount);
                        debugDisplayBuffers.frontDepthValid = true;
                    }
                    return true;
                case ViewImageMode::VisibleNormal:
                    if (!debugDisplayBuffers.visibleNormalValid) {
                        debugDisplayBuffers.visibleNormal =
                            Pale::downloadFloat4Buffer(queue, sensor.visibleNormalBuffer, pixelCount);
                        debugDisplayBuffers.visibleNormalValid = true;
                    }
                    return true;
                case ViewImageMode::MedianDepthNormal:
                case ViewImageMode::MeanDepthNormal:
                    if (!debugDisplayBuffers.depthNormalValid) {
                        debugDisplayBuffers.depthNormal =
                            Pale::downloadFloat4Buffer(queue, sensor.normalFromDepthBuffer, pixelCount);
                        debugDisplayBuffers.depthNormalValid = true;
                    }
                    return true;
                case ViewImageMode::NormalLoss:
                    if (!debugDisplayBuffers.normalLoss) {
                        // Shared height skips the depth-normal pass.
                        debugDisplayBuffers.normalLoss = settings.sharedHeightEnabled
                            ? viewer::NormalLossView{} : viewer::evaluateNormalLoss(queue, sensor, normalLossMode);
                    }
                    return true;
                case ViewImageMode::DepthDistortion:
                    if (!debugDisplayBuffers.depthDistortionValid) {
                        debugDisplayBuffers.depthDistortion =
                            Pale::downloadFloatBuffer(queue, sensor.depthDistortionBuffer, pixelCount);
                        debugDisplayBuffers.depthDistortionValid = true;
                    }
                    return true;
                case ViewImageMode::IntraSlabDepth:
                case ViewImageMode::IntraSlabRayDepth:
                    if (!debugDisplayBuffers.intraSlabDepthValid) {
                        debugDisplayBuffers.intraSlabDepth =
                            Pale::downloadFloatBuffer(queue, sensor.intraSlabDepthBuffer, pixelCount);
                        debugDisplayBuffers.intraSlabRayDepth =
                            Pale::downloadFloatBuffer(queue, sensor.intraSlabRayDepthBuffer, pixelCount);
                        float maximum = 0.0f;
                        double planeSum = 0.0;
                        double raySum = 0.0;
                        for (std::size_t i = 0u; i < pixelCount; ++i) {
                            const float planeLoss = debugDisplayBuffers.intraSlabDepth[i];
                            const float rayLoss = debugDisplayBuffers.intraSlabRayDepth[i];
                            if (std::isfinite(planeLoss)) {
                                maximum = std::max(maximum, planeLoss);
                                planeSum += planeLoss;
                            }
                            if (std::isfinite(rayLoss)) {
                                maximum = std::max(maximum, rayLoss);
                                raySum += rayLoss;
                            }
                        }
                        debugDisplayBuffers.slabLossColorMaximum = maximum;
                        debugDisplayBuffers.slabPlaneLossMean = planeSum / std::max(pixelCount, std::size_t{1});
                        debugDisplayBuffers.slabRayLossMean = raySum / std::max(pixelCount, std::size_t{1});
                        debugDisplayBuffers.intraSlabDepthValid = true;
                    }
                    return true;
                case ViewImageMode::PositionPrimitiveScore:
                    if (!debugDisplayBuffers.positionPrimitiveScoreValid) {
                        ensurePositionPrimitiveIndices();

                        debugDisplayBuffers.positionPrimitiveScore.assign(pixelCount, -1.0f);
                        debugDisplayBuffers.positionObservedPrimitiveScores.clear();
                        debugDisplayBuffers.positionObservedPrimitiveCount = 0u;
                        debugDisplayBuffers.positionUnsampledPrimitiveCount = 0u;
                        debugDisplayBuffers.positionPrimitiveScoreMax = 0.0f;
                        debugDisplayBuffers.positionPrimitiveSplitThreshold = 0.0f;
                        debugDisplayBuffers.positionPrimitiveMetadataAvailable = false;

                        const std::optional<Pale::AssetHandle> pointCloudHandle =
                            firstPointCloudHandle(scene);
                        const std::shared_ptr<Pale::PointAsset> pointCloudAsset =
                            pointCloudHandle ? assetAccessor.getPointCloud(*pointCloudHandle) : nullptr;
                        if (pointCloudAsset) {
                            std::vector<float> primitiveSignals;
                            std::vector<std::uint32_t> primitiveSampleCounts;
                            std::vector<float> primitiveThresholds;
                            primitiveSignals.reserve(sceneGpu.pointCount);
                            primitiveSampleCounts.reserve(sceneGpu.pointCount);
                            primitiveThresholds.reserve(sceneGpu.pointCount);

                            bool completeMetadata = true;
                            for (const Pale::PointGeometry& geometry : pointCloudAsset->points) {
                                const std::size_t pointCount = geometry.positions.size();
                                if (geometry.densificationPositionSignals.size() != pointCount ||
                                    geometry.densificationPositionSampleCounts.size() != pointCount ||
                                    geometry.densificationPositionThresholds.size() != pointCount) {
                                    completeMetadata = false;
                                    break;
                                }
                                primitiveSignals.insert(
                                    primitiveSignals.end(),
                                    geometry.densificationPositionSignals.begin(),
                                    geometry.densificationPositionSignals.end());
                                primitiveSampleCounts.insert(
                                    primitiveSampleCounts.end(),
                                    geometry.densificationPositionSampleCounts.begin(),
                                    geometry.densificationPositionSampleCounts.end());
                                primitiveThresholds.insert(
                                    primitiveThresholds.end(),
                                    geometry.densificationPositionThresholds.begin(),
                                    geometry.densificationPositionThresholds.end());
                            }

                            completeMetadata = completeMetadata &&
                                primitiveSignals.size() == sceneGpu.pointCount;
                            if (completeMetadata && !primitiveThresholds.empty()) {
                                completeMetadata = std::all_of(
                                        primitiveThresholds.begin(),
                                        primitiveThresholds.end(),
                                        [](float threshold) {
                                            return std::isfinite(threshold) && threshold > 0.0f;
                                        });
                                if (completeMetadata) {
                                    // Preserve per-primitive saved thresholds when previewing another value.
                                    auto sortedThresholds = primitiveThresholds;
                                    std::sort(sortedThresholds.begin(), sortedThresholds.end());
                                    const float savedThreshold = sortedThresholds[sortedThresholds.size() / 2u];
                                    debugDisplayBuffers.positionPrimitiveSplitThreshold =
                                        savedThreshold;
                                    debugDisplayBuffers.positionPrimitiveMetadataAvailable = true;
                                    if (positionWhatIfThresholdPointCloudPath !=
                                            currentPointCloudPath ||
                                        positionWhatIfReferenceThreshold != savedThreshold ||
                                        !std::isfinite(positionWhatIfDisplayThreshold) ||
                                        positionWhatIfDisplayThreshold <= 0.0f) {
                                        positionWhatIfDisplayThreshold = kPositionDefaultThreshold;
                                        positionWhatIfReferenceThreshold = savedThreshold;
                                        positionWhatIfThresholdPointCloudPath =
                                            currentPointCloudPath;
                                    }
                                    debugDisplayBuffers.positionObservedPrimitiveScores.reserve(
                                        primitiveSignals.size());
                                    for (std::size_t primitiveIndex = 0u;
                                         primitiveIndex < primitiveSignals.size();
                                         ++primitiveIndex) {
                                        float signal = primitiveSignals[primitiveIndex];
                                        if (primitiveSampleCounts[primitiveIndex] == 0u) {
                                            primitiveSignals[primitiveIndex] = -2.0f;
                                            ++debugDisplayBuffers.positionUnsampledPrimitiveCount;
                                            continue;
                                        }
                                        if (!std::isfinite(signal) || signal < 0.0f) {
                                            primitiveSignals[primitiveIndex] = -1.0f;
                                            continue;
                                        }
                                        signal *= savedThreshold / primitiveThresholds[primitiveIndex];
                                        primitiveSignals[primitiveIndex] = signal;
                                        debugDisplayBuffers.positionObservedPrimitiveScores.push_back(
                                            signal);
                                        ++debugDisplayBuffers.positionObservedPrimitiveCount;
                                        debugDisplayBuffers.positionPrimitiveScoreMax = std::max(
                                            debugDisplayBuffers.positionPrimitiveScoreMax, signal);
                                    }
                                    for (std::size_t pixelIndex = 0u;
                                         pixelIndex < pixelCount;
                                         ++pixelIndex) {
                                        const uint32_t primitiveIndex =
                                            debugDisplayBuffers.positionPrimitiveIndices[pixelIndex];
                                        if (primitiveIndex < primitiveSignals.size()) {
                                            debugDisplayBuffers.positionPrimitiveScore[pixelIndex] =
                                                primitiveSignals[primitiveIndex];
                                        }
                                    }
                                }
                            }
                        }
                        debugDisplayBuffers.positionPrimitiveScoreValid = true;
                    }
                    return true;
                case ViewImageMode::DensificationOrigin:
                    if (!debugDisplayBuffers.densificationOriginValid) {
                        debugDisplayBuffers.densificationOrigin =
                            makeDensificationOriginMap();
                        debugDisplayBuffers.densificationOriginValid = true;
                    }
                    return true;
                case ViewImageMode::PrimitiveAge:
                    if (!debugDisplayBuffers.primitiveAgeValid) {
                        debugDisplayBuffers.primitiveAge = makePrimitiveAgeMap();
                        debugDisplayBuffers.primitiveAgeValid = true;
                    }
                    return true;
                case ViewImageMode::Rendered:
                    return true;
            }

            return false;
        };

        // Keep the displayed linear samples available for exposure changes even
        // when an exclusive preview job takes ownership of the render buffers.
        struct RenderedImage {
            RawFrame beauty, depth;
            viewer::DisplayTransform transform;
            OrbitCamera orbit;
        };
        RenderedImage busyImage;
        const auto renderedImage = [&] {
            const bool matching = displayedPathGeneration && filtered.generation == displayedPathGeneration;
            const auto& beauty = matching && viewportDenoise ? filtered.rgba :
                matching && compareFilterInput ? filtered.input : rawRenderPixels;
            return RenderedImage{beauty, debugDisplayBuffers.medianDepth, displayedTransform, displayedOrbit};
        };
        const auto uploadRenderedImage = [&](const RenderedImage& image, const Pale::CameraGPU& camera,
                                             const SceneBounds& sceneBounds, std::vector<uint8_t>& output) {
            composeViewportPixels(*image.beauty, image.transform, image.orbit, camera, sceneBounds,
                camera.width, camera.height, showViewportGrid, forceRenderOpacity, viewportBackgroundColor,
                viewportBackgroundCache, output, image.depth.get());
            texture.update(output, camera.width, camera.height);
        };

        auto updateDisplayTexture = [&]() {
            // Ordinary viewport batches own the device buffers until handoff.
            if (liveViewportWork && viewImageMode != ViewImageMode::Rendered) {
                renderRequested = true;
                return;
            }
            if (viewImageMode != ViewImageMode::Rendered && renderPixels.empty()) {
                return;
            }

            if (viewImageMode != ViewImageMode::Rendered) {
                if (!ensureDebugDisplayBuffer(viewImageMode, false)) {
                    if (viewImageMode == ViewImageMode::AdjointDerivative) {
                        // Clear the old map. The viewport explains why it is unavailable.
                        pixels.assign(renderPixels.size(), 0u);
                        screenshotPixels.clear();
                        texture.update(pixels, displayedRenderWidth, displayedRenderHeight);
                    }
                    return;
                }

                switch (viewImageMode) {
                    case ViewImageMode::TransportScore: {
                        const auto& indices = debugDisplayBuffers.positionPrimitiveIndices;
                        pixels.assign(indices.size() * 4u, 0u);
                        for (std::size_t p = 0; p < indices.size(); ++p) {
                            pixels[4*p+3] = 255;
                            const auto index = indices[p];
                            if (index >= transportScores.size() || buildProducts.points[index].isEmissive()) continue;
                            const bool affected = transportScores[index] < transportThreshold;
                            pixels[4*p] = affected ? 255 : 45;
                            pixels[4*p+1] = affected ? 45 : 150;
                            pixels[4*p+2] = affected ? 140 : 100;
                        }
                        break;
                    }
                    case ViewImageMode::QuadraticMls: {
                        const auto& indices = debugDisplayBuffers.positionPrimitiveIndices;
                        const auto& fit = *debugDisplayBuffers.quadraticMls;
                        pixels.assign(indices.size() * 4u, 0u);
                        for (std::size_t p = 0; p < indices.size(); ++p) {
                            pixels[4*p+3] = 255;
                            const auto* row = fit.at(indices[p]);
                            if (!row) continue;
                            if (row->status != Pale::Mls::Valid) {
                                const uint8_t gray = row->status == Pale::Mls::Emitter ? 255u : 128u;
                                pixels[4*p] = pixels[4*p+1] = pixels[4*p+2] = gray;
                                continue;
                            }
                            const auto color = scalarColor(
                                viewer::mlsColorLevel(row->loss, mlsColorMaximum, mlsLogColors), scalarColorMap);
                            pixels[4*p] = channelToByte(color.r);
                            pixels[4*p+1] = channelToByte(color.g);
                            pixels[4*p+2] = channelToByte(color.b);
                        }
                        break;
                    }
                    case ViewImageMode::TargetLoss: {
                        auto values = debugDisplayBuffers.targetLoss;
                        float maximum = targetLossColorMaximum;
                        if (targetLossLogColors) {
                            for (auto& value : values) if (value >= 0) value = std::log1p(value / maximum * 100.0f);
                            maximum = std::log1p(100.0f);
                        }
                        colorizeScalarBufferFixedRange(values, displayedRenderWidth, displayedRenderHeight,
                            0.0f, maximum, scalarColorMap, pixels);
                        // Unknown surfels are gray; background stays black.
                        for (std::size_t p = 0; p < values.size(); ++p) {
                            if (values[p] == -1.0f || values[p] == -2.0f) {
                                const uint8_t value = values[p] == -2.0f ? 128u : 0u;
                                pixels[4*p] = pixels[4*p+1] = pixels[4*p+2] = value;
                            }
                        }
                        break;
                    }
                    case ViewImageMode::SurfaceOverlap:
                        colorizeScalarBufferFixedRange(
                            debugDisplayBuffers.surfaceOverlap, displayedRenderWidth, displayedRenderHeight,
                            0.0f, surfaceOverlapMetric == kSlabOverflowMetric ? 100.0f : surfaceOverlapColorMaximum,
                            scalarColorMap, pixels);
                        break;
                    case ViewImageMode::TerminalTransmittance: {
                        const auto& values = debugDisplayBuffers.terminalTransmittance;
                        colorizeScalarBufferFixedRange(values, displayedRenderWidth, displayedRenderHeight,
                            0.0f, terminalTargetAttenuation * terminalTargetAttenuation, scalarColorMap, pixels);
                        for (std::size_t p = 0; p < values.size(); ++p) {
                            if (values[p] == 0.0f) {
                                pixels[4*p] = pixels[4*p+1] = pixels[4*p+2] = 0;
                            } else if (values[p] < 0.0f) {
                                pixels[4*p] = pixels[4*p+2] = 255;
                                pixels[4*p+1] = 0;
                            }
                        }
                        break;
                    }
                    case ViewImageMode::SurfelDensity: {
                        const auto& density = debugDisplayBuffers.surfelDensity;
                        const std::size_t grid = static_cast<std::size_t>(density.gridSize);
                        pixels.assign(static_cast<std::size_t>(displayedRenderWidth) * displayedRenderHeight * 4u, 0u);
                        const float maximum = std::max(densityColorMaximum, 1.0f);
                        for (std::size_t y = 0; y < displayedRenderHeight; ++y) {
                            for (std::size_t x = 0; x < displayedRenderWidth; ++x) {
                                const auto count = density.counts[(y * grid / displayedRenderHeight) * grid +
                                                                  x * grid / displayedRenderWidth];
                                const std::size_t offset = (y * displayedRenderWidth + x) * 4u;
                                pixels[offset + 3u] = 255u;
                                if (count == 0u) continue;
                                const float value = densityLogScale
                                    ? std::log1p(static_cast<float>(count)) / std::log1p(maximum)
                                    : static_cast<float>(count) / maximum;
                                const auto color = scalarColor(std::clamp(value, 0.0f, 1.0f), scalarColorMap);
                                pixels[offset] = channelToByte(color.r);
                                pixels[offset + 1u] = channelToByte(color.g);
                                pixels[offset + 2u] = channelToByte(color.b);
                            }
                        }
                        break;
                    }
                    case ViewImageMode::MeanDepth:
                        colorizeScalarBuffer(
                            debugDisplayBuffers.meanDepth,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            true,
                            false,
                            scalarColorMap,
                            pixels);
                        break;
                    case ViewImageMode::MedianDepth:
                    case ViewImageMode::FrontDepth:
                        colorizeScalarBuffer(
                            viewImageMode == ViewImageMode::FrontDepth
                                ? debugDisplayBuffers.frontDepth : *debugDisplayBuffers.medianDepth,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            true,
                            false,
                            scalarColorMap,
                            pixels);
                        break;
                    case ViewImageMode::VisibleNormal:
                        colorizeNormalBuffer(
                            debugDisplayBuffers.visibleNormal,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            pixels);
                        break;
                    case ViewImageMode::MedianDepthNormal:
                    case ViewImageMode::MeanDepthNormal:
                        colorizeNormalBuffer(
                            debugDisplayBuffers.depthNormal,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            pixels);
                        break;
                    case ViewImageMode::NormalLoss:
                        colorizeScalarBuffer(debugDisplayBuffers.normalLoss->pixels,
                            displayedRenderWidth, displayedRenderHeight, false, false,
                            scalarColorMap, pixels, normalLossColorMaximum);
                        break;
                    case ViewImageMode::DepthDistortion:
                        colorizeScalarBuffer(
                            debugDisplayBuffers.depthDistortion,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            false,
                            true,
                            scalarColorMap,
                            pixels);
                        break;
                    case ViewImageMode::IntraSlabDepth:
                    case ViewImageMode::IntraSlabRayDepth:
                        colorizeScalarBuffer(
                            viewImageMode == ViewImageMode::IntraSlabDepth
                                ? debugDisplayBuffers.intraSlabDepth : debugDisplayBuffers.intraSlabRayDepth,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            false,
                            true,
                            scalarColorMap,
                            pixels,
                            debugDisplayBuffers.slabLossColorMaximum);
                        break;
                    case ViewImageMode::PositionPrimitiveScore:
                        colorizeThresholdedPrimitiveScores(
                            debugDisplayBuffers.positionPrimitiveScore,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            positionWhatIfDisplayThreshold,
                            scalarColorMap,
                            pixels,
                            true);
                        break;
                    case ViewImageMode::DensificationOrigin:
                        colorizeDensificationOrigins(
                            debugDisplayBuffers.densificationOrigin,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            pixels);
                        break;
                    case ViewImageMode::PrimitiveAge:
                        colorizePrimitiveAges(
                            debugDisplayBuffers.primitiveAge,
                            displayedRenderWidth,
                            displayedRenderHeight,
                            static_cast<std::uint32_t>(
                                std::max(primitiveAgeColdAfterIterations, 1)),
                            pixels);
                        break;
                    case ViewImageMode::AdjointDerivative:
                        pixels.resize(viewerAdjointImage.size() * 4u);
                        for (std::size_t p = 0; p < viewerAdjointImage.size(); ++p) {
                            const float g = viewerAdjointImage[p];
                            const auto value = std::isfinite(g) ? static_cast<uint8_t>(255.0f * std::clamp(
                                std::abs(g) / viewerAdjointColorMaximum, 0.0f, 1.0f)) : uint8_t{0};
                            pixels[4*p] = std::isfinite(g) && g < 0.0f ? 255u - value : 255u;
                            pixels[4*p+1] = std::isfinite(g) ? 255u - value : 0u;
                            pixels[4*p+2] = std::isfinite(g) && g > 0.0f ? 255u - value : 255u;
                            pixels[4*p+3] = 255u;
                        }
                        break;
                    case ViewImageMode::Rendered:
                        break;
                }
                screenshotPixels = viewImageMode == ViewImageMode::AdjointDerivative ? pixels :
                    viewer::transparentScreenshotPixels(
                        pixels, renderPixels, displayedRenderWidth, displayedRenderHeight);
                texture.update(pixels, displayedRenderWidth, displayedRenderHeight);
                return;
            }

            if (!rawRenderPixels) return;
            const auto image = renderedImage();
            screenshotPixels = viewer::straightAlphaScreenshot(*image.beauty, image.transform);
            uploadRenderedImage(image, displayedCamera, displayedBounds, pixels);
        };

        auto setViewImageMode = [&](ViewImageMode nextMode) {
            if (settings.meshDisplay != Pale::pbr::Display::Rendered) {
                settings.meshDisplay = Pale::pbr::Display::Rendered;
                tracerDirty = renderRequested = true;
            }
            if (viewImageMode == nextMode) {
                return;
            }

            // A newly selected diagnostic needs fresh buffers.
            viewImageMode = nextMode;
            revealAdjointControls = nextMode == ViewImageMode::AdjointDerivative;
            if (revealAdjointControls) holdPreviewForInspector = true;
            previewRecovery.manualRetry();
            renderRequested = true;
            if (nextMode == ViewImageMode::Rendered) {
                updateDisplayTexture();
            }
        };

        const auto selectViewportTool = [&](int tool) {
            viewportTool = tool;
            if (tool == 1) objectGizmoOperation = surfelGizmoOperation = ImGuizmo::TRANSLATE;
            if (tool == 2) objectGizmoOperation = surfelGizmoOperation = ImGuizmo::ROTATE;
            if (tool == 3) {
                objectGizmoOperation = ImGuizmo::SCALE;
                surfelGizmoOperation = kSurfelScale;
            }
        };
        const auto editQueued = [&] {
            return queuedSelectionChanged || sceneTree.deletion || sceneTree.visibility || sceneTree.centerMesh || pendingViewportEdit;
        };
        const auto handleViewportShortcuts = [&](bool busy) {
            if (!busy) syncHistory();
            const auto queueHistory = [&](bool redo) {
                if (!walkNavigationActive && !ImGuizmo::IsUsingAny()) history.request(redo, editQueued());
            };
            // Queue taps in event order, even if a preview still owns the scene.
            const auto queueShortcut = [&](ImGuiKey key, bool shifted) {
                if ((busy ? busySelectionKind : sceneSelectionKind) == viewer::SceneItemKind::Mesh &&
                    !walkNavigationActive && !shifted && !ImGuizmo::IsUsingAny() &&
                    (key == ImGuiKey_G || key == ImGuiKey_R || key == ImGuiKey_S)) {
                    selectViewportTool(key == ImGuiKey_G ? 1 : key == ImGuiKey_R ? 2 : 3);
                    showMeshGizmo = gizmosEnabled = true;
                    return;
                }
                switch (key) {
                    case ImGuiKey_R: viewportCheckpointShortcut = shifted ? kResetToOutput : 0; break;
                    case ImGuiKey_F: viewportCheckpointShortcut = viewer::kFirstSavedCheckpoint; break;
                    case ImGuiKey_L:
                        if (!useFileShortcuts()) return;
                        viewportCheckpointShortcut = viewer::kLatestSavedCheckpoint;
                        break;
                    case ImGuiKey_N: viewportCheckpointShortcut = -2; break;
                    case ImGuiKey_M: viewportCheckpointShortcut = 2; break;
                    default: return;
                }
                training.checkpointSelection.reset();
                training.checkpointNavigation.reset();
            };
            const auto selected=busy?queuedView.value_or(viewImageMode):viewImageMode;
            const auto current = viewer::viewImageModeIndex(selected);
            if (const auto index = viewportModeShortcuts.readFrame(current, viewer::kViewImageModes.size(), queueHistory, queueShortcut)) {
                const auto requested = viewer::kViewImageModes[*index].mode;
                requestedMap.reset();
                if(busy)queuedView=requested;else setViewImageMode(requested);
            }
        };

        auto ensureViewerAdjointGradients = [&]() {
            const bool hasUsableGradients =
                viewerAdjointGradients.gradPosition != nullptr &&
                viewerAdjointGradients.numPoints == sceneGpu.pointCount &&
                viewerAdjointGradients.cameraSlotCount == 1u;
            if (hasUsableGradients) {
                return;
            }

            if (viewerAdjointGradients.gradPosition != nullptr ||
                viewerAdjointGradients.numPoints != 0u) {
                Pale::freeGradientsForScene(queue, viewerAdjointGradients);
            }

            viewerAdjointGradients = Pale::makeGradientsForScene(queue, *renderBuildProducts, nullptr);
        };

        const auto adjointCloud = [&]() -> viewer::AdjointCloud {
            if (const auto handle = firstPointCloudHandle(scene)) {
                const auto found = buildProducts.pointCloudIndexById.find(*handle);
                if (found != buildProducts.pointCloudIndexById.end()) {
                    const auto& range = buildProducts.pointCloudRanges.at(found->second);
                    return {range.firstPoint, range.pointCount};
                }
            }
            return {};
        };

        const auto adjointUnavailable = [&](const Pale::PathTracerSettings& settings, uint32_t pointCount) -> const char* {
            if (settings.sharedHeightEnabled) return "Disable the shared surface experiment to compute derivatives.";
            if (!pointCount) return "Load a point cloud to compute derivatives.";
            return nullptr;
        };

        auto runViewerAdjointPass = [&](std::vector<Pale::SensorGPU>& renderSensors,
                                        Pale::PathTracerSettings adjointSettings) {
            viewerAdjointImageValid = false;
            const bool derivativeView = viewImageMode == ViewImageMode::AdjointDerivative;
            if (!runAdjointEveryRender && !runAdjointNextRender && !derivativeView) {
                return;
            }
            runAdjointNextRender = false;
            lastViewerAdjointMs = 0.0;
            lastViewerAdjointLoss = 0.0f;
            if (const char* reason = adjointUnavailable(settings, sceneGpu.pointCount)) {
                viewerAdjointStatus = reason;
                return;
            }
            if (derivativeView) {
                const auto target = viewerAdjointTarget.resolve(sceneGpu.pointCount, adjointCloud(), sceneTreeGroups);
                if (!target) {
                    viewerAdjointStatus = "Choose a valid group or surfel ID in Engine > Adjoint profiling.";
                    return;
                }
                adjointSettings.surfelIndexForDebugImages = target->first;
                adjointSettings.lastSurfelIndexForDebugImages = target->last;
            }
            previewStage = "Computing adjoint pass";
            const auto depth = Pale::usesForwardPaths(adjointSettings.integratorKind) ? adjointSettings.pathBounces : 1u;
            adjointSettings.maxAdjointBounces = viewerAdjointMatchPathDepth ? depth
                : std::min(static_cast<uint32_t>(viewerAdjointBounces), depth);
            adjointSettings.adjointSamplesPerPixel = interactivePreview ? 1u
                : static_cast<uint32_t>(viewerAdjointSamplesPerPixel);
            adjointSettings.renderDebugGradientImages = derivativeView;
            adjointSettings.seed = static_cast<uint64_t>(viewerAdjointSeed);
            const auto start = std::chrono::steady_clock::now();
            {
                Pale::ScopedTimer timer("Viewer adjoint source setup", spdlog::level::debug);
                if (derivativeView) {
                    // d(sum of linear RGB)/dRGB = (1,1,1), with no pixel-count
                    // normalization, exposure, tone mapping, or regularizer terms.
                    queue.fill(sensor.framebuffer, Pale::float4{1.0f, 1.0f, 1.0f, 0.0f},
                        static_cast<std::size_t>(sensor.width) * sensor.height).wait();
                } else {
                    prepareRealtimeViewerRgbLossAdjointSource(
                        queue, sensor, lastViewerAdjointLoss);
                }
            }
            {
                Pale::ScopedTimer timer("Viewer adjoint gradient buffer setup", spdlog::level::debug);
                ensureViewerAdjointGradients();
                if (derivativeView) {
                    const auto pixelCount = static_cast<std::size_t>(sensor.width) * sensor.height;
                    if (viewerAdjointDebugImages.numPixels != pixelCount) {
                        Pale::freeDebugImagesForScene(queue, &viewerAdjointDebugImages, 1u);
                        Pale::SceneBuild::BuildProducts debugBuildProducts;
                        debugBuildProducts.cameraGPUs = {sensor.camera};
                        debugBuildProducts.cameraGPUs[0].useForAdjointPass = 1u;
                        Pale::ensureDebugImagesForScene(queue, debugBuildProducts, &viewerAdjointDebugImages);
                    }
                }
            }

            tracer.getSettings() = adjointSettings;
            {
                Pale::ScopedTimer timer("Viewer adjoint pass total", spdlog::level::debug);
                tracer.renderBackward(renderSensors, viewerAdjointGradients,
                    derivativeView ? &viewerAdjointDebugImages : nullptr, true, !derivativeView);
            }
            tracer.getSettings() = settings;
            queue.wait_and_throw();

            const auto stop = std::chrono::steady_clock::now();
            lastViewerAdjointMs =
                std::chrono::duration<double, std::milli>(stop - start).count();
            if (derivativeView) {
                const float* columns[] = {
                    viewerAdjointDebugImages.framebufferPosX, viewerAdjointDebugImages.framebufferPosY,
                    viewerAdjointDebugImages.framebufferPosZ, viewerAdjointDebugImages.framebufferRotX,
                    viewerAdjointDebugImages.framebufferRotY, viewerAdjointDebugImages.framebufferRotZ,
                    viewerAdjointDebugImages.framebufferScaleU, viewerAdjointDebugImages.framebufferScaleV,
                    viewerAdjointDebugImages.framebufferOpacity, viewerAdjointDebugImages.framebufferAlbedo,
                    viewerAdjointDebugImages.framebufferBeta};
                static_assert(std::size(columns) == std::size(adjointProperties));
                viewerAdjointImage = Pale::downloadFloatBuffer(queue,
                    columns[viewerAdjointProperty], viewerAdjointDebugImages.numPixels);
                viewerAdjointPeak = 0.0f;
                for (float g : viewerAdjointImage)
                    if (std::isfinite(g)) viewerAdjointPeak = std::max(viewerAdjointPeak, std::abs(g));
                if (fitAdjointOnNextImage && viewerAdjointPeak > 0.0f && !interactivePreview) {
                    viewerAdjointColorMaximum = adjointColorScale(viewerAdjointImage);
                    fitAdjointOnNextImage = false;
                }
                viewerAdjointImageValid = true;
                viewerAdjointStatus = viewerAdjointPeak > 0.0f ? "" : "No nonzero finite sensitivities in this sample.";
            } else {
                viewerAdjointStatus.clear();
            }
        };

        const auto makeRenderCamera = [&] {
            renderWidth = std::clamp(renderWidth, 16u, 4096u);
            renderHeight = std::clamp(renderHeight, 16u, 4096u);
            const auto& cameras = buildProducts.cameraGPUs;
            if (cameras.empty()) {
                cameraSource = CameraSource::Viewport;
                selectedSceneCameraIndex = 0;
            } else {
                selectedSceneCameraIndex = std::clamp(selectedSceneCameraIndex, 0, static_cast<int>(cameras.size() - 1));
            }
            auto camera = cameraSource == CameraSource::SceneXml
                ? cameras[selectedSceneCameraIndex] : orbit.makeGpuCamera(renderWidth, renderHeight);
            renderWidth = camera.width = std::max(camera.width, 1u);
            renderHeight = camera.height = std::max(camera.height, 1u);
            return camera;
        };
        const auto makeDisplayTransform = [&](ViewImageMode mode) {
            viewer::DisplayTransform display;
            if (!Pale::pbr::usesStudioShading(settings.meshDisplay)) {
                display.gamma = gamma;
                display.srgb = useSrgbEncoding;
                display.agx = useBlenderAgx ? blenderAgx : nullptr;
            }
            display.exposureEnabled = viewer::usesViewportExposure(mode, settings.meshDisplay);
            display.setExposureEV(exposureEV);
            return display;
        };
        const auto refreshViewportExposure = [&] {
            if (previewWork.busy() && !liveViewportWork) {
                if (!busyImage.beauty || !busyImage.transform.setExposureEV(exposureEV)) return;
                std::vector<uint8_t> output;
                uploadRenderedImage(busyImage, busyCamera, busyBounds, output);
                return;
            }
            if (viewImageMode != ViewImageMode::Rendered || !rawRenderPixels) return;
            if (displayedTransform.setExposureEV(exposureEV)) updateDisplayTexture();
        };
        const auto navigationWheel = [&] {
            const auto shading = previewWork.busy() && !liveViewportWork ? busyGltf.channel : settings.meshDisplay;
            if (!viewer::consumeExposureWheel(io, viewer::usesViewportExposure(viewImageMode, shading), exposureEV))
                return io.MouseWheel;
            refreshViewportExposure();
            return 0.f;
        };
        const auto setupRenderSensor = [&queue](Pale::SensorGPU& target, bool& allocated, bool& dirty,
                                                const Pale::CameraGPU& camera, const viewer::DisplayTransform& display,
                                                bool mesh) {
            if (!allocated || target.width != camera.width || target.height != camera.height) {
                if (allocated) destroySensor(queue, target);
                allocated = false;
                target = createSensor(queue, camera);
                allocated = true;
                dirty = true;
            }
            if (mesh && !target.meshInstanceIndexBuffer) {
                target.meshInstanceIndexBuffer = sycl::malloc_device<uint32_t>(size_t(camera.width) * camera.height, queue);
                if (!target.meshInstanceIndexBuffer) throw std::bad_alloc();
            } else if (!mesh && target.meshInstanceIndexBuffer) {
                freeDevicePtr(queue, target.meshInstanceIndexBuffer);
            }
            target.camera = camera;
            target.exposureCorrection = display.exposure;
            target.gammaCorrection = display.gamma;
            target.useSrgbEncoding = display.srgb;
        };
        const auto limitInteractiveRender = [](Pale::PathTracerSettings& active, int bounces, int layers) {
            active.pathBounces = std::min(active.pathBounces, static_cast<uint32_t>(bounces));
            active.pathSamples = 1;
            active.pathLightSamples = std::min(active.pathLightSamples, 1u);
            active.emitterSamples = std::min(active.emitterSamples, 1u);
            active.rendererDebugMaxSplatEventsPerRay = std::min(
                Pale::rendererDebugMaxSplatEventsPerRay(active), static_cast<uint32_t>(layers));
        };
        const auto accumulateViewportPaths = [&tracer, &queue, &pathFilm](
            const Pale::SensorGPU& target, int grid, uint32_t previousSpp, bool wantGuides, bool needCenterDiagnostics,
            bool& guidesReady, std::string& error) {
            pathFilm.resize(target.width, target.height);
            bool captureGuides = wantGuides && !guidesReady && error.empty();
            if (captureGuides) {
                try { pathFilm.prepareDenoiser(grid * grid); }
                catch (const std::exception& failure) {
                    error = failure.what();
                    Pale::Log::PA_WARN("{}", error);
                    pathFilm.releaseDenoiser();
                    captureGuides = false;
                }
            }
            renderPathFilmBatch(tracer, queue, target, grid, previousSpp, pathFilm, captureGuides, needCenterDiagnostics);
            guidesReady |= captureGuides;
        };
        const auto publishRenderProfile = [&](double milliseconds, std::vector<Pale::ScopedTimerRecord> timers,
                                              const Pale::RenderProfilingCounters& counters) {
            lastRenderMs = milliseconds;
            renderFrameTimeHistory.push_back(static_cast<float>(milliseconds));
            if (renderFrameTimeHistory.size() > kFrameTimeHistoryCapacity)
                renderFrameTimeHistory.erase(renderFrameTimeHistory.begin());
            lastTimerRecords = std::move(timers);
            lastProfilingCounters = counters;
        };

        auto renderNow = [&](bool keepFilteredDisplay, const viewer::DisplayTransform& display) {
            // Until every render/diagnostic pass succeeds, the old published
            // image and camera remain a complete, consistent presentation.
            previewPublication.begin(PublishedPreviewState{std::move(renderPixels),
                std::move(pixels),std::move(screenshotPixels),std::move(rawRenderPixels),std::move(viewerAdjointImage),
                viewerAdjointImageValid, viewerAdjointPeak, viewerAdjointColorMaximum, fitAdjointOnNextImage,
                std::move(debugDisplayBuffers),
                displayedTransform,displayedOrbit,displayedBounds,displayedCameraSource,displayedCamera,
                displayedRenderWidth,displayedRenderHeight,displayedPathGeneration});
            debugDisplayBuffers=DebugDisplayBuffers{};
            viewerAdjointImageValid=false;
            try {
            if(sceneUploadPending) {
                previewStage = "Uploading scene";
                Pale::SceneUpload::uploadOrReallocate(buildProducts, sceneGpu, queue, uploadTransformsOnly);
                sceneGpu.profileCounters=gpuCounterProfilingEnabled?deviceProfilingCounters:nullptr;
                sceneUploadPending=false;
            }
            previewStage = "Preparing preview inputs";
            if (viewImageMode == ViewImageMode::TransportScore && transportDirty) computeTransportScores();
            if (viewImageMode == ViewImageMode::TargetLoss && targetLossDirty) computeTargetLoss();
            const auto camera = makeRenderCamera();
            renderBuildProducts->cameraGPUs.clear();
            renderBuildProducts->cameraGPUs.push_back(camera);

            previewStage = "Preparing camera buffers";
            setupRenderSensor(sensor, hasSensor, tracerDirty, camera, display, useSelectionMap());

            Pale::ScopedTimerDetail::setProfilingEnabled(timerProfilingEnabled);
            Pale::ScopedTimerDetail::clearProfilingRecords();

            Pale::RenderProfilingCounters* desiredProfilingCounters =
                gpuCounterProfilingEnabled ? deviceProfilingCounters : nullptr;
            if (sceneGpu.profileCounters != desiredProfilingCounters) {
                sceneGpu.profileCounters = desiredProfilingCounters;
                tracerDirty = true;
            }
            if (desiredProfilingCounters != nullptr) {
                queue.memset(
                    desiredProfilingCounters,
                    0,
                    sizeof(Pale::RenderProfilingCounters)).wait();
            }

            Pale::PathTracerSettings activeTracerSettings =
                makeViewerDebugSettings(settings, viewImageMode, normalLossUseMeanDepth);
            const bool progressivePath = !interactivePreview && viewImageMode == ViewImageMode::Rendered &&
                Pale::usesForwardPaths(activeTracerSettings.integratorKind) && !activeTracerSettings.sharedHeightEnabled;
            if (!progressivePath || !continuePathPreview) {
                accumulatedPathSamples = 0;
                ++pathGeneration;
                pathGuidesReady = false;
            }
            if (!progressivePath && !interactivePreview) pathFilm.releaseDenoiser();
            if (progressivePath) {
                const auto remaining = activeTracerSettings.pathSamples - accumulatedPathSamples;
                activeTracerSettings.pathSampleOffset = accumulatedPathSamples;
                activeTracerSettings.pathSamples = std::min(remaining, std::clamp(accumulatedPathSamples, 1u, 4u));
            }
            if (interactivePreview) limitInteractiveRender(activeTracerSettings, movingPathBounces, movingSurfelLayers);
            // Replay samples the unit-source derivative independently. Keep one
            // primal sample for the viewport without paying for a full beauty pass.
            if (viewImageMode == ViewImageMode::AdjointDerivative)
                activeTracerSettings.pathSamples = 1u;

            if (tracerDirty) {
                tracer.getSettings() = activeTracerSettings;
                tracer.setScene(sceneGpu, *renderBuildProducts);
                tracerDirty = false;
            } else {
                tracer.getSettings() = activeTracerSettings;
            }

            std::vector<Pale::SensorGPU> renderSensors{sensor};
            renderSensors.front().frontDepthBuffer = viewImageMode == ViewImageMode::FrontDepth
                ? Pale::ensureFrontDepthBuffer(queue, sensor) : nullptr;
            const auto start = std::chrono::steady_clock::now();
            // Deleting the last primitive leaves a transparent canvas with no rays to trace.
            const bool hasPrimitives = sceneGpu.pointCount != 0u || sceneGpu.triangleCount != 0u;
            const bool readGroundDepth = viewImageMode == ViewImageMode::Rendered;
            const auto meshMode = activeTracerSettings.meshDisplay;
            const bool studio = Pale::pbr::usesStudioShading(meshMode);
            const bool surfacePreview = meshMode != Pale::pbr::Display::Rendered && !Pale::pbr::requiresMesh(meshMode);
            const bool cameraOnly = viewer::isDepthOrNormalView(viewImageMode) || surfacePreview;
            displayedPathGeneration = 0;
            previewStage = studio ? "Shading surfaces" : cameraOnly ? "Computing surface diagnostics" : "Rendering forward pass";
            if (cameraOnly) {
                // Settling the camera restores the full layer limit, but needs no lighting samples.
                if (hasPrimitives) tracer.renderCameraDiagnostics(renderSensors.front());
                else clearSensor(queue, renderSensors.front());
                if (surfacePreview) rawRenderPixels = std::make_shared<std::vector<float>>(Pale::downloadSensorRGBARAW(queue, sensor));
            } else if (progressivePath && hasPrimitives) {
                const auto batch = activeTracerSettings.pathSamples;
                const int grid = effectiveAaGrid(camera, activeTracerSettings, aaGrid);
                const bool wantGuides = viewportDenoise && accumulatedPathSamples > 0 && accumulatedPathSamples + batch >=
                    std::min(settings.pathSamples, static_cast<uint32_t>(denoiseStartSample)) && !desiredProfilingCounters;
                accumulateViewportPaths(sensor, grid, accumulatedPathSamples, wantGuides, true, pathGuidesReady, denoiseError);
                accumulatedPathSamples += batch;
                if (!keepFilteredDisplay)
                    rawRenderPixels = std::make_shared<std::vector<float>>(pathFilm.readRaw());
                displayedPathGeneration = pathGeneration;
            } else {
                auto aa = hasPrimitives && viewImageMode == ViewImageMode::Rendered && !interactivePreview
                    ? renderSurfelAa(tracer, queue, sensor, aaGrid) : std::vector<float>{};
                clearSensor(queue, renderSensors.front());
                if (readGroundDepth) tracer.getSettings().computeSurfaceDiagnostics = true;
                if (hasPrimitives) tracer.renderForward(renderSensors);
                rawRenderPixels = std::make_shared<std::vector<float>>(
                    aa.empty() ? Pale::downloadSensorRGBARAW(queue, sensor) : std::move(aa));
            }
            previewStage = "Computing preview diagnostics";
            if (!cameraOnly) runViewerAdjointPass(renderSensors, activeTracerSettings);
            const auto stop = std::chrono::steady_clock::now();
            Pale::RenderProfilingCounters counters{};
            if (desiredProfilingCounters)
                queue.memcpy(&counters, desiredProfilingCounters, sizeof(counters)).wait_and_throw();
            publishRenderProfile(std::chrono::duration<double, std::milli>(stop - start).count(),
                                 Pale::ScopedTimerDetail::snapshotProfilingRecords(), counters);

            // New integration samples stay on the GPU between filter updates. Keep the
            // existing texture, screenshot, camera and overlay data together until publication.
            if (keepFilteredDisplay) {
                cameraDirty = renderRequested = false;
                return;
            }
            if (viewImageMode != ViewImageMode::Rendered) renderPixels = Pale::downloadSensorRGBA(queue, sensor);
            debugDisplayBuffers.invalidate();
            if (readGroundDepth) {
                debugDisplayBuffers.medianDepth = std::make_shared<std::vector<float>>(
                    Pale::downloadFloatBuffer(queue, sensor.medianDepthBuffer, static_cast<std::size_t>(renderWidth) * renderHeight));
            }
            if (sensor.meshInstanceIndexBuffer) debugDisplayBuffers.meshInstances = Pale::downloadUint32Buffer(
                queue, sensor.meshInstanceIndexBuffer, size_t(renderWidth) * renderHeight);
            displayedOrbit = orbit;
            displayedBounds = bounds;
            displayedCameraSource = cameraSource;
            displayedCamera = camera;
            displayedRenderWidth = renderWidth;
            displayedRenderHeight = renderHeight;
            // Prepare diagnostic data on the renderer thread too: some views
            // launch their own SYCL kernels. OpenGL upload stays on the UI thread.
            if (viewImageMode != ViewImageMode::Rendered) {
                ensureDebugDisplayBuffer(viewImageMode, true);
            }
            cameraDirty = false;
            renderRequested = false;
            } catch(...) {
                previewPublication.finish(false,restorePublishedPreview);
                throw;
            }
        };

        const auto updateWalkNavigation = [&](OrbitCamera& camera) {
            // Consume the captured GLFW cursor once across both idle and preview-worker frames.
            double cursorX, cursorY;
            glfwGetCursorPos(window, &cursorX, &cursorY);
            const ImVec2 delta{static_cast<float>(cursorX - walkCursorX), static_cast<float>(cursorY - walkCursorY)};
            walkCursorX = cursorX;
            walkCursorY = cursorY;
            walkSpeed = std::clamp(walkSpeed * std::exp(navigationWheel() * 0.2f), 0.01f, 1000.0f);
            const glm::vec3 direction{
                static_cast<float>(ImGui::IsKeyDown(ImGuiKey_D)) - static_cast<float>(ImGui::IsKeyDown(ImGuiKey_A)),
                static_cast<float>(ImGui::IsKeyDown(ImGuiKey_W)) - static_cast<float>(ImGui::IsKeyDown(ImGuiKey_S)),
                static_cast<float>(ImGui::IsKeyDown(ImGuiKey_E)) - static_cast<float>(ImGui::IsKeyDown(ImGuiKey_Q))};
            const bool looking = delta.x != 0.0f || delta.y != 0.0f;
            const bool moving = glm::dot(direction, direction) > 0.0f;
            if (looking) camera.lookAround(delta);
            if (moving) {
                const float speedMultiplier = io.KeyShift ? 4.0f : (io.KeyAlt ? 0.25f : 1.0f);
                camera.walk(direction, walkSpeed * speedMultiplier * std::min(io.DeltaTime, 0.1f));
            }
            return looking || moving;
        };

        const auto releaseWalkCursor = [&] {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            if (glfwRawMouseMotionSupported()) {
                glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
            }
        };
        const auto walkExitRequest = [&]() -> std::optional<bool> {
            if (!glfwGetWindowAttrib(window, GLFW_FOCUSED) ||
                viewerKeyPressed(ImGuiKey_Escape) || walkMouseClicked(ImGuiMouseButton_Right)) return true;
            if (viewerKeyPressed(ImGuiKey_Enter) || viewerKeyPressed(ImGuiKey_Backslash) ||
                walkMouseClicked(ImGuiMouseButton_Left)) return false;
            return std::nullopt;
        };
        const auto finishWalkNavigation = [&](bool cancel) {
            if (!walkNavigationActive) {
                return;
            }
            if (cancel) {
                orbit = orbitBeforeWalk;
                cameraSource = cameraSourceBeforeWalk;
            }
            walkNavigationActive = false;
            releaseWalkCursor();
            viewportPickArmed = false;
            pressedLightMarker.reset();
            viewportGizmoMouseCapture = false;
            cameraDirty = true;
            tracerDirty = true;
            renderRequested = true;
        };

        bool resetOrbitRequested = false;
        const auto resetOrbitView = [&]() {
            finishWalkNavigation(false);
            orbit = initialOrbit;
            orbit.target = !gltf.path.empty() ? gltf.center : glm::vec3(0.f);
            cameraImageView.reset();
            cameraSource = CameraSource::Viewport;
            cameraDirty = true;
            tracerDirty = true;
            renderRequested = true;
        };

        bool cloudShown = false, anySurfelLightShown = false;
        std::vector<bool> groupShown, surfelLightShown;
        const auto refreshSurfelHierarchy = [&] {
            if (sceneTreeDirty) {
                emitterHierarchy.emitters.clear();
                cloudShown = anySurfelLightShown = false;
                groupShown.clear();
                surfelLightShown.clear();
                sceneTreeSurfelCount = 0;
                sceneTreeGroups.clear();
                if (auto handle = firstPointCloudHandle(scene)) {
                    if (auto cloud = assetAccessor.getPointCloud(*handle); cloud && !cloud->points.empty()) {
                        cloudShown = buildProducts.pointCloudIndexById.contains(*handle);
                        for (const auto& geometry : cloud->points) {
                            for (std::size_t i = 0; i < std::min(geometry.positions.size(), geometry.powers.size()); ++i) {
                                if (geometry.powers[i] <= 0) continue;
                                emitterHierarchy.emitters.push_back(sceneTreeSurfelCount + i);
                                surfelLightShown.push_back(cloudShown && viewer::surfelVisible(geometry, i));
                                anySurfelLightShown |= surfelLightShown.back();
                            }
                            sceneTreeSurfelCount += geometry.positions.size();
                        }
                        const auto& block = cloud->points.front();
                        sceneTreeGroups = block.groups;
                        for (const auto& group : sceneTreeGroups) {
                            const auto end = group.first + group.count;
                            const bool shown = cloudShown && (end > block.hidden.size() ||
                                std::find(block.hidden.begin() + group.first, block.hidden.begin() + end, 0) != block.hidden.begin() + end);
                            groupShown.push_back(shown);
                        }
                    }
                }
                emitterHierarchy.build(sceneTreeGroups);
                sceneTreeDirty = false;
            }
        };
        const auto makeSceneGroups=[&] {
            const auto areaLights=collectAreaLights(scene);
            refreshSurfelHierarchy();
            using Kind = viewer::SceneItemKind;
            std::vector<viewer::SceneTreeGroup> sceneGroups{{"Geometry", Kind::AllGeometry, {}},
                {"Emitters", Kind::AllEmitters, {}}, {"Cameras", Kind::AllCameras, {}}};
            auto& geometry = sceneGroups[0];
            auto& emitters = sceneGroups[1];
            auto& cameras = sceneGroups[2];
            if (sceneTreeSurfelCount) geometry.items.push_back({Kind::Geometry, 0,
                "Surfels · " + std::to_string(sceneTreeSurfelCount), "All surfels, including emitters",
                viewer::ui::Icon::Cube, sceneSelectionKind == Kind::Geometry,
                static_cast<int>(sceneTreeSurfelCount), selectedViewportSurfel(), cloudShown});
            for (std::size_t i = 0; i < sceneTreeGroups.size(); ++i) {
                const auto& group = sceneTreeGroups[i];
                const bool cluster = emitterHierarchy.isCluster[i];
                if (group.count == 1 && std::binary_search(sceneTreeEmitterIndices.begin(),
                        sceneTreeEmitterIndices.end(), group.first)) continue;
                const bool pickedMember = cluster && sceneSelectionKind == Kind::SurfelEmitter &&
                    selectedSurfelEditorIndex >= 0 && std::size_t(selectedSurfelEditorIndex) >= group.first &&
                    std::size_t(selectedSurfelEditorIndex) < group.first + group.count;
                auto& category = cluster ? emitters : geometry;
                category.items.push_back({Kind::SurfelGroup, static_cast<int>(i), group.name,
                    std::to_string(group.count) + (cluster ? " linked emitter surfels" : " beta surfels"),
                    cluster ? viewer::ui::Icon::Light : viewer::ui::Icon::Cube,
                    pickedMember || (sceneSelectionKind == Kind::SurfelGroup && selectedSurfelGroup == static_cast<int>(i)),
                    0, -1, groupShown[i]});
            }
            int meshOrdinal=0;
            for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent,Pale::TagComponent>().each()) {
                Pale::Entity entity(id,scene.get());
                if (!entity.hasComponent<Pale::AreaLightComponent>())
                    geometry.items.push_back({Kind::Mesh, meshOrdinal, tag.tag, "Source triangle mesh", viewer::ui::Icon::Cube,
                        sceneSelectionKind == Kind::Mesh && selectedTreeEntity == tag.tag, 0, -1, mesh.visible});
                ++meshOrdinal;
            }
            geometry.visible = std::any_of(geometry.items.begin(), geometry.items.end(),
                [](const auto& item) { return item.visible.value_or(false); });
            bool lightsShown = anySurfelLightShown;
            for (std::size_t i = 0; i < areaLights.size(); ++i) {
                auto light = areaLights[i];
                const bool shown = meshVisible(light);
                lightsShown |= shown;
                emitters.items.push_back({Kind::Emitter, static_cast<int>(i), entityName(light), "Mesh area emitter",
                    viewer::ui::Icon::Light, sceneSelectionKind == Kind::Emitter && selectedLightIndex == static_cast<int>(i),
                    0, -1, shown});
            }
            emitters.visible = lightsShown;
            const auto& singles = emitterHierarchy.standalone;
            emitters.total = emitters.items.size() + singles.size();
            const auto addSurfelEmitterRow=[&](std::size_t index) {
                const auto name = surfelEmitterName(sceneTreeGroups, index);
                const auto slot = std::lower_bound(sceneTreeEmitterIndices.begin(), sceneTreeEmitterIndices.end(), index)
                                - sceneTreeEmitterIndices.begin();
                emitters.items.push_back({Kind::SurfelEmitter, static_cast<int>(index), name, "Beta surfel area emitter",
                    viewer::ui::Icon::Light, sceneSelectionKind == Kind::SurfelEmitter && selectedSurfelEditorIndex == static_cast<int>(index),
                    0, -1, surfelLightShown[slot]});
            };
            for (std::size_t i = 0; i < std::min<std::size_t>(singles.size(), 256); ++i)
                addSurfelEmitterRow(singles[i]);
            if (singles.size() > 256 && selectedSurfelEditorIndex >= 0 &&
                std::binary_search(singles.begin() + 256, singles.end(), std::size_t(selectedSurfelEditorIndex)))
                addSurfelEmitterRow(selectedSurfelEditorIndex);
            for (std::size_t i=0;i<buildProducts.cameraGPUs.size();++i)
                cameras.items.push_back({viewer::SceneItemKind::Camera,static_cast<int>(i),buildProducts.cameraGPUs[i].name,"Calibrated camera · fixed pose and intrinsics",viewer::ui::Icon::Camera,(cameraSource==CameraSource::SceneXml || sceneSelectionKind==viewer::SceneItemKind::Camera) && selectedSceneCameraIndex==static_cast<int>(i)});
            if (!sceneTreeGroups.empty())
                std::swap(geometry, emitters);
            return sceneGroups;
        };

        const auto changeVisibility = [&](const viewer::SceneTreeVisibility& target) {
            using Kind = viewer::SceneItemKind;
            if (target.revision != sceneRevision || sceneRebuildPending) return;
            const auto kind = target.kind;
            const auto index = static_cast<std::size_t>(target.index);
            if (kind == Kind::AllGeometry || kind == Kind::Mesh) {
                int ordinal = 0;
                for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each()) {
                    if ((kind == Kind::AllGeometry || ordinal == target.index) &&
                        !Pale::Entity(id, scene.get()).hasComponent<Pale::AreaLightComponent>())
                        mesh.visible = target.visible;
                    ++ordinal;
                }
            }
            if (kind == Kind::AllEmitters || kind == Kind::Emitter) {
                auto lights = collectAreaLights(scene);
                for (std::size_t i = 0; i < lights.size(); ++i)
                    if ((kind == Kind::AllEmitters || i == index) && lights[i].hasComponent<Pale::MeshComponent>())
                        lights[i].getComponent<Pale::MeshComponent>().visible = target.visible;
            }
            const bool wholeCloud = kind == Kind::AllGeometry || kind == Kind::Geometry;
            const bool subset = kind == Kind::SurfelGroup || kind == Kind::SurfelEmitter ||
                                (kind == Kind::AllEmitters && !sceneTreeEmitterIndices.empty());
            if (auto entity = firstPointCloudEntity(scene); entity && (wholeCloud || subset)) {
                auto& component = entity.getComponent<Pale::PointCloudComponent>();
                const auto cloud = assetAccessor.getPointCloud(component.pointCloudID);
                if (wholeCloud) {
                    // A cloud eye preserves a partial selection. If every group
                    // was hidden individually, showing the cloud reveals all.
                    if (cloud && target.visible) {
                        for (auto& block : cloud->points) {
                            if (kind == Kind::AllGeometry || std::find(block.hidden.begin(), block.hidden.end(), 0) == block.hidden.end())
                                block.hidden.clear();
                        }
                    }
                    component.visible = target.visible;
                } else if (cloud) {
                    if (kind == Kind::SurfelGroup && index >= sceneTreeGroups.size()) return;
                    std::size_t offset = 0;
                    for (auto& block : cloud->points) {
                        viewer::setSurfelVisibility(block, component.visible, target.visible, [&](std::size_t i) {
                            if (kind == Kind::AllEmitters) return i < block.powers.size() && block.powers[i] > 0;
                            if (kind == Kind::SurfelEmitter) return offset + i == index;
                            const auto& group = sceneTreeGroups[index];
                            return offset + i >= group.first && offset + i - group.first < group.count;
                        });
                        offset += block.positions.size();
                    }
                    if (target.visible) component.visible = true;
                }
            }
            // Viewport-only changes never fork a live run or edit the source PLY.
            requestSceneRebuild();
        };

        const auto deleteTreeItem = [&](const viewer::SceneTreeDeletion& target) {
            using Kind = viewer::SceneItemKind;
            if (target.revision != sceneRevision || sceneRebuildPending) return;
            const auto kind = target.kind;
            const auto index = static_cast<std::size_t>(target.index);
            const auto handle = firstPointCloudHandle(scene);
            const auto cloud = handle ? assetAccessor.getPointCloud(*handle) : nullptr;

            if (kind == Kind::Surfel || kind == Kind::SurfelEmitter) {
                deleteSurfel(target.index);
            } else if (kind == Kind::SurfelGroup) {
                if (!cloud || cloud->points.empty() || index >= cloud->points.front().groups.size()) return;
                auto& geometry = cloud->points.front();
                const auto group = geometry.groups[index];
                recordEdit("Delete surfel group", [&] {
                    return viewer::rememberSurfelErase(cloud, geometry, {group.first, group.count});
                }, EditScope::Snapshot, 0, group.count * surfelBytes);
                eraseSurfels(geometry, [&](std::size_t i) { return i >= group.first && i < group.first + group.count; });
            } else {
                std::vector<Pale::Entity> toRemove;
                if (kind == Kind::AllEmitters || kind == Kind::Emitter) {
                    const auto lights = collectAreaLights(scene);
                    if (kind == Kind::AllEmitters) toRemove = lights;
                    else if (index < lights.size()) toRemove.push_back(lights[index]);
                }
                if (kind == Kind::AllGeometry || kind == Kind::Mesh) {
                    std::size_t ordinal = 0;
                    for (auto id : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>()) {
                        Pale::Entity entity(id, scene.get());
                        if (!entity.hasComponent<Pale::AreaLightComponent>() &&
                            (kind == Kind::AllGeometry || ordinal == index))
                            toRemove.push_back(entity);
                        ++ordinal;
                    }
                }
                const bool deletingCameras = kind == Kind::Camera || kind == Kind::AllCameras;
                Pale::Entity previousCamera;
                if (deletingCameras) {
                    const auto cameras = sceneCameraEntities(scene);
                    if (kind == Kind::AllCameras) toRemove = cameras;
                    else if (index < cameras.size()) toRemove.push_back(cameras[index]);
                    if (toRemove.empty()) return;
                    recordCameras(kind == Kind::AllCameras ? "Delete all cameras" : "Delete camera");
                    if (static_cast<std::size_t>(selectedSceneCameraIndex) < cameras.size()) {
                        previousCamera = cameras[selectedSceneCameraIndex];
                        if (cameraSource == CameraSource::SceneXml && std::find(toRemove.begin(), toRemove.end(), previousCamera) != toRemove.end()) {
                            orbit = makeOrbitCameraFromSceneCamera(buildProducts.cameraGPUs[selectedSceneCameraIndex], bounds, orbit);
                            cameraSource = CameraSource::Viewport;
                        }
                    }
                } else {
                    const bool clear = cloud && (kind == Kind::Geometry || kind == Kind::AllGeometry);
                    const bool eraseLights = cloud && kind == Kind::AllEmitters && !sceneTreeEmitterIndices.empty();
                    if (!clear && !eraseLights && toRemove.empty()) return;
                    const char* label = kind == Kind::AllGeometry ? "Delete all geometry" :
                        kind == Kind::AllEmitters ? "Delete all emitters" : kind == Kind::Geometry ? "Delete all surfels" :
                        kind == Kind::Emitter ? "Delete area light" : "Delete mesh";
                    recordRemoval(label, toRemove, clear || eraseLights ? cloud : nullptr, clear);
                    if (clear) {
                        // History took the old blocks. Keep one empty, editable block.
                        cloud->points.emplace_back();
                    } else if (eraseLights) {
                        for (auto& geometry : cloud->points)
                            eraseSurfels(geometry, [&](std::size_t i) {
                                return i < geometry.powers.size() && geometry.powers[i] > 0;
                            });
                    }
                }
                for (auto entity : toRemove) {
                    const auto name = entityName(entity);
                    if (deletingCameras) {
                        removedSensors.insert(name);
                        std::erase_if(addedCameras, [&](const auto& camera) { return camera.name == name; });
                    } else {
                        removedShapes.insert(name);
                        if (name.starts_with("RuntimeMesh: ")) {
                            currentRuntimeMeshPath.clear();
                            meshPathBuffer.fill('\0');
                            meshStatus = "Removed runtime mesh";
                        }
                    }
                    scene->destroyEntity(entity);
                }
                if (deletingCameras) {
                    const auto cameras = sceneCameraEntities(scene);
                    const auto it = std::find(cameras.begin(), cameras.end(), previousCamera);
                    selectedSceneCameraIndex = it == cameras.end() ? 0 : static_cast<int>(it - cameras.begin());
                    cameraDirty = true;
                }
            }
            clearDeletedSelection();
            surfelEditorStatus.clear();
            rebuildSceneGpu();
        };

        const auto writePreviewEvent = [&](const char* name, const std::string* error = nullptr) {
            try {
                YAML::Node event;
                event["event"] = name;
                event["activity"] = previewActivity;
                if (const char* stage = previewStage.load()) event["stage"] = stage;
                event["unix_ms"] = viewer::jsonNumber(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
                event["elapsed_ms"] = viewer::jsonNumber(previewWatchdog.elapsedMilliseconds());
                event["scene"] = previewJobScene.string();
                event["pointcloud"] = previewJobPointCloud.string();
                event["view"] = previewJobView;
                if (error) {
                    event["error"] = *error;
                    event["failure"] = viewer::jsonNumber(previewRecovery.failures());
                    event["width"] = viewer::jsonNumber(renderWidth);
                    event["height"] = viewer::jsonNumber(renderHeight);
                    event["scene_upload_pending"] = sceneUploadPending;
                    event["loaded_generation"] = viewer::jsonNumber(training.loadedGeneration);
                }
                std::filesystem::create_directories(previewDiagnosticsLog.parent_path());
                std::ofstream output;
                output.exceptions(std::ios::failbit | std::ios::badbit);
                output.open(previewDiagnosticsLog, std::ios::app);
                viewer::writeJsonValue(output, event);
                output << '\n';
                output.close();
            } catch (const std::exception& error) {
                Pale::Log::PA_WARN("Cannot write preview diagnostics: {}", error.what());
            }
        };
        const auto recordPreviewFailure=[&](const std::string& error) {
            previewRecovery.fail(error);
            tracerDirty=true;
            renderRequested=true;
            Pale::Log::PA_ERROR("Preview failed during {} (failure {}): {}",previewActivity,previewRecovery.failures(),error);
            writePreviewEvent("preview_failure", &error);
        };
        const auto recordLongPreview = [&](const char* event, const char* status) {
            const char* stage = previewStage.load();
            Pale::Log::PA_INFO("{} · {} · {:.1f} s elapsed", status, stage ? stage : previewActivity,
                previewWatchdog.elapsedMilliseconds() / 1000.0);
            writePreviewEvent(event);
        };
        const auto drawPreviewFailureNotice=[&](const viewer::ViewportCanvas& canvas,bool busy) {
            if(previewRecovery.error().empty())return false;
            const auto cursor=ImGui::GetCursorScreenPos();
            ImGui::SetCursorScreenPos(ImVec2(canvas.min.x+50,canvas.min.y+8));
            ImGui::PushStyleColor(ImGuiCol_ChildBg,ImVec4(.13f,.14f,.16f,.98f));
            ImGui::BeginChild("Preview recovery",ImVec2(std::min(620.f,std::max(120.f,canvas.size.x-65)),std::min(180.f,std::max(75.f,canvas.size.y-20))),ImGuiChildFlags_Borders);
            ImGui::TextColored(previewRecovery.failed()?ImVec4(1,.65f,.35f,1):viewer::ui::green,"%s",
                previewRecovery.failed()?(previewRecovery.paused()?"Preview paused after repeated failures":"Preview update failed; retrying"):"Preview recovered");
            ImGui::TextWrapped("%s",previewRecovery.error().c_str());
            if(previewRecovery.failed()) {
                if(busy)ImGui::BeginDisabled();
                if(ImGui::Button("Retry preview")) {
                    previewRecovery.manualRetry();
                    if(busy)queuedRefresh=true;else renderRequested=true;
                }
                if(busy)ImGui::EndDisabled();
                if(busy&&ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("The current preview must finish before retrying.");
            } else if(ImGui::Button("Dismiss"))previewRecovery.dismiss();
            ImGui::SameLine();if(ImGui::Button("Copy error"))
                ImGui::SetClipboardText(previewRecovery.error().c_str());
            ImGui::TextWrapped("Details: %s",previewDiagnosticsLog.string().c_str());
            const bool hovered=ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
            ImGui::EndChild();ImGui::PopStyleColor();ImGui::SetCursorScreenPos(cursor);
            return hovered;
        };

        std::optional<std::filesystem::path> requestedExamplePreset;
        std::optional<viewer::SurfelFdControls::View> requestedFixture;
        const auto drawSurfelChecks = [&] {
            if (auto view = surfelChecks.draw(!training.openingSaved()))
                requestedFixture = std::move(view);
        };
        const auto drawApplicationMenu=[&](bool busy) {
            std::optional<viewer::TrainingLaunch> launch;
            if (ImGui::BeginMainMenuBar()) {
                const bool imageMode = showImageInspector;
                viewer::ui::editorTabs(showImageInspector);
                if (imageMode) {
                    imageInspector.drawOpenMenu();
                    ImGui::EndMainMenuBar();
                    return launch;
                }
                if (ImGui::BeginMenu("File")) {
                    const bool canBrowse = !training.openingSaved() && !sceneBrowser.active();
                    if (imageInspector.drawOpenMenu(!sceneBrowser.active())) showImageInspector = true;
                    if (ImGui::MenuItem("Open mesh file...", nullptr, false, canBrowse))
                        browseScene(SceneSelection::MeshFile);
                    if (ImGui::MenuItem("Open mesh folder...", nullptr, false, canBrowse))
                        browseScene(SceneSelection::MeshFolder);
                    if (ImGui::MenuItem("New empty scene", nullptr, false, !training.openingSaved()))
                        requestedExamplePreset = std::filesystem::path(PALE_DEFAULT_ASSET_DIR) / "EmptyScene" / "viewer.yaml";
                    if (ImGui::BeginMenu("Example scenes", !training.openingSaved())) {
                        if (ImGui::MenuItem("Default"))
                            requestedExamplePreset = std::filesystem::path(PALE_DEFAULT_ASSET_DIR) / "NewScene" / "viewer.yaml";
                        if (ImGui::MenuItem("The Clearing"))
                            requestedExamplePreset = starterPresetPath;
                        ImGui::Separator();
                        const auto exampleRoot = starterPresetPath.parent_path().parent_path() / "PathTracing";
                        for (const auto& [label, directory] : {std::pair{"Fox in hematite", "FoxReflection"},
                                {"Diffuse color bleeding", "ColorBleeding"}, {"Cornell box", "CornellBox"}}) {
                            const auto preset = exampleRoot / directory / "viewer.yaml";
                            std::error_code ec;
                            const bool installed = std::filesystem::is_regular_file(preset, ec);
                            if (ImGui::MenuItem(label, nullptr, false, installed)) requestedExamplePreset = preset;
                            if (!installed && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                                ImGui::SetTooltip("Missing scene preset: %s", preset.string().c_str());
                        }
                        ImGui::EndMenu();
                    }
                    ImGui::EndMenu();
                }
                if (ImGui::BeginMenu("Edit")) {
                    const bool pending = editQueued();
                    if (ImGui::MenuItem("Undo", "Ctrl+Z", false, pending || history.canUndo())) history.request(false, pending);
                    if (ImGui::MenuItem("Redo", "Ctrl+Shift+Z", false, history.canRedo())) history.request(true, pending);
                    if (ImGui::BeginMenu("Undo History", !pending && history.size() != 0)) {
                        for (int i = static_cast<int>(history.size()); i >= 0; --i) {
                            ImGui::PushID(i);
                            if (ImGui::MenuItem(history.label(i), nullptr, history.position() == std::size_t(i)))
                                history.seek(i);
                            ImGui::PopID();
                        }
                        ImGui::EndMenu();
                    }
                    ImGui::EndMenu();
                }
                if (ImGui::BeginMenu("Reconstruction")) {
                    if (ImGui::MenuItem("Training setup"))
                        requestedReconstructionTab = viewer::ui::ReconstructionTab::TrainingSetup;
                    if (ImGui::MenuItem("Emitter reconstruction"))
                        requestedReconstructionTab = viewer::ui::ReconstructionTab::Emitters;
                    if (training.drawRunMenuItem(busy && training.useWorkingSnapshot))
                        launch = viewer::TrainingLaunch::Primary;
                    if (training.drawBasisActions(true, optimizationFolderAnchor))
                        requestedReconstructionTab = viewer::ui::ReconstructionTab::TrainingSetup;
                    ImGui::Separator();
                    if (ImGui::MenuItem("Export mesh"))
                        requestedReconstructionTab = viewer::ui::ReconstructionTab::ExportMesh;
                    if(ImGui::MenuItem("Open previous reconstruction...",nullptr,false,!training.process.active()&&!training.openingSaved()))
                        training.openReconstructionBrowser();
                    if(ImGui::MenuItem("Open output folder",nullptr,false,training.hasCurrentRun()))
                        training.openRunOutputFolder();
                    if(training.continuesSavedRun()) {
                        const bool available=!training.process.active()&&!training.openingSaved();
                        if(ImGui::MenuItem("Start new reconstruction",nullptr,false,available&&(!busy||!training.useWorkingSnapshot)))
                            launch=viewer::TrainingLaunch::New;
                        if(!training.usingBasis() && ImGui::MenuItem("Mark as completed",nullptr,false,available))training.markSavedRunCompleted();
                    }
                    ImGui::EndMenu();
                }
                if (ImGui::BeginMenu("Tests")) {
                    if (ImGui::MenuItem("Surfel finite differences…")) surfelChecks.open();
                    ImGui::EndMenu();
                }
                if (ImGui::BeginMenu("Window")) {
                    ImGui::MenuItem(viewer::ui::sceneTreeTitle, nullptr, &showSceneTree);
                    ImGui::MenuItem("Run monitor", nullptr, &showTrainingProgress);
                    ImGui::MenuItem(viewer::ui::consoleTitle, nullptr, &showConsole);
                    if (ImGui::MenuItem("Restore workspace layout")) dockLayoutInitialized=false;
                    ImGui::Separator();
                    ImGui::MenuItem("Profiling", nullptr, &showProfilingWindow);
                    ImGui::EndMenu();
                }
                ImGui::EndMainMenuBar();
            }
            return launch;
        };
        const auto gltfToolbar = [&] {
            return viewer::GltfToolbar{settings.meshDisplay, visibleMeshTriangles, bool(gltf.beforeTrainingMesh),
                                       gltf.path.empty() && !discoveredMesh.empty()};
        };
        const auto drawViewportStatus=[&](bool busy, bool comparing) {
            if (viewer::drawPreviewControls(autoRender)) {
                previewRecovery.manualRetry();
                if (busy) queuedRefresh = true;
                else renderRequested = true;
            }
            ImGui::SameLine();
            ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
            ImGui::SameLine();
            if (previewWatchdog.longRunning()) {
                if (ImGui::SmallButton("Copy diagnostics path"))
                    ImGui::SetClipboardText(previewDiagnosticsLog.string().c_str());
                ImGui::SameLine();
            }
            // Work begins and ends many times during a single gesture. Keep the
            // visible guidance unchanged and expose transient details on hover.
            const auto ui = busy ? busyGltf : gltfToolbar();
            if (ui.triangles)
                ImGui::TextDisabled("%zu triangles  ·  %u surfels  ·  %s", ui.triangles,
                    busy ? busyPointCount : sceneGpu.pointCount, training.sceneStatus());
            else ImGui::TextDisabled("%s  ·  %u surfels  ·  %s",
                training.sceneStatus(),
                busy?busyPointCount:sceneGpu.pointCount,
                (walkNavigationActive && !queuedWalkFinish) ? "WASD walk · Enter to finish" :
                comparing ? "EXR wheel exposure · Ctrl+wheel zoom" : "Drag orbit · RMB pan · Wheel zoom");
            if(ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::Text("Last preview: %.1f ms",busy?busyRenderMs:lastRenderMs);
                if (comparing)
                    ImGui::TextUnformatted("Scroll over the EXR to adjust exposure for the EXR and Rendered shading. Ctrl+wheel zooms both. Drag the EXR to pan.");
                if (ui.triangles) ImGui::TextUnformatted("Click a mesh or surfel to select it. Right-click a mesh for actions.");
                else ImGui::TextUnformatted("Fast preview limits splat events. Full quality returns when idle.");
                ImGui::TextUnformatted("Preview updates run in the background; navigation and edits remain available.");
                ImGui::EndTooltip();
            }
        };

        // Keep the same controls and geometry while the renderer owns the scene.
        // Scene-source changes wait for handoff; display choices can be queued.
        const auto drawViewportToolbar=[&](bool busy) {
            const bool trainingActive = training.process.active();
            auto ui = busy ? busyGltf : gltfToolbar();
            if (queuedView) ui.channel = Pale::pbr::Display::Rendered;
            ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x, 160.f));
            viewer::drawShadingSelector("##ViewportShading", ui, requestedMap);
            ImGui::SameLine();
            if (ImGui::GetContentRegionAvail().x < 140.f) ImGui::NewLine();
            ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x, 18.f * ImGui::GetFontSize()));
            const auto mode = requestedMap ? ViewImageMode::Rendered : queuedView.value_or(viewImageMode);
            if (const auto selected = viewer::drawViewSelector("##ViewportMode", mode,
                    requestedMap.value_or(ui.channel) != Pale::pbr::Display::Rendered)) {
                requestedMap.reset();
                if (busy) queuedView = *selected;
                else setViewImageMode(*selected);
            }
            if (ui.canLoadPaired) {
                ImGui::SameLine();
                const char* label = "Load paired mesh";
                if (ImGui::GetContentRegionAvail().x < ImGui::CalcTextSize(label).x + 2 * ImGui::GetStyle().FramePadding.x)
                    ImGui::NewLine();
                if (ImGui::Button(label)) loadPairedMesh = true;
                ImGui::SetItemTooltip("Add the exported mesh alongside the current surfels");
            }
            if (training.hasRun()) {
                ImGui::SameLine();
                if (ImGui::GetContentRegionAvail().x < 168.f) ImGui::NewLine();
                ImGui::SetNextItemWidth(168);
                const char* liveSource = trainingActive ? "Live training" : "Latest preview";
                const char* source = "Editable snapshot";
                switch (training.view) {
                    case viewer::TrainingView::Live: source = liveSource; break;
                    case viewer::TrainingView::Frozen: source = "Frozen preview"; break;
                    case viewer::TrainingView::Saved:
                        source = training.openedReconstruction ? "Saved reconstruction" : "Follow saved";
                        break;
                    case viewer::TrainingView::History: source = "Checkpoint history"; break;
                    case viewer::TrainingView::Snapshot: break;
                    case viewer::TrainingView::Initializer: source = "Dataset preview"; break;
                    case viewer::TrainingView::SceneFiles: source = "Scene files"; break;
                }
                if(ImGui::BeginCombo("##SceneSource",source)) {
                    if(!training.openedReconstruction&&(training.process.active()||(training.stopRequested&&training.live.IsMap()))&&ImGui::Selectable(liveSource,training.view==viewer::TrainingView::Live)) {
                        if(busy)queuedSceneSource=viewer::TrainingView::Live;else enterTrainingView(viewer::TrainingView::Live);
                    }
                    if(ImGui::Selectable(training.openedReconstruction?"Latest saved":"Follow saved",training.view==viewer::TrainingView::Saved)) {
                        if(busy)queuedSceneSource=viewer::TrainingView::Saved;else enterTrainingView(viewer::TrainingView::Saved);
                    }
                    if(ImGui::Selectable("Browse checkpoints...")) {training.requestedMonitorTab=2;showTrainingProgress=true;}
                    ImGui::Separator();
                    if(ImGui::Selectable("Edit latest saved snapshot")) {
                        if(busy)editLatestRequested=true;else editLatestSavedSnapshot();
                    }
                    if(hasWorkingSnapshot && modelReadOnly() && ImGui::Selectable("Return to edits")) {
                        if(busy)returnToEditsRequested=true;else restoreWorkingSnapshot();
                    }
                    ImGui::EndCombo();
                }
                // Keep the published iteration visible during live updates.
                const auto selectedView = queuedSceneSource.value_or(training.view);
                std::optional<uint64_t> requestedIteration;
                if (selectedView == viewer::TrainingView::History) {
                    requestedIteration = training.historyIteration;
                } else if (selectedView == viewer::TrainingView::Saved && training.view == viewer::TrainingView::Saved &&
                           pendingTrainingPreview && pendingTrainingPreview->run == training.runIdentity()) {
                    requestedIteration = pendingTrainingPreview->iteration;
                }
                const bool iterationLoading = requestedIteration && *requestedIteration != training.viewedIteration;
                std::string iterationLabel = ui.trainingMesh ? "Mesh checkpoint" : "Iteration " + std::to_string(training.viewedIteration);
                const std::string loadingLabel = iterationLoading
                    ? "→ " + std::to_string(*requestedIteration) + " (loading)" : "";
                if (!trainingActive && iterationLoading) iterationLabel += " " + loadingLabel;
                ImGui::SameLine();ImGui::TextColored(kUiAccent,"%s",iterationLabel.c_str());
                if(ImGui::IsItemHovered()) {
                    ImGui::BeginTooltip();
                    ImGui::Text("Surfel iteration: %llu",static_cast<unsigned long long>(training.viewedIteration));
                    if (!displayedOverlayPointCloud.empty())
                        ImGui::TextWrapped("Displayed PLY: %s", displayedOverlayPointCloud.c_str());
                    if(iterationLoading)
                        ImGui::Text("Loading checkpoint: %llu",static_cast<unsigned long long>(*requestedIteration));
                    if(training.hasCurrentRun())ImGui::Text("Run iteration: %llu",static_cast<unsigned long long>(training.integer("iteration")));
                    ImGui::TextUnformatted(modelReadOnly()?"Read-only inspection":source);
                    ImGui::EndTooltip();
                }
                if (training.canToggleLatestMesh(ui.trainingMesh)) {
                    ImGui::SameLine();
                    const float width = ImGui::CalcTextSize(training.latestMeshLabel(ui.trainingMesh)).x + 2.f * ImGui::GetStyle().FramePadding.x;
                    if (ImGui::GetContentRegionAvail().x < width) ImGui::NewLine();
                    training.drawLatestMeshButton(ui.trainingMesh, width);
                }
                if (trainingActive && !ui.trainingMesh) {
                    ImGui::SameLine();
                    const auto& style = ImGui::GetStyle();
                    const float followWidth = ImGui::GetFrameHeight() + ImGui::CalcTextSize("Follow live").x +
                        style.ItemInnerSpacing.x + style.ItemSpacing.x + ImGui::CalcTextSize("Update to latest").x +
                        2.f * style.FramePadding.x;
                    if (ImGui::GetContentRegionAvail().x < followWidth) ImGui::NewLine();
                    bool followLive = selectedView == viewer::TrainingView::Live;
                    const bool waitingForPreview = followLive && !canFreezeTrainingPreview();
                    if (waitingForPreview) ImGui::BeginDisabled();
                    if (ImGui::Checkbox("Follow live", &followLive)) {
                        if (training.checkpointNavigation == viewer::kLatestSavedCheckpoint)
                            training.checkpointNavigation.reset();
                        const auto next = followLive ? viewer::TrainingView::Live : viewer::TrainingView::Frozen;
                        if (busy) {
                            if (next == training.view) queuedSceneSource.reset();
                            else queuedSceneSource = next;
                        } else {
                            enterTrainingView(next);
                        }
                    }
                    if (waitingForPreview) ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip("%s", waitingForPreview ? "Waiting for the first live preview"
                            : "Follow the training preview or hold the displayed surfels");
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Update to latest")) {
                        queuedSceneSource.reset();
                        training.checkpointSelection.reset();
                        training.checkpointNavigation = viewer::kLatestSavedCheckpoint;
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Load the latest saved checkpoint and hold it in the viewport.");
                    if (iterationLoading) {
                        ImGui::SameLine();
                        ImGui::TextDisabled("%s", loadingLabel.c_str());
                    }
                }
            }
            ImGui::SameLine();
            const auto& style = ImGui::GetStyle();
            const float overlayWidth = 2.f * ImGui::GetFrameHeight() + ImGui::CalcTextSize("Gizmos").x
                + 2.f * style.ItemInnerSpacing.x;
            if (ImGui::GetContentRegionAvail().x < overlayWidth) ImGui::NewLine();
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, ImGui::GetContentRegionAvail().x - overlayWidth));
            ImGui::Checkbox("Gizmos", &gizmosEnabled);
            ImGui::SameLine(0.f, style.ItemInnerSpacing.x);
            if (ImGui::ArrowButton("##ViewportAidsMenu", ImGuiDir_Down)) ImGui::OpenPopup("ViewportAids");
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) ImGui::SetTooltip("Gizmo and overlay settings");
            if(ImGui::BeginPopup("ViewportAids")) {
                ImGui::SeparatorText("Viewport overlays");
                if(ImGui::Checkbox("Ground grid",&showViewportGrid)) {
                    if(busy)queuedRefresh=true;else updateDisplayTexture();
                }
                ImGui::SeparatorText("Gizmos");
                if(!gizmosEnabled)ImGui::BeginDisabled();
                ImGui::Checkbox("Navigation gizmo",&showNavigationGizmo);
                ImGui::Checkbox("Emitter markers",&showLightMarkers);
                ImGui::Checkbox("Camera gizmos",&showCameraGizmos);
                ImGui::Checkbox("Mesh transform handles", &showMeshGizmo);
                ImGui::Checkbox("Emitter transform handles",&showLightGizmo);
                ImGui::Checkbox("Surfel transform handles",&showSurfelGizmo);
                if(!gizmosEnabled)ImGui::EndDisabled();
                ImGui::SeparatorText("Transform coordinates");
                bool local=objectGizmoMode==ImGuizmo::LOCAL;
                if(ImGui::RadioButton("World",!local))objectGizmoMode=surfelGizmoMode=ImGuizmo::WORLD;
                ImGui::SameLine(); if(ImGui::RadioButton("Local",local))objectGizmoMode=surfelGizmoMode=ImGuizmo::LOCAL;
                ImGui::EndPopup();
            }
            ImGui::Separator();
        };

        const auto sceneNavigationCamera = [&]() -> const Pale::CameraGPU* {
            if (selectedSceneCameraIndex < 0 ||
                static_cast<std::size_t>(selectedSceneCameraIndex) >= buildProducts.cameraGPUs.size()) return nullptr;
            return &buildProducts.cameraGPUs[static_cast<std::size_t>(selectedSceneCameraIndex)];
        };
        struct ComparisonLayout {
            viewer::ViewportCanvas render;
            const viewer::ImageInspector* reference = nullptr;
            bool referenceActive = false;

            void zoomAt(viewer::CameraImageView& view, ImVec2 focus, float wheel) const {
                if (reference) reference->zoomAt(view, render, focus, wheel);
                else view.zoomAt(focus, render.min, render.size, wheel);
            }
        };
        const auto updateNavigationGizmo = [&](const ComparisonLayout& layout, OrbitCamera& pose,
                                               CameraSource& source, const Pale::CameraGPU* sceneCamera,
                                               const SceneBounds& sceneBounds, bool interactive, bool cameraImageReady) {
            using Action = viewer::NavigationGizmo::Action;
            const auto& canvas = layout.render;
            const bool usingSceneCamera = source == CameraSource::SceneXml && sceneCamera;
            const auto view = usingSceneCamera ? syclMatrixToGlm(sceneCamera->view) : pose.viewMatrix();
            const auto input = navigationGizmo.update(canvas, glm::mat3(view), gizmosEnabled && showNavigationGizmo,
                interactive && !layout.referenceActive && !ImGuizmo::IsUsingAny() && !pressedLightMarker,
                usingSceneCamera, !usingSceneCamera && pose.isOrthographic(), sceneCamera != nullptr);
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsMouseDown(ImGuiMouseButton_Middle) &&
                !ImGui::IsMouseDown(ImGuiMouseButton_Right)) viewportGizmoMouseCapture = false;
            if (input.capturesMouse && (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
                ImGui::IsMouseClicked(ImGuiMouseButton_Middle) || ImGui::IsMouseClicked(ImGuiMouseButton_Right))) {
                viewportGizmoMouseCapture = true;
            }
            bool cameraChanged = false;
            const bool dragging = input.action == Action::Orbit || input.action == Action::Zoom || input.action == Action::Pan;
            const bool moved = input.delta.y != 0.0f || (input.action != Action::Zoom && input.delta.x != 0.0f);
            if (input.action == Action::Camera) {
                source = usingSceneCamera ? CameraSource::Viewport : CameraSource::SceneXml;
                cameraChanged = true;
            } else if (input.action != Action::None && (!dragging || moved)) {
                const float zoom = -input.delta.y / 20.0f;
                if (usingSceneCamera && (input.action == Action::Zoom || input.action == Action::Pan)) {
                    if (cameraImageReady) {
                        if (input.action == Action::Pan) cameraImageView.drag(input.delta);
                        else layout.zoomAt(cameraImageView, {canvas.min.x + canvas.size.x * 0.5f,
                                                            canvas.min.y + canvas.size.y * 0.5f}, zoom);
                    }
                } else {
                    if (usingSceneCamera) {
                        pose = makeOrbitCameraFromSceneCamera(*sceneCamera, sceneBounds, pose);
                        source = CameraSource::Viewport;
                    }
                    switch (input.action) {
                        case Action::Orbit: pose.orbit(input.delta); break;
                        case Action::Snap: pose.snapToAxis(input.axis); break;
                        case Action::Zoom: pose.zoom(zoom); break;
                        case Action::Pan: pose.pan(input.delta); break;
                        case Action::Projection: pose.setOrthographic(!pose.isOrthographic()); break;
                        default: break;
                    }
                    cameraChanged = true;
                }
            }
            if (cameraChanged || (dragging && !usingSceneCamera)) interactionPreview.record(PreviewEdit::Camera);
            return std::pair{input.capturesMouse, cameraChanged};
        };

        const auto refreshLightMarkerMetadata=[&] {
            auto lights=collectAreaLights(scene);
            if(!lightMarkersDirty&&lightLocalCenters.size()==lights.size())return;
            lightLocalCenters.clear();
            for(auto light:lights) {
                glm::vec3 low(std::numeric_limits<float>::infinity()),high(-std::numeric_limits<float>::infinity());
                if(light.hasComponent<Pale::MeshComponent>())if(const auto mesh=assetAccessor.getMesh(light.getComponent<Pale::MeshComponent>().meshID))
                    for(const auto& part:mesh->submeshes)for(const auto& position:part.positions) {low=glm::min(low,position);high=glm::max(high,position);}
                lightLocalCenters.push_back(std::isfinite(low.x)?(low+high)*.5f:glm::vec3(0));
            }
            surfelLightMarkers.clear();
            auto entity=firstPointCloudEntity(scene);const auto handle=firstPointCloudHandle(scene);
            const auto asset=handle?assetAccessor.getPointCloud(*handle):nullptr;
            const auto transform=entity&&entity.hasComponent<Pale::TransformComponent>()?entity.getComponent<Pale::TransformComponent>().getTransform():glm::mat4(1);
            int index=0;
            if(asset)for(const auto& geometry:asset->points)for(std::size_t i=0;i<geometry.positions.size();++i,++index)
                if(i<geometry.powers.size()&&geometry.powers[i]>0)surfelLightMarkers.push_back({glm::vec3(transform*glm::vec4(geometry.positions[i],1)),index});
            lightMarkersDirty=false;
        };
        const auto publishDisplayedOverlays=[&] {
            // Publish picking data with its image. The busy UI keeps using the
            // last displayed map until the worker and GL upload both succeed.
            if (!debugDisplayBuffers.meshInstances.empty()) {
                if (displayedRevision != sceneRevision || displayedMeshes.names.empty()) {
                    displayedMeshMaterials.clear();
                    for (auto [id, mesh, tag] : scene->getAllEntitiesWith<Pale::MeshComponent, Pale::TagComponent>().each())
                        if (hasMeshMaterial(Pale::Entity(id, scene.get()))) displayedMeshMaterials.insert(tag.tag);
                }
                displayedMeshes = {displayedRenderWidth, displayedRenderHeight,
                                   std::move(debugDisplayBuffers.meshInstances), buildProducts.meshInstanceNames};
                const auto cloud = adjointCloud();
                displayedMeshes.firstSurfel = cloud.first;
                displayedMeshes.surfelCount = cloud.count;
            } else {
                displayedMeshes = {};
                displayedMeshMaterials.clear();
                meshOutline.destroy();
            }
            outlinedInstance = UINT32_MAX;
            displayedExportMetadata=captureExportMetadata();
            displayedExportRunConfig.clear();
            if(training.status["scene"].IsScalar()&&currentScenePath==std::filesystem::path(training.status["scene"].as<std::string>()))
                displayedExportRunConfig=viewer::findRunConfig(training.runDirectory());
            displayedLivePacket=livePacketLeases.retain(currentPointCloudPath);
            displayedRevision = sceneRevision;
            displayedViewingCamera = displayedCameraSource == CameraSource::SceneXml ? selectedSceneCameraIndex : -1;
            displayedCameraGizmos.clear();
            for (const auto& calibrated : buildProducts.cameraGPUs) {
                const float distance = glm::distance(Pale::sycl2glm(calibrated.pos), bounds.center);
                displayedCameraGizmos.push_back(viewer::makeCameraGizmo(calibrated,std::max(.03f, .075f*distance)));
            }
            refreshLightMarkerMetadata();displayedLightMarkers.clear();
            auto lights=collectAreaLights(scene);
            for(std::size_t i=0;i<lights.size();++i)
                if (meshVisible(lights[i]))
                    displayedLightMarkers.push_back({glm::vec3(lights[i].getComponent<Pale::TransformComponent>().getTransform()*glm::vec4(lightLocalCenters[i],1)),{static_cast<int>(i),-1},entityName(lights[i])});
            refreshSurfelHierarchy();
            for (std::size_t j = 0; j < surfelLightMarkers.size();) {
                const auto& marker = surfelLightMarkers[j];
                if (j < surfelLightShown.size() && !surfelLightShown[j]) { ++j; continue; }
                const int groupId = sceneTreeEmitterIndices.size() == surfelLightMarkers.size() &&
                                    sceneTreeEmitterIndices[j] == std::size_t(marker.editorIndex)
                    ? emitterHierarchy.groupByLight[j] : -1;
                if (groupId < 0 || sceneTreeGroups[groupId].first != std::size_t(marker.editorIndex)) {
                    displayedLightMarkers.push_back({marker.worldCenter, {-1, marker.editorIndex},
                        surfelEmitterName(sceneTreeGroups, marker.editorIndex)});
                    ++j;
                    continue;
                }
                const auto& group = sceneTreeGroups[groupId];
                glm::dvec3 center(0.);
                for (std::size_t k = 0; k < group.count; ++k)
                    center += glm::dvec3(surfelLightMarkers[j + k].worldCenter);
                displayedLightMarkers.push_back({glm::vec3(center / double(group.count)), {-1, marker.editorIndex},
                    group.name + " · " + std::to_string(group.count) + " linked surfels", group.count});
                j += group.count;
            }
            displayedOverlayPointCloud=currentPointCloudPath;displayedOverlayScene=currentScenePath;
            orbitVideoBounds = sceneOrbitBounds;
            if ((modelReadOnly() || displayedLivePacket) && !loadedTrainingSceneRun.empty() &&
                loadedTrainingSceneRun == training.runIdentity()) {
                orbitVideoDirectory = training.runDirectory();
            } else {
                orbitVideoDirectory = std::filesystem::absolute(currentPointCloudPath.empty() ? gltf.path : currentPointCloudPath).lexically_normal().parent_path();
                if (orbitVideoDirectory.filename() == "points") orbitVideoDirectory = orbitVideoDirectory.parent_path();
            }
        };
        const auto datasetReferenceRequest = [&](const Pale::CameraGPU& camera) {
            return DatasetReferenceRequest{displayedOverlayScene, displayedExportRunConfig,
                                           camera.name, camera.width, camera.height};
        };
        const auto drawDatasetComparison = [&](const viewer::ViewportCanvas& canvas,
                                               CameraSource source, const Pale::CameraGPU& camera,
                                               bool navigationCaptured) -> ComparisonLayout {
            if (!texture.id || source != CameraSource::SceneXml) return {canvas};
            const std::string key = displayedOverlayScene.string() + "/" + camera.name;
            if (key != cameraImageKey) {
                cameraImageView.reset();
                cameraImageKey = key;
            }
            if (!showDatasetReference || canvas.size.x < 2.0f) return {canvas};

            const auto request = datasetReferenceRequest(camera);
            if (datasetReferenceWork.valid() &&
                datasetReferenceWork.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                const bool matches = pendingDatasetReference == request;
                try {
                    auto next = datasetReferenceWork.get();
                    if (matches) {
                        datasetReference.setReference(std::move(next), exposureEV);
                        datasetReferenceError.clear();
                    }
                } catch (const std::exception& error) {
                    if (matches) datasetReferenceError = error.what();
                }
                if (matches) resolvedDatasetReference = std::move(pendingDatasetReference);
                pendingDatasetReference.reset();
            }
            if (resolvedDatasetReference != request && !datasetReferenceWork.valid()) {
                try {
                    pendingDatasetReference = request;
                    datasetReferenceWork = std::async(std::launch::async, loadDatasetReference, request, repositoryRoot);
                } catch (const std::exception& error) {
                    pendingDatasetReference.reset();
                    resolvedDatasetReference = request;
                    datasetReferenceError = error.what();
                }
            }

            if (resolvedDatasetReference != request || !datasetReferenceError.empty()) return {canvas};
            const auto [render, reference] = viewer::viewportComparisonCanvases(canvas, ImGui::GetStyle().ItemSpacing.x);
            const bool interactive = !navigationCaptured && !io.WantTextInput && !ImGui::GetTopMostPopupModal();
            const bool active = datasetReference.drawReference(reference, cameraImageView, exposureEV, interactive);
            refreshViewportExposure();
            return {render, &datasetReference, active};
        };
        const auto navigateCameraImage = [&](const ComparisonLayout& layout, bool pan, float wheel) {
            if (pan) cameraImageView.drag(io.MouseDelta);
            if (wheel != 0) layout.zoomAt(cameraImageView, io.MousePos, wheel);
        };
        const auto drawViewportToolRail=[&](ImVec2 canvas) {
            const auto after=ImGui::GetCursorScreenPos();ImGui::SetCursorScreenPos(ImVec2(canvas.x+8,canvas.y+42));ImGui::BeginGroup();
            for(const auto& [tool,icon,label]:std::array<std::tuple<int,viewer::ui::Icon,const char*>,4>{{
                {0,viewer::ui::Icon::Select,"Select"},{1,viewer::ui::Icon::Move,"Move selection"},
                {2,viewer::ui::Icon::Rotate,"Rotate selection"},{3,viewer::ui::Icon::Scale,"Scale selection"}}}) {
                if (viewer::ui::iconButton(label, icon, viewportTool == tool, ImVec2(30,30))) selectViewportTool(tool);
            }
            ImGui::EndGroup();ImGui::SetCursorScreenPos(after);
        };
        const auto adjointKernelStatus=[&] {
            auto status = Pale::adjointKernelProgressMessage();
            if(status.empty() && training.process.active()) status = training.adjointKernelStatus;
            return status;
        };
        const auto drawAdjointKernelStatus=[](const viewer::ViewportCanvas& canvas,const std::string& status) {
            if(status.empty() || canvas.size.x <= 48.f || canvas.size.y <= 42.f) return;
            const ImVec2 label(canvas.min.x+48.f,canvas.min.y+42.f);
            const ImVec2 limit(canvas.min.x+canvas.size.x,canvas.min.y+canvas.size.y);
            const auto textSize=ImGui::CalcTextSize(status.c_str());
            auto* draw=ImGui::GetWindowDrawList();
            draw->PushClipRect(canvas.min,limit,true);
            draw->AddRectFilled(label,ImVec2(label.x+textSize.x+16.f,label.y+textSize.y+10.f),
                ImGui::GetColorU32(viewer::ui::panel),4.f);
            draw->AddText(ImVec2(label.x+8.f,label.y+5.f),ImGui::GetColorU32(ImGuiCol_Text),status.c_str());
            draw->PopClipRect();
        };
        const auto drawViewportActivity = [&](const viewer::ViewportCanvas& canvas) {
            std::string label;
            if (!orbitVideoActive && previewWatchdog.visible()) {
                label = viewer::previewProgressLabel(previewWatchdog, previewActivity,
                    previewStage.load(), !texture.id, previewUsesGpu);
            } else if (training.openingSaved()) {
                label = "Loading saved reconstruction...";
            } else if (training.process.active() && !training.stopRequested && training.view == viewer::TrainingView::Live &&
                       training.trainingActivityTimer.longRunning()) {
                label = std::to_string(training.trainingActivityTimer.elapsedMilliseconds() / 1000) +
                    " s  ·  Reconstruction\n" + training.trainingActivity;
            } else return;
            const float line = ImGui::GetTextLineHeight();
            const float wrap = std::max(1.f, canvas.size.x - line - 44.f);
            const auto size = ImGui::CalcTextSize(label.c_str(), nullptr, false, wrap);
            const ImVec2 box(line + 24.f + size.x, size.y + 12.f);
            const ImVec2 min = texture.id
                ? ImVec2(canvas.min.x + 8.f, canvas.min.y + std::max(0.f, canvas.size.y - box.y - 10.f))
                : ImVec2(canvas.min.x + std::max(0.f, (canvas.size.x - box.x) * .5f),
                         canvas.min.y + std::max(0.f, (canvas.size.y - box.y) * .5f));
            const ImVec2 max(min.x + box.x, min.y + box.y);
            const ImVec2 textPos(min.x + line + 16.f, min.y + 6.f);
            auto* draw = ImGui::GetWindowDrawList();
            draw->PushClipRect(canvas.min, ImVec2(canvas.min.x + canvas.size.x, canvas.min.y + canvas.size.y), true);
            draw->AddRectFilled(min, max, ImGui::GetColorU32(viewer::ui::panel), 4.f);
            draw->AddRect(min, max, ImGui::GetColorU32(viewer::ui::border), 4.f);
            viewer::ui::drawSpinner(ImVec2(min.x + 8.f + line * .5f, textPos.y + line * .5f), line * .34f);
            draw->AddText(nullptr, 0.f, textPos, ImGui::GetColorU32(ImGuiCol_Text), label.c_str(), nullptr, wrap);
            draw->PopClipRect();
        };
        const auto drawDisplayedLightMarkers=[&](const Pale::CameraGPU& camera,ImVec2 origin,ImVec2 size,bool hoverable,
                viewer::SceneItemKind selectedKind,int selectedSurfel,int selectedArea) {
            std::optional<LightMarkerSelection> hovered;std::string name;float nearest=14.f*14.f;
            if(!gizmosEnabled||!showLightMarkers||walkNavigationActive)return hovered;
            auto* draw=ImGui::GetWindowDrawList();draw->PushClipRect(origin,ImVec2(origin.x+size.x,origin.y+size.y),true);
            const auto mouse=ImGui::GetMousePos();
            for(const auto& marker:displayedLightMarkers) {
                const auto screen=viewer::projectViewportPoint(camera,marker.center,{origin.x,origin.y},{size.x,size.y});if(!screen)continue;
                const ImVec2 point(screen->x+18,screen->y-18);
                if(point.x<origin.x||point.x>=origin.x+size.x||point.y<origin.y||point.y>=origin.y+size.y)continue;
                const bool selected=marker.selection.areaIndex>=0
                    ? selectedKind==viewer::SceneItemKind::Emitter&&selectedSurfel<0&&selectedArea==marker.selection.areaIndex
                    : selectedSurfel >= marker.selection.surfelIndex &&
                      std::size_t(selectedSurfel - marker.selection.surfelIndex) < marker.count;
                const float distance=(point.x-mouse.x)*(point.x-mouse.x)+(point.y-mouse.y)*(point.y-mouse.y);
                if(hoverable&&distance<nearest) {nearest=distance;hovered=marker.selection;name=marker.name;}
                const auto color=selected?IM_COL32(255,255,255,255):IM_COL32(255,201,75,255);
                draw->AddLine(ImVec2(screen->x,screen->y),point,IM_COL32(255,201,75,140));
                draw->AddCircleFilled(point,9,IM_COL32(25,23,18,235),16);draw->AddCircle(point,selected?11:7,color,16,1.5f);
                draw->AddCircleFilled(point,3,IM_COL32(255,201,75,255),12);
                for(int axis=0;axis<4;++axis) {const float a=axis*1.5707963f,x=std::cos(a),y=std::sin(a);draw->AddLine(ImVec2(point.x+x*5,point.y+y*5),ImVec2(point.x+x*9,point.y+y*9),color,1.5f);}
            }
            draw->PopClipRect();if(hovered) {ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);ImGui::SetTooltip("%s\nClick to select and edit",name.c_str());}
            return hovered;
        };
        const auto drawMeshOutline = [&](ImVec2 origin, ImVec2 size, viewer::SceneItemKind kind, const std::string& name) {
            uint32_t selected = kind == viewer::SceneItemKind::Mesh ? displayedMeshes.find(name) : UINT32_MAX;
            if (queuedScenePick && queuedScenePick->second == displayedRevision)
                selected = queuedScenePick->first.kind == viewer::SceneItemKind::Mesh
                    ? displayedMeshes.find(queuedScenePick->first.name) : UINT32_MAX;
            if (selected == UINT32_MAX || (pendingViewportEdit && pendingViewportEdit->action == ViewportAction::DeselectMesh))
                return;
            if (outlinedInstance != selected) {
                const auto rgba = displayedMeshes.outline(selected);
                if (rgba.empty()) return;
                try {
                    meshOutline.update(rgba, displayedMeshes.width, displayedMeshes.height);
                } catch (const std::exception& e) {
                    Pale::Log::PA_WARN("Mesh outline: {}", e.what());
                    meshOutline.destroy();
                }
                outlinedInstance = selected;
            }
            if (meshOutline.id)
                ImGui::GetWindowDrawList()->AddImage(toImTextureId(meshOutline.id), origin, {origin.x + size.x, origin.y + size.y});
        };
        const auto drawViewportActions = [&](const Pale::CameraGPU& camera, ImVec2 origin, ImVec2 size,
                glm::vec3 focus, bool imageHovered, bool lightMarkerHovered, bool allowEdits, int surfel, int activeCamera,
                Pale::pbr::Display channel, std::optional<int> xraySurfel = {}) {
            const bool canPoint = imageHovered && allowEdits && !walkNavigationActive && !ImGuizmo::IsUsingAny();
            const auto meshAtCursor = [&] {
                const auto mouse = ImGui::GetMousePos();
                return displayedMeshes.pick((mouse.x - origin.x) / size.x, (mouse.y - origin.y) / size.y);
            };
            const auto selectMesh = [&](uint32_t id) {
                if (id == UINT32_MAX) {
                    pendingViewportEdit = ViewportEdit{ViewportAction::DeselectMesh, displayedRevision};
                    queuedScenePick.reset();
                } else {
                    queuedScenePick = std::pair{viewer::SceneTreeItem{viewer::SceneItemKind::Mesh, int(id),
                        displayedMeshes.names[id], {}}, displayedRevision};
                    if (pendingViewportEdit && pendingViewportEdit->action == ViewportAction::DeselectMesh)
                        pendingViewportEdit.reset();
                }
            };
            std::optional<int> cameraMarker;
            if (gizmosEnabled && showCameraGizmos)
                cameraMarker = viewer::drawCameraGizmos(displayedCameraGizmos, displayedViewingCamera, activeCamera,
                    camera, origin, size, canPoint && !lightMarkerHovered);
            const bool canPick = !displayedMeshes.instances.empty() && canPoint && !lightMarkerHovered &&
                                 !cameraMarker && !viewportGizmoMouseCapture && !ImGuizmo::IsOver();
            if (geometryPickClick.released(ImGuiMouseButton_Left, canPick, displayedRevision)) {
                const auto mouse = ImGui::GetMousePos();
                const float u = (mouse.x - origin.x) / size.x, v = (mouse.y - origin.y) / size.y;
                const int index = xraySurfel.value_or(displayedMeshes.pickSurfel(u, v));
                if (index >= 0) {
                    queuedScenePick = std::pair{viewer::SceneTreeItem{viewer::SceneItemKind::Surfel, index,
                        "Surfel " + std::to_string(index), {}}, displayedRevision};
                } else {
                    selectMesh(displayedMeshes.pick(u, v));
                }
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) pressedCameraMarker = cameraMarker;
            bool consumed = cameraMarker.has_value() || pressedCameraMarker.has_value();
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                if (pressedCameraMarker && pressedCameraMarker == cameraMarker &&
                    !ImGui::IsMouseDragPastThreshold(ImGuiMouseButton_Left))
                    pendingViewportEdit = ViewportEdit{ViewportAction::SelectCamera,displayedRevision,-1,*cameraMarker};
                pressedCameraMarker.reset();
            }
            const char* popup = "Viewport context";
            if (viewportContextClick.released(ImGuiMouseButton_Right, canPoint, displayedRevision)) {
                const auto mouse = ImGui::GetMousePos();
                contextTarget = {ViewportAction::Add,displayedRevision,surfel,cameraMarker.value_or(activeCamera),
                    camera,focus,viewer::makePickRay(camera,{mouse.x,mouse.y},{origin.x,origin.y},{size.x,size.y})};
                if (!lightMarkerHovered && !cameraMarker) {
                    contextTarget.mesh = meshAtCursor();
                    if (contextTarget.mesh != UINT32_MAX) selectMesh(contextTarget.mesh);
                }
                ImGui::OpenPopup(popup);
            }
            if (ImGui::BeginPopup(popup)) {
                consumed = true;
                if (contextTarget.mesh != UINT32_MAX) {
                    const bool current = allowEdits && contextTarget.revision == displayedRevision;
                    const char* name = current && contextTarget.mesh < displayedMeshes.names.size()
                        ? displayedMeshes.names[contextTarget.mesh].c_str() : nullptr;
                    ImGui::BeginDisabled(!current);
                    const auto action = viewer::drawMeshMenu(name, name && displayedMeshMaterials.contains(name));
                    ImGui::EndDisabled();
                    if (action == viewer::MeshAction::Frame) {
                        contextTarget.action = ViewportAction::FrameMesh;
                        pendingViewportEdit = contextTarget;
                    } else if (action == viewer::MeshAction::Center && name) {
                        sceneTree.centerMesh = viewer::MeshCenterRequest{name, contextTarget.revision};
                    } else if (action == viewer::MeshAction::Inspect && name) {
                        selectMesh(contextTarget.mesh);
                        requestedMeshMaterial = name;
                    } else if (action == viewer::MeshAction::Deselect) selectMesh(UINT32_MAX);
                } else {
                    if (ImGui::MenuItem("Add surfel", nullptr, false, allowEdits && contextTarget.ray.has_value())) {
                        contextTarget.action = ViewportAction::Add;
                        pendingViewportEdit = contextTarget;
                    }
                    if (ImGui::MenuItem("Add light", nullptr, false, allowEdits)) {
                        contextTarget.action = ViewportAction::AddLight;
                        pendingViewportEdit = contextTarget;
                    }
                    if (ImGui::MenuItem("Deselect surfel", nullptr, false, allowEdits && surfel >= 0 && surfel == contextTarget.surfel)) {
                        contextTarget.action = ViewportAction::Deselect;
                        pendingViewportEdit = contextTarget;
                        queuedScenePick.reset();
                        queuedLightMarkerPick.reset();
                    }
                    if (ImGui::MenuItem("Delete selected surfel","Del",false,allowEdits && contextTarget.surfel>=0)) {
                        contextTarget.action = ViewportAction::Delete;
                        pendingViewportEdit = contextTarget;
                    }
                }
                ImGui::Separator();
                viewer::drawShadingMenu(channel, requestedMap);
                ImGui::Separator();
                if (ImGui::MenuItem("Add camera at origin",nullptr,false,allowEdits)) {
                    contextTarget.action = ViewportAction::CameraAtOrigin;
                    pendingViewportEdit = contextTarget;
                }
                if (ImGui::MenuItem("Add camera from viewport",nullptr,false,allowEdits)) {
                    contextTarget.action = ViewportAction::CameraFromView;
                    pendingViewportEdit = contextTarget;
                }
                if (ImGui::MenuItem("View through active camera",nullptr,displayedViewingCamera==contextTarget.camera &&
                        displayedViewingCamera>=0,allowEdits && !displayedCameraGizmos.empty())) {
                    contextTarget.action = ViewportAction::ToggleCamera;
                    pendingViewportEdit = contextTarget;
                }
                ImGui::EndPopup();
            } else if (allowEdits && !walkNavigationActive && surfel>=0 && ImGui::IsWindowFocused() &&
                       !ImGui::GetIO().WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
                       ImGui::IsKeyPressed(ImGuiKey_Delete,false)) {
                pendingViewportEdit = ViewportEdit{ViewportAction::Delete, displayedRevision,surfel};
            }
            return consumed;
        };
        const auto inspectorContextKey=[&](viewer::ui::Inspector page) {
            std::string key=std::to_string(static_cast<int>(page))+"/"+std::to_string(static_cast<int>(viewImageMode));
            if(const auto* window=ImGui::FindWindowByName("Properties"))key+="/"+std::to_string(window->Size.x)+"/"+std::to_string(window->Size.y)+"/"+std::to_string(window->Pos.x)+"/"+std::to_string(window->Pos.y);
            if(page==viewer::ui::Inspector::Selection || page==viewer::ui::Inspector::Material)key+="/"+currentPointCloudPath.string()+"/"+std::to_string(static_cast<int>(sceneSelectionKind))+"/"+std::to_string(selectedSurfelEditorIndex)+"/"+std::to_string(selectedLightIndex)+"/"+std::to_string(selectedSurfelGroup)+"/"+selectedTreeEntity;
            if(page==viewer::ui::Inspector::Camera||page==viewer::ui::Inspector::Files||page==viewer::ui::Inspector::Engine)key+="/"+currentScenePath.string();
            return key;
        };
        const auto capturePreviewUi=[&] {
            busyGltf = gltfToolbar();
            busyProfilingScene=sceneGpu;busyProfilingCounters=lastProfilingCounters;
            busyTimerRecords=lastTimerRecords;busyFrameTimes=renderFrameTimeHistory;
            busyTimerProfilingEnabled=timerProfilingEnabled;busyGpuCounterProfilingEnabled=gpuCounterProfilingEnabled;
            busyOverlayMatchesScene=displayedOverlayPointCloud==currentPointCloudPath&&displayedOverlayScene==currentScenePath;
            busySelectedLightIndex=selectedLightIndex;
            busySelectedCameraIndex=selectedSceneCameraIndex;
            busyHasWorkspace=hasWorkingSnapshot||(!modelReadOnly()&&firstPointCloudHandle(scene).has_value());
            cachedSceneGroups=makeSceneGroups();cachedSceneName=sceneTreeName();
            cachedTreeRevision = sceneRevision;
            queuedOrbit=orbit;busyBounds=displayedBounds;busyCamera=displayedCamera;busyCameraSource=displayedCameraSource;
            busyImage = displayedTransform.exposureEnabled && rawRenderPixels
                ? renderedImage() : RenderedImage{};
            busyNavigationSource = cameraSource;
            if (const auto* camera = sceneNavigationCamera()) busySceneCamera = *camera;
            else busySceneCamera.reset();
            busyPointCount=static_cast<uint32_t>(buildProducts.points.size());busyRenderMs=lastRenderMs;
            busyCameraNames.clear();for(const auto& camera:buildProducts.cameraGPUs)busyCameraNames.emplace_back(camera.name);
            busyHasSelection = busyHasMeshMaterial = false;
            busySelectionName = selectedTreeEntity;
            busySelectionKind = sceneSelectionKind;
            busySelectionIndex=selectedViewportSurfel();busyLightCenter=glm::vec3(0);busyPointCloudTransform=glm::mat4(1);
            if(auto entity=firstPointCloudEntity(scene);entity&&entity.hasComponent<Pale::TransformComponent>())busyPointCloudTransform=entity.getComponent<Pale::TransformComponent>().getTransform();
            if (sceneSelectionKind == viewer::SceneItemKind::Mesh) {
                if (auto mesh = meshByName(busySelectionName)) {
                    const auto& transform = mesh.getComponent<Pale::TransformComponent>();
                    busySelectionPosition = transform.translation;
                    busySelectionRotation = transform.rotationEuler;
                    busySelectionScale = transform.scale;
                    busyHasSelection = meshVisible(mesh);
                    busyHasMeshMaterial = hasMeshMaterial(mesh);
                }
            } else if (sceneSelectionKind == viewer::SceneItemKind::Emitter) {
                const auto lights=collectAreaLights(scene);
                if(selectedLightIndex>=0&&static_cast<std::size_t>(selectedLightIndex)<lights.size()) {
                    auto light=lights[selectedLightIndex];busySelectionName=entityName(light);
                    if(static_cast<std::size_t>(selectedLightIndex)<lightLocalCenters.size())busyLightCenter=lightLocalCenters[selectedLightIndex];
                    const auto& transform=light.getComponent<Pale::TransformComponent>();
                    busySelectionPosition=transform.translation;busySelectionRotation=transform.rotationEuler;busySelectionScale=transform.scale;
                    const auto& emitter=light.getComponent<Pale::AreaLightComponent>();busySelectionColor=emitter.radiance;busySelectionPower=emitter.flux;
                    if(light.hasComponent<Pale::MaterialComponent>())if(const auto material=assetManager.get<Pale::Material>(light.getComponent<Pale::MaterialComponent>().materialID)) {busySelectionColor=material->baseColor;busySelectionPower=material->power;}
                    busyHasSelection=meshVisible(light);
                }
            } else if(busySelectionIndex>=0) {
                if(const auto handle=firstPointCloudHandle(scene)) {
                    const auto cloud=assetAccessor.getPointCloud(*handle);
                    if(cloud)if(const auto point=resolveEditableSurfel(*cloud,busySelectionIndex);point&&point->hasFootprint()) {
                        busySelectionName="Surfel "+std::to_string(busySelectionIndex);
                        busySelectionPosition=point->pointGeometry->positions[point->localIndex];
                        const auto& geometry=*point->pointGeometry;const auto i=point->localIndex;
                        busySelectionRotation=glm::degrees(glm::eulerAngles(normalizeQuaternionOrIdentity(geometry.quat[i])));
                        busySelectionScale=glm::vec3(geometry.scales[i],1);
                        busyHasSelection=cloudShown && viewer::surfelVisible(geometry, i);
                    }
                }
            }
        };
        startPreviewJob=[&](std::function<void()> work,std::function<void()> completion,const char* activity) {
            capturePreviewUi();previewActivity=activity;previewCompletion=std::move(completion);
            previewJobScene=currentScenePath;previewJobPointCloud=currentPointCloudPath;
            previewJobView = viewer::kViewImageModes[viewer::viewImageModeIndex(viewImageMode)].name;
            interactivePreview = interactionPreview.active();
            previewStage = nullptr;
            previewWatchdog.begin();
            try {previewWork.start(std::move(work));}
            catch(const std::exception& error) {previewWatchdog.finish();previewCompletion={};recordPreviewFailure(error.what());}
        };

        struct EngineInspector {
            struct Controls {
                Pale::PathTracerSettings settings;
                viewer::IntegratorRenderQuality integratorQuality;
                Pale::SceneBuild::BuildOptions buildOptions;
                int aaGrid;
                bool viewportDenoise;
                int denoiseStartSample;
                viewer::InteractionPreview interactionPreview;
                int movingPathBounces, movingSurfelLayers;
                bool runAdjointEveryRender;
                int viewerAdjointSamplesPerPixel, viewerAdjointBounces;
                bool matchPathDepth;
                int seed, property;
                viewer::AdjointTarget target;
                float colorMaximum;
            } controls;

            struct Status {
                ViewImageMode viewMode;
                uint32_t samples, denoisedSamples;
                const char* denoiser;
                double denoiseMs;
                std::string denoiseError;
                double adjointMs;
                float adjointLoss;
                std::string adjointStatus;
                viewer::AdjointCloud cloud;
                int selectedGroup;
                std::optional<viewer::AdjointRange> picked;
                bool derivativeValid;
                float derivativePeak;
                uint32_t pointCount, triangleCount, blasNodeCount, tlasNodeCount;
                glm::vec3 cameraPosition;
            } status;

            struct Edits {
                bool settings = false, render = false, tracer = false, bvh = false;
                bool antiAliasing = false, interaction = false;
                bool denoise = false, denoiseStartSample = false;
                std::optional<ViewImageMode> view;
                bool adjointTarget = false;
                enum Color { Unchanged, Manual, Percentile, Peak } color = Unchanged;
                bool adjointControls = false, adjointOnce = false;
                bool requestsRender() const { return settings || render || bvh || antiAliasing || view.has_value(); }
            } edits;
        };

        // The worker uses the scene and active render state. Engine widgets
        // edit a private copy until the current render or denoise job finishes.
        std::optional<EngineInspector> busyEngineInspector;
        const auto captureEngineInspector = [&] {
            const bool showDenoise = !renderRequested && displayedPathGeneration &&
                filtered.generation == displayedPathGeneration;
            const auto cloud = adjointCloud();
            const int selectedGroup = sceneSelectionKind == viewer::SceneItemKind::SurfelGroup ||
                                      sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter
                ? selectedSurfelGroup : -1;
            const auto picked = selectedSurfelEditorIndex >= 0 &&
                (sceneSelectionKind == viewer::SceneItemKind::Geometry ||
                 sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter)
                ? cloud.globalRange(selectedSurfelEditorIndex, 1) : std::nullopt;
            return EngineInspector{
                .controls = {settings, integratorQuality, buildOptions, aaGrid,
                             viewportDenoise, denoiseStartSample, interactionPreview, movingPathBounces,
                             movingSurfelLayers, runAdjointEveryRender,
                             viewerAdjointSamplesPerPixel, viewerAdjointBounces, viewerAdjointMatchPathDepth,
                             viewerAdjointSeed, viewerAdjointProperty, viewerAdjointTarget, viewerAdjointColorMaximum},
                .status = {viewImageMode, renderRequested ? 0u : accumulatedPathSamples,
                           showDenoise ? filtered.samples : 0u, viewportDenoiserBackend, filtered.milliseconds,
                           denoiseError, lastViewerAdjointMs,
                           lastViewerAdjointLoss, viewerAdjointStatus, cloud, selectedGroup, picked,
                           viewerAdjointImageValid, viewerAdjointPeak, sceneGpu.pointCount,
                           sceneGpu.triangleCount, sceneGpu.blasNodeCount, sceneGpu.tlasNodeCount, orbit.position()},
                .edits = {},
            };
        };

        const auto applyEngineInspector = [&](const EngineInspector& engine) {
            const auto& controls = engine.controls;
            const auto& edits = engine.edits;
            if (edits.settings) {
                settings = controls.settings;
                integratorQuality = controls.integratorQuality;
                targetLossDirty = transportDirty = true;
            }
            if (edits.antiAliasing) {
                aaGrid = controls.aaGrid;
            }
            if (edits.interaction) {
                interactionPreview.camera = controls.interactionPreview.camera;
                interactionPreview.emitter = controls.interactionPreview.emitter;
                interactionPreview.surfel = controls.interactionPreview.surfel;
                movingPathBounces = controls.movingPathBounces;
                movingSurfelLayers = controls.movingSurfelLayers;
            }
            if (edits.denoiseStartSample) denoiseStartSample = controls.denoiseStartSample;
            if (edits.adjointControls) {
                runAdjointEveryRender = controls.runAdjointEveryRender;
                viewerAdjointSamplesPerPixel = controls.viewerAdjointSamplesPerPixel;
                viewerAdjointBounces = controls.viewerAdjointBounces;
                viewerAdjointMatchPathDepth = controls.matchPathDepth;
                viewerAdjointSeed = controls.seed;
            }
            if (edits.adjointTarget) {
                viewerAdjointProperty = controls.property;
                viewerAdjointTarget = controls.target;
                viewerAdjointImageValid = false;
                fitAdjointOnNextImage = true;
                inspectorHandoffFrames = std::max(inspectorHandoffFrames, 1);
            }
            runAdjointNextRender |= edits.adjointOnce;
            if (edits.view) {
                setViewImageMode(*edits.view);
                revealAdjointControls = false; // The inspector is already open.
            }
            // The worker can move or replace the signed image. Fit colors only
            // after it returns ownership, and never fit an obsolete target.
            using Edits = EngineInspector::Edits;
            if (edits.color == Edits::Manual ||
                (edits.color != Edits::Unchanged && viewerAdjointImageValid && viewerAdjointPeak > 0.0f)) {
                viewerAdjointColorMaximum = edits.color == Edits::Percentile ? adjointColorScale(viewerAdjointImage)
                    : edits.color == Edits::Peak ? viewerAdjointPeak : controls.colorMaximum;
                fitAdjointOnNextImage = false;
                updateDisplayTexture();
            }
            if (edits.bvh) {
                buildOptions = controls.buildOptions;
                requestSceneRebuild();
            }
            tracerDirty |= edits.tracer;
            renderRequested |= edits.requestsRender();
            if (edits.denoise) {
                ++viewportDenoiseRevision;
                viewportDenoise = controls.viewportDenoise;
                compareFilterInput = !viewportDenoise;
                if (viewportDenoise) denoiseError.clear();
                updateDisplayTexture();
            }
        };

        // Geometry arrays stay immutable during rendering and denoising.
        // Scene loads keep using the cached panel until the new scene is ready.
        const auto drawEngineInspector = [&renderBuildProducts, &showProfilingWindow, &sceneTreeGroups,
                                           &adjointProperties, &revealAdjointControls, &inspectorHandoffFrames,
                                           &adjointUnavailable, &gltf](EngineInspector& engine) {
            auto& controls = engine.controls;
            auto& settings = controls.settings;
            auto& edits = engine.edits;
            const auto& status = engine.status;
            if (viewer::ui::section("Render quality", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                constexpr Pale::IntegratorKind modes[]{Pale::IntegratorKind::direct, Pale::IntegratorKind::pathTracing, Pale::IntegratorKind::hybrid};
                const char* names[]{"Direct lighting", "Path tracing", "Hybrid lighting"};
                int activeMode=static_cast<int>(std::find(std::begin(modes),std::end(modes),settings.integratorKind)-std::begin(modes));
                if (viewer::ui::property("Integrator", [&] { return ImGui::Combo("##integrator",&activeMode,names,IM_ARRAYSIZE(names)); })) {
                    controls.integratorQuality.switchIntegrator(settings, modes[activeMode]);
                    settings.sharedHeightEnabled=false;
                    edits.tracer=edits.settings=true;
                }
                const bool hybrid = settings.integratorKind == Pale::IntegratorKind::hybrid;
                const bool pathTracing = Pale::usesForwardPaths(settings.integratorKind) && !settings.sharedHeightEnabled;
                if (pathTracing) {
                    const auto current = viewer::RenderQuality::from(settings);
                    const auto& presets = viewer::kRenderQualityPresets;
                    const auto active = std::find_if(presets.begin(), presets.end(), [&](const auto& quality) {
                        return quality.forIntegrator(settings.integratorKind) == current;
                    });
                    if (viewer::ui::property("Quality preset", [&] {
                        if (!ImGui::BeginCombo("##quality", active == presets.end() ? "Custom" : active->label)) return false;
                        bool changed = false;
                        for (auto option = presets.begin(); option != presets.end(); ++option) {
                            const bool selected = option == active;
                            if (ImGui::Selectable(option->label, selected) && !selected) {
                                option->forIntegrator(settings.integratorKind).apply(settings);
                                changed = true;
                            }
                            if (selected) ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                        return changed;
                    })) {
                        edits.settings = true;
                    }
                    auto pathControl=[&](const char* label,uint32_t& setting,int lo,int hi) {
                        int value=static_cast<int>(setting);
                        if (viewer::ui::property(label,[&] { return ImGui::SliderInt("##value",&value,lo,hi,"%d",ImGuiSliderFlags_AlwaysClamp); })) {
                            setting=static_cast<uint32_t>(value);
                            edits.settings=true;
                        }
                    };
                    if (viewer::isDepthOrNormalView(edits.view.value_or(status.viewMode)))
                        ImGui::TextDisabled("Primal sampling paused");
                    else
                        ImGui::TextDisabled("Viewport samples  %u / %u", edits.requestsRender() ? 0u : status.samples, settings.pathSamples);
                    pathControl("Max path bounces",settings.pathBounces,1,12);
                    pathControl(hybrid ? "Continuation samples per pixel" : "Samples per pixel",settings.pathSamples,1,512);
#ifdef PALE_VIEWER_OIDN
                    edits.denoise |= ImGui::Checkbox("Viewport denoise (GPU)", &controls.viewportDenoise);
                    if (controls.viewportDenoise) {
                        edits.denoiseStartSample |= viewer::ui::property("Denoise start sample", [&] {
                            return ImGui::SliderInt("##denoisestart", &controls.denoiseStartSample, 1, 512,
                                                   "%d", ImGuiSliderFlags_AlwaysClamp);
                        });
                        if (!status.denoiseError.empty() && !edits.denoise)
                            ImGui::TextWrapped("%s. Showing raw render.", status.denoiseError.c_str());
                        else if (status.denoisedSamples && !edits.requestsRender())
                            ImGui::TextDisabled("OIDN %s  %u spp  %.1f ms", status.denoiser,
                                                status.denoisedSamples, status.denoiseMs);
                        else
                            ImGui::Dummy(ImVec2(0.f, ImGui::GetTextLineHeight()));
                    }
#else
                    ImGui::TextDisabled("GPU denoising unavailable in this build");
#endif
                    pathControl("Light samples per hit",settings.pathLightSamples,0,32);
                    pathControl("Roulette from bounce",settings.pathRouletteStart,1,13);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("13 keeps every path until the bounce limit.");
                }
                if (settings.integratorKind == Pale::IntegratorKind::direct) {
                    int spp = static_cast<int>(settings.pathSamples);
                    if (viewer::ui::property("Samples per pixel", [&] {
                        return ImGui::SliderInt("##spp", &spp, 1, 512, "%d", ImGuiSliderFlags_AlwaysClamp);
                    })) {
                        settings.pathSamples = static_cast<uint32_t>(spp);
                        edits.settings = true;
                    }
                }
                int surfelBrdf = settings.surfelBrdfKind == Pale::SurfelBrdfKind::Ggx ? 1 : 0;
                if (viewer::ui::property("Surfel BSDF", [&] { return ImGui::Combo("##bsdf", &surfelBrdf, "Lambertian\0GGX\0"); })) {
                    settings.surfelBrdfKind = surfelBrdf == 1
                        ? Pale::SurfelBrdfKind::Ggx : Pale::SurfelBrdfKind::Lambertian;
                    edits.tracer = edits.settings = true;
                }
                const bool canBlend = canBlendGgxNormals(settings, status.viewMode);
                ImGui::BeginDisabled(!canBlend);
                edits.settings |= ImGui::Checkbox("Opacity-blended GGX normals", &settings.ggxSlabShadingNormal);
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("Requires beta surfels, Path tracing and GGX.\n"
                                      "Blend shading normals using each surfel's opacity contribution within its slab.\n"
                                      "Off uses individual surfel normals.");

                const int currentGrid = controls.aaGrid;
                int aaIndex = currentGrid == 4 ? 2 : (currentGrid == 2 ? 1 : 0);
                if (viewer::ui::property("Anti-aliasing", [&] { return ImGui::Combo("##aa", &aaIndex, "Off\0" "4 rays/pixel\0" "16 rays/pixel\0"); })) {
                    controls.aaGrid = 1 << aaIndex;
                    edits.antiAliasing = true;
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Average subpixel rays in linear light for depth-ordered and slab compositing.");
                int samples = static_cast<int>(settings.emitterSamples);
                if ((!pathTracing || hybrid) && viewer::ui::property(hybrid ? "Direct samples per light" : "Samples per light", [&] { return ImGui::SliderInt("##samples", &samples, 1, 256, "%d", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp); })) {
                    settings.emitterSamples = static_cast<uint32_t>(samples);
                    edits.tracer = edits.settings = true;
                }
                if ((!pathTracing || hybrid) && ImGui::IsItemHovered()) ImGui::SetTooltip("More samples resolve soft shadows across each area emitter.");
            }
            if (viewer::ui::section("Surfel traversal", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                constexpr uint32_t inspectionLayers = std::min(40u, Pale::kMaxSplatEventsPerRay);
                constexpr uint32_t inspectionHits = std::min(32u, Pale::kMaxLocalSurfelHits);
                if (ImGui::Button("Inspection limits")) {
                    settings.rendererDebugMaxSplatEventsPerRay = inspectionLayers;
                    settings.rendererDebugMaxLocalSurfelHits = inspectionHits;
                    settings.rendererDebugPointHitBatchLookahead = true;
                    edits.tracer = edits.settings = true;
                }
                ImGui::SetItemTooltip("Use %u layers and %u local hits with batch look-ahead for this view.\n"
                                      "The saved training settings stay unchanged.", inspectionLayers, inspectionHits);
                const auto limit = [](const char* label, int& value, int maximum, const char* help) {
                    return viewer::ui::property(label, [&] {
                        const bool changed = ImGui::SliderInt("##limit", &value, 1, maximum, "%d", ImGuiSliderFlags_AlwaysClamp);
                        ImGui::SetItemTooltip("%s", help);
                        return changed;
                    });
                };
                int layers = static_cast<int>(Pale::rendererDebugMaxSplatEventsPerRay(settings));
                if (limit("Surfel layers per ray", layers, Pale::kMaxSplatEventsPerRay,
                          "Higher limits let rays traverse more transparent layers at extra cost.\n"
                          "Magenta in Terminal transmittance loss marks incomplete camera rays.")) {
                    settings.rendererDebugMaxSplatEventsPerRay = static_cast<uint32_t>(layers);
                    edits.tracer = edits.settings = true;
                }
                int members = static_cast<int>(Pale::rendererDebugMaxLocalSurfelHits(settings));
                if (limit("Max local surfel hits", members, Pale::kMaxLocalSurfelHits,
                          "Maximum surfels blended in one layer, including the first hit.\n"
                          "Check Layers at hit limit in Profiling. A full layer might still fit exactly.")) {
                    settings.rendererDebugMaxLocalSurfelHits = static_cast<uint32_t>(members);
                    edits.settings = true;
                }
                edits.interaction |= limit("Moving surfel layers", controls.movingSurfelLayers, Pale::kMaxSplatEventsPerRay,
                    "Fast previews use the smaller of this limit and Surfel layers per ray.\n"
                    "Choose which edits use fast previews under Interaction preview.");
                const auto& preview = controls.interactionPreview;
                if (preview.camera || preview.emitter || preview.surfel)
                    ImGui::TextDisabled("Fast preview uses up to %d layers per ray", std::min(layers, controls.movingSurfelLayers));
                else
                    ImGui::TextDisabled("Fast preview is off");

                int batch = static_cast<int>(Pale::rendererDebugPointHitBatchSize(settings));
                if (limit("Point hit batch size", batch, Pale::kMaxPointHitBatch,
                          "Hits gathered per query. A ray can use multiple batches.\n"
                          "Set to 1 to traverse one layer at a time.")) {
                    settings.rendererDebugPointHitBatchSize = static_cast<uint32_t>(batch);
                    edits.settings = true;
                }
                edits.settings |= ImGui::Checkbox("Point hit batch look-ahead", &settings.rendererDebugPointHitBatchLookahead);
                ImGui::SetItemTooltip("Gather extra hits so a local layer can span a batch boundary.\n"
                                      "Keep this on when increasing Max local surfel hits.");
                if (batch > 1 && members > 1 && !settings.rendererDebugPointHitBatchLookahead)
                    ImGui::TextWrapped("Without look-ahead, a batch boundary can cut a layer short.");

                auto& slabDepth = settings.rendererDebugLocalLayerDepth;
                int slabDepthMode = static_cast<int>(slabDepth.mode);
                const char* slabDepthModes[] = {
                    "Along surface normal", "Symmetric along ray"
                };
                if (ImGui::Combo("Slab distance", &slabDepthMode, slabDepthModes, 2)) {
                    slabDepth.mode = static_cast<Pale::LocalLayerDepthMode>(slabDepthMode);
                    edits.tracer = true;
                    edits.settings = true;
                }
                const bool symmetricSlabDepth = slabDepth.mode == Pale::LocalLayerDepthMode::SymmetricRayDepth;
                ImGui::TextWrapped(symmetricSlabDepth
                    ? "Use a fixed ray distance for slab membership and for skipping the launch slab on shadow and continuation rays."
                    : "Measure slab thickness along the geometric normal. Shadow and continuation rays skip farther at grazing angles.");
                ImGui::TextWrapped("Normal alignment and member limits apply in both modes.");
                if (!symmetricSlabDepth) {
                    if (ImGui::SliderFloat("Minimum view cosine", &slabDepth.minViewCosine,
                                           1.e-6f, 1.f, "%.6f", ImGuiSliderFlags_AlwaysClamp)) {
                        edits.tracer = true;
                        edits.settings = true;
                    }
                    ImGui::SetItemTooltip("Cap slab search and ray exclusion at %.2fx the normal distance tolerance.\n"
                                          "Both use geometric normals before GGX normal blending.",
                                          1.f / slabDepth.minViewCosine);
                }
                float localLayerDepthEpsilon = settings.rendererDebugLocalLayerDepthEpsilon;
                if (ImGui::DragFloat(
                        symmetricSlabDepth
                            ? "Ray depth half-width##LocalLayerDepthEpsilon"
                            : "Normal distance tolerance##LocalLayerDepthEpsilon",
                        &localLayerDepthEpsilon,
                        0.0005f,
                        0.0f,
                        10.0f,
                        "%.6f")) {
                    settings.rendererDebugLocalLayerDepthEpsilon =
                        std::max(localLayerDepthEpsilon, 0.0f);
                    edits.settings = true;
                }

                float localLayerNormalCosineThreshold =
                    settings.rendererDebugLocalLayerNormalCosineThreshold;
                if (ImGui::SliderFloat(
                        "Local layer normal cosine",
                        &localLayerNormalCosineThreshold,
                        -1.0f,
                        1.0f,
                        "%.3f")) {
                    settings.rendererDebugLocalLayerNormalCosineThreshold =
                        std::clamp(localLayerNormalCosineThreshold, -1.0f, 1.0f);
                    edits.settings = true;
                }

                ImGui::BeginDisabled(settings.integratorKind == Pale::IntegratorKind::pathTracing);
                edits.settings |= ImGui::Checkbox("Share layer direct light",
                                                  &settings.rendererDebugShareLocalLayerDirectLighting);
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("Direct and hybrid only. Evaluate incident light once per camera slab.");

            }
            if (viewer::ui::section("Point BVH")) {
                const ScopedSectionIndent sectionIndent;
                bool pointBvhBuildChanged = false;

                int pointBvhMaxLeafPoints = static_cast<int>(controls.buildOptions.bvhMaxLeafPoints);
                if (ImGui::SliderInt("Leaf size", &pointBvhMaxLeafPoints, 1, 32)) {
                    controls.buildOptions.bvhMaxLeafPoints =
                        static_cast<uint32_t>(std::clamp(pointBvhMaxLeafPoints, 1, 32));
                    pointBvhBuildChanged = true;
                }

                pointBvhBuildChanged |= ImGui::Checkbox(
                    "Binned SAH",
                    &controls.buildOptions.pointBvhUseBinnedSah);

                edits.bvh |= pointBvhBuildChanged;
            }
            if (viewer::ui::section("Interaction preview")) {
                const ScopedSectionIndent sectionIndent;
                edits.interaction |= ImGui::Checkbox("Fast preview for viewport camera edits", &controls.interactionPreview.camera);
                edits.interaction |= ImGui::Checkbox("Fast preview for emitter edits", &controls.interactionPreview.emitter);
                edits.interaction |= ImGui::Checkbox("Fast preview for surfel edits", &controls.interactionPreview.surfel);
                if (Pale::usesForwardPaths(settings.integratorKind))
                    edits.interaction |= viewer::ui::property("Moving bounce limit", [&] { return ImGui::SliderInt(
                        "##limit", &controls.movingPathBounces, 1, 12, "%d", ImGuiSliderFlags_AlwaysClamp); });
                ImGui::TextWrapped("Set Moving surfel layers under Surfel traversal. Full quality returns when interaction stops.");
            }
            if (viewer::ui::section("Renderer debug")) {
                const ScopedSectionIndent sectionIndent;
                if (ImGui::Checkbox("Shared surface experiment", &settings.sharedHeightEnabled)) {
                    if (settings.sharedHeightEnabled) {
                        controls.integratorQuality.switchIntegrator(settings, Pale::IntegratorKind::direct);
                        edits.view = ViewImageMode::Rendered;
                    }
                    edits.tracer = true;
                    edits.settings = true;
                }
                if (settings.sharedHeightEnabled) {
                    bool changed = false;
                    changed |= ImGui::Checkbox("Two overlapping slabs", &settings.sharedHeightTwoSlabs);
                    if (settings.sharedHeightTwoSlabs) {
                        changed |= ImGui::InputInt("Slab A first surfel", &settings.sharedHeightSlabStartA);
                        changed |= ImGui::SliderInt("Slab A surfel count", &settings.sharedHeightSlabCountA, 1, 8);
                        changed |= ImGui::InputInt("Slab B first surfel", &settings.sharedHeightSlabStartB);
                        changed |= ImGui::SliderInt("Slab B surfel count", &settings.sharedHeightSlabCountB, 1, 8);
                        changed |= ImGui::DragFloat("Slab half width", &settings.sharedHeightSlabHalfWidth, 0.01f, 0.001f, 100.0f);
                        changed |= ImGui::DragFloat("Slab half depth h", &settings.sharedHeightSlabHalfDepth, 0.005f, 0.001f, 100.0f);
                        changed |= ImGui::DragFloat("Slab A lateral shift", &settings.sharedHeightSlabLateralShiftA, 0.01f);
                        changed |= ImGui::DragFloat("Slab B lateral shift", &settings.sharedHeightSlabLateralShiftB, 0.01f);
                        changed |= ImGui::DragFloat("Slab A depth shift", &settings.sharedHeightSlabDepthShiftA, 0.005f);
                        changed |= ImGui::DragFloat("Slab B depth shift", &settings.sharedHeightSlabDepthShiftB, 0.005f);
                        changed |= ImGui::DragFloat("Slab coverage", &settings.sharedHeightSlabCoverage, 0.1f, 0.01f, 100.0f);
                        ImGui::TextWrapped("Ranges are fixed GPU indices, up to eight surfels per slab. Invalid ranges or emissive members render blank. Offsets move support boundaries without changing membership. Excessive offsets can remove coverage.");
                    } else {
                        changed |= ImGui::InputInt("Height member A (-1: auto)", &settings.sharedHeightMemberA);
                        changed |= ImGui::InputInt("Height member B (-1: auto)", &settings.sharedHeightMemberB);
                    }
                    changed |= ImGui::Combo("Height shading", &settings.sharedHeightShading,
                        "Area lights (unshadowed)\0Albedo\0Surface normals\0Slab weights (A red, B blue)\0");
                    if (changed) {
                        settings.sharedHeightMemberA = std::max(-1, settings.sharedHeightMemberA);
                        settings.sharedHeightMemberB = std::max(-1, settings.sharedHeightMemberB);
                        edits.settings = true;
                    }
                    if (!settings.sharedHeightTwoSlabs) {
                        int members[2]{settings.sharedHeightMemberA, settings.sharedHeightMemberB};
                        for (int m = 0; m < 2; ++m) {
                            if (members[m] < 0) {
                                for (std::size_t i = 0; i < renderBuildProducts->points.size(); ++i) {
                                    if (int(i) != members[1 - m] && !renderBuildProducts->points[i].isEmissive()) {
                                        members[m] = int(i); break;
                                    }
                                }
                            }
                        }
                        ImGui::Text("GPU surfel indices: %d, %d", members[0], members[1]);
                        bool validPair = members[0] >= 0 && members[1] >= 0 && members[0] != members[1];
                        for (int member : members)
                            validPair = validPair && member >= 0 &&
                                std::size_t(member) < renderBuildProducts->points.size() &&
                                !renderBuildProducts->points[member].isEmissive();
                        if (!validPair)
                            ImGui::TextWrapped("Select two distinct, non-emissive surfels. Invalid selections render blank.");
                    }
                    if (renderBuildProducts->instances.size() != 1 ||
                        renderBuildProducts->instances.front().geometryType != Pale::GeometryType::PointCloud)
                        ImGui::TextWrapped("This experiment requires one point-cloud instance and no meshes; this scene will render blank.");
                    ImGui::TextWrapped("Forward experiment: cubic footprint blend. Two-slab mode blends geometry before intersection; h controls smooth depth support. Beta is unused for joined members. No shadows, indirect lighting, or adjoint. Use Primal Render and Height shading to inspect it. Other surfels remain separate.");
                    ImGui::Separator();
                }
                ImGui::TextDisabled("Debug maps are computed only for the selected Display view");
            }
            if (revealAdjointControls) ImGui::SetNextItemOpen(true);
            if (viewer::ui::section("Adjoint profiling")) {
                if (revealAdjointControls) {
                    ImGui::SetScrollHereY(0.05f);
                    // Cache the scrolled inspector before a render takes over the UI.
                    inspectorHandoffFrames = std::max(inspectorHandoffFrames, 1);
                }
                revealAdjointControls = false;
                const ScopedSectionIndent sectionIndent;
                bool derivativeView = edits.view.value_or(status.viewMode) == ViewImageMode::AdjointDerivative;
                if (ImGui::Checkbox("Show derivative image", &derivativeView)) {
                    edits.view = derivativeView ? ViewImageMode::AdjointDerivative : ViewImageMode::Rendered;
                }
                bool targetChanged = drawAdjointTarget(controls.target, sceneTreeGroups, status.selectedGroup, status.picked);
                const auto pointCount = status.pointCount;
                const auto target = controls.target.resolve(pointCount, status.cloud, sceneTreeGroups);
                if (target && target->first == target->last)
                    ImGui::Text("Global ID %u  ·  1 surfel", target->first);
                else if (target)
                    ImGui::TextWrapped("Global IDs %u to %u  ·  %u surfels", target->first, target->last,
                                       target->last - target->first + 1);
                else if (pointCount)
                    ImGui::TextWrapped("Choose a current group or ordered IDs from 0 to %u.", pointCount - 1);
                targetChanged |= viewer::ui::property("Derivative property", [&] {
                    return ImGui::Combo("##property", &controls.property, adjointProperties,
                                        IM_ARRAYSIZE(adjointProperties));
                });
                if (targetChanged) {
                    edits.adjointTarget = true;
                    edits.color = EngineInspector::Edits::Unchanged;
                    if (derivativeView) edits.render = true;
                }
                ImGui::TextWrapped("Each pixel measures the change in linear R+G+B when all selected "
                    "surfels change by the same amount. Rotations use local radians.");

                ImGui::SeparatorText("Sampling");
                const bool multiBounce = Pale::usesForwardPaths(settings.integratorKind);
                bool changed = viewer::drawAdjointQuality(controls.viewerAdjointSamplesPerPixel,
                                                           !multiBounce || controls.matchPathDepth);
                if (changed) controls.matchPathDepth = true;
                changed |= viewer::ui::property("Adjoint SPP", [&] {
                    return ImGui::SliderInt("##spp", &controls.viewerAdjointSamplesPerPixel, 1, 256, "%d",
                        ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                });
                if (multiBounce)
                    changed |= ImGui::Checkbox("Match path bounces", &controls.matchPathDepth);
                if (!multiBounce) {
                    ImGui::TextDisabled("Adjoint bounces  1");
                } else if (controls.matchPathDepth) {
                    ImGui::TextDisabled("Adjoint bounces  %u", settings.pathBounces);
                } else {
                    const int limit = static_cast<int>(settings.pathBounces);
                    int depth = std::min(controls.viewerAdjointBounces, limit);
                    if (viewer::ui::property("Adjoint bounces", [&] {
                        return ImGui::SliderInt("##depth", &depth, 1, limit, "%d", ImGuiSliderFlags_AlwaysClamp);
                    })) {
                        controls.viewerAdjointBounces = depth;
                        changed = true;
                    }
                }
                changed |= viewer::ui::property("Adjoint seed", [&] {
                    return ImGui::InputInt("##seed", &controls.seed);
                });
                controls.seed = std::max(0, controls.seed);
                if (ImGui::Button("Resample adjoint")) {
                    controls.seed = controls.seed == std::numeric_limits<int>::max() ? 0 : controls.seed + 1;
                    changed = true;
                }
                edits.adjointControls |= changed;
                if (changed && (derivativeView || controls.runAdjointEveryRender)) edits.render = true;

                if (derivativeView) {
                    ImGui::SeparatorText("Signed sensitivity");
                    if (viewer::ui::property("Full color at |derivative|", [&] {
                        return ImGui::DragFloat("##peak", &controls.colorMaximum, 0.001f,
                            1.0e-10f, 1.0e10f, "%.6g", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                    })) {
                        edits.color = EngineInspector::Edits::Manual;
                    }
                    const bool valid = status.derivativeValid && !edits.adjointTarget;
                    ImGui::BeginDisabled(!valid || status.derivativePeak == 0.0f);
                    if (ImGui::Button("Fit colors (98%)")) edits.color = EngineInspector::Edits::Percentile;
                    ImGui::SameLine();
                    if (ImGui::Button("Fit to peak")) edits.color = EngineInspector::Edits::Peak;
                    ImGui::EndDisabled();
                    if (valid) ImGui::Text("Peak |derivative|  %.6g", status.derivativePeak);
                    ImGui::TextWrapped("Red positive, blue negative, white zero, magenta non-finite. "
                        "Hover for the signed value. A new target or property fits colors to the "
                        "98th percentile of nonzero magnitudes.");
                    ImGui::TextWrapped("Path replay differentiates continuous changes along sampled paths. "
                        "Visibility boundary terms are omitted.");
                } else if (viewer::isDepthOrNormalView(edits.view.value_or(status.viewMode))) {
                    ImGui::TextWrapped("RGB loss profiling is paused in depth and normal views.");
                } else {
                    ImGui::SeparatorText("RGB loss");
                    if (ImGui::Button("Run adjoint once")) edits.adjointOnce = edits.render = true;
                    ImGui::SameLine();
                    if (ImGui::Checkbox("Every render", &controls.runAdjointEveryRender))
                        edits.adjointControls = edits.render = true;
                    ImGui::Text("Adjoint RGB objective  %.6g", status.adjointLoss);
                }
                ImGui::Text("Last adjoint  %.3f ms", status.adjointMs);
                if (const char* reason = adjointUnavailable(settings, pointCount)) ImGui::TextWrapped("%s", reason);
                else if (!status.adjointStatus.empty()) ImGui::TextWrapped("%s", status.adjointStatus.c_str());
            }
            if (viewer::ui::section("Scene statistics & profiling")) {
                const ScopedSectionIndent sectionIndent;
                ImGui::Text("Surfels: %u", status.pointCount);
                ImGui::Text("Triangles: %u", status.triangleCount);
                ImGui::Text("BLAS nodes: %u", status.blasNodeCount);
                ImGui::Text("TLAS nodes: %u", status.tlasNodeCount);
                ImGui::Checkbox("Show profiling window", &showProfilingWindow);
                ImGui::Text("Camera: %.3f %.3f %.3f",
                            status.cameraPosition.x, status.cameraPosition.y, status.cameraPosition.z);
            }
        };

        const auto startEnginePreviewJob = [&](std::function<void()> work, std::function<void()> completion,
                                               const char* activity) {
            busyEngineInspector = captureEngineInspector();
            startPreviewJob(std::move(work), std::move(completion), activity);
            if (!previewWork.busy()) busyEngineInspector.reset();
        };

        struct ViewportBatch {
            // These descriptors own the device allocations during this job.
            // The UI's copies are used only for the last published counts.
            Pale::GPUSceneBuffers scene;
            Pale::SensorGPU sensor;
            bool hasSensor;
            bool uploadPending;
            bool transformsOnly;
            bool tracerDirty;
            bool guidesReady;
            std::string denoiseError;
            RawFrame raw;
            std::vector<float> medianDepth;
            std::vector<uint32_t> meshInstances;
            double milliseconds = 0.0;
            std::vector<Pale::ScopedTimerRecord> timers;
            Pale::RenderProfilingCounters counters{};
        };
        std::shared_ptr<ViewportBatch> viewportBatch;
        const auto reclaimViewportWork = [&] {
            liveViewportWork = false;
            busyImage = {};
            if (const auto batch = std::exchange(viewportBatch, nullptr)) {
                sceneGpu = batch->scene;
                sensor = batch->sensor;
                hasSensor = batch->hasSensor;
                if (batch->uploadPending) {
                    uploadTransformsOnly = batch->transformsOnly && (!sceneUploadPending || uploadTransformsOnly);
                    sceneUploadPending = true;
                }
                tracerDirty |= batch->tracerDirty;
            }
            viewportDenoiserBackend = pathFilm.backend();
        };
        const auto startLiveViewportJob = [&](std::function<void()> work, std::function<void()> publish,
                                              const char* activity) {
            startPreviewJob(std::move(work), std::move(publish), activity);
            liveViewportWork = previewWork.busy();
            if (!liveViewportWork) reclaimViewportWork();
        };
        const auto viewportResultIsCurrent = [&](uint64_t revision, uint64_t generation) {
            return revision == sceneRevision && generation == pathGeneration &&
                !renderRequested && !sceneUploadPending && viewImageMode == ViewImageMode::Rendered;
        };
        const auto publishRenderedPreview = [&](bool wasInteractive, bool refreshOverlays) {
            compareFilterInput = false;
            displayedTransform = makeDisplayTransform(viewImageMode);
            updateDisplayTexture();
            if (refreshOverlays) publishDisplayedOverlays();
            lastPreviewInteractive = wasInteractive;
            if (filtered.generation != displayedPathGeneration) filtered = {};
            previewRecovery.succeeded();
            if (pendingTrainingPreview && pendingTrainingPreview->run == training.runIdentity() && modelReadOnly()) {
                training.viewedIteration = pendingTrainingPreview->iteration;
                displayedTrainingPreview = std::move(*pendingTrainingPreview);
            } else if (!modelReadOnly()) {
                displayedTrainingPreview.reset();
            }
            pendingTrainingPreview.reset();
        };

        const auto startViewportPathBatch = [&](bool freshPreview, bool moving, bool keepFilteredDisplay) {
            const auto camera = makeRenderCamera();
            const auto source = cameraSource;
            const auto pose = orbit;
            const auto cameraBounds = bounds;
            const auto revision = sceneRevision;
            const auto denoiseRevision = viewportDenoiseRevision;
            const bool restart = freshPreview || moving;
            const auto generation = pathGeneration + (restart ? 1u : 0u);
            const auto previousSamples = restart ? 0u : accumulatedPathSamples;
            const bool needDepth = previousSamples == 0;
            auto active = makeViewerDebugSettings(settings, ViewImageMode::Rendered);
            if (moving) {
                limitInteractiveRender(active, movingPathBounces, movingSurfelLayers);
            } else {
                active.pathSampleOffset = previousSamples;
                active.pathSamples = std::min(settings.pathSamples - previousSamples, std::clamp(previousSamples, 1u, 4u));
            }
            const auto samples = moving ? 0u : previousSamples + active.pathSamples;
            const int grid = moving ? 1 : effectiveAaGrid(camera, active, aaGrid);
            const auto display = makeDisplayTransform(ViewImageMode::Rendered);
            const std::shared_ptr<const Pale::SceneBuild::BuildProducts> products = renderBuildProducts;
            const auto profilingCounters = gpuCounterProfilingEnabled ? deviceProfilingCounters : nullptr;
            const bool profileTimers = timerProfilingEnabled;
            const bool wantGuides = viewportDenoise && denoiseError.empty() && previousSamples > 0 &&
                samples >= std::min(settings.pathSamples, static_cast<uint32_t>(denoiseStartSample)) && !profilingCounters;
            const bool readRaw = !keepFilteredDisplay || samples >= settings.pathSamples;
            const auto batch = std::make_shared<ViewportBatch>(ViewportBatch{
                .scene = sceneGpu, .sensor = sensor, .hasSensor = hasSensor,
                .uploadPending = sceneUploadPending, .transformsOnly = uploadTransformsOnly, .tracerDirty = tracerDirty,
                .guidesReady = !restart && pathGuidesReady,
                .denoiseError = {}, .raw = {}, .medianDepth = {}, .timers = {},
            });
            viewportBatch = batch;
            startLiveViewportJob(
                [batch, products, camera, display, active, profileTimers, profilingCounters, grid, previousSamples,
                 moving, needDepth, mesh = useSelectionMap(), wantGuides, readRaw, &queue, &tracer, &pathFilm, &setupRenderSensor, &accumulateViewportPaths, &previewStage] {
                    try {
                        if (batch->uploadPending) {
                            previewStage = "Uploading scene";
                            batch->tracerDirty = true;
                            Pale::SceneUpload::uploadOrReallocate(*products, batch->scene, queue, batch->transformsOnly);
                            batch->uploadPending = false;
                        }
                        previewStage = "Preparing camera buffers";
                        setupRenderSensor(batch->sensor, batch->hasSensor, batch->tracerDirty, camera, display, mesh);
                        Pale::ScopedTimerDetail::setProfilingEnabled(profileTimers);
                        Pale::ScopedTimerDetail::clearProfilingRecords();
                        if (batch->scene.profileCounters != profilingCounters) {
                            batch->scene.profileCounters = profilingCounters;
                            batch->tracerDirty = true;
                        }
                        if (profilingCounters)
                            queue.memset(profilingCounters, 0, sizeof(batch->counters)).wait_and_throw();
                        tracer.getSettings() = active;
                        if (batch->tracerDirty) {
                            tracer.setScene(batch->scene, *products);
                            batch->tracerDirty = false;
                        }
                        const auto began = std::chrono::steady_clock::now();
                        previewStage = "Rendering forward pass";
                        if (moving) {
                            tracer.getSettings().computeSurfaceDiagnostics = true;
                            batch->raw = std::make_shared<std::vector<float>>(renderDisplayFrame(tracer, queue, batch->sensor, 1));
                        } else {
                            accumulateViewportPaths(batch->sensor, grid, previousSamples, wantGuides, needDepth,
                                                    batch->guidesReady, batch->denoiseError);
                            if (readRaw) batch->raw = std::make_shared<std::vector<float>>(pathFilm.readRaw());
                        }
                        previewStage = "Reading preview buffers";
                        if (needDepth)
                            batch->medianDepth = Pale::downloadFloatBuffer(queue, batch->sensor.medianDepthBuffer,
                                static_cast<std::size_t>(camera.width) * camera.height);
                        if (mesh && needDepth)
                            batch->meshInstances = Pale::downloadUint32Buffer(queue, batch->sensor.meshInstanceIndexBuffer,
                                size_t(camera.width) * camera.height);
                        if (profilingCounters)
                            queue.memcpy(&batch->counters, profilingCounters, sizeof(batch->counters)).wait_and_throw();
                        queue.wait_and_throw();
                        batch->milliseconds = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - began).count();
                        batch->timers = Pale::ScopedTimerDetail::snapshotProfilingRecords();
                    } catch (...) {
                        queue.wait();
                        throw;
                    }
                },
                [&, batch, camera, source, pose, cameraBounds, revision, generation, denoiseRevision,
                 samples, restart, moving, needDepth, keepFilteredDisplay] {
                    previewRecovery.succeeded();
                    // A first batch can show its captured pose while navigation queues another.
                    const bool intermediatePose = cameraDirty && restart && source == CameraSource::Viewport && cameraSource == source;
                    if (!viewportResultIsCurrent(revision, generation) || (cameraDirty && !intermediatePose)) return;
                    accumulatedPathSamples = intermediatePose ? 0u : samples;
                    pathGuidesReady = !intermediatePose && batch->guidesReady;
                    if (!batch->denoiseError.empty() && denoiseRevision == viewportDenoiseRevision)
                        denoiseError = std::move(batch->denoiseError);
                    publishRenderProfile(batch->milliseconds, std::move(batch->timers), batch->counters);
                    if (!batch->raw) return;
                    rawRenderPixels = std::move(batch->raw);
                    if (keepFilteredDisplay && viewportDenoise && denoiseError.empty()) return;

                    if (needDepth) {
                        debugDisplayBuffers.invalidate();
                        debugDisplayBuffers.medianDepth = std::make_shared<std::vector<float>>(std::move(batch->medianDepth));
                        debugDisplayBuffers.meshInstances = std::move(batch->meshInstances);
                        renderPixels.clear();
                        viewerAdjointImageValid = false;
                    }
                    displayedOrbit = pose;
                    displayedBounds = cameraBounds;
                    displayedCameraSource = source;
                    displayedCamera = camera;
                    displayedRenderWidth = camera.width;
                    displayedRenderHeight = camera.height;
                    displayedPathGeneration = moving || intermediatePose ? 0u : generation;
                    publishRenderedPreview(moving, needDepth);
                }, viewer::renderPreviewActivity);
            if (liveViewportWork) {
                sceneUploadPending = tracerDirty = cameraDirty = renderRequested = false;
                pathGeneration = generation;
                if (restart) {
                    accumulatedPathSamples = 0;
                    pathGuidesReady = false;
                }
            }
        };

        const auto startViewportDenoise = [&] {
            struct DenoiseResult {
                FilteredFrame frame;
                bool guidesReady;
                std::string error;
            };
            auto result = std::make_shared<DenoiseResult>(DenoiseResult{
                .frame = {.rgba = {}, .input = rawRenderPixels, .generation = displayedPathGeneration,
                          .samples = accumulatedPathSamples},
                .guidesReady = pathGuidesReady, .error = {},
            });
            const auto camera = displayedCamera;
            const auto sceneBuffers = sceneGpu;
            const auto revision = sceneRevision;
            const auto denoiseRevision = viewportDenoiseRevision;
            const auto guideSettings = makeViewerDebugSettings(settings, ViewImageMode::Rendered);
            const int grid = effectiveAaGrid(camera, guideSettings, aaGrid);
            const bool needsRaw = filtered.generation == pathGeneration && filtered.input == rawRenderPixels &&
                                  filtered.samples < accumulatedPathSamples;
            startLiveViewportJob([result, camera, sceneBuffers, guideSettings, grid, needsRaw, &tracer, &pathFilm, &previewStage] {
                try {
                    if (needsRaw) result->frame.input = std::make_shared<std::vector<float>>(pathFilm.readRaw());
                    const auto began = std::chrono::steady_clock::now();
                    if (!result->guidesReady) {
                        previewStage = "Preparing denoiser guides";
                        const int count = grid * grid;
                        pathFilm.prepareDenoiser(count);
                        forEachSubpixel(camera, grid, [&](const auto& subCamera, int i) {
                            tracer.renderDenoiseGuides(sceneBuffers, guideSettings, subCamera, pathFilm.guideTarget(count));
                            pathFilm.accumulateGuides(i, count);
                        });
                        result->guidesReady = true;
                    }
                    previewStage = "Filtering preview";
                    result->frame.rgba = std::make_shared<std::vector<float>>(pathFilm.denoise());
                    result->frame.milliseconds = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - began).count();
                } catch (const std::exception& error) {
                    result->error = error.what();
                    result->guidesReady = false;
                    pathFilm.releaseDenoiser();
                    Pale::Log::PA_WARN("{}", result->error);
                }
            }, [&, result, revision, denoiseRevision] {
                if (cameraDirty || !viewportResultIsCurrent(revision, result->frame.generation) ||
                    result->frame.generation != displayedPathGeneration) return;
                pathGuidesReady = result->guidesReady;
                if (denoiseRevision != viewportDenoiseRevision) return;
                rawRenderPixels = result->frame.input;
                if (!result->error.empty()) {
                    denoiseError = std::move(result->error);
                    filtered = {};
                } else {
                    filtered = std::move(result->frame);
                    lastDenoise = std::chrono::steady_clock::now();
                }
                updateDisplayTexture();
            }, "Denoising viewport on GPU");
        };

        const auto drawCameraSettings = [&] {
            if (viewer::ui::section("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                int cameraSourceIndex = cameraSource == CameraSource::SceneXml ? 1 : 0;
                const char* cameraSources[] = {"Viewport camera", "scene.xml camera"};
                if (ImGui::Combo("Camera source", &cameraSourceIndex, cameraSources, 2)) {
                    cameraSource =
                        cameraSourceIndex == 1 && !buildProducts.cameraGPUs.empty()
                            ? CameraSource::SceneXml
                            : CameraSource::Viewport;
                    cameraDirty = true;
                    tracerDirty = true;
                    renderRequested = true;
                }

                if (cameraSource == CameraSource::SceneXml) {
                    ImGui::TextDisabled("Up/Down: next/previous scene camera (wraps)");
                    if (buildProducts.cameraGPUs.empty()) {
                        ImGui::Text("No scene.xml cameras loaded");
                    } else if (ImGui::BeginCombo(
                                   "Scene camera",
                                   buildProducts.cameraGPUs[static_cast<std::size_t>(selectedSceneCameraIndex)].name)) {
                        for (std::size_t cameraIndex = 0; cameraIndex < buildProducts.cameraGPUs.size(); ++cameraIndex) {
                            const bool selected =
                                static_cast<int>(cameraIndex) == selectedSceneCameraIndex;
                            const char* cameraName = buildProducts.cameraGPUs[cameraIndex].name;
                            if (ImGui::Selectable(cameraName, selected)) {
                                selectedSceneCameraIndex = static_cast<int>(cameraIndex);
                                cameraDirty = true;
                                tracerDirty = true;
                                renderRequested = true;
                            }
                            if (selected) {
                                ImGui::SetItemDefaultFocus();
                            }
                        }
                        ImGui::EndCombo();
                    }
                }

                if(cameraSource==CameraSource::SceneXml&&ImGui::Button("Fit camera image"))cameraImageView.reset();
                ImGui::Checkbox("Ground truth comparison", &showDatasetReference);
                if (showDatasetReference && displayedCameraSource == CameraSource::SceneXml &&
                    !datasetReferenceError.empty() && resolvedDatasetReference == datasetReferenceRequest(displayedCamera))
                    ImGui::SetItemTooltip("%s", datasetReferenceError.c_str());
                else
                    ImGui::SetItemTooltip("Scroll over the EXR to adjust its exposure. Rendered shading shares this setting. Ctrl+scroll zooms both panes.");
                if (ImGui::Button("Reset view")) {
                    resetOrbitView();
                }
                if (cameraSource == CameraSource::Viewport && !orbit.isOrthographic()) {
                    if (ImGui::DragFloat("FOV", &orbit.fovyDegrees, 0.25f, 5.0f, 160.0f, "%.1f deg")) {
                        interactionPreview.record(PreviewEdit::Camera);
                        cameraDirty = true;
                    }
                }
            }
            if (showDatasetReference && displayedCameraSource == CameraSource::SceneXml &&
                resolvedDatasetReference == datasetReferenceRequest(displayedCamera) && datasetReferenceError.empty() &&
                viewer::ui::section("Ground truth EXR", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                datasetReference.drawReferenceProperties(exposureEV);
            }
        };

        const auto canRenderOrbit = [&] {
            return texture.id && !orbitVideoDirectory.empty() && sceneMatchesDisplayedPreview() &&
                !sceneUploadPending && (!modelReadOnly() || training.loadedGeneration != 0);
        };
        const auto makeOrbitVideoCamera = [&] {
            const auto [width, height] = OrbitVideoSettings::sizes[orbitVideoSettings.resolution];
            const auto& framingBounds = !orbitVideoSettings.distance && orbitVideoSettings.excludeEmitters
                ? orbitVideoBounds.withoutEmitters : orbitVideoBounds.model;
            OrbitCamera camera = displayedOrbit;
            camera.setOrthographic(false);
            camera.target = orbitVideoSettings.lookAtPoint(framingBounds.center);
            camera.fovyDegrees = std::clamp(camera.fovyDegrees, 5.0f, 160.0f);
            const float halfVerticalFov = 0.5f * glm::radians(camera.fovyDegrees);
            const float halfHorizontalFov = std::atan(std::tan(halfVerticalFov) * width / height);
            // A sphere around the pivot must still contain the whole model
            // when the look-at point is away from the model center.
            const float radius = framingBounds.radius + glm::length(framingBounds.center - camera.target);
            camera.distance = orbitVideoSettings.distance.value_or(
                1.12f * radius / std::sin(std::min(halfVerticalFov, halfHorizontalFov)));
            camera.nearClip = std::min({camera.nearClip, 0.05f * framingBounds.radius, 0.05f * camera.distance});
            camera.farClip = std::max(camera.farClip, camera.distance + 2.0f * radius);
            return camera;
        };
        const auto drawOrbitVideo = [&](bool busy) {
            if (!viewer::ui::section("Render 360° orbit", ImGuiTreeNodeFlags_DefaultOpen)) return;
            const ScopedSectionIndent sectionIndent;
            ImGui::BeginDisabled(orbitVideoActive);
            ImGui::TextUnformatted("Look-at point");
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::Combo("##OrbitLookAt", &orbitVideoSettings.lookAt, "Model center\0World origin (0, 0, 0)\0Custom (X, Y, Z)\0");
            if (orbitVideoSettings.lookAt == OrbitVideoSettings::Custom) {
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::InputFloat3("##OrbitLookAtCoordinates", glm::value_ptr(orbitVideoSettings.customLookAt), "%.6g");
            }

            bool autoFrame = !orbitVideoSettings.distance;
            if (ImGui::Checkbox("Auto frame", &autoFrame)) {
                if (autoFrame) orbitVideoSettings.distance.reset();
                else orbitVideoSettings.distance = makeOrbitVideoCamera().distance;
            }
            ImGui::SetItemTooltip("Choose the distance automatically to fit the model around the look-at point.");
            ImGui::BeginDisabled(!autoFrame);
            ImGui::Checkbox("Exclude emitters from auto frame", &orbitVideoSettings.excludeEmitters);
            ImGui::SetItemTooltip("Frame the non-emissive surfels when available.");
            ImGui::EndDisabled();
            if (orbitVideoSettings.distance) {
                ImGui::InputFloat("Distance", &*orbitVideoSettings.distance, 0.0f, 0.0f, "%.6g");
                ImGui::SetItemTooltip("Camera distance from the look-at point, in scene units.");
            } else if (!orbitVideoDirectory.empty()) {
                ImGui::TextDisabled("Distance %.6g", makeOrbitVideoCamera().distance);
            }

            constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
            ImGui::SliderFloat("Elevation", &orbitVideoSettings.elevation, 1.0f, 85.0f, "%.1f°", clamp);
            ImGui::SliderInt("Frame rate", &orbitVideoSettings.fps, 12, 120, "%d fps", clamp);
            ImGui::SliderInt("Duration", &orbitVideoSettings.seconds, 1, 60, "%d s", clamp);
            ImGui::Combo("Resolution", &orbitVideoSettings.resolution, "854 × 480\0" "1280 × 720\0"
                "1920 × 1080\0" "3840 × 2160\0");
            if (Pale::pbr::usesStudioShading(settings.meshDisplay)) {
                ImGui::TextDisabled("Uses the viewport's studio shading.");
            } else if (Pale::usesForwardPaths(settings.integratorKind) && !settings.sharedHeightEnabled) {
                ImGui::Combo("Quality preset", &orbitVideoSettings.qualityChoice, [](void*, int i) {
                    return i == 0 ? "Use viewport settings" : viewer::kRenderQualityPresets[i - 1].label;
                }, nullptr, static_cast<int>(viewer::kRenderQualityPresets.size()) + 1);
#ifdef PALE_VIEWER_OIDN
                ImGui::Checkbox("Denoise video (GPU)", &orbitVideoSettings.denoise);
#else
                ImGui::TextDisabled("GPU denoising unavailable in this build");
#endif
            } else {
                ImGui::TextDisabled("Quality presets and denoising require path tracing or hybrid lighting.");
            }
            ImGui::EndDisabled();
            if (!orbitVideoDirectory.empty()) {
                ImGui::TextWrapped("MP4 output folder\n%s", orbitVideoDirectory.c_str());
                if (ImGui::Button("Open output folder")) {
                    std::error_code error;
                    if (!std::filesystem::is_directory(orbitVideoDirectory, error) ||
                        !viewer::ui::openFolderInShell(orbitVideoDirectory)) {
                        orbitVideoStatus = "Could not open orbit output folder. " + orbitVideoDirectory.string();
                    }
                }
            }
            const int frameCount = orbitVideoSettings.fps * orbitVideoSettings.seconds;
            if (orbitVideoActive) {
                const int frames = orbitVideoFrames.load();
                const auto label = std::to_string(frames) + " / " + std::to_string(frameCount) + " frames";
                ImGui::ProgressBar(static_cast<float>(frames) / frameCount, ImVec2(-1, 0), label.c_str());
                const bool cancelling = cancelOrbitVideo.load();
                ImGui::BeginDisabled(cancelling);
                if (ImGui::Button(cancelling ? "Cancelling..." : "Cancel render")) cancelOrbitVideo.store(true);
                ImGui::EndDisabled();
            } else {
                const bool ready = !busy && canRenderOrbit();
                ImGui::BeginDisabled(!ready);
                if (ImGui::Button("Render MP4")) orbitVideoRequested = true;
                ImGui::EndDisabled();
                if (!ready) ImGui::TextDisabled("Waiting for the reconstruction preview.");
            }
            if (!orbitVideoStatus.empty()) ImGui::TextWrapped("%s", orbitVideoStatus.c_str());
        };

        const auto startOrbitVideo = [&] {
            orbitVideoRequested = false;
            if (!canRenderOrbit()) {
                orbitVideoStatus = "Wait for the loaded reconstruction to finish its preview.";
                return;
            }

            const auto directory = orbitVideoDirectory;
            const auto [width, height] = OrbitVideoSettings::sizes[orbitVideoSettings.resolution];
            const int fps = orbitVideoSettings.fps;
            const int frameCount = fps * orbitVideoSettings.seconds;
            const float elevation = orbitVideoSettings.elevation;
            if (!std::isfinite(elevation)) {
                orbitVideoStatus = "Enter an elevation between 1° and 85°.";
                return;
            }
            const auto camera = makeOrbitVideoCamera();
            if (!std::isfinite(camera.target.x) || !std::isfinite(camera.target.y) || !std::isfinite(camera.target.z)) {
                orbitVideoStatus = "Enter finite X, Y, and Z coordinates for the look-at point.";
                return;
            }
            if (!std::isfinite(camera.distance) || camera.distance <= 0.0f) {
                orbitVideoStatus = "Enter a finite distance greater than zero.";
                return;
            }
            if (!(camera.nearClip > 0.0f) || !std::isfinite(camera.farClip) || !std::isfinite(camera.fovyDegrees)) {
                orbitVideoStatus = "The selected camera settings are outside the supported range.";
                return;
            }
            const auto modelBounds = orbitVideoBounds.model;
            const auto initialOffset = Pale::sycl2glm(displayedCamera.pos) - camera.target;
            auto renderSettings = makeViewerDebugSettings(settings, ViewImageMode::Rendered);
            const bool pathRendering = Pale::usesForwardPaths(renderSettings.integratorKind);
            if (pathRendering && orbitVideoSettings.qualityChoice > 0) {
                const auto& preset = viewer::kRenderQualityPresets[orbitVideoSettings.qualityChoice - 1];
                preset.forIntegrator(renderSettings.integratorKind).apply(renderSettings);
            }
            const bool denoise = pathRendering && orbitVideoSettings.denoise;
            const auto display = makeDisplayTransform(ViewImageMode::Rendered);
            const auto background = viewportBackgroundColor;
            const bool forceOpacity = forceRenderOpacity;
            auto result = std::make_shared<std::string>();
            orbitVideoStatus.clear();
            orbitVideoFrames.store(0);
            cancelOrbitVideo.store(false);
            startPreviewJob([&, directory, width, height, fps, frameCount, elevation, initialOffset, camera = camera, grid = aaGrid,
                    modelBounds, renderSettings, denoise, display, background, forceOpacity, result]() mutable {
                try {
                    viewer::OrbitVideoEncoder encoder(cancelOrbitVideo);
                    encoder.start(directory, width, height, fps);
                    auto exportScene = sceneGpu;
                    exportScene.profileCounters = nullptr;
                    Pale::PathTracer exportTracer(queue, renderSettings);
                    exportTracer.setScene(exportScene, buildProducts);
                    const auto releaseSensor = [&](Pale::SensorGPU* exportSensor) {
                        queue.wait();
                        destroySensor(queue, *exportSensor);
                    };
                    auto exportSensor = createSensor(queue, camera.makeGpuCamera(width, height));
                    std::unique_ptr<Pale::SensorGPU, decltype(releaseSensor)> sensorLifetime(&exportSensor, releaseSensor);
                    exportSensor.exposureCorrection = display.exposure;
                    exportSensor.gammaCorrection = display.gamma;
                    exportSensor.useSrgbEncoding = display.srgb;
                    viewer::ViewportBackgroundCache backgroundCache;
                    viewer::ViewportPathFilm exportFilm(queue);
                    std::vector<uint8_t> framePixels;
                    Pale::ScopedTimerDetail::setProfilingEnabled(false);
                    for (int frame = 0; frame < frameCount && !cancelOrbitVideo.load(); ++frame) {
                        camera.lookAlong(-viewer::orbitVideoEyeDirection(initialOffset, elevation, frame, frameCount));
                        exportSensor.camera = camera.makeGpuCamera(width, height);
                        auto rgb = denoise ? renderDenoisedFrame(exportTracer, queue, exportSensor, grid, exportFilm)
                                           : renderDisplayFrame(exportTracer, queue, exportSensor, grid);
                        composeViewportPixels(rgb, display, camera,
                            exportSensor.camera, modelBounds, width, height, false, forceOpacity,
                            background, backgroundCache, framePixels);
                        if (!encoder.writeFrame(framePixels)) break;
                        orbitVideoFrames.store(frame + 1);
                    }
                    const auto output = encoder.finish();
                    *result = output.empty() ? "Orbit render cancelled." : "Saved " + output.string();
                } catch (const std::exception& error) {
                    *result = "Orbit render failed. " + std::string(error.what());
                }
            }, [&, result] { orbitVideoStatus = std::move(*result); }, "Rendering 360° orbit");
            orbitVideoActive = previewWork.busy();
            if (!orbitVideoActive) orbitVideoStatus = "Could not start the orbit render worker.";
        };
        const auto loadRequestedDataset = [&] {
            const auto request = *training.datasetLoadRequest;
            training.datasetLoadRequest.reset();
            if (!preserveWorkingSnapshot()) return;
            finishWalkNavigation(false);
            followLaunchAfterPreview = false;
            invalidateSceneMaterials();
            training.message = "Loading dataset…";
            auto loadedScene = std::make_shared<std::filesystem::path>();
            startPreviewJob([&, request, loadedScene] {
                const auto source = request.directory / "scene.xml";
                auto xml = source;
                if (request.camerasOnly) {
                    try {
                        if (!viewer::reconstructionFile(request.points))
                            throw std::runtime_error("Missing emitter surfels at " + request.points.string());
                        const auto cameras = viewer::emitterCameraScene(source);
                        xml = viewer::reserveDirectory(repositoryRoot / "output/viewer_snapshots", "snapshot_") / "cameras.xml";
                        if (!cameras.save_file(xml.c_str())) throw std::runtime_error("Could not write " + xml.string());
                    } catch (const std::exception& error) {
                        pointCloudStatus = error.what();
                        return;
                    }
                }
                if (!replaceSceneAndPointCloud(xml, request.points, true)) return;
                // Look up reference images in the dataset, but keep the exact
                // scene used for this preview for future edits and exports.
                currentScenePath = source;
                *loadedScene = xml;
                orbit = initialOrbit;
                cameraSource = CameraSource::Viewport;
                cameraDirty = renderRequested = true;
            }, [&, request, loadedScene] {
                if (loadedScene->empty()) { training.message = pointCloudStatus; return; }
                clearOptimizationFolder();
                clearDeletedSelection();
                training.view = viewer::TrainingView::Initializer;
                training.useWorkingSnapshot = false;
                workingSourceScene = *loadedScene;
                workingDirectory = request.camerasOnly ? workingSourceScene.parent_path() : std::filesystem::path{};
                hasWorkingSnapshot = false;
                workingIteration = training.viewedIteration = training.loadedGeneration = 0;
                loadedTrainingSceneRun.clear();
                framedTrainingRun.clear();
                pendingTrainingPreview.reset();
                displayedTrainingPreview.reset();
                loadedLivePacket.reset();
                previewRecovery.manualRetry();
                training.message = pointCloudStatus = "Loaded " + request.points.filename().string() + " · " +
                    std::to_string(buildProducts.points.size()) + " surfels · " +
                    std::to_string(buildProducts.cameraGPUs.size()) + " cameras";
            }, "Loading dataset");
            training.loadingInitializer = previewWork.busy();
            if (!training.loadingInitializer) training.message = "Could not start the dataset loader.";
        };
        const auto beginProperties = [&](bool hasMaterial) {
            if (requestedReconstructionTab) {
                inspectorPage = viewer::ui::Inspector::Reconstruction;
                ImGui::SetNextWindowCollapsed(false);
                ImGui::SetNextWindowFocus();
            }
            ImGui::Begin("Properties", nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
            ImGui::BeginChild("InspectorRail", ImVec2(32,0), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
            viewer::ui::inspectorRail(inspectorPage, hasMaterial);
            ImGui::EndChild();
            ImGui::SameLine(0,8);
        };
        const auto drawReconstruction = [&](bool hasWorkspace, bool busy) {
            std::optional<viewer::TrainingLaunch> launch;
            viewer::ui::reconstructionTabs(requestedReconstructionTab, [&](viewer::ui::ReconstructionTab tab) {
                if (tab == viewer::ui::ReconstructionTab::ExportMesh) {
                    if (meshExport.draw(displayedExportMetadata.IsMap(), displayedOverlayPointCloud.filename().string()))
                        meshExportRequested = true;
                    if (!meshExport.process.active() && !meshExport.process.runDirectory.empty()) {
                        const auto file = meshExport.process.runDirectory / "mesh/reconstruction.glb";
                        if (viewer::reconstructionFile(file) && ImGui::Button("View extracted mesh")) {
                            requestedExport = file;
                        }
                    }
                } else {
                    try {
                        if (tab == viewer::ui::ReconstructionTab::Emitters) {
                            if (training.drawEmitterSetup()) launch = viewer::TrainingLaunch::Emitter;
                        } else if (training.drawSetup(hasWorkspace, busy, optimizationFolderAnchor,
                                       busy ? busyGltf.trainingMesh : bool(gltf.beforeTrainingMesh))) {
                            launch = viewer::TrainingLaunch::Primary;
                        }
                    }
                    catch (const std::exception& error) { training.message = error.what(); }
                }
            });
            return launch;
        };
        bool closeAfterReconstruction = false;
        const auto presentFrame = [&] {
            ImGui::Render();
            int width = 0, height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            glViewport(0, 0, width, height);
            glClearColor(kBlenderViewportBackground.x, kBlenderViewportBackground.y, kBlenderViewportBackground.z, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
        };
        const auto drawBusyFrame=[&] {
            // The worker exclusively owns scene/renderer state. This frame reads
            // CPU snapshots and UI-owned training state, never in-flight buffers.
            ImGui_ImplOpenGL3_NewFrame();ImGui_ImplGlfw_NewFrame();
            io.ConfigInputTrickleEventQueue=!walkNavigationActive;ImGui::NewFrame();
            handleViewportShortcuts(true);
            if (!io.WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
                viewerKeyPressed(ImGuiKey_Space)) resetOrbitRequested = true;
            auto launch=launchTrainingRequested;
            launchTrainingRequested.reset();
            if(const auto requested=drawApplicationMenu(true))launch=requested;
            auto* viewport=ImGui::GetMainViewport();const auto dock=ImHashStr("PaleRealtimeViewerDockSpace");
            if(!dockLayoutInitialized) {viewer::ui::defaultDockLayout(dock,viewport);dockLayoutInitialized=true;}
            ImGui::DockSpaceOverViewport(dock,viewport,ImGuiDockNodeFlags_PassthruCentralNode);ImGuizmo::BeginFrame();ImGuizmo::Enable(!ImGui::GetTopMostPopupModal());
            if(auto pick=sceneTree.draw(cachedSceneName,cachedSceneGroups,showSceneTree,cachedTreeRevision)) {
                // A scene replacement may renumber rows; preserve selection only
                // for a render of the same immutable scene.
                if(previewActivity!="Updating training scene")queuedScenePick=std::pair{*pick,cachedTreeRevision};
                inspectorPage=viewer::ui::Inspector::Selection;
            }
            beginProperties(busyHasMeshMaterial);
            const auto cachedPage=inspectorPage;
            auto& cachedInspector=inspectorBodies[static_cast<int>(cachedPage)];
            const bool liveOrbitControls = orbitVideoActive && inspectorPage == viewer::ui::Inspector::Camera;
            const bool liveEngineControls = inspectorPage == viewer::ui::Inspector::Engine &&
                busyEngineInspector.has_value() && !walkNavigationActive;
            if(inspectorPage!=viewer::ui::Inspector::Reconstruction&&cachedInspector.valid&&!liveOrbitControls&&!liveEngineControls)
                ImGui::SetNextWindowScroll(ImVec2(-1,cachedInspector.scroll));
            ImGui::BeginChild(viewer::ui::inspectorName(inspectorPage),ImVec2(0,0));
            if(inspectorPage==viewer::ui::Inspector::Reconstruction) {
                ImGui::SeparatorText(viewer::ui::inspectorName(inspectorPage));
                if (auto request = drawReconstruction(busyHasWorkspace, true)) launch = request;
            }
            else if (liveOrbitControls) {
                // The export uses its own camera. The viewport camera state
                // is stable while this worker is running.
                ImGui::BeginDisabled();
                drawCameraSettings();
                ImGui::EndDisabled();
                drawOrbitVideo(true);
            }
            else if (liveEngineControls) {
                ImGui::SeparatorText(viewer::ui::inspectorName(inspectorPage));
                ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .52f);
                drawEngineInspector(*busyEngineInspector);
                ImGui::PopItemWidth();
            }
            else if(cachedInspector.valid) {
                cachedInspector.geometry.draw(*ImGui::GetWindowDrawList(),ImGui::GetWindowPos(),cachedInspector.size);
                ImGui::Dummy(ImVec2(1,std::max(1.f,cachedInspector.contentHeight)));
                if(cachedPage==inspectorPage&&ImGui::IsWindowHovered()&&
                   (ImGui::IsMouseClicked(ImGuiMouseButton_Left)||io.MouseWheel!=0))
                    inspectorInput.queue(static_cast<int>(inspectorPage),cachedInspector.key,io.MousePos,io.MouseWheel,ImGui::IsMouseClicked(ImGuiMouseButton_Left));
            }
            else {
                ImGui::SeparatorText(viewer::ui::inspectorName(inspectorPage));
                ImGui::TextDisabled("Updating preview…");
            }
            ImGui::EndChild();ImGui::End();
            if(launch&&!training.process.active()) {
                if(training.usesWorkingSnapshot(*launch)) {training.message="Wait for the current preview before starting from an edited snapshot";}
                else try {
                    const bool preserve=!modelReadOnly();
                    const auto previousView=training.view;
                    training.launch({},*launch);showTrainingProgress=true;
                    if(preserve) {training.view=previousView;followLaunchAfterPreview=true;}
                } catch(const std::exception& error) {
                    training.reportFailure(std::string("Could not start reconstruction. ") + error.what(), false);
                }
            }
            ImGui::Begin("Viewport",nullptr,ImGuiWindowFlags_NoCollapse|ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
            drawViewportToolbar(true);
            const auto fullCanvas = viewer::viewportCanvas();
            const auto layout = drawDatasetComparison(fullCanvas, busyCameraSource, busyCamera, walkNavigationActive);
            const auto& viewportCanvas = layout.render;
            const auto available=viewportCanvas.size;
            const auto kernelStatus=adjointKernelStatus();
            const bool previewNoticeHovered=drawPreviewFailureNotice(viewportCanvas,true);
            auto navigationSource = queuedCameraSource.value_or(queuedOrbitChanged ? CameraSource::Viewport : busyNavigationSource);
            const auto [navigationMouse, navigationChanged] = updateNavigationGizmo(
                layout, queuedOrbit, navigationSource, busySceneCamera ? &*busySceneCamera : nullptr,
                busyBounds, !walkNavigationActive && !previewNoticeHovered, texture.id && busyCameraSource == CameraSource::SceneXml);
            if (navigationChanged) {
                queuedOrbitChanged = true;
                queuedCameraSource = navigationSource;
            }
            if(texture.id) {
                const auto canvas=viewportCanvas.min;
                const ImVec2 canvasMax(canvas.x+available.x,canvas.y+available.y);
                const auto placement=viewer::viewportImagePlacement(viewportCanvas,busyCameraSource==CameraSource::SceneXml,cameraImageView,texture.width,texture.height);
                const auto size=placement.size,origin=placement.min;
                ImGui::SetCursorScreenPos(origin);ImGui::PushClipRect(canvas,canvasMax,true);
                ImGui::Image(toImTextureId(texture.id),size);
                const ImVec2 toolsMin(canvas.x+8,canvas.y+42),toolsMax(canvas.x+42,canvas.y+182);
                const bool toolsHovered=ImGui::IsMouseHoveringRect(toolsMin,toolsMax);
                const bool imageHovered=ImGui::IsItemHovered()&&!toolsHovered;
                const bool replacingScene=previewActivity=="Updating training scene"||!busyOverlayMatchesScene;
                const int viewportSurfel = busySelectionIndex;
                if (!replacingScene && displayedRevision == cachedTreeRevision)
                    drawMeshOutline(origin, size, busySelectionKind, busySelectionName);
                if (gizmosEnabled && viewImageMode != ViewImageMode::AdjointDerivative &&
                    busyOverlayMatchesScene && busyHasSelection && viewportSurfel >= 0) {
                    const auto footprint = surfelFootprint(busyPointCloudTransform, busySelectionPosition,
                        glm::quat(glm::radians(busySelectionRotation)), glm::vec2(busySelectionScale));
                    viewer::drawSurfelOutline(*ImGui::GetWindowDrawList(), busyCamera, origin, size, footprint);
                }
                drawViewportToolRail(canvas);
                viewer::drawViewportLabel(*ImGui::GetWindowDrawList(), canvas,
                    busyCameraSource == CameraSource::SceneXml ? busyCamera.name : busyCamera.orthographic ? "User orthographic" : "User perspective");
                const auto hoveredMarker=drawDisplayedLightMarkers(busyCamera,origin,size,imageHovered&&!replacingScene&&!navigationMouse,busySelectionKind,viewportSurfel,busySelectedLightIndex);
                const bool contextInput = drawViewportActions(busyCamera,origin,size,queuedOrbit.target,
                    imageHovered && !navigationMouse, hoveredMarker.has_value(),
                    !replacingScene && displayedRevision == cachedTreeRevision,
                    viewportSurfel, busySelectedCameraIndex, busyGltf.channel);
                if(!replacingScene) {
                    if(ImGui::IsMouseClicked(ImGuiMouseButton_Left))pressedLightMarker=hoveredMarker;
                    if(pressedLightMarker&&ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                        if(hoveredMarker==pressedLightMarker&&io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Left]<io.MouseDragThreshold*io.MouseDragThreshold)
                            queuedLightMarkerPick=std::make_pair(*hoveredMarker,displayedOverlayPointCloud);
                        pressedLightMarker.reset();
                    }
                }
                bool gizmoCapturing=viewportGizmoMouseCapture||navigationMouse||contextInput;
                if(replacingScene&&gizmosEnabled&&viewportTool!=0) {
                    displayedSelectedHandles.draw(*ImGui::GetWindowDrawList(),origin,size);
                    if(displayedSelectedHandles.contains(io.MousePos,origin,size)) {
                        gizmoCapturing=true;
                        if(ImGui::IsMouseDown(ImGuiMouseButton_Left))viewportGizmoMouseCapture=true;
                    }
                }
                ImGuizmo::Enable(!navigationMouse && !ImGui::GetTopMostPopupModal());
                const bool meshGizmo = busySelectionKind == viewer::SceneItemKind::Mesh;
                const bool emitter = busySelectionKind == viewer::SceneItemKind::Emitter;
                const bool objectGizmo = meshGizmo || emitter;
                if (viewImageMode != ViewImageMode::AdjointDerivative && !walkNavigationActive &&
                    busyHasSelection && !replacingScene && gizmosEnabled && viewportTool != 0 &&
                    (meshGizmo ? showMeshGizmo : emitter ? showLightGizmo : showSurfelGizmo)) {
                    glm::mat4 matrix=glm::translate(glm::mat4(1),busySelectionPosition)*glm::mat4_cast(glm::quat(glm::radians(busySelectionRotation)));
                    if(objectGizmo)matrix=glm::translate(glm::scale(matrix,busySelectionScale),busyLightCenter);
                    else {
                        if (surfelGizmoOperation==kSurfelScale) matrix=glm::scale(matrix,busySelectionScale);
                        matrix=busyPointCloudTransform*matrix;
                    }
                    auto view=syclMatrixToGlm(busyCamera.view),projection=syclMatrixToGlm(busyCamera.proj);
                    ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());ImGuizmo::SetOrthographic(busyCamera.orthographic != 0u);
                    ImGuizmo::SetRect(origin.x,origin.y,size.x,size.y);ImGuizmo::PushID(meshGizmo ? "mesh-gizmo" : emitter ? "area-light-gizmo" : "surfel-gizmo");
                    const auto operation = objectGizmo ? objectGizmoOperation : surfelGizmoOperation;
                    const auto mode = viewportTool == 3 ? ImGuizmo::LOCAL : objectGizmo ? objectGizmoMode : surfelGizmoMode;
                    if (ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(projection), operation, mode, glm::value_ptr(matrix))) {
                        if (objectGizmo) {
                            Pale::TransformComponent transform;transform.setTransform(glm::translate(matrix,-busyLightCenter));
                            busySelectionPosition=transform.translation;busySelectionRotation=transform.rotationEuler;busySelectionScale=transform.scale;
                        } else {
                            const auto local=glm::inverse(busyPointCloudTransform)*matrix;
                            if (surfelGizmoOperation==kSurfelScale) busySelectionScale=glm::vec3(gizmoEllipseRadii(local),1.f);
                            else if (surfelGizmoOperation==ImGuizmo::ROTATE)
                                busySelectionRotation=glm::degrees(glm::eulerAngles(extractRotationQuaternion(local)));
                            else busySelectionPosition=glm::vec3(local[3]);
                        }
                        queuedSelectionChanged=true;
                    }
                    gizmoCapturing=gizmoCapturing||ImGuizmo::IsOver()||ImGuizmo::IsUsingAny();ImGuizmo::PopID();
                }
                if (!layout.referenceActive && (imageHovered || (busyCameraSource == CameraSource::SceneXml &&
                    ImGui::IsMouseHoveringRect(canvas, canvasMax))) && !previewNoticeHovered && !toolsHovered &&
                    !hoveredMarker && !gizmoCapturing && !io.WantTextInput && !walkNavigationActive && !ImGui::GetTopMostPopupModal()) {
                    const bool orbitInput=ImGui::IsMouseDragging(ImGuiMouseButton_Left);
                    const bool panInput=ImGui::IsMouseDragging(ImGuiMouseButton_Right)||ImGui::IsMouseDragging(ImGuiMouseButton_Middle);
                    const float wheel = navigationWheel();
                    if(navigationSource==CameraSource::SceneXml&&!orbitInput) {
                        navigateCameraImage(layout, panInput, wheel);
                    } else if(orbitInput||panInput||wheel!=0) {
                        interactionPreview.record(PreviewEdit::Camera);
                        if(navigationSource==CameraSource::SceneXml&&busySceneCamera)
                            queuedOrbit=makeOrbitCameraFromSceneCamera(*busySceneCamera,busyBounds,queuedOrbit);
                        if(orbitInput)queuedOrbit.orbit(io.MouseDelta);
                        if(panInput)queuedOrbit.pan(io.MouseDelta);
                        if(wheel!=0)queuedOrbit.zoom(wheel);
                        queuedOrbitChanged=true;
                        queuedCameraSource=CameraSource::Viewport;
                    }
                }
                ImGui::PopClipRect();viewer::finishViewportCanvas(fullCanvas);
            } else if(!kernelStatus.empty()) {
                drawViewportToolRail(viewportCanvas.min);
                viewer::finishViewportCanvas(fullCanvas);
            } else if (starterPreview.id && previewJobPointCloud == startupPointCloudPath && previewActivity != "Updating training scene") {
                drawStarterPreview(viewportCanvas);
                viewer::finishViewportCanvas(fullCanvas);
            } else viewer::finishViewportCanvas(fullCanvas);
            navigationGizmo.draw(*ImGui::GetWindowDrawList(), viewportBackgroundColor);
            drawAdjointKernelStatus(viewportCanvas,kernelStatus);
            if(walkNavigationActive&&!queuedWalkFinish) {
                queuedWalkFinish = walkExitRequest();
                if (queuedWalkFinish) {
                    releaseWalkCursor();
                } else if (updateWalkNavigation(queuedOrbit)) {
                    interactionPreview.record(PreviewEdit::Camera);
                    queuedOrbitChanged = true;
                }
            }
            drawViewportActivity(viewportCanvas);
            drawViewportStatus(true, layout.reference != nullptr);
            ImGui::End();
            training.drawProgress(showTrainingProgress, optimizationFolderAnchor, busyGltf.trainingMesh);
            viewerConsole->draw(showConsole);
            training.drawReconstructionBrowser();
            if(drawProfilingWindow(training,showProfilingWindow,busyTimerProfilingEnabled,busyGpuCounterProfilingEnabled,
                busyRenderMs,busyFrameTimes,busyCamera.width,busyCamera.height,busyProfilingScene,busyProfilingCounters,busyTimerRecords))
                queuedProfilingSettings=true;
            drawSurfelChecks();
            if (!closeAfterReconstruction) launchMeshExport(true);
            training.drawStopDialog();
            presentFrame();
        };

        // This guard is declared after all worker-referenced lambdas, so an
        // exception in the UI joins the worker before those captures unwind.
        struct ViewerWorkLifetime {
            viewer::TrainingSession& training;
            viewer::TrainingSession& exporter;
            viewer::PreviewWork& preview;
            std::atomic<bool>& cancelOrbit;
            ~ViewerWorkLifetime() {
                cancelOrbit.store(true);
                training.shutdown();exporter.shutdown();
                try {preview.finish();}catch(...){}
            }
        } viewerWorkLifetime{training.process,meshExport.process,previewWork,cancelOrbitVideo};

        while (true) {
            glfwPollEvents();
            training.poll();
            if (glfwWindowShouldClose(window)) {
                if (!training.process.active()) break;
                glfwSetWindowShouldClose(window, GLFW_FALSE);
                if (!closeAfterReconstruction) {
                    closeAfterReconstruction = true;
                    training.send("stop");
                    meshExport.shutdown();
                    cancelOrbitVideo.store(true);
                }
            }
            if (closeAfterReconstruction && !training.process.active()) break;
            meshExport.poll();
            surfelChecks.poll();
            if (!training.openingSaved() && !requestedFixture && !requestedExamplePreset)
                requestedFixture = surfelChecks.nextFollowedView();
            if(previewWork.ready()) {
                const auto priorTextureRevision=texture.revision;
                const auto completionFailed=[&](const std::string& error) {
                    if (training.loadingInitializer) training.message = error;
                    reclaimViewportWork();
                    previewPublication.finish(texture.revision!=priorTextureRevision,restorePublishedPreview);
                    recordPreviewFailure(error);
                };
                try {
                    previewWork.finish();
                    reclaimViewportWork();
                    if(previewCompletion)previewCompletion();
                    previewPublication.finish(true,restorePublishedPreview);
                    if (previewWatchdog.longRunning()) recordLongPreview("preview_finished", "Preview work finished");
                }
                catch(const std::bad_alloc&) {completionFailed("Preview memory allocation failed. Reduce preview resolution or diagnostic cost, then retry.");}
                catch(const std::exception& error) {completionFailed(error.what());}
                catch(...) {completionFailed("Unknown preview worker failure");}
                previewWatchdog.finish();
                if (auto engine = std::exchange(busyEngineInspector, std::nullopt)) {
                    try { applyEngineInspector(*engine); }
                    catch (const std::exception& error) { recordPreviewFailure(error.what()); }
                }
                if (orbitVideoActive && orbitVideoStatus.empty()) orbitVideoStatus = "The orbit render worker stopped unexpectedly.";
                orbitVideoActive = false;
                previewCompletion={};
                training.loadingInitializer=false;
                if(queuedProfilingSettings) {
                    if(gpuCounterProfilingEnabled!=busyGpuCounterProfilingEnabled)tracerDirty=true;
                    timerProfilingEnabled=busyTimerProfilingEnabled;gpuCounterProfilingEnabled=busyGpuCounterProfilingEnabled;
                    queuedProfilingSettings=false;renderRequested=true;
                }
                if(queuedLightMarkerPick) {
                    if(queuedLightMarkerPick->second==currentPointCloudPath) {
                        const auto pick=queuedLightMarkerPick->first;
                        if (pick.areaIndex >= 0) {
                            const auto lights = collectAreaLights(scene);
                            selectedLightIndex = pick.areaIndex;
                            if (std::size_t(selectedLightIndex) < lights.size()) selectedTreeEntity = entityName(lights[selectedLightIndex]);
                            selectedSurfelEditorIndex = -1;
                            sceneSelectionKind = viewer::SceneItemKind::Emitter;
                        }
                        else {selectedSurfelEditorIndex=pick.surfelIndex;sceneSelectionKind=viewer::SceneItemKind::SurfelEmitter;}
                        openLightControls=true;inspectorPage=viewer::ui::Inspector::Selection;
                    }
                    queuedLightMarkerPick.reset();
                }
                if (std::exchange(queuedSelectionChanged, false) && cachedTreeRevision == sceneRevision) {
                    if (busySelectionKind == viewer::SceneItemKind::Mesh) {
                        if (auto mesh = meshByName(busySelectionName)) {
                            recordPose(mesh, gizmoGesture);
                            auto& transform = mesh.getComponent<Pale::TransformComponent>();
                            transform.translation = busySelectionPosition;
                            transform.setRotationEuler(busySelectionRotation);
                            transform.scale = glm::max(busySelectionScale, glm::vec3(.001f));
                        }
                    } else if (busySelectionKind == viewer::SceneItemKind::Emitter) {
                        for(auto light:collectAreaLights(scene))if(entityName(light)==busySelectionName) {
                            recordLight(light, gizmoGesture);
                            auto& transform=light.getComponent<Pale::TransformComponent>();transform.translation=busySelectionPosition;transform.setRotationEuler(busySelectionRotation);transform.scale=busySelectionScale;
                            auto& emitter=light.getComponent<Pale::AreaLightComponent>();emitter.radiance=busySelectionColor;emitter.flux=busySelectionPower;
                            if(light.hasComponent<Pale::MaterialComponent>())if(auto material=assetManager.get<Pale::Material>(light.getComponent<Pale::MaterialComponent>().materialID)) {material->baseColor=busySelectionColor;material->power=busySelectionPower;}
                            openLightControls=true;break;
                        }
                    } else if(const auto handle=firstPointCloudHandle(scene)) {
                        const auto cloud=assetAccessor.getPointCloud(*handle);
                        if(cloud)if(auto point=resolveEditableSurfel(*cloud,busySelectionIndex);point&&point->pointGeometry) {
                            auto& geometry=*point->pointGeometry;const auto i=point->localIndex;
                            const auto range = emitterHierarchy.editRange(geometry, busySelectionIndex, i);
                            recordSurfels("Transform surfels", cloud, geometry, range, gizmoGesture);
                            if (geometry.positions[i] != busySelectionPosition)
                                viewer::moveSurfels(geometry, range, i, busySelectionPosition);
                            if (glm::degrees(glm::eulerAngles(normalizeQuaternionOrIdentity(geometry.quat[i]))) != busySelectionRotation)
                                viewer::rotateSurfels(geometry, range, i, glm::quat(glm::radians(busySelectionRotation)));
                            if (geometry.scales[i] != glm::vec2(busySelectionScale))
                                viewer::resizeSurfels(geometry, range, i, glm::vec2(busySelectionScale));
                            selectedSurfelEditorIndex=busySelectionIndex;openLightControls=geometry.powers[i]>0;openSurfelControls=!openLightControls;
                        }
                    }
                    if (busySelectionKind == viewer::SceneItemKind::Mesh) requestSceneRebuild(busySelectionName);
                    else rebuildSceneGpu();
                }
                if (queuedOrbitChanged) {
                    orbit = queuedOrbit;
                    cameraSource = queuedCameraSource.value_or(CameraSource::Viewport);
                    if (cameraSource == CameraSource::SceneXml && !sceneNavigationCamera()) cameraSource = CameraSource::Viewport;
                    cameraDirty = renderRequested = true;
                    queuedOrbitChanged = false;
                }
                queuedCameraSource.reset();
                if(queuedWalkFinish) {finishWalkNavigation(*queuedWalkFinish);queuedWalkFinish.reset();}
                if(queuedView) {setViewImageMode(*queuedView);queuedView.reset();}
                if(queuedSceneSource) {enterTrainingView(*queuedSceneSource);queuedSceneSource.reset();}
                if(editLatestRequested) {editLatestRequested=false;editLatestSavedSnapshot();}
                if(returnToEditsRequested) {returnToEditsRequested=false;restoreWorkingSnapshot();}
                if(queuedRefresh) {renderRequested=true;queuedRefresh=false;}
                refreshViewportExposure();
                if(followLaunchAfterPreview) {
                    if(saveWorkingSnapshot()) {invalidateSceneMaterials();training.view=viewer::TrainingView::Live;training.loadedGeneration=0;}
                    followLaunchAfterPreview=false;
                }
            }
            if (previewWork.busy() && !orbitVideoActive) {
                const auto report = previewWatchdog.poll();
                if (report == viewer::WorkProgressTimer::Report::Started) {
                    Pale::Log::PA_WARN("{} is still in progress ({:.1f} s elapsed)", previewActivity,
                        previewWatchdog.elapsedMilliseconds() / 1000.0);
                    writePreviewEvent("preview_long_work");
                } else if (report == viewer::WorkProgressTimer::Report::StillRunning)
                    recordLongPreview("preview_progress", "Preview still working");
            }
            if (!dropState.image.empty()) {
                showImageInspector = true;
                imageInspector.open(std::exchange(dropState.image, {}));
            } else if (!dropState.pendingPath.empty()) showImageInspector = false;
            imageInspector.update();
            datasetReference.update();

            // Keep training and in-flight work above alive, but isolate 2D input and
            // leave the renderer idle until we return to the same 3D workspace.
            if (showImageInspector) {
                if (walkNavigationActive && !queuedWalkFinish) {
                    if (previewWork.busy()) { queuedWalkFinish = false; releaseWalkCursor(); }
                    else finishWalkNavigation(false);
                }
                viewportPickArmed = viewportGizmoMouseCapture = false;
                pressedLightMarker.reset();
                ImGui_ImplOpenGL3_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                io.ConfigInputTrickleEventQueue = true;
                inspectorInput.deliver(-1, {}, glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
                ImGui::NewFrame();
                drawApplicationMenu(previewWork.busy());
                if (dockLayoutInitialized)
                    ImGui::DockSpaceOverViewport(ImHashStr("PaleRealtimeViewerDockSpace"), ImGui::GetMainViewport(),
                        ImGuiDockNodeFlags_KeepAliveOnly);
                if (!io.WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
                    viewerKeyPressed(ImGuiKey_Escape)) showImageInspector = false;
                imageInspector.draw();
                training.drawStopDialog();
                presentFrame();
                continue;
            }
            if(previewWork.busy() && !liveViewportWork) {drawBusyFrame();continue;}
            if (const auto request = std::exchange(sceneTree.visibility, std::nullopt))
                changeVisibility(*request);
            if (auto deletion = std::exchange(sceneTree.deletion, std::nullopt))
                deleteTreeItem(*deletion);
            if (auto request = std::exchange(sceneTree.centerMesh, std::nullopt);
                request && request->revision == sceneRevision && !sceneRebuildPending) {
                const auto& names = buildProducts.meshInstanceNames;
                const auto found = std::find(names.begin(), names.end(), request->name);
                if (auto entity = meshByName(request->name); entity && found != names.end()) {
                    auto& pose = entity.getComponent<Pale::TransformComponent>();
                    auto& local = entity.getComponent<Pale::MeshComponent>().primitiveTransform;
                    centeredMesh = request->name;
                    const auto center = viewer::meshCenter(buildProducts, uint32_t(found - names.begin()),
                                                          glm::dmat3(pose.getTransform() * local));
                    if (center) {
                        recordPose(entity, 0, "Geometry to Origin");
                        viewer::geometryToOrigin(pose, local, *center);
                        requestSceneRebuild(centeredMesh);
                        centerStatus = center->volume ? "Pivot set to the center of volume."
                            : "No closed volume. Pivot set to the area-weighted surface center.";
                    } else centerStatus = "Cannot center this mesh. No valid surface area.";
                    Pale::Log::PA_INFO("{}: {}", centeredMesh, centerStatus);
                }
            }
            if (resetOrbitRequested) {
                resetOrbitView();
                resetOrbitRequested = false;
            }
            if (pendingViewportEdit) {
                const auto edit = *pendingViewportEdit;
                pendingViewportEdit.reset();
                if (edit.revision == sceneRevision) {
                    if (edit.action == ViewportAction::DeselectMesh) {
                        if (sceneSelectionKind == viewer::SceneItemKind::Mesh) clearDeletedSelection();
                        else deselectSurfel();
                    } else if (edit.action == ViewportAction::FrameMesh) {
                        for (const auto& node : buildProducts.topLevelNodes) {
                            if (!node.count || node.leftChild != edit.mesh) continue;
                            const auto lo = Pale::sycl2glm(node.aabbMin), hi = Pale::sycl2glm(node.aabbMax);
                            const SceneBounds meshBounds{.5f * (lo + hi), std::max(.001f, glm::length(hi - lo) * .5f)};
                            orbit = fittedMeshOrbit(meshBounds, renderWidth, renderHeight);
                            orbit.lookAlong(Pale::sycl2glm(edit.view.forward));
                            cameraSource = CameraSource::Viewport;
                            cameraImageView.reset();
                            cameraDirty = tracerDirty = renderRequested = true;
                            break;
                        }
                    } else if (edit.action == ViewportAction::Deselect) {
                        if (selectedViewportSurfel() == edit.surfel) deselectSurfel();
                    } else if (edit.action == ViewportAction::Delete) deleteSurfel(edit.surfel);
                    else if (edit.action == ViewportAction::Add && edit.ray) {
                        const auto pose = syclMatrixToGlm(edit.view.invView);
                        const auto forward = -glm::normalize(glm::vec3(pose[2]));
                        const auto& ray = *edit.ray;
                        const float focusDepth = std::max(.01f, glm::dot(edit.focus-ray.origin,forward));
                        float t = focusDepth/std::max(.001f,glm::dot(ray.direction,forward));
                        if (const auto hit = pickEditableSurfel(scene,assetAccessor,ray))
                            t = std::max(.001f, hit->t*(1.f-1.e-4f));
                        addSurfel(ray.origin + t*ray.direction, std::max(.005f, .022f*t));
                    } else if (edit.action == ViewportAction::AddLight) {
                        addSurfel({0.f, 0.f, 2.f}, 0.2f, /*emits=*/true);
                    } else if (edit.action == ViewportAction::CameraAtOrigin || edit.action == ViewportAction::CameraFromView) {
                        recordCameras("Add camera");
                        const auto& source = edit.view;
                        if (cameraSource == CameraSource::SceneXml)
                            orbit = makeOrbitCameraFromSceneCamera(source,bounds,orbit);
                        cameraSource = CameraSource::Viewport;
                        std::string name;
                        for (unsigned n=1; ; ++n) {
                            name = "Camera " + std::to_string(n);
                            if (std::none_of(buildProducts.cameraGPUs.begin(),buildProducts.cameraGPUs.end(),
                                [&](const auto& c) { return name == c.name; })) break;
                        }
                        auto entity = scene->createEntity(name);
                        auto pose = syclMatrixToGlm(source.invView);
                        if (edit.action == ViewportAction::CameraAtOrigin) pose[3]=glm::vec4(0,0,0,1);
                        entity.getComponent<Pale::TransformComponent>().setTransform(pose);
                        auto& component = entity.addComponent<Pale::CameraComponent>();
                        component.projectionType = source.orthographic ? Pale::CameraComponent::Type::Orthographic :
                            Pale::CameraComponent::Type::Perspective;
                        component.useForAdjointPass = false;
                        component.fovy = source.fovy;
                        component.camera.width = source.width; component.camera.height = source.height;
                        component.camera.setProjectionMatrix(syclMatrixToGlm(source.proj));
                        if (!source.orthographic) {
                            const float focal = .5f*source.height/std::tan(.5f*glm::radians(source.fovy));
                            const auto fx=source.hasPinholeIntrinsics?source.fx:focal, fy=source.hasPinholeIntrinsics?source.fy:focal;
                            const auto cx=source.hasPinholeIntrinsics?source.cx:.5f*source.width;
                            const auto cy=source.hasPinholeIntrinsics?source.cy:.5f*source.height;
                            component.pinholeIntrinsics.isValid=true;
                            component.pinholeIntrinsics.fx=fx; component.pinholeIntrinsics.fy=fy;
                            component.pinholeIntrinsics.cx=cx; component.pinholeIntrinsics.cy=cy;
                            component.camera.setPinholeIntrinsics(fx,fy,cx,cy);
                        }
                        rebuildSceneGpu();
                        const auto found = std::find_if(buildProducts.cameraGPUs.begin(),buildProducts.cameraGPUs.end(),
                            [&](const auto& camera) { return name == camera.name; });
                        if (found != buildProducts.cameraGPUs.end()) {
                            addedCameras.push_back(*found);
                            selectedSceneCameraIndex=static_cast<int>(found-buildProducts.cameraGPUs.begin());
                            selectedTreeEntity=name; selectedSurfelEditorIndex=-1;
                            sceneSelectionKind=viewer::SceneItemKind::Camera;
                            sceneTree.revealSelection=sceneSelectionKind;
                            inspectorPage=viewer::ui::Inspector::Camera;
                        }
                        cameraDirty = true;
                    } else if (edit.camera >= 0 && static_cast<std::size_t>(edit.camera) < buildProducts.cameraGPUs.size()) {
                        selectedSceneCameraIndex = edit.camera;
                        sceneSelectionKind = viewer::SceneItemKind::Camera;
                        selectedSurfelEditorIndex = -1;
                        selectedTreeEntity = buildProducts.cameraGPUs[edit.camera].name;
                        inspectorPage = viewer::ui::Inspector::Camera;
                        if (edit.action == ViewportAction::ToggleCamera) {
                            if (cameraSource == CameraSource::SceneXml && displayedViewingCamera == edit.camera) {
                                orbit = makeOrbitCameraFromSceneCamera(buildProducts.cameraGPUs[edit.camera],bounds,orbit);
                                cameraSource = CameraSource::Viewport;
                            } else {
                                cameraSource = CameraSource::SceneXml;
                                cameraImageView = {};
                            }
                            cameraDirty = tracerDirty = renderRequested = true;
                        }
                    }
                }
            }
            const bool inspectNormals = requestedFixture && requestedFixture->normals && !requestedExamplePreset;
            if (requestedFixture && !requestedExamplePreset) requestedExamplePreset = requestedFixture->preset;
            requestedFixture.reset();
            if (requestedExamplePreset) {
                const auto selectedPreset = *std::exchange(requestedExamplePreset, std::nullopt);
                try {
                    const auto defaults = loadRenderPreset(selectedPreset);
                    const auto directory = selectedPreset.parent_path();
                    const auto starterScene = directory / defaults["scene"].as<std::string>();
                    const auto starterCloud = directory / defaults["pointcloud"].as<std::string>();
                    auto nextAgx = loadBlenderAgx(defaults, directory);
                    if (workspaceEdited && !modelReadOnly() && !saveWorkingSnapshot())
                        throw std::runtime_error(training.message);
                    finishWalkNavigation(false);
                    if (!replaceSceneAndPointCloud(starterScene, starterCloud, false, &defaults)) throw std::runtime_error(pointCloudStatus);
                    settings = makeDefaultSettings();
                    applyRenderPreset(settings, preset);
                    integratorQuality = {};
                    const bool useSceneCamera = defaults["scene_camera"].as<bool>(false);
                    initialOrbit = presetOrbitCamera(buildProducts, bounds, defaults);
                    orbit = initialOrbit;
                    cameraSource = useSceneCamera && !buildProducts.cameraGPUs.empty()
                        ? CameraSource::SceneXml : CameraSource::Viewport;
                    cameraImageView = {};
                    setViewImageMode(inspectNormals ? ViewImageMode::VisibleNormal : ViewImageMode::Rendered);
                    showViewportGrid = defaults["show_grid"].as<bool>(true);
                    exposureEV = std::log2(defaults["exposure"].as<float>(1.f));
                    aaGrid = defaults["aa_grid"].as<int>(1);
#ifdef PALE_VIEWER_OIDN
                    if (defaults["viewport_denoise"]) viewportDenoise = defaults["viewport_denoise"].as<bool>();
#endif
                    if (defaults["denoise_start_sample"])
                        denoiseStartSample = std::clamp(defaults["denoise_start_sample"].as<int>(), 1, 512);
                    forceRenderOpacity = false;
                    blenderAgx = std::move(nextAgx);
                    useBlenderAgx = static_cast<bool>(blenderAgx);
                    gamma = 1.f;
                    useSrgbEncoding = true;
                    training.view = viewer::TrainingView::SceneFiles;
                    followLaunchAfterPreview = false;
                    pendingTrainingPreview.reset(); displayedTrainingPreview.reset();
                    loadedLivePacket.reset(); loadedTrainingSceneRun.clear();
                    training.loadedGeneration = 0;
                    training.viewedIteration = 0;
                    training.checkpointNavigation.reset(); training.checkpointSelection.reset();
                    viewportCheckpointShortcut.reset();
                    workingDirectory.clear(); workingSourceScene = starterScene;
                    workingIteration = 0; hasWorkingSnapshot = workspaceEdited = false;
                    sceneSelectionKind = viewer::SceneItemKind::Geometry;
                    selectedSurfelGroup = -1; selectedTreeEntity.clear(); queuedScenePick.reset();
                    openSurfelControls = openLightControls = false;
                    sceneTree.search.fill(0);
                    inspectorPage = viewer::ui::Inspector::Engine;
                    previewRecovery.manualRetry();
                    cameraDirty = tracerDirty = autoRender = renderRequested = true;
                    pointCloudStatus = "Opened " + defaults["name"].as<std::string>();
                } catch (const std::exception& error) {
                    pointCloudStatus = error.what();
                    Pale::Log::PA_ERROR("Could not open scene preset: {}", pointCloudStatus);
                }
            }
            if(training.preparedReconstruction) {
                if(!preserveWorkingSnapshot()) {
                    training.preparedReconstruction.reset();training.message="Could not preserve the editable scene before opening a reconstruction";
                } else {
                    const bool sameRun=training.openedReconstruction&&
                        training.runDirectory()==training.preparedReconstruction->entry.directory;
                    const bool preserveScene=sameRun&&modelReadOnly();
                    finishWalkNavigation(false);
                    training.openPreparedReconstruction();invalidateSceneMaterials();
                    if (training.openedReconstruction->fromOutputSearch) clearOptimizationFolder();
                    if (training.usingBasis()) requestedReconstructionTab = viewer::ui::ReconstructionTab::TrainingSetup;
                    if(!preserveScene)loadedTrainingSceneRun.clear();
                    if(!sameRun) {previewSettingsRun.clear();framedTrainingRun.clear();}
                    pendingTrainingPreview.reset();loadedLivePacket.reset();lastTrainingViewPoll={};
                    if(!sameRun) {
                        selectedSurfelEditorIndex=-1;selectedLightIndex=0;
                        sceneSelectionKind=viewer::SceneItemKind::Geometry;selectedTreeEntity.clear();
                    }
                    showTrainingProgress=true;sceneTreeDirty=true;previewRecovery.manualRetry();
                }
            }
            if (walkNavigationActive && !glfwGetWindowAttrib(window, GLFW_FOCUSED)) {
                finishWalkNavigation(true);
            }
            if (glfwWindowShouldClose(window)) continue;

            // Finish earlier preview and saved-run work before accepting a new scene.
            std::optional<viewer::FolderDrop> droppedRun;
            if (!previewWork.busy() && !training.openingSaved() && sceneBrowser.active()) {
                try {
                    if (const auto path = sceneBrowser.poll()) {
                        if (sceneSelection == SceneSelection::PointCloud) replacePointCloud(*path);
                        else if (sceneSelection == SceneSelection::MeshFile && isPlyPath(*path)) loadRuntimeMesh(*path);
                        else requestedGltf = *path;
                    }
                } catch (const std::exception& error) { reportBrowserError(error); }
            }
            if (!dropState.pendingPath.empty() && !previewWork.busy() && !training.openingSaved()) {
                const auto droppedPath = std::exchange(dropState.pendingPath, {});
                finishWalkNavigation(false);
                std::error_code error;
                const auto previousPointCloud = currentPointCloudPath;
                bool accepted = false;
                if (std::filesystem::is_directory(droppedPath, error)) {
                    auto folder = viewer::resolveFolderDrop(droppedPath);
                    if (!folder.cloud.empty()) droppedRun = std::move(folder);
                    else if (!folder.mesh.empty()) requestedGltf = folder.mesh;
                    else {
                        viewer::OptimizationFolderAnchor anchor;
                        anchor.set(droppedPath);
                        // An empty folder also owns navigation while it waits for checkpoints.
                        accepted = refreshLatestOptimizationPointCloud(anchor) || !anchor.pointsDirectory;
                        if (accepted) {
                            if (!anchor.pointsDirectory) {
                                latestOptimizationMode = false;
                                latestOptimizationPointsDirectory.clear();
                                latestOptimizationSnapshots.clear();
                                latestOptimizationSnapshotIndex = 0;
                            }
                            optimizationFolderAnchor = std::move(anchor);
                            training.folderHistory = {};
                            training.requestedMonitorTab = 1;
                            showTrainingProgress = true;
                        }
                    }
                } else if (viewer::isGltf(droppedPath)) {
                    requestedGltf = droppedPath;
                } else {
                    accepted = handleDroppedPly(droppedPath);
                }
                if (accepted) {
                    training.view = viewer::TrainingView::SceneFiles;
                    if (previousPointCloud != currentPointCloudPath)
                        training.viewedIteration = viewer::parseIterationPointCloudFilename(currentPointCloudPath).value_or(0);
                    workingIteration = training.viewedIteration;
                    training.loadedGeneration = 0;
                    training.checkpointNavigation.reset();
                    training.checkpointSelection.reset();
                    viewportCheckpointShortcut.reset();
                    pendingTrainingPreview.reset();
                    displayedTrainingPreview.reset();
                    loadedTrainingSceneRun.clear();
                    loadedLivePacket = livePacketLeases.retain(currentPointCloudPath);
                    workingDirectory.clear();
                    hasWorkingSnapshot = false;
                    previewRecovery.manualRetry();
                }
            }

            if (!previewWork.busy() && !training.openingSaved()) {
                if (auto channel = std::exchange(requestedMap, std::nullopt);
                    channel && (!Pale::pbr::requiresMesh(*channel) || visibleMeshTriangles)) {
                    setViewImageMode(ViewImageMode::Rendered);
                    settings.meshDisplay = *channel;
                    tracerDirty = renderRequested = true;
                }
                // Final exports can arrive while a saved run is already open.
                const auto now = std::chrono::steady_clock::now();
                if (discoveredMesh.empty() && now - lastMeshCheck > std::chrono::seconds(2)) {
                    lastMeshCheck = now;
                    discoveredMesh = viewer::pairedMesh(currentPointCloudPath);
                }
                if (auto file = std::exchange(requestedExport, {}); !file.empty() && requestedGltf.empty()) {
                    if (!exportedCloud.empty() && exportedCloud == currentPointCloudPath && gltf.path.empty()) {
                        discoveredMesh = file;
                        loadPairedMesh = true;
                    } else requestedGltf = file;
                }
                const auto finalMesh = training.takeFinalMeshRequest(optimizationFolderAnchor);
                const bool loadFinal = !droppedRun && requestedGltf.empty() && !finalMesh.empty();
                if (loadFinal) requestedGltf = finalMesh;
                const auto toggle = training.takeMeshToggle(bool(gltf.beforeTrainingMesh));
                const bool changingScene = droppedRun || !requestedGltf.empty();
                const bool attaching = std::exchange(loadPairedMesh, false) && !changingScene && gltf.path.empty();
                const bool loadLatest = !changingScene && !attaching && toggle.value_or(false);
                const bool closePreview = !changingScene && toggle == false && gltf.beforeTrainingMesh;
                if (changingScene || attaching || loadLatest || closePreview) {
                    finishWalkNavigation(false);
                    const auto file = std::exchange(requestedGltf, {});
                    if (changingScene && workspaceEdited && !preserveWorkingSnapshot()) {
                        meshStatus = training.message;
                        continue;
                    }
                    const auto next = std::make_shared<OpenedScene>();
                    const auto products = std::make_shared<Pale::SceneBuild::BuildProducts>();
                    if (attaching && !viewer::reconstructionFile(discoveredMesh))
                        discoveredMesh = viewer::pairedMesh(currentPointCloudPath);
                    if (attaching && discoveredMesh.empty()) {
                        meshStatus = "The paired mesh is no longer available";
                        continue;
                    }
                    const auto source = loadLatest ? training.latestMesh : attaching ? discoveredMesh : file;
                    std::optional<TrainingPreview> finalPreview;
                    if (loadFinal && training.hasCurrentRun()) {
                        const auto step = training.integer("iteration");
                        finalPreview = TrainingPreview{training.runIdentity(), step, step + 1};
                        if (training.status["scene"].IsScalar()) next->xml = training.status["scene"].as<std::string>();
                    } else if (!changingScene) {
                        next->scene = scene;
                        next->view = gltf;
                        next->view.channel = settings.meshDisplay;
                    }
                    const auto options = buildOptions;
                    // Discard shortcuts for the outgoing scene, keeping taps during loading.
                    if (changingScene) viewportCheckpointShortcut.reset();
                    startPreviewJob([&, next, products, source, options, droppedRun, changingScene, loadFinal, loadLatest, attaching] {
                        std::shared_ptr<const viewer::GltfView::Visibility> originalVisibility;
                        if (!changingScene) {
                            const auto handle = firstPointCloudHandle(next->scene);
                            originalVisibility = std::make_shared<viewer::GltfView::Visibility>(next->scene,
                                handle ? assetAccessor.getPointCloud(*handle) : nullptr);
                        }
                        try {
                            if (droppedRun) {
                                // Discover exports lazily so opening a run doesn't overlay two reconstructions.
                                next->cloud = droppedRun->cloud;
                                next->xml = droppedRun->xml.empty() ? assetsDirectory / "EmptyScene/scene.xml" : droppedRun->xml;
                                next->scene = loadSceneWithPointCloud(assetManager, next->xml, next->cloud);
                                if (next->scene->getAllEntitiesWith<Pale::AreaLightComponent>().empty() &&
                                    !viewer::GltfView::hasSurfelLights(next->scene, assetAccessor))
                                    next->view.addStudio(next->scene);
                            } else if (changingScene) {
                                *next = openMesh(assetManager, source, next->xml, {}, loadFinal);
                            } else if (loadLatest) {
                                next->view.inspectTrainingMesh(next->scene, source, originalVisibility);
                            } else if (attaching) {
                                auto mesh = viewer::GltfView::read(source);
                                mesh.channel = next->view.channel;
                                next->view = std::move(mesh);
                                next->view.attach(next->scene, assetAccessor, true);
                            } else {
                                next->view.closeTrainingMesh(next->scene);
                            }
                            *products = Pale::SceneBuild::build(next->scene, assetAccessor, options);
                        } catch (...) {
                            if (attaching && !next->view.path.empty()) {
                                next->view.detach(next->scene);
                                if (gltf.lightSource == "Studio") next->view.addStudio(next->scene);
                            } else if (!changingScene && next->view.beforeTrainingMesh != gltf.beforeTrainingMesh) {
                                next->view.select(next->scene, GeometryView::Surfels);
                                auto original = gltf;
                                original.geometry = GeometryView::Surfels;
                                original.select(next->scene, GeometryView::Combined);
                            }
                            if (originalVisibility) originalVisibility->restore(next->scene);
                            throw;
                        }
                    }, [&, next, products, changingScene, droppedRun, loadFinal, finalPreview, loadLatest, closePreview] {
                        if (finalPreview && finalPreview->run != training.runIdentity()) return;
                        const auto previousOrbit = orbit;
                        if (changingScene) centeredMesh.clear();
                        if (changingScene || loadLatest || closePreview || scene != next->scene)
                            historyResetPending = true;
                        scene = std::move(next->scene);
                        gltf = std::move(next->view);
                        if (loadLatest) {
                            viewBeforeTrainingMesh = viewImageMode;
                            sharedHeightBeforeTrainingMesh = settings.sharedHeightEnabled;
                        } else if (changingScene || !gltf.path.empty())
                            discoveredMesh = droppedRun ? droppedRun->mesh : gltf.path;
                        if (changingScene) {
                            currentPointCloudPath = next->cloud;
                            currentScenePath = next->xml.empty() ? gltf.path : next->xml;
                            if (!currentPointCloudPath.empty()) plyBrowserDirectory = currentPointCloudPath.parent_path();
                            copyPathToBuffer(currentPointCloudPath, pointCloudPathBuffer);
                            currentRuntimeMeshPath.clear();
                            training.checkpointNavigation.reset();
                            training.checkpointSelection.reset();
                            displayedTrainingPreview.reset();
                            pendingTrainingPreview = finalPreview;
                            loadedLivePacket.reset();
                            addedCameras.clear();
                            removedSensors.clear();
                            removedShapes.clear();
                            environmentPath.fill(0);
                        }
                        if (finalPreview) {
                            training.view = viewer::TrainingView::Saved;
                            loadedTrainingSceneRun = finalPreview->run;
                            training.loadedGeneration = finalPreview->generation;
                        } else if (changingScene && !loadFinal) {
                            training.view = viewer::TrainingView::SceneFiles;
                            training.loadedGeneration = training.viewedIteration = 0;
                            loadedTrainingSceneRun.clear();
                            workingDirectory.clear();
                            workingSourceScene = currentScenePath;
                            workingIteration = 0;
                            workspaceEdited = hasWorkingSnapshot = latestOptimizationMode = false;
                            optimizationFolderAnchor.clear();
                            if (droppedRun) {
                                optimizationFolderAnchor.set(droppedRun->folder);
                                auto snapshots = listOptimizationPointCloudSnapshots(droppedRun->folder / "points");
                                if (!snapshots.empty()) {
                                    optimizationFolderAnchor.pointsDirectory = droppedRun->folder / "points";
                                    const auto latest = snapshots.size() - 1;
                                    selectFileSnapshot(std::move(snapshots), latest);
                                }
                                training.folderHistory = {};
                                training.requestedMonitorTab = 1;
                                showTrainingProgress = true;
                            }
                            if (currentPointCloudPath.empty()) settings = makeDefaultSettings();
                            else if (!latestOptimizationMode) loadPointCloudShading(currentPointCloudPath);
                            selectedSceneCameraIndex = selectedLightIndex = 0;
                            cameraImageView.reset();
                        }
                        settings.sharedHeightEnabled = closePreview && sharedHeightBeforeTrainingMesh;
                        runAdjointEveryRender = runAdjointNextRender = false;
                        setViewImageMode(closePreview ? viewBeforeTrainingMesh : ViewImageMode::Rendered);
                        settings.meshDisplay = gltf.channel;
                        if (closePreview) lastTrainingViewPoll = {};
                        selectedSurfelEditorIndex = selectedSurfelGroup = -1;
                        selectedTreeEntity.clear();
                        sceneSelectionKind = viewer::SceneItemKind::Geometry;
                        openSurfelControls = openLightControls = false;
                        queuedScenePick.reset();
                        rebuildSceneGpu(products.get());
                        // A saved run may still be waiting for its first preview.
                        const bool firstFrame = finalPreview && framedTrainingRun != finalPreview->run;
                        if ((changingScene && !loadFinal) || firstFrame) {
                            orbit = buildProducts.cameraGPUs.empty() ? fittedMeshOrbit(bounds, renderWidth, renderHeight)
                                                                  : makeInitialOrbitCamera(buildProducts, bounds);
                            initialOrbit = orbit;
                            cameraSource = firstFrame || buildProducts.cameraGPUs.empty() ? CameraSource::Viewport : CameraSource::SceneXml;
                            if (firstFrame) framedTrainingRun = finalPreview->run;
                        } else orbit = previousOrbit;
                        meshBrowserDirectory = discoveredMesh.empty() ? currentPointCloudPath.parent_path() : discoveredMesh.parent_path();
                        copyPathToBuffer(discoveredMesh, meshPathBuffer);
                        if (droppedRun) {
                            meshStatus = discoveredMesh.empty() ? "No paired mesh found" : "Paired mesh available: " + discoveredMesh.filename().string();
                            pointCloudStatus = "Loaded " + std::to_string(buildProducts.points.size()) + " beta surfels";
                        } else {
                            if (gltf.path.empty()) meshStatus = "Removed preview mesh";
                            else {
                                meshStatus = "Loaded " + gltf.path.filename().string();
                                pointCloudStatus = gltf.paired ? "Paired reconstruction" : "Standalone mesh";
                            }
                        }
                        cameraDirty = tracerDirty = renderRequested = true;
                        previewRecovery.manualRetry();
                    }, droppedRun ? "Opening beta surfels" : loadFinal ? "Loading final mesh" :
                        loadLatest ? "Loading latest mesh" :
                        changingScene ? "Opening glTF scene" : attaching ? "Loading paired mesh" : "Removing preview mesh");
                    if (previewWork.busy()) continue;
                }
            }

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            // Avoid replaying stale movement over several expensive render frames.
            io.ConfigInputTrickleEventQueue = !walkNavigationActive;
            if(inspectorInput.pending())inspectorHandoffFrames=std::max(inspectorHandoffFrames,2);
            inspectorInput.deliver(static_cast<int>(inspectorPage),inspectorContextKey(inspectorPage),glfwGetMouseButton(window,GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS);
            ImGui::NewFrame();
            handleViewportShortcuts(false);
            // Snapshot the actual object representation to detect every settings
            // control without coupling cache invalidation to individual widgets.
            std::array<unsigned char, sizeof(settings)> settingsBeforeUi;
            std::memcpy(settingsBeforeUi.data(), &settings, sizeof(settings));

            bool navigationInputCaptured = walkNavigationActive;
            const bool navigationShortcutAllowed =
                !io.WantTextInput && !io.KeyCtrl && !io.KeyAlt && !io.KeySuper && !ImGui::GetTopMostPopupModal();
            if ((walkNavigationActive || navigationShortcutAllowed) &&
                viewerKeyPressed(ImGuiKey_Space)) {
                resetOrbitView();
                navigationInputCaptured = true;
            } else if (walkNavigationActive) {
                if (const auto cancel = walkExitRequest()) {
                    finishWalkNavigation(*cancel);
                } else if (updateWalkNavigation(orbit)) {
                    interactionPreview.record(PreviewEdit::Camera);
                    cameraDirty = true;
                    renderRequested |= !autoRender;
                }
            } else if (navigationShortcutAllowed && viewerKeyPressed(ImGuiKey_Backslash)) {
                orbitBeforeWalk = orbit;
                cameraSourceBeforeWalk = cameraSource;
                if (cameraSource == CameraSource::SceneXml && !buildProducts.cameraGPUs.empty()) {
                    orbit = makeOrbitCameraFromSceneCamera(
                        buildProducts.cameraGPUs[static_cast<std::size_t>(selectedSceneCameraIndex)], bounds, orbit);
                }
                orbit.setOrthographic(false);
                cameraSource = CameraSource::Viewport;
                walkNavigationActive = true;
                navigationInputCaptured = true;
                walkSpeed = std::clamp(bounds.radius * 0.5f, 0.1f, 50.0f);
                viewportPickArmed = false;
                viewportGizmoMouseCapture = false;
                glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
                if (glfwRawMouseMotionSupported()) {
                    glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
                }
                glfwGetCursorPos(window, &walkCursorX, &walkCursorY);
                cameraDirty = true;
                tracerDirty = true;
                renderRequested = true;
            } else if (!ImGui::GetTopMostPopupModal() && viewerKeyPressed(ImGuiKey_Escape)) {
                Pale::Log::PA_INFO("Viewer close requested by Escape");
                glfwSetWindowShouldClose(window, GLFW_TRUE);
            }

            // Capture walk input without dimming the UI or the rendered image.
            // This ImGui version makes color pickers transparent inside
            // BeginDisabled(false), so only open a disabled scope when needed.
            if (navigationInputCaptured) {
                ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.0f);
                ImGui::BeginDisabled();
                ImGui::PopStyleVar();
            }
            if(const auto launch=drawApplicationMenu(false))launchTrainingRequested=launch;
            applyHistory();

            ImGuiViewport* mainViewport = ImGui::GetMainViewport();
            const ImGuiID dockspaceId = ImHashStr("PaleRealtimeViewerDockSpace");
            if (!dockLayoutInitialized) {
                dockLayoutInitialized = true;
                viewer::ui::defaultDockLayout(dockspaceId, mainViewport);
            }
            ImGui::DockSpaceOverViewport(
                dockspaceId,
                mainViewport,
                ImGuiDockNodeFlags_PassthruCentralNode);
            ImGuizmo::BeginFrame();

            // Walk navigation owns mouse movement, but viewer shortcuts remain available.
            if (!io.WantTextInput &&
                !io.KeyCtrl &&
                !io.KeyAlt &&
                !io.KeySuper && !ImGui::GetTopMostPopupModal()) {
                if (useFileShortcuts() && ImGui::IsKeyDown(ImGuiKey_LeftArrow)) {
                    stepLatestOptimizationSnapshot(-1);
                }

                if (useFileShortcuts() && ImGui::IsKeyDown(ImGuiKey_RightArrow)) {
                    stepLatestOptimizationSnapshot(1);
                }

                // Scene cameras cycle once per frame while held, like the
                // horizontal snapshot arrows. Keep one-shot snapshot behavior
                // for the viewport camera and preserve short camera-key taps.
                const bool cycleSceneCameras = cameraSource == CameraSource::SceneXml;
                const int verticalArrowStep =
                    static_cast<int>(viewerKeyPressed(ImGuiKey_UpArrow) ||
                        (cycleSceneCameras && ImGui::IsKeyDown(ImGuiKey_UpArrow))) -
                    static_cast<int>(viewerKeyPressed(ImGuiKey_DownArrow) ||
                        (cycleSceneCameras && ImGui::IsKeyDown(ImGuiKey_DownArrow)));
                if (verticalArrowStep != 0) {
                    if (cameraSource == CameraSource::SceneXml) {
                        const int cameraCount = static_cast<int>(buildProducts.cameraGPUs.size());
                        if (cameraCount > 1) {
                            selectedSceneCameraIndex =
                                (selectedSceneCameraIndex + verticalArrowStep + cameraCount) % cameraCount;
                            cameraDirty = true;
                            tracerDirty = true;
                            renderRequested = true;
                        }
                    } else if (useFileShortcuts()) {
                        stepLatestOptimizationSnapshot(verticalArrowStep);
                    }
                }

            }
            std::vector<Pale::Entity> areaLights = collectAreaLights(scene);
            if (areaLights.empty()) {
                selectedLightIndex = 0;
            } else {
                selectedLightIndex = std::clamp(
                    selectedLightIndex,
                    0,
                    static_cast<int>(areaLights.size() - 1u));
            }
            Pale::Entity selectedLight =
                areaLights.empty() ? Pale::Entity{} : areaLights[static_cast<std::size_t>(selectedLightIndex)];

            auto sceneGroups=makeSceneGroups();
            cachedSceneGroups=sceneGroups;cachedSceneName=sceneTreeName();
            auto treePick=sceneTree.draw(cachedSceneName,sceneGroups,showSceneTree,sceneRevision);
            if (!treePick && queuedScenePick && queuedScenePick->second == sceneRevision) {
                treePick = std::move(queuedScenePick->first);
                if (treePick->kind == viewer::SceneItemKind::Mesh || treePick->kind == viewer::SceneItemKind::SurfelEmitter)
                    sceneTree.revealSelection = treePick->kind;
            }
            queuedScenePick.reset();
            if (auto picked=treePick) {
                if(picked->kind==viewer::SceneItemKind::Emitter && (picked->index<0 || static_cast<std::size_t>(picked->index)>=areaLights.size()))picked.reset();
                if(picked && picked->kind==viewer::SceneItemKind::SurfelEmitter && (picked->index<0 || !std::binary_search(sceneTreeEmitterIndices.begin(),sceneTreeEmitterIndices.end(),static_cast<std::size_t>(picked->index))))picked.reset();
                if(picked && picked->kind==viewer::SceneItemKind::Camera && (picked->index<0 || static_cast<std::size_t>(picked->index)>=buildProducts.cameraGPUs.size()))picked.reset();
                if(picked) {
                sceneSelectionKind=picked->kind; selectedTreeEntity=picked->name;
                openLightControls = openSurfelControls = false;
                inspectorPage=viewer::ui::Inspector::Selection;
                if (picked->kind==viewer::SceneItemKind::Mesh) {
                    selectedSurfelEditorIndex = selectedSurfelGroup = -1;
                } else if (picked->kind==viewer::SceneItemKind::Emitter) {
                    selectedLightIndex=picked->index; selectedLight=areaLights[selectedLightIndex]; selectedSurfelEditorIndex=-1; openLightControls=true;
                } else if (picked->kind==viewer::SceneItemKind::Surfel) {
                    selectedSurfelEditorIndex = picked->index;
                    selectedSurfelGroup = -1;
                    openLightControls = std::binary_search(sceneTreeEmitterIndices.begin(), sceneTreeEmitterIndices.end(),
                        static_cast<std::size_t>(picked->index));
                    openSurfelControls = !openLightControls;
                } else if (picked->kind==viewer::SceneItemKind::SurfelEmitter) {
                    selectedSurfelEditorIndex=picked->index; openLightControls=true;
                } else if (picked->kind==viewer::SceneItemKind::SurfelGroup) {
                    selectedSurfelEditorIndex = -1;
                    selectedSurfelGroup = picked->index;
                    if (std::size_t(selectedSurfelGroup) < emitterHierarchy.isCluster.size() &&
                        emitterHierarchy.isCluster[selectedSurfelGroup]) {
                        selectedSurfelEditorIndex = static_cast<int>(sceneTreeGroups[selectedSurfelGroup].first);
                        openLightControls = true;
                    }
                    groupTranslation = groupRotation = glm::vec3(0.f);
                    groupScale = 1.f;
                } else if (picked->kind==viewer::SceneItemKind::Camera) {
                    selectedSceneCameraIndex = picked->index;
                    selectedSurfelEditorIndex = selectedSurfelGroup = -1;
                    openLightControls = openSurfelControls = false;
                    cameraSource = CameraSource::SceneXml;
                    inspectorPage = viewer::ui::Inspector::Camera;
                    cameraDirty = tracerDirty = renderRequested = true;
                } else if (picked->kind==viewer::SceneItemKind::Geometry) {
                    selectedSurfelEditorIndex = sceneTreeSurfelCount == 1 ? 0 : -1;
                    selectedSurfelGroup = -1;
                    sceneSelectionKind=viewer::SceneItemKind::Geometry; openSurfelControls=true;
                }
            }
            }
            if (openLightControls || openSurfelControls) {
                inspectorPage = viewer::ui::Inspector::Selection;
                sceneSelectionKind = openLightControls ? (selectedSurfelEditorIndex >= 0 ? viewer::SceneItemKind::SurfelEmitter : viewer::SceneItemKind::Emitter) : viewer::SceneItemKind::Geometry;
            }
            // Tree rows, viewport hits, light markers and numeric picks all
            // resolve to the same linked emitter without losing the picked ID.
            if (sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter) {
                const int cluster = emitterHierarchy.groupFor(selectedSurfelEditorIndex);
                if (selectedSurfelGroup != cluster) {
                    groupTranslation = groupRotation = glm::vec3(0.f);
                    groupScale = 1.f;
                }
                selectedSurfelGroup = cluster;
                if (cluster >= 0) {
                    selectedTreeEntity = sceneTreeGroups[cluster].name;
                    if (sceneTree.revealSelection == viewer::SceneItemKind::SurfelEmitter)
                        sceneTree.revealSelection = viewer::SceneItemKind::SurfelGroup;
                }
            }
            if (revealAdjointControls) inspectorPage = viewer::ui::Inspector::Engine;
            auto selectedMesh = sceneSelectionKind == viewer::SceneItemKind::Mesh
                ? meshByName(selectedTreeEntity) : Pale::Entity{};
            if (auto name = std::exchange(requestedMeshMaterial, std::nullopt); selectedMesh && name == selectedTreeEntity)
                inspectorPage = viewer::ui::Inspector::Material;
            beginProperties(hasMeshMaterial(selectedMesh));
            ImGui::BeginChild(viewer::ui::inspectorName(inspectorPage), ImVec2(0,0));
            ImGui::SeparatorText(viewer::ui::inspectorName(inspectorPage));
            ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .52f);
            if (inspectorPage == viewer::ui::Inspector::Reconstruction) {
                const bool hasWorkspace = hasWorkingSnapshot || (!modelReadOnly() && firstPointCloudHandle(scene).has_value());
                if (auto request = drawReconstruction(hasWorkspace, false)) launchTrainingRequested = request;
            }
            if (inspectorPage == viewer::ui::Inspector::View) {
            if (!gltf.path.empty() && viewer::ui::section("Mesh lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                ImGui::TextWrapped("%s lighting", gltf.lightSource.c_str());
                ImGui::SetNextItemWidth(-1);
                ImGui::InputTextWithHint("##HDR", "Environment (.hdr)", environmentPath.data(), environmentPath.size());
                const auto editEnvironment = [&](std::shared_ptr<Pale::pbr::Environment> map, float strength) {
                    const auto bytes = gltf.environment && gltf.environment != map
                        ? gltf.environment->pixels.size() * sizeof(glm::vec3) : 0;
                    recordEdit("Change environment", [&] {
                        return viewer::rememberEnvironment(gltf, scene);
                    }, EditScope::Local, ImGui::GetActiveID(), bytes);
                    gltf.setEnvironment(scene, std::move(map), strength);
                    requestSceneRebuild();
                };
                if (ImGui::Button("Load HDR")) {
                    try {
                        editEnvironment(Pale::pbr::loadEnvironment(environmentPath.data()), 1.f);
                    } catch (const std::exception& e) { Pale::Log::PA_ERROR("Environment: {}", e.what()); }
                }
                if (gltf.environment) {
                    ImGui::SameLine();
                    if (ImGui::Button("Clear HDR")) editEnvironment({}, gltf.lightSource == "Studio" ? .15f : 0.f);
                    float strength = gltf.environmentStrength;
                    if (gltf.environment && ImGui::DragFloat("Intensity", &strength, .01f, 0.f, 1000.f, "%.3f", ImGuiSliderFlags_AlwaysClamp))
                        editEnvironment(gltf.environment, strength);
                }
            }
            if (viewer::ui::section("Display", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                ImGui::SetNextItemWidth(-1.f);
                viewer::drawShadingSelector("##DisplayShading", gltfToolbar(), requestedMap);
                ImGui::SetNextItemWidth(-1.f);
                if (const auto selected = viewer::drawViewSelector("##DisplayView", viewImageMode,
                        requestedMap.value_or(settings.meshDisplay) != Pale::pbr::Display::Rendered)) {
                    requestedMap.reset();
                    setViewImageMode(*selected);
                }
                if (viewImageMode == ViewImageMode::AdjointDerivative &&
                    ImGui::Button("Open Engine > Adjoint profiling"))
                    revealAdjointControls = true;
                if (viewImageMode != ViewImageMode::AdjointDerivative &&
                    viewImageMode != ViewImageMode::Rendered &&
                    viewer::ui::section("View options", ImGuiTreeNodeFlags_DefaultOpen)) {
                    const ScopedSectionIndent sectionIndent;
                    if (viewImageMode == ViewImageMode::TerminalTransmittance) {
                        if (ImGui::SliderFloat("Target attenuation", &terminalTargetAttenuation, 0.8f, 1.0f, "%.2f")) {
                            debugDisplayBuffers.terminalTransmittanceValid = false;
                            updateDisplayTexture();
                        }
                        ImGui::TextWrapped("Camera rays only. Loss = max(0, target - attenuation)^2. Empty rays and rays meeting the target are black. Magenta means traversal limit reached; escape is unknown.");
                        ImGui::Text("Fixed loss color range: 0 to %.3f", terminalTargetAttenuation * terminalTargetAttenuation);
                        ImGui::TextWrapped("Preview only: no opacity or training updates. Uses surfel footprints and slab compositing.");
                    }
                    if (viewImageMode == ViewImageMode::NormalLoss) {
                        int mode = normalLossMode == Pale::NormalConsistencyMode::TwoDgs ? 1 : 0;
                        if (ImGui::Combo("Normal loss", &mode, "PGSR\0" "2DGS\0")) {
                            normalLossMode = mode ? Pale::NormalConsistencyMode::TwoDgs : Pale::NormalConsistencyMode::Pgsr;
                            renderRequested = true;
                        }
                        if (ImGui::Checkbox("Use mean depth", &normalLossUseMeanDepth))
                            renderRequested = true;
                        ImGui::TextWrapped(mode == 0
                            ? "Camera-space L1 over all pixels. Missing depth normals use a zero target."
                            : "Opacity-weighted dot product loss over pixels with both normals.");
                        if (settings.sharedHeightEnabled) {
                            ImGui::TextWrapped("Disable Shared surface experiment to preview normal loss.");
                        } else if (const auto& loss = debugDisplayBuffers.normalLoss) {
                            if (loss->count) {
                                ImGui::Text("Raw mean %.6g    Peak %.6g", loss->mean, loss->peak);
                                ImGui::Text("Pixels in mean %zu / %zu", loss->count, loss->pixels.size());
                            } else ImGui::TextDisabled("No valid normal pairs");
                        }
                        if (ImGui::SliderFloat("Color maximum", &normalLossColorMaximum, 0.0001f, 4.f, "%.4f",
                                               ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp))
                            updateDisplayTexture();
                        ImGui::TextWrapped("Black means zero or excluded. Hover for raw loss at a pixel.");
                    }
                    if (viewImageMode == ViewImageMode::DepthDistortion) {
                        ImGui::TextWrapped("Preview uses unit loss weight. Colors rescale to each frame.");
                        int distortionDepthMode = settings.depthDistortionWorldSpace ? 0 : 1;
                        const char* distortionDepthModes[] = {"World distance (absolute)", "Normalized depth (squared)"};
                        if (ImGui::Combo("Depth distortion", &distortionDepthMode, distortionDepthModes, 2)) {
                            settings.depthDistortionWorldSpace = distortionDepthMode == 0;
                            renderRequested = true;
                        }
                    }

                    if (viewImageMode == ViewImageMode::FrontDepth) {
                        ImGui::TextWrapped("Depth at 35%% accumulated opacity. Rays that do not reach 65%% are black.");
                    }
                    if ((viewImageMode == ViewImageMode::MedianDepth || viewImageMode == ViewImageMode::MedianDepthNormal ||
                         (viewImageMode == ViewImageMode::NormalLoss && !normalLossUseMeanDepth)) &&
                        viewer::ui::section("Median depth settings", ImGuiTreeNodeFlags_DefaultOpen)) {
                        const ScopedSectionIndent sectionIndent;
                        if (ImGui::SliderFloat("Median depth threshold", &settings.medianDepthThreshold,
                                               0.001f, 0.999f, "%.3f", ImGuiSliderFlags_AlwaysClamp)) {
                            settings.medianDepthThreshold = std::clamp(settings.medianDepthThreshold, 0.001f, 0.999f);
                            renderRequested = true;
                        }
                        ImGui::TextWrapped("Accumulated opacity needed to select depth. Lower values select earlier hits.");
                        if (ImGui::Checkbox("Retain last accepted depth", &settings.medianDepthRetainLastHit)) {
                            renderRequested = true;
                        }
                        ImGui::TextWrapped("If the threshold is never reached, use the last accepted surface hit. Empty rays still have no depth.");
                        ImGui::TextDisabled("The existing traversal-limit fallback remains active.");
                    }
                    if (viewImageMode == ViewImageMode::IntraSlabDepth ||
                        viewImageMode == ViewImageMode::IntraSlabRayDepth) {
                        ImGui::TextWrapped("Both slab losses use the same logarithmic color scale and unit weight.");
                        ImGui::TextWrapped("Mean ray depth: equal-weight squared hit-depth differences from the slab mean.");
                        if (settings.sharedHeightEnabled) {
                            ImGui::TextWrapped("Slab loss previews are unavailable while Shared surface experiment is enabled.");
                        } else if (debugDisplayBuffers.intraSlabDepthValid) {
                            ImGui::Text("Mean per pixel: plane %.6g | ray %.6g",
                                debugDisplayBuffers.slabPlaneLossMean, debugDisplayBuffers.slabRayLossMean);
                            ImGui::Text("Shared color range: 0 to %.6g", debugDisplayBuffers.slabLossColorMaximum);
                        }
                    }
                    if (viewImageMode == ViewImageMode::MeanDepth ||
                        viewImageMode == ViewImageMode::FrontDepth ||
                        viewImageMode == ViewImageMode::MedianDepth ||
                        viewImageMode == ViewImageMode::NormalLoss ||
                        viewImageMode == ViewImageMode::DepthDistortion ||
                        viewImageMode == ViewImageMode::IntraSlabDepth ||
                        viewImageMode == ViewImageMode::IntraSlabRayDepth ||
                        viewImageMode == ViewImageMode::PositionPrimitiveScore ||
                        viewImageMode == ViewImageMode::TerminalTransmittance ||
                        viewImageMode == ViewImageMode::SurfelDensity ||
                        viewImageMode == ViewImageMode::QuadraticMls ||
                        viewImageMode == ViewImageMode::SurfaceOverlap ||
                        viewImageMode == ViewImageMode::TargetLoss) {
                        int scalarColorMapIndex = static_cast<int>(scalarColorMap);
                        const char* scalarColorMaps[] = {"Viridis", "Jet"};
                        if (ImGui::Combo(
                                "Scalar colormap",
                                &scalarColorMapIndex,
                                scalarColorMaps,
                                IM_ARRAYSIZE(scalarColorMaps))) {
                            scalarColorMap = static_cast<ScalarColorMap>(scalarColorMapIndex);
                            updateDisplayTexture();
                        }
                    }
                    if (viewImageMode == ViewImageMode::QuadraticMls) {
                        ImGui::TextWrapped("Raw quadratic loss at the frontmost surfel. Hover for the fit and support.");
                        const auto& fit = debugDisplayBuffers.quadraticMls;
                        if (fit) {
                            const auto valid = fit->counts[Pale::Mls::Valid];
                            ImGui::Text("Valid fits   %zu / %zu", valid, fit->anchors.size() - fit->counts[Pale::Mls::Emitter]);
                            if (valid) {
                                ImGui::Text("Mean %.6g    Peak %.6g", fit->mean, fit->peak);
                                ImGui::Text("Radius-weighted mean %.6g", fit->radiusWeightedMean);
                            } else ImGui::TextDisabled("No valid local fits");
                            if (ImGui::TreeNode("Skipped patches")) {
                                for (unsigned i = Pale::Mls::Emitter; i < Pale::Mls::StatusCount; ++i)
                                    ImGui::Text("%s   %zu", viewer::mlsStatus(static_cast<Pale::Mls::Status>(i)), fit->counts[i]);
                                ImGui::TreePop();
                            }
                        }
                        bool recolor = ImGui::DragFloat("Loss color maximum", &mlsColorMaximum,
                            0.0001f, 1.e-9f, 10.f, "%.6g", ImGuiSliderFlags_AlwaysClamp);
                        if (fit && fit->peak > 0.f && ImGui::Button("Fit colors to peak")) {
                            mlsColorMaximum = fit->peak;
                            recolor = true;
                        }
                        recolor |= ImGui::Checkbox("Logarithmic colors", &mlsLogColors);
                        if (recolor) updateDisplayTexture();
                        const auto start = ImGui::GetCursorScreenPos();
                        const float width = std::max(ImGui::GetContentRegionAvail().x, 1.f);
                        for (int i = 0; i < 64; ++i) {
                            const auto rgb = scalarColor(i / 63.f, scalarColorMap);
                            ImGui::GetWindowDrawList()->AddRectFilled(
                                {start.x + i * width / 64.f, start.y}, {start.x + (i+1) * width / 64.f, start.y + 8.f},
                                ImGui::GetColorU32(ImVec4(rgb.r, rgb.g, rgb.b, 1.f)));
                        }
                        ImGui::Dummy({width, 8.f});
                        ImGui::Text("0  to  %.6g", mlsColorMaximum);
                        ImGui::TextWrapped("Gray means no fit. White marks emitters. Black means no surfel.");
                        if (ImGui::TreeNode("Preview fit settings")) {
                            int candidates = static_cast<int>(mlsPreviewOptions.candidates);
                            bool refit = ImGui::SliderInt("Candidates", &candidates, 6, 32, "%d", ImGuiSliderFlags_AlwaysClamp);
                            mlsPreviewOptions.candidates = static_cast<unsigned>(candidates);
                            refit |= ImGui::DragFloat("Radius scale", &mlsPreviewOptions.radiusScale,
                                0.01f, 1.e-6f, 100.f, "%.4g", ImGuiSliderFlags_AlwaysClamp);
                            if (ImGui::IsItemHovered())
                                ImGui::SetTooltip("mls_radius_scale multiplies 3 * sqrt(su * sv) within the candidate list.");
                            refit |= ImGui::DragFloat("Tangent weight", &mlsPreviewOptions.eta,
                                0.001f, 1.e-6f, 100.f, "%.6g", ImGuiSliderFlags_AlwaysClamp);
                            refit |= ImGui::Checkbox("Align normal signs", &mlsPreviewOptions.alignSigns);
                            if (refit) {
                                mlsCache.reset();
                                debugDisplayBuffers.quadraticMls.reset();
                                renderRequested = true;
                            }
                            ImGui::TextWrapped("Fresh neighbors in each cloud. Changes affect only this preview.");
                            ImGui::TreePop();
                        }
                    }
                    if (viewImageMode == ViewImageMode::SurfaceOverlap) {
                        const char* metrics[] = {"Mean slab members", "Slab overflow footprint (%)", "Center slab members"};
                        bool refreshMap = ImGui::Combo("Overlap metric", &surfaceOverlapMetric, metrics, IM_ARRAYSIZE(metrics));
                        refreshMap |= ImGui::Checkbox("Normal-distance overlap", &settings.surfaceOverlapNormalDistance);
                        if (ImGui::DragFloat("Overlap distance tolerance", &settings.surfaceOverlapDepthTolerance,
                                0.0001f, 1.0e-5f, 10.0f, "%.6f", ImGuiSliderFlags_AlwaysClamp)) {
                            settings.surfaceOverlapDepthTolerance = std::max(settings.surfaceOverlapDepthTolerance, 1.0e-5f);
                            refreshMap = true;
                        }
                        ImGui::TextWrapped(settings.surfaceOverlapNormalDistance
                            ? "Symmetric distance along each surfel's normal. Includes neighbors in front and behind; ray intervals widen at grazing angles."
                            : "Symmetric distance along each camera ray. At grazing angles, the same normal separation can fall outside the interval.");
                        const float normalCosine = Pale::rendererDebugLocalLayerNormalCosineThreshold(settings);
                        const auto memberLimit = Pale::rendererDebugMaxLocalSurfelHits(settings);
                        ImGui::Text("Inherited normal cosine: %.3f (%.1f degrees)",
                            normalCosine, glm::degrees(std::acos(normalCosine)));
                        ImGui::Text("Overflow: more than %u total members (including anchor)", memberLimit);
                        ImGui::TextDisabled("Overlap distance is independent of Surfel traversal. Alpha filtering is disabled.");
                        if (viewImageMode == ViewImageMode::SurfaceOverlap && surfaceOverlapMetric != kSlabOverflowMetric) {
                            refreshMap |= ImGui::SliderFloat("Overlap color maximum (members)",
                                &surfaceOverlapColorMaximum, 1.0f, 128.0f, "%.1f");
                            surfaceOverlapColorMaximum = std::max(surfaceOverlapColorMaximum, 1.0f);
                        }
                        if (refreshMap) {
                            debugDisplayBuffers.surfaceOverlapValid = false;
                            renderRequested = true;
                        }
                        ImGui::Text("Observed surfels: %zu   peak mean slab members: %.2f",
                            surfaceOverlapEligibleCount, surfaceOverlapPeak);
                        ImGui::Text("64 samples/surfel x %zu cameras; last calculation: %.1f ms",
                            surfaceOverlapViews.size(), surfaceOverlapComputeMs);
                        ImGui::TextWrapped("Counts full-footprint intersections in a slab anchored at each sample, using the renderer's "
                            "ray-facing normal test and the overlap distance above. Counts include the anchor, exclude lights, and continue beyond the member limit.");
                        ImGui::TextWrapped("Overflow is the percentage of in-frame sample/camera pairs exceeding the slab capacity. "
                            "Color range: 0%% to 100%%. Member counts are averaged over those pairs.");
                        ImGui::TextWrapped(buildProducts.cameraGPUs.empty()
                            ? "No saved scene cameras: using the displayed camera; scores change when it moves."
                            : "Uses saved scene cameras; orbiting the viewer only changes which surfel scores are displayed.");
                        ImGui::TextWrapped("Potential membership only: hidden surfaces are included; occlusion, transmission and ray-event limits "
                            "are not applied. Black means no observed surfel. Training uses the same scoring rule with its own overlap settings; viewer changes are preview-only.");
                    }
                    if (viewImageMode == ViewImageMode::TransportScore) {
                        if (ImGui::Checkbox("Use saved run settings", &transportUseSavedSettings)) {
                            transportDirty = true; renderRequested = true;
                        }
                        if (ImGui::Button("Recompute contributions")) { transportDirty = true; renderRequested = true; }
                        ImGui::TextWrapped("%s", transportStatus.c_str());
                        bool recolor = ImGui::Combo("Score component", &transportComponent, "Camera + shadow\0Camera only\0Shadow only\0");
                        constexpr const char* trainingMeanLabel = "Mean across training cameras";
                        const char* sourceLabel = transportSource < 0 || transportSource >= int(transportViews.size()) ? trainingMeanLabel : transportViews[transportSource].name.c_str();
                        if (ImGui::BeginCombo("Score source", sourceLabel)) {
                            if (ImGui::Selectable(trainingMeanLabel, transportSource < 0)) { transportSource = -1; recolor = true; }
                            for (std::size_t i = 0; i < transportViews.size(); ++i) {
                                ImGui::PushID(static_cast<int>(i));
                                const auto label = transportViews[i].name + (transportViews[i].training ? " [training]" : " [held out]");
                                if (ImGui::Selectable(label.c_str(), transportSource == int(i))) { transportSource = int(i); recolor = true; }
                                ImGui::PopID();
                            }
                            ImGui::EndCombo();
                        }
                        recolor |= ImGui::DragFloat("Passing score per view", &transportThreshold, 0.001f, 0.0f, 1e9f, "%.6g", ImGuiSliderFlags_AlwaysClamp);
                        if (ImGui::Button("Reset passing score to config default")) {
                            transportThreshold = viewer::defaults::transportMinScore;
                            recolor = true;
                        }
                        if (recolor) { refreshTransportSelection(); updateDisplayTexture(); }
                        ImGui::Checkbox("X-ray affected centers", &transportXray);
                        ImGui::Text("Below threshold: %zu surfels", transportAffected.size());
                        const auto trainingCameras = std::count_if(transportViews.begin(), transportViews.end(),
                            [](const auto& view) { return view.training; });
                        ImGui::Text("Training cameras: %zu / %zu", static_cast<std::size_t>(trainingCameras), transportViews.size());
                        if (!transportViews.empty() && trainingCameras == 0)
                            ImGui::TextWrapped("No cameras are marked for training. The preview uses zero for the training mean. Select an individual camera to inspect its contributions.");
                        ImGui::TextWrapped("Pink surfels fall below the threshold. Green surfels pass. This preview leaves all surfels in place.");
                        ImGui::TextWrapped("The training mean includes cameras with zero support. Camera + shadow uses the same units as pruning, which averages over the views sampled during training.");
                        ImGui::TextWrapped("Scores use incoming transmission and effective opacity. X-ray shows up to 20,000 affected centers, including occluded ones. Click a marker to inspect it.");
                        if (ImGui::Button("Select next affected surfel")) {
                            const auto handle = firstPointCloudHandle(scene);
                            const auto found = handle ? buildProducts.pointCloudIndexById.find(*handle) : buildProducts.pointCloudIndexById.end();
                            if (found != buildProducts.pointCloudIndexById.end()) {
                                const auto& range = buildProducts.pointCloudRanges.at(found->second);
                                int first = -1, next = -1;
                                for (const auto primitive : transportAffected) {
                                    if (primitive < range.firstPoint || primitive - range.firstPoint >= range.pointCount) continue;
                                    const int local = static_cast<int>(primitive - range.firstPoint);
                                    if (first < 0) first = local;
                                    if (local > selectedSurfelEditorIndex) { next = local; break; }
                                }
                                selectedSurfelEditorIndex = next >= 0 ? next : first;
                            }
                        }
                        if (selectedSurfelEditorIndex >= 0) {
                            const auto id = static_cast<std::size_t>(selectedSurfelEditorIndex);
                            // Optimization snapshots contain one editable point cloud; the score buffers use global point indices.
                            const auto handle = firstPointCloudHandle(scene);
                            const auto found = handle ? buildProducts.pointCloudIndexById.find(*handle) : buildProducts.pointCloudIndexById.end();
                            if (found != buildProducts.pointCloudIndexById.end()) {
                                const auto& range = buildProducts.pointCloudRanges.at(found->second);
                                const auto primitive = range.firstPoint + id;
                                if (id < range.pointCount && primitive < transportScores.size()) {
                                    ImGui::Text("Selected surfel %d: %.6g", selectedSurfelEditorIndex, transportScores[primitive]);
                                    if (ImGui::BeginTable("Contribution breakdown", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_ScrollY, ImVec2(0, 160))) {
                                        ImGui::TableSetupColumn("Camera"); ImGui::TableSetupColumn("Camera score"); ImGui::TableSetupColumn("Shadow score"); ImGui::TableHeadersRow();
                                        for (const auto& view : transportViews) {
                                            ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::TextUnformatted(view.name.c_str());
                                            ImGui::TableNextColumn(); ImGui::Text("%.6g", view.camera[primitive]);
                                            ImGui::TableNextColumn(); ImGui::Text("%.6g", view.shadow[primitive]);
                                        }
                                        ImGui::EndTable();
                                    }
                                }
                            }
                        }
                    }
                    if (viewImageMode == ViewImageMode::TargetLoss) {
                        ImGui::InputText("Target dataset / images", targetDatasetBuffer.data(), targetDatasetBuffer.size());
                        ImGui::Combo("Target color space", &targetColorSpace, "Linear\0sRGB\0");
                        if (ImGui::Button("Apply targets")) {
                            targetDatasetManual = true;
                            targetLossDirty = true;
                            renderRequested = true;
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Discover from loaded run")) {
                            targetDatasetManual = false;
                            targetLossDirty = true;
                            renderRequested = true;
                        }
                        if (ImGui::Button("Reproject target loss")) {
                            targetLossDirty = true;
                            renderRequested = true;
                        }
                        const char* cameraLabel = targetLossCamera >= 0 && targetLossCamera < int(targetLossViews.size())
                            ? targetLossViews[targetLossCamera].cameraName.c_str() : "All target images";
                        bool recolor = false;
                        if (ImGui::BeginCombo("Loss source camera", cameraLabel)) {
                            if (ImGui::Selectable("All target images", targetLossCamera == -1)) { targetLossCamera = -1; recolor = true; }
                            for (std::size_t i = 0; i < targetLossViews.size(); ++i) {
                                if (ImGui::Selectable(targetLossViews[i].cameraName.c_str(), targetLossCamera == int(i))) {
                                    targetLossCamera = int(i);
                                    recolor = true;
                                }
                            }
                            ImGui::EndCombo();
                        }
                        if (targetLossCamera == -1)
                            recolor |= ImGui::Combo("Across cameras", &targetLossAggregation, "Visibility-weighted mean\0Worst camera mean\0");
                        recolor |= ImGui::DragFloat("Loss color maximum", &targetLossColorMaximum, 0.0001f,
                            1.0e-8f, 1.0e8f, "%.6g", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                        recolor |= ImGui::Checkbox("Logarithmic loss colors", &targetLossLogColors);
                        if (ImGui::Button("Fit loss colors to peak")) {
                            const auto& scores = targetLossCamera >= 0 && targetLossCamera < int(targetLossViews.size())
                                ? targetLossViews[targetLossCamera].mean : (targetLossAggregation == 0 ? targetLossMean : targetLossWorst);
                            targetLossColorMaximum = 1.0e-8f;
                            for (float value : scores) if (std::isfinite(value)) targetLossColorMaximum = std::max(targetLossColorMaximum, value);
                            recolor = true;
                        }
                        if (recolor) updateDisplayTexture();
                        double loss = 0, unassigned = 0;
                        std::size_t pixelsWithoutSurfels = 0, sourcePixels = 0, sourceViews = 0;
                        for (std::size_t i = 0; i < targetLossViews.size(); ++i) {
                            if (targetLossCamera >= 0 && int(i) != targetLossCamera) continue;
                            const auto& view = targetLossViews[i];
                            loss += view.imageMean;
                            unassigned += view.unassignedMean;
                            pixelsWithoutSurfels += view.unassignedPixels;
                            sourcePixels += view.pixelCount;
                            ++sourceViews;
                        }
                        if (sourceViews) {
                            ImGui::Text("Image half-MSE: %.6g   unassigned: %.6g", loss / sourceViews, unassigned / sourceViews);
                            ImGui::Text("Pixels without a surfel contribution: %zu / %zu", pixelsWithoutSurfels, sourcePixels);
                        }
                        ImGui::TextWrapped("%s", targetLossStatus.c_str());
                        ImGui::Text("Last projection: %.1f ms", targetLossComputeMs);
                        ImGui::TextWrapped("Linear RGB half-squared error, weighted by slab opacity and transmission onto each surfel. "
                            "Gray: no target observation. Black: background. Colors remain fixed while orbiting.");
                        ImGui::TextWrapped("Completely missing geometry has no surfel to color; its image loss is included in unassigned above. "
                            "This is image-error attribution, not a geometry gradient or a geometric regularizer.");
                        ImGui::TextWrapped("Projection refreshes after geometry or renderer changes. Exposure and display gamma do not affect the linear loss. "
                            "Targets must match scene camera names and resolution; alpha is ignored, as in training.");
                    }
                    if (viewImageMode == ViewImageMode::SurfelDensity) {
                        if (ImGui::SliderInt("Density grid (cells per axis)", &densityGridSize, 8, 256)) {
                            densityGridSize = std::clamp(densityGridSize, 8, 256);
                            debugDisplayBuffers.surfelDensityValid = false;
                            updateDisplayTexture();
                        }
                        bool recolorDensity = ImGui::SliderFloat(
                            "Density color maximum (surfels/cell)", &densityColorMaximum,
                            1.0f, 10000.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
                        recolorDensity |= ImGui::Checkbox("Logarithmic density colors", &densityLogScale);
                        const auto& density = debugDisplayBuffers.surfelDensity;
                        if (ImGui::Button("Fit density colors to current peak")) {
                            densityColorMaximum = static_cast<float>(std::max(density.peak, 1u));
                            recolorDensity = true;
                        }
                        if (recolorDensity) {
                            densityColorMaximum = std::max(densityColorMaximum, 1.0f);
                            updateDisplayTexture();
                        }
                        ImGui::Text("Non-emissive surfels: %zu   centers in view: %zu", density.total, density.inView);
                        ImGui::Text("Peak: %u surfels/cell   grid: %d x %d", density.peak, density.gridSize, density.gridSize);
                        ImGui::TextWrapped(
                            "Counts all projected centers, including hidden and transparent surfels; lights are excluded. "
                            "Black means an empty cell. Colors saturate at the selected maximum.");
                        ImGui::TextWrapped(
                            "Compare snapshots with the same camera, grid and color maximum. "
                            "The scale stays fixed until you change it. This is screen-space concentration, not world-space density.");
                    }
                    if (viewImageMode == ViewImageMode::PositionPrimitiveScore) {
                        if (!debugDisplayBuffers.positionPrimitiveMetadataAvailable) {
                            ImGui::TextWrapped(
                                "This PLY does not contain saved position densification statistics. "
                                "Run optimization again to generate a trustworthy visualization.");
                        } else {
                            const float savedThreshold =
                                debugDisplayBuffers.positionPrimitiveSplitThreshold;
                            ImGui::Text(
                                "Saved threshold: %.9g",
                                savedThreshold);
                            const float sliderMinimum = static_cast<float>(std::max(
                                static_cast<double>(std::numeric_limits<float>::min()),
                                static_cast<double>(std::min(savedThreshold, kPositionDefaultThreshold)) * 1.0e-3));
                            const float sliderMaximum = static_cast<float>(std::min(
                                static_cast<double>(std::numeric_limits<float>::max()),
                                static_cast<double>(std::max(savedThreshold, kPositionDefaultThreshold)) * 1.0e3));
                            if (ImGui::SliderFloat(
                                    "What-if position threshold",
                                    &positionWhatIfDisplayThreshold,
                                    sliderMinimum,
                                    sliderMaximum,
                                    "%.9g",
                                    ImGuiSliderFlags_Logarithmic)) {
                                positionWhatIfDisplayThreshold = std::clamp(
                                    positionWhatIfDisplayThreshold,
                                    sliderMinimum,
                                    sliderMaximum);
                                updateDisplayTexture();
                            }
                            if (ImGui::Button("Use saved##position-threshold")) {
                                positionWhatIfDisplayThreshold = savedThreshold;
                                updateDisplayTexture();
                            }
                            ImGui::SameLine();
                            if (ImGui::Button("Use config default##position-threshold")) {
                                positionWhatIfDisplayThreshold = kPositionDefaultThreshold;
                                updateDisplayTexture();
                            }
                            ImGui::TextDisabled(
                                "Below: saved G_i / selected threshold; magenta: at/above boundary");

                            const std::size_t splitCandidateCount = static_cast<std::size_t>(
                                std::count_if(
                                    debugDisplayBuffers.positionObservedPrimitiveScores.begin(),
                                    debugDisplayBuffers.positionObservedPrimitiveScores.end(),
                                    [&](float signal) {
                                        return signal >= positionWhatIfDisplayThreshold;
                                    }));
                            ImGui::Text(
                                "Observed: %zu   above selected: %zu   max G_i: %.9g",
                                debugDisplayBuffers.positionObservedPrimitiveCount,
                                splitCandidateCount,
                                debugDisplayBuffers.positionPrimitiveScoreMax);
                            ImGui::TextDisabled(
                                "Values are the optimizer's saved interval-average statistics");
                            ImGui::Text("Without interval samples: %zu (gray)",
                                debugDisplayBuffers.positionUnsampledPrimitiveCount);
                            ImGui::TextDisabled("Frontmost surfel per pixel; black: background");
                            ImGui::TextWrapped(
                                "New surfels and intervals with no accumulated position signal have no score yet. "
                                "Training can skip the first half of each densification interval.");
                        }
                    }
                    if (viewImageMode == ViewImageMode::DensificationOrigin) {
                        ImGui::TextDisabled(
                            "gray: initial/unknown  green: clone  blue: position split");
                    }
                    if (viewImageMode == ViewImageMode::PrimitiveAge) {
                        if (ImGui::SliderInt(
                                "Cold after iterations",
                                &primitiveAgeColdAfterIterations,
                                1,
                                100000,
                                "%d",
                                ImGuiSliderFlags_Logarithmic)) {
                            primitiveAgeColdAfterIterations = std::max(
                                primitiveAgeColdAfterIterations, 1);
                            updateDisplayTexture();
                        }
                        ImGui::TextDisabled(
                            "red: created/split now  blue: age >= selected range");
                    }
                }
                ImGui::BeginDisabled(screenshotPixels.empty());
                if (ImGui::Button("Save screenshot (PNG)")) {
                    try {
                        const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
                        const auto directory = repositoryRoot / "output" / "screenshots";
                        std::filesystem::path path;
                        do {
                            path = directory / ("viewport_" + std::to_string(milliseconds) + "_" +
                                                std::to_string(screenshotSequence++) + ".png");
                        } while (std::filesystem::exists(path));
                        if (!Pale::Utils::savePNG(path, screenshotPixels,
                                                  displayedRenderWidth, displayedRenderHeight)) {
                            throw std::runtime_error("PNG writer could not save " + path.string());
                        }
                        screenshotStatus = "Saved " + path.string();
                        Pale::Log::PA_INFO("{}", screenshotStatus);
                    } catch (const std::exception& error) {
                        screenshotStatus = "Screenshot failed: " + std::string(error.what());
                    }
                }
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Save the displayed render at its native resolution with surface opacity.\n"
                                      "Transparent background without the grid, controls, or gizmos.");
                }
                if (!screenshotStatus.empty()) {
                    ImGui::TextWrapped("%s", screenshotStatus.c_str());
                }
            }
            if (viewer::ui::section("Appearance")) {
                    const ScopedSectionIndent sectionIndent;
                    if (ImGui::Checkbox("Force opacity = 1", &forceRenderOpacity)) {
                        updateDisplayTexture();
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Hide the background behind contributing rays. Does not change surfel opacity or primal RGB.");
                    }
                    if (ImGui::ColorEdit3("Background color", &viewportBackgroundColor.x)) {
                        updateDisplayTexture();
                    }
                    const bool exposureEnabled = viewer::usesViewportExposure(viewImageMode, settings.meshDisplay);
                    ImGui::BeginDisabled(!exposureEnabled);
                    bool transformChanged = ImGui::DragFloat("Exposure", &exposureEV, 0.01f,
                        -viewer::maxExposureEV, viewer::maxExposureEV, "%+.2f EV", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::EndDisabled();
                    if (blenderAgx && ImGui::Checkbox("Blender AgX (sRGB)", &useBlenderAgx))
                        transformChanged = true;
                    if (!useBlenderAgx && ImGui::Checkbox("sRGB output", &useSrgbEncoding)) {
                        transformChanged = true;
                    }
                    if (!useBlenderAgx && !useSrgbEncoding &&
                        ImGui::DragFloat("Gamma", &gamma, 0.01f, 0.1f, 5.0f, "%.3f")) {
                        transformChanged = true;
                    }
                    if (transformChanged) {
                        if (viewImageMode == ViewImageMode::Rendered && rawRenderPixels &&
                            displayedTransform.exposureEnabled == exposureEnabled) {
                            displayedTransform = makeDisplayTransform(viewImageMode);
                            updateDisplayTexture();
                        } else renderRequested = true;
                    }
            }

            }
            if (inspectorPage == viewer::ui::Inspector::Camera) {
                drawCameraSettings();
                drawOrbitVideo(false);
            }
            if (inspectorPage == viewer::ui::Inspector::Files) {
            if (modelReadOnly()) ImGui::BeginDisabled();
            if (viewer::ui::section("Scene files", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                ImGui::TextWrapped("Scene: %s", currentScenePath.string().c_str());
                ImGui::TextWrapped("Point cloud: %s", currentPointCloudPath.string().c_str());
                ImGui::Text("Point cloud PLY path");
                ImGui::PushItemWidth(-1.0f);
                ImGui::InputText("##PlyPath", pointCloudPathBuffer.data(), pointCloudPathBuffer.size());
                ImGui::PopItemWidth();
                if (ImGui::Button("Load point cloud PLY")) {
                    replacePointCloud(std::filesystem::path(pointCloudPathBuffer.data()));
                }
                ImGui::SameLine();
                if (ImGui::Button("Browse##PointCloud")) {
                    browseScene(SceneSelection::PointCloud);
                }
                if (optimizationFolderAnchor.active()) {
                    ImGui::TextWrapped("Training folder: %s", optimizationFolderAnchor.folder.string().c_str());
                    if (optimizationFolderAnchor.pointsDirectory) {
                        ImGui::TextWrapped("Anchored run: %s",
                            optimizationFolderAnchor.pointsDirectory->parent_path().string().c_str());
                    }
                }
                ImGui::TextDisabled("Drop a training folder to anchor checkpoint navigation.");
                if (ImGui::Button("Reset to OptimizationOutput")) {
                    clearOptimizationFolder();
                    refreshLatestOptimizationPointCloud(optimizationFolderAnchor);
                }
                if (ImGui::Button(optimizationFolderAnchor.active() ? "Refresh latest checkpoint (R)" : "Load latest run PLY")) {
                    refreshLatestOptimizationPointCloud(optimizationFolderAnchor);
                }
                ImGui::SameLine();
                if (ImGui::Button("First")) {
                    jumpToOptimizationSnapshotBoundary(false);
                }
                ImGui::SameLine();
                if (ImGui::Button("Last")) {
                    jumpToOptimizationSnapshotBoundary(true);
                }
                if (!pointCloudStatus.empty()) {
                    ImGui::TextWrapped("%s", pointCloudStatus.c_str());
                }
                ImGui::Separator();
                ImGui::TextWrapped(
                    "Runtime mesh: %s",
                    currentRuntimeMeshPath.empty() ? "(none)" : currentRuntimeMeshPath.string().c_str());
                ImGui::Text("Mesh path (.glb, .gltf, .ply)");
                ImGui::PushItemWidth(-1.0f);
                ImGui::InputText("##MeshPlyPath", meshPathBuffer.data(), meshPathBuffer.size());
                ImGui::PopItemWidth();
                if (ImGui::Button("Load mesh")) {
                    const auto path = std::filesystem::path(meshPathBuffer.data());
                    if (isPlyPath(path)) loadRuntimeMesh(path);
                    else requestedGltf = path;
                }
                ImGui::SameLine();
                if (ImGui::Button("Browse##Mesh")) {
                    browseScene(SceneSelection::MeshFile);
                }
                if (!currentRuntimeMeshPath.empty()) {
                    ImGui::SameLine();
                    if (ImGui::Button("Remove mesh")) {
                        removeRuntimeMeshes();
                    }
                }
                if (!meshStatus.empty()) {
                    ImGui::TextWrapped("%s", meshStatus.c_str());
                }
                ImGui::Separator();

            }

            if (modelReadOnly()) ImGui::EndDisabled();

            }
            if (inspectorPage == viewer::ui::Inspector::Material && selectedMesh) {
                ImGui::TextWrapped("%s", selectedTreeEntity.c_str());
                if (settings.meshDisplay != Pale::pbr::Display::Rendered || viewImageMode != ViewImageMode::Rendered) {
                    if (ImGui::Button("Show rendered material")) requestedMap = Pale::pbr::Display::Rendered;
                }
                const auto& mesh = selectedMesh.getComponent<Pale::MeshComponent>();
                if (mesh.primitive && mesh.primitive->material) {
                    const auto& material = mesh.primitive->material;
                    auto before = material->data;
                    if (viewer::drawGltfMaterial(*material, gltf.originals.at(material.get()))) {
                        recordEdit("Edit mesh material", [&] {
                            return [material, before]() mutable { std::swap(material->data, before); };
                        }, EditScope::Local, ImGui::GetActiveID());
                        requestSceneRebuild();
                    }
                } else if (selectedMesh.hasComponent<Pale::MaterialComponent>()) {
                    if (auto material = assetManager.get<Pale::Material>(selectedMesh.getComponent<Pale::MaterialComponent>().materialID)) {
                        auto before = viewer::rememberValues(material->baseColor, material->roughness, material->metallic);
                        bool edited = viewer::ui::color3("Base color", &material->baseColor.x);
                        edited |= viewer::ui::scalar("Diffuse", &material->roughness, .01f, 0.f, 1.f, "%.3f");
                        edited |= viewer::ui::scalar("Specular", &material->metallic, .01f, 0.f, 1.f, "%.3f");
                        if (edited) {
                            recordEdit("Edit mesh material", [&] {
                                return [material, before]() mutable { before(); };
                            }, EditScope::Local, ImGui::GetActiveID());
                            requestSceneRebuild();
                        }
                    }
                }
            }
            if (inspectorPage == viewer::ui::Inspector::Selection) {
            ImGui::TextColored(kUiAccent, "%s", modelReadOnly() && !selectedMesh ? "INSPECT SELECTION" : "EDIT SELECTION");
            const bool editingCluster = sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter && selectedSurfelGroup >= 0;
            if (sceneSelectionKind == viewer::SceneItemKind::SurfelGroup || editingCluster) {
                const auto handle = firstPointCloudHandle(scene);
                const auto cloud = handle ? assetAccessor.getPointCloud(*handle) : nullptr;
                if (cloud && !cloud->points.empty() && selectedSurfelGroup >= 0 &&
                    static_cast<std::size_t>(selectedSurfelGroup) < cloud->points.front().groups.size()) {
                    auto& geometry = cloud->points.front();
                    const auto& group = geometry.groups[selectedSurfelGroup];
                    ImGui::SeparatorText(group.name.c_str());
                    if (editingCluster)
                        ImGui::TextColored(kUiAccent, "Editing all %zu emitter surfels", group.count);
                    else
                        ImGui::Text("Group #%d  ·  %zu beta surfels", selectedSurfelGroup, group.count);
                    if (!editingCluster || viewer::ui::section("Cluster transform")) {
                        ImGui::DragFloat3("Translate", &groupTranslation.x, 0.01f);
                        ImGui::DragFloat3("Rotate (degrees)", &groupRotation.x, 0.5f);
                        ImGui::DragFloat("Uniform scale", &groupScale, 0.01f, 0.001f, 1000.f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
                        if (ImGui::Button("Apply transform") &&
                            (groupTranslation != glm::vec3(0) || groupRotation != glm::vec3(0) || groupScale != 1.f)) {
                            recordSurfels("Transform surfel group", cloud, geometry, {group.first, group.count}, 0);
                            glm::vec3 low = geometry.positions[group.first], high = low;
                            const auto end = group.first + group.count;
                            for (auto i = group.first; i < end; ++i) {
                                low = glm::min(low, geometry.positions[i]);
                                high = glm::max(high, geometry.positions[i]);
                            }
                            glm::vec3 pivot = .5f * (low + high);
                            pivot.z = low.z;
                            const glm::quat rotation(glm::radians(groupRotation));
                            for (auto i = group.first; i < end; ++i) {
                                geometry.positions[i] = pivot + groupTranslation + rotation * ((geometry.positions[i]-pivot)*groupScale);
                                geometry.quat[i] = normalizeQuaternionOrIdentity(rotation * geometry.quat[i]);
                                viewer::resizeSurfel(geometry, i, geometry.scales[i] * groupScale);
                            }
                            groupTranslation = groupRotation = glm::vec3(0.f);
                            groupScale = 1.f;
                            requestSceneRebuild();
                        }
                    }
                }
            }
            if (sceneSelectionKind == viewer::SceneItemKind::Camera && !buildProducts.cameraGPUs.empty()) {
                const auto& camera=buildProducts.cameraGPUs[static_cast<std::size_t>(selectedSceneCameraIndex)];
                ImGui::TextWrapped("%s",camera.name); ImGui::SeparatorText("Calibration");
                ImGui::Text("Image  %u × %u",camera.width,camera.height);
                ImGui::Text("Focal length  %.3f  %.3f",camera.fx,camera.fy);
                ImGui::Text("Principal point  %.3f  %.3f",camera.cx,camera.cy);
                ImGui::TextWrapped("Dataset pose and intrinsics are fixed.");
                if(ImGui::Button("View through camera")) {cameraSource=CameraSource::SceneXml; cameraDirty=tracerDirty=renderRequested=true;}
            }
            if (selectedMesh) {
                ImGui::TextWrapped("%s", selectedTreeEntity.c_str());
                ImGui::SeparatorText("Transform");
                ImGui::PushID(selectedTreeEntity.c_str());
                auto pose = selectedMesh.getComponent<Pale::TransformComponent>();
                if (viewer::drawMeshTransform(pose)) {
                    recordPose(selectedMesh, ImGui::GetActiveID());
                    selectedMesh.getComponent<Pale::TransformComponent>() = pose;
                    requestSceneRebuild(selectedTreeEntity);
                }
                ImGui::PopID();
                ImGui::TextDisabled("G Move   R Rotate   S Scale");
                if (centeredMesh == selectedTreeEntity) ImGui::TextWrapped("%s", centerStatus.c_str());
                if (hasMeshMaterial(selectedMesh) && ImGui::Button("Open material", ImVec2(-1, 0)))
                    requestedMeshMaterial = selectedTreeEntity;
            }
            if (openLightControls) ImGui::SetNextItemOpen(true);
            if ((sceneSelectionKind == viewer::SceneItemKind::Emitter || sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter) && viewer::ui::section("Emission", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                if (openLightControls) ImGui::SetScrollHereY(0.15f);

                if (modelReadOnly()) ImGui::TextDisabled("Edits create a private snapshot.");
                if (sceneSelectionKind == viewer::SceneItemKind::Emitter) {
                if (areaLights.empty()) {
                    ImGui::TextWrapped("No editable mesh area lights in the scene");
                } else {
                    const std::string selectedLightName = entityName(selectedLight);
                    ImGui::SetNextItemWidth(-1);
                    if (ImGui::BeginCombo("##SelectedLight", selectedLightName.c_str())) {
                        for (std::size_t lightIndex = 0; lightIndex < areaLights.size(); ++lightIndex) {
                            const bool selected = static_cast<int>(lightIndex) == selectedLightIndex;
                            const std::string label =
                                entityName(areaLights[lightIndex]) + "##Light" + std::to_string(lightIndex);
                            if (ImGui::Selectable(label.c_str(), selected)) {
                                selectedLightIndex = static_cast<int>(lightIndex);
                                selectedLight = areaLights[lightIndex];
                                selectedTreeEntity = entityName(selectedLight);
                                selectedSurfelEditorIndex = -1;
                            }
                            if (selected) {
                                ImGui::SetItemDefaultFocus();
                            }
                        }
                        ImGui::EndCombo();
                    }


                    bool lightChanged = false;
                    auto transform = selectedLight.getComponent<Pale::TransformComponent>();
                    if (viewer::ui::float3("Location", &transform.translation.x, 0.01f, -10000.0f, 10000.0f, "%.3f")) {
                        lightChanged = true;
                    }
                    glm::vec3 rotationEuler = transform.rotationEuler;
                    if (viewer::ui::float3("Rotation", &rotationEuler.x, 0.25f, -360.0f, 360.0f, "%.1f")) {
                        transform.setRotationEuler(rotationEuler);
                        lightChanged = true;
                    }
                    if (viewer::ui::float3("Scale", &transform.scale.x, 0.01f, 0.001f, 10000.0f, "%.3f")) {
                        transform.scale = glm::max(transform.scale, glm::vec3(0.001f));
                        lightChanged = true;
                    }

                    auto areaLight = selectedLight.getComponent<Pale::AreaLightComponent>();
                    std::shared_ptr<Pale::Material> lightMaterial;
                    if (selectedLight.hasComponent<Pale::MaterialComponent>()) {
                        const auto& materialComponent = selectedLight.getComponent<Pale::MaterialComponent>();
                        lightMaterial = assetManager.get<Pale::Material>(materialComponent.materialID);
                    }

                    glm::vec3 emissionColor = lightMaterial ? lightMaterial->baseColor : areaLight.radiance;
                    float emissionPower = lightMaterial ? lightMaterial->power : areaLight.flux;
                    if (areaLight.radianceSpecified) {
                        ImGui::Text("Linear RGB radiance  %.6g  %.6g  %.6g",
                                    emissionColor.r, emissionColor.g, emissionColor.b);
                        ImGui::TextDisabled("%s, %s, fixed during optimization",
                            areaLight.twoSided ? "Two-sided" : "One-sided",
                            areaLight.cameraVisible ? "camera-visible" : "hidden from camera");
                    } else if (viewer::ui::color3("Color", &emissionColor.x)) {
                        areaLight.radiance = emissionColor;
                        lightChanged = true;
                    }
                    if (!areaLight.radianceSpecified && viewer::ui::scalar("Power", &emissionPower, 0.1f, 0.0f, 1000000.0f, "%.3f")) {
                        emissionPower = std::max(emissionPower, 0.0f);
                        areaLight.flux = emissionPower;
                        lightChanged = true;
                    }
                    if (!lightMaterial && !areaLight.radianceSpecified) {
                        ImGui::TextWrapped("Selected light has no editable emissive material");
                    }


                    if (lightChanged) {
                        recordLight(selectedLight, ImGui::GetActiveID());
                        selectedLight.getComponent<Pale::TransformComponent>() = transform;
                        selectedLight.getComponent<Pale::AreaLightComponent>() = areaLight;
                        if (lightMaterial) {
                            lightMaterial->baseColor = emissionColor;
                            lightMaterial->power = emissionPower;
                        }
                        requestSceneRebuild();
                    }
                }

                }
                if (sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter) {
                    const auto handle = firstPointCloudHandle(scene);
                    const auto cloud = handle ? assetAccessor.getPointCloud(*handle) : nullptr;
                    const auto point = cloud ? resolveEditableSurfel(*cloud, selectedSurfelEditorIndex) : std::nullopt;
                    if (point) {
                        auto& geometry = *point->pointGeometry;
                        const auto i = point->localIndex;
                        const auto range = emitterHierarchy.editRange(geometry, selectedSurfelEditorIndex, i);
                        if (range.count == 1)
                            ImGui::TextWrapped("%s", surfelEmitterName(sceneTreeGroups, selectedSurfelEditorIndex).c_str());
                        float brightness = viewer::emissionBrightness(geometry.emission[i]);
                        const int first = selectedSurfelEditorIndex - static_cast<int>(i - range.first);
                        if (brightnessSurfel != first || brightnessAsset.lock() != cloud) {
                            brightnessColors.clear();
                            brightnessSurfel = first;
                            brightnessAsset = cloud;
                        }
                        bool changed = viewer::ui::property("Brightness", [&] {
                            return ImGui::SliderFloat("##brightness", &brightness, 0.f, 1000.f, "%.3g",
                                ImGuiSliderFlags_Logarithmic);
                        });
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", range.count > 1
                            ? "Adjust each member's brightness by the same amount, preserving its color."
                            : "Scale all three spectral amplitudes together. Ctrl-click to enter a value.");
                        const auto editEmission = [&] {
                            recordSurfels("Edit emission", cloud, geometry, range, ImGui::GetActiveID());
                        };
                        if (changed) {
                            editEmission();
                            viewer::setBrightness(geometry, range, i, brightness, brightnessColors);
                        }
                        auto amplitudes = geometry.emission[i];
                        if (viewer::ui::float3("R/G/B amplitudes", &amplitudes.x, .02f, 0.f, FLT_MAX, "%.3f")) {
                            editEmission();
                            const auto previous = geometry.emission[i];
                            range.each([&](std::size_t j) {
                                for (int c = 0; c < 3; ++c)
                                    if (amplitudes[c] != previous[c])
                                        geometry.emission[j][c] = std::max(0.f, amplitudes[c]);
                            });
                            changed = true;
                        }
                        auto& coneAngles = geometry.emissionConeDegrees;
                        float coneAngle = i < coneAngles.size() ? coneAngles[i] : 180.f;
                        if (viewer::ui::property("Emission cone", [&] {
                            return ImGui::SliderFloat("##emission_cone", &coneAngle, 0.f, 180.f, "%.1f°",
                                ImGuiSliderFlags_AlwaysClamp);
                        })) {
                            editEmission();
                            coneAngles.resize(geometry.positions.size(), 180.f);
                            range.assign(coneAngles, coneAngle);
                            changed = true;
                        }
                        if (ImGui::IsItemHovered())
                            ImGui::SetTooltip("Full angle around the surfel normal. 180° emits across the front hemisphere. 0° turns emission off.");
                        bool normalized = geometry.areaNormalizedEmitters.contains(i);
                        if (ImGui::Checkbox("Normalize by area", &normalized)) {
                            editEmission();
                            range.each([&](std::size_t j) {
                                if (normalized) geometry.areaNormalizedEmitters.insert(j);
                                else geometry.areaNormalizedEmitters.erase(j);
                            });
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Keep total emitted power fixed when the ellipse is resized.");
                        if (changed) requestSceneRebuild();
                    }
                }
            }

            openLightControls = false;
            if (openSurfelControls) ImGui::SetNextItemOpen(true);
            if ((sceneSelectionKind == viewer::SceneItemKind::Geometry || sceneSelectionKind == viewer::SceneItemKind::SurfelEmitter) && viewer::ui::section("Surfel properties", ImGuiTreeNodeFlags_DefaultOpen)) {
                const ScopedSectionIndent sectionIndent;
                const std::optional<Pale::AssetHandle> pointCloudHandle = firstPointCloudHandle(scene);
                const std::shared_ptr<Pale::PointAsset> pointCloudAsset =
                    pointCloudHandle ? assetAccessor.getPointCloud(*pointCloudHandle) : nullptr;

                if (openSurfelControls) ImGui::SetScrollHereY(0.15f);
                if(modelReadOnly())ImGui::TextWrapped("Changing a property creates a private editable snapshot; training continues.");

                if (!pointCloudAsset) {
                    ImGui::TextWrapped("No editable point cloud is loaded");
                    selectedSurfelEditorIndex = -1;
                } else {
                    std::size_t surfelCount = countSurfels(*pointCloudAsset);

                    if (ImGui::Button("Add surfel")) {
                        addSurfel(orbit.target, std::max(.01f, orbit.distance*.025f));
                        surfelCount = countSurfels(*pointCloudAsset);
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Create a Z-up surfel at the viewport focus.");

                    selectedSurfelEditorIndex = std::clamp(
                        selectedSurfelEditorIndex,
                        -1,
                        static_cast<int>(surfelCount) - 1);

                    if (viewer::ui::property("Surfel index", [&] { return ImGui::InputInt("##index", &selectedSurfelEditorIndex); })) {
                        selectedSurfelEditorIndex = std::clamp(
                            selectedSurfelEditorIndex,
                            -1,
                            static_cast<int>(surfelCount) - 1);
                        if (selectedSurfelEditorIndex >= 0) {
                            openLightControls = std::binary_search(sceneTreeEmitterIndices.begin(), sceneTreeEmitterIndices.end(),
                                static_cast<std::size_t>(selectedSurfelEditorIndex));
                            sceneSelectionKind = openLightControls ? viewer::SceneItemKind::SurfelEmitter : viewer::SceneItemKind::Geometry;
                        } else deselectSurfel();
                    }
                    if (surfelCount && ImGui::IsItemHovered()) ImGui::SetTooltip("Surfel index 0 to %zu. Use -1 to clear selection.", surfelCount - 1u);

                    if (selectedSurfelEditorIndex>=0 && ImGui::Button("Delete selected surfel"))
                        deleteSurfel(selectedSurfelEditorIndex);
                    const auto selectedSurfel = resolveEditableSurfel(*pointCloudAsset, selectedSurfelEditorIndex);
                    bool surfelChanged = false;
                    if (!selectedSurfel) {
                        ImGui::TextWrapped(selectedSurfelEditorIndex < 0 ? "No surfel selected" : "The selected surfel could not be resolved");
                    } else {
                        Pale::PointGeometry& pointGeometry = *selectedSurfel->pointGeometry;
                        const std::size_t localSurfelIndex = selectedSurfel->localIndex;
                        const auto range = emitterHierarchy.editRange(pointGeometry, selectedSurfelEditorIndex, localSurfelIndex);
                        const auto editSurfel = [&] {
                            recordSurfels(range.count > 1 ? "Edit linked surfels" : "Edit surfel",
                                          pointCloudAsset, pointGeometry, range, ImGui::GetActiveID());
                            surfelChanged = true;
                        };
                        bool emits = pointGeometry.powers[localSurfelIndex] > 0;
                        if (range.count > 1) {
                            ImGui::TextWrapped("Property changes affect all %zu surfels in this cluster.", range.count);
                        } else if (ImGui::Checkbox("Emits light", &emits)) {
                            editSurfel();
                            pointGeometry.powers[localSurfelIndex] = emits ? 1.f : 0.f;
                            pointGeometry.emission[localSurfelIndex] = glm::vec3(emits ? 1.f : 0.f);
                            sceneSelectionKind = emits ? viewer::SceneItemKind::SurfelEmitter : viewer::SceneItemKind::Geometry;
                            selectedSurfelGroup = -1;
                            selectedTreeEntity = emits ? surfelEmitterName(sceneTreeGroups, selectedSurfelEditorIndex) : "Surfels";
                            openLightControls = emits;
                            openSurfelControls = !emits;
                            sceneTree.revealSelection = sceneSelectionKind;
                        }

                        auto position = pointGeometry.positions[localSurfelIndex];
                        if (viewer::ui::float3("Position", &position.x, .001f, -10000.f, 10000.f, "%.4f")) {
                            editSurfel();
                            viewer::moveSurfels(pointGeometry, range, localSurfelIndex, position);
                        }
                        glm::vec3 degrees = glm::degrees(glm::eulerAngles(pointGeometry.quat[localSurfelIndex]));
                        if (viewer::ui::float3("Rotation (°)", &degrees.x, .25f, -360.f, 360.f, "%.2f")) {
                            editSurfel();
                            viewer::rotateSurfels(pointGeometry, range, localSurfelIndex, glm::quat(glm::radians(degrees)));
                        }
                        glm::vec2 radii = pointGeometry.scales[localSurfelIndex];
                        if (viewer::ui::property("Ellipse radii", [&] { return ImGui::DragFloat2("##radii",
                                &radii.x, .001f, 1.e-6f, 10000.f, "%.4f", ImGuiSliderFlags_AlwaysClamp); })) {
                            editSurfel();
                            viewer::resizeSurfels(pointGeometry, range, localSurfelIndex, radii);
                        }

                        if (localSurfelIndex < pointGeometry.albedos.size()) {
                            glm::vec3 albedo = pointGeometry.albedos[localSurfelIndex];
                            if (ImGui::ColorEdit3("Albedo", &albedo.x, ImGuiColorEditFlags_Float)) {
                                editSurfel();
                                range.assign(pointGeometry.albedos, glm::clamp(albedo, glm::vec3(0.0f), glm::vec3(1.0f)));
                            }
                        }

                        if (ImGui::BeginTable("##SelectedSurfelMaterial", 2,
                                              ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoPadOuterX)) {
                            ImGui::TableNextColumn();
                            ImGui::TextUnformatted("Roughness");
                            ImGui::TableNextColumn();
                            ImGui::TextUnformatted("Metalness");
                            ImGui::TableNextRow();

                            const auto drawMaterialSlider = [&](const char* id, std::vector<float>& values,
                                                                float defaultValue) {
                                ImGui::TableNextColumn();
                                ImGui::SetNextItemWidth(-1.0f);
                                float value = localSurfelIndex < values.size() ? values[localSurfelIndex] : defaultValue;
                                if (ImGui::SliderFloat(id, &value, 0.0f, 1.0f, "%.6f", ImGuiSliderFlags_AlwaysClamp)) {
                                    editSurfel();
                                    values.resize(pointGeometry.positions.size(), defaultValue);
                                    range.assign(values, value);
                                }
                            };
                            drawMaterialSlider("##Roughness", pointGeometry.roughnesses, Pale::kDefaultSurfelRoughness);
                            drawMaterialSlider("##Metalness", pointGeometry.metalnesses, Pale::kDefaultSurfelMetalness);
                            ImGui::EndTable();
                        }

                        const auto transmissionControl=[&](const char* label,std::vector<float>& values,float fallback,float low,float high) {
                            float value=localSurfelIndex<values.size()?values[localSurfelIndex]:fallback;
                            if (viewer::ui::property(label,[&] { return ImGui::SliderFloat("##value",&value,low,high,"%.3f",ImGuiSliderFlags_AlwaysClamp); })) {
                                editSurfel();
                                values.resize(pointGeometry.positions.size(),fallback);
                                range.assign(values, value);
                            }
                        };
                        transmissionControl("Transmission",pointGeometry.transmissions,0.f,0.f,1.f);
                        if (localSurfelIndex<pointGeometry.transmissions.size() && pointGeometry.transmissions[localSurfelIndex]>0.f) {
                            transmissionControl("Diffuse fraction",pointGeometry.diffuseTransmissions,0.f,0.f,1.f);
                            transmissionControl("Index of refraction",pointGeometry.indicesOfRefraction,1.5f,1.f,4.f);
                        }
                        float opacity = pointGeometry.opacities[localSurfelIndex];
                        if (viewer::ui::property("Opacity", [&] {
                            return ImGui::SliderFloat("##opacity", &opacity, 0.f, 1.f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
                        })) {
                            editSurfel();
                            range.assign(pointGeometry.opacities, opacity);
                        }
                        float beta = pointGeometry.betas[localSurfelIndex];
                        if (viewer::ui::scalar("Beta", &beta, .02f, -100.f, Pale::kBetaMax, "%.3f")) {
                            editSurfel();
                            range.assign(pointGeometry.betas, Pale::capSurfelBeta(beta));
                        }

                        if (surfelChanged) {
                            surfelEditorStatus = range.count > 1 ? "Updated " + std::to_string(range.count) + " linked surfels"
                                : "Updated surfel " + std::to_string(selectedSurfelEditorIndex);
                            requestSceneRebuild();
                        }

                    }

                    if (!surfelEditorStatus.empty()) {
                        ImGui::TextWrapped("%s", surfelEditorStatus.c_str());
                    }
                }
            }

            if (sceneSelectionKind == viewer::SceneItemKind::Geometry && viewer::ui::section("Global surfel material")) {
                const ScopedSectionIndent sectionIndent;
                const auto handle = firstPointCloudHandle(scene);
                const auto pointCloudAsset = handle ? assetAccessor.getPointCloud(*handle) : nullptr;
                if (pointCloudAsset) {
                    if (materialControlAsset.lock() != pointCloudAsset) {
                        materialControlAsset = pointCloudAsset;
                        globalSurfelRoughness = Pale::kDefaultSurfelRoughness;
                        globalSurfelMetalness = Pale::kDefaultSurfelMetalness;
                        for (const auto& geometry : pointCloudAsset->points) {
                            if (geometry.positions.empty()) continue;
                            if (!geometry.roughnesses.empty()) globalSurfelRoughness = geometry.roughnesses.front();
                            if (!geometry.metalnesses.empty()) globalSurfelMetalness = geometry.metalnesses.front();
                            break;
                        }
                    }
                    ImGui::SliderFloat("Roughness", &globalSurfelRoughness, 0.0f, 1.0f, "%.3f",
                                       ImGuiSliderFlags_AlwaysClamp);
                    ImGui::SliderFloat("Metalness", &globalSurfelMetalness, 0.0f, 1.0f, "%.3f",
                                       ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::Button("Apply to all surfels")) {
                        std::vector<std::shared_ptr<Pale::PointAsset>> clouds;
                        std::unordered_set<Pale::AssetHandle> updatedClouds;
                        std::size_t count = 0;
                        for (auto [entity, component] : scene->getAllEntitiesWith<Pale::PointCloudComponent>().each()) {
                            if (!updatedClouds.insert(component.pointCloudID).second) continue;
                            if (const auto cloud = assetAccessor.getPointCloud(component.pointCloudID)) {
                                clouds.push_back(cloud);
                                count += countSurfels(*cloud);
                            }
                        }
                        if (count) recordEdit("Apply global surfel material", [&] {
                            return viewer::rememberSurfelMaterials(clouds);
                        }, EditScope::Snapshot, 0, count * 2 * sizeof(float));
                        for (const auto& cloud : clouds) {
                            for (auto& geometry : cloud->points) {
                                geometry.roughnesses.assign(geometry.positions.size(), globalSurfelRoughness);
                                geometry.metalnesses.assign(geometry.positions.size(), globalSurfelMetalness);
                            }
                        }
                        surfelEditorStatus = "Updated roughness and metalness for all surfels";
                        requestSceneRebuild();
                    }


                }
            }
            ImGui::Spacing();
            openSurfelControls = false;
            }
            if (inspectorPage == viewer::ui::Inspector::Engine) {
                auto engine = captureEngineInspector();
                drawEngineInspector(engine);
                applyEngineInspector(engine);
            }
            if (inspectorPage == viewer::ui::Inspector::View) {
            if (viewer::ui::section("Navigation help")) {
                const ScopedSectionIndent sectionIndent;
                ImGui::TextWrapped("Ctrl+Z undoes a scene edit. Ctrl+Shift+Z or Ctrl+Y redoes it.");
                ImGui::TextWrapped("Space centers the orbit on the world origin. Backslash enters walk navigation.");
                if (walkNavigationActive) {
                    ImGui::TextWrapped("Walk: mouse look, WASD move, Q/E down/up; Shift fast, Alt slow; wheel changes speed.");
                    ImGui::TextWrapped("Enter / left click / Backslash: keep view. Escape / right click: cancel.");
                    ImGui::Text("Walk speed: %.2f units/s", walkSpeed);
                }
                ImGui::TextWrapped("1-9, 0: select display mode. +/-: cycle display modes.");
                ImGui::TextWrapped("Drag to orbit, right or middle drag to pan, and scroll to zoom.");
                ImGui::TextWrapped("Shift+scroll over the rendered image adjusts exposure by ¼ EV per step.");
            }

            }
            ImGui::PopItemWidth();
            {
                auto& cached=inspectorBodies[static_cast<int>(inspectorPage)];
                cached.position=ImGui::GetWindowPos();cached.size=ImGui::GetWindowSize();
                cached.scroll=ImGui::GetScrollY();
                cached.contentHeight=std::max(1.f,ImGui::GetCurrentWindow()->DC.CursorMaxPos.y-ImGui::GetCurrentWindow()->DC.CursorStartPos.y);
                cached.key=inspectorContextKey(inspectorPage);cached.geometry.capture(*ImGui::GetWindowDrawList(),0,cached.position,cached.size);cached.valid=true;
                auto* properties=ImGui::FindWindowByName("Properties");auto& context=*ImGui::GetCurrentContext();
                inspectorEditActive = (context.ActiveIdWindow && properties &&
                    ImGui::IsWindowWithinBeginStackOf(context.ActiveIdWindow, properties) &&
                    (io.WantTextInput || ImGui::IsMouseDown(ImGuiMouseButton_Left))) ||
                    (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && ImGui::IsMouseDown(ImGuiMouseButton_Left));
                holdPreviewForInspector=inspectorInput.pending()||inspectorHandoffFrames>0||inspectorEditActive;
                for(const auto& popup:context.OpenPopupStack)
                    if(popup.Window&&properties&&ImGui::IsWindowWithinBeginStackOf(popup.Window,properties))holdPreviewForInspector=true;
                if(!context.OpenPopupStack.empty()&&context.NavWindow&&properties&&
                   ImGui::IsWindowWithinBeginStackOf(context.NavWindow,properties))holdPreviewForInspector=true;
                if(inspectorHandoffFrames>0)--inspectorHandoffFrames;
            }
            ImGui::EndChild();
            ImGui::End();
            openLightControls = openSurfelControls = false;
            if (training.datasetChanged) {
                training.datasetChanged=false;
                training.message="Dataset selected for the next reconstruction";
            }
            if (const auto launch=launchTrainingRequested;launch) {
                launchTrainingRequested.reset();
                try {
                    if (!training.process.active()) {
                        if (currentPointCloudPath.empty() && !workspaceEdited && training.usesWorkingSnapshot(*launch) && !hasWorkingSnapshot)
                            training.reportFailure("Add or load surfels to train from an editable snapshot.", false);
                        else if (!preserveWorkingSnapshot())
                            training.reportFailure("Could not preserve the editable scene. " + training.message, false);
                        else {
                            training.launch(training.usesWorkingSnapshot(*launch)?workingDirectory/"workspace.json":std::filesystem::path{},*launch);
                            showTrainingProgress=true;
                        }
                    }
                } catch (const std::exception& error) {
                    training.reportFailure(std::string("Could not start reconstruction. ") + error.what(), false);
                }
            }

            ImGui::Begin(
                "Viewport",
                nullptr,
                ImGuiWindowFlags_NoCollapse|ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);

            drawViewportToolbar(false);
            const auto fullCanvas = viewer::viewportCanvas();
            const auto layout = drawDatasetComparison(fullCanvas, displayedCameraSource, displayedCamera, navigationInputCaptured);
            const auto& viewportCanvas = layout.render;
            const auto available=viewportCanvas.size;
            const auto kernelStatus=adjointKernelStatus();
            const bool previewNoticeHovered=drawPreviewFailureNotice(viewportCanvas,previewWork.busy());
            const auto [navigationMouse, navigationChanged] = updateNavigationGizmo(
                layout, orbit, cameraSource, sceneNavigationCamera(), displayedBounds,
                !navigationInputCaptured && !previewNoticeHovered, texture.id && displayedCameraSource == CameraSource::SceneXml);
            if (navigationChanged) {
                cameraDirty = true;
                renderRequested |= !autoRender;
            }
            if (cameraSource == CameraSource::Viewport) {
                const uint32_t targetRenderWidth = renderExtentFromAvailable(fullCanvas.size.x);
                const uint32_t targetRenderHeight = renderExtentFromAvailable(fullCanvas.size.y);
                if (renderWidth != targetRenderWidth || renderHeight != targetRenderHeight) {
                    renderWidth = targetRenderWidth;
                    renderHeight = targetRenderHeight;
                    cameraDirty = true;
                    renderRequested = true;
                }
            }
            if (texture.id != 0) {
                const ImVec2 imageCanvasMin=viewportCanvas.min;
                const ImVec2 imageCanvasMax(imageCanvasMin.x+available.x,imageCanvasMin.y+available.y);
                const bool calibrated = displayedCameraSource == CameraSource::SceneXml;
                const auto placement=viewer::viewportImagePlacement(viewportCanvas,calibrated,cameraImageView,texture.width,texture.height);
                const ImVec2 imageSize=placement.size;
                ImGui::SetCursorScreenPos(placement.min);
                ImGui::PushClipRect(imageCanvasMin,imageCanvasMax,true);
                ImGui::Image(toImTextureId(texture.id), imageSize);
                const ImVec2 imageMin = ImGui::GetItemRectMin();
                const bool cameraCanvasHovered=ImGui::IsMouseHoveringRect(imageCanvasMin,imageCanvasMax);
                const ImVec2 toolsMin(imageCanvasMin.x+8,imageCanvasMin.y+42), toolsMax(imageCanvasMin.x+42,imageCanvasMin.y+182);
                const bool toolsHovered = ImGui::IsMouseHoveringRect(toolsMin,toolsMax);
                const bool imageHovered = ImGui::IsItemHovered() && !toolsHovered;
                auto* overlay=ImGui::GetWindowDrawList();
                const bool overlayMatchesScene=displayedOverlayPointCloud==currentPointCloudPath&&displayedOverlayScene==currentScenePath;
                if (imageHovered && overlayMatchesScene && displayedRevision == sceneRevision &&
                    ((viewImageMode == ViewImageMode::QuadraticMls && debugDisplayBuffers.quadraticMls) ||
                     (viewImageMode == ViewImageMode::NormalLoss && debugDisplayBuffers.normalLoss)) &&
                    imageSize.x > 0 && imageSize.y > 0) {
                    const auto mouse = ImGui::GetMousePos();
                    const int x = int((mouse.x - imageMin.x) * displayedRenderWidth / imageSize.x);
                    const int y = int((mouse.y - imageMin.y) * displayedRenderHeight / imageSize.y);
                    const auto& indices = debugDisplayBuffers.positionPrimitiveIndices;
                    const bool inside = x >= 0 && y >= 0 && x < int(displayedRenderWidth) && y < int(displayedRenderHeight);
                    const auto pixel = std::size_t(y) * displayedRenderWidth + x;
                    if (inside && viewImageMode == ViewImageMode::NormalLoss &&
                        pixel < debugDisplayBuffers.normalLoss->pixels.size()) {
                        const float loss = debugDisplayBuffers.normalLoss->pixels[pixel];
                        if (std::isfinite(loss)) ImGui::SetTooltip("Pixel (%d, %d)\nNormal loss %.7g", x, y, loss);
                        else ImGui::SetTooltip("Pixel (%d, %d)\nExcluded from normal loss", x, y);
                    } else if (inside && viewImageMode == ViewImageMode::QuadraticMls &&
                               indices.size() == std::size_t(displayedRenderWidth) * displayedRenderHeight) {
                        const auto id = indices[pixel];
                        if (const auto* row = debugDisplayBuffers.quadraticMls->at(id)) {
                            if (row->status == Pale::Mls::Valid)
                                ImGui::SetTooltip("Surfel %u\nQuadratic MLS loss %.7g\nEffective support %.2f\nRadius %.6g",
                                    id, row->loss, row->support, row->radius);
                            else ImGui::SetTooltip("Surfel %u\n%s", id, viewer::mlsStatus(row->status));
                        }
                    }
                }
                if (overlayMatchesScene && displayedRevision == sceneRevision)
                    drawMeshOutline(imageMin, imageSize, sceneSelectionKind, selectedTreeEntity);
                const int viewportSurfel = selectedViewportSurfel();
                auto pointCloudEntity = overlayMatchesScene && viewportSurfel >= 0 ? firstPointCloudEntity(scene) : Pale::Entity{};
                const auto cloud = pointCloudEntity
                    ? assetAccessor.getPointCloud(pointCloudEntity.getComponent<Pale::PointCloudComponent>().pointCloudID) : nullptr;
                const auto editableSurfel = cloud ? resolveEditableSurfel(*cloud, viewportSurfel) : std::nullopt;
                // Edit handles would obscure the very pixels being inspected.
                const bool hasFootprint = viewImageMode != ViewImageMode::AdjointDerivative &&
                    cloudShown && editableSurfel && editableSurfel->hasFootprint() &&
                    viewer::surfelVisible(*editableSurfel->pointGeometry, editableSurfel->localIndex);
                const auto pointCloudTransform = pointCloudEntity && pointCloudEntity.hasComponent<Pale::TransformComponent>()
                    ? pointCloudEntity.getComponent<Pale::TransformComponent>().getTransform() : glm::mat4(1.f);
                if (gizmosEnabled && hasFootprint) {
                    const auto& geometry = *editableSurfel->pointGeometry;
                    const auto i = editableSurfel->localIndex;
                    const auto footprint = surfelFootprint(pointCloudTransform, geometry.positions[i], geometry.quat[i], geometry.scales[i]);
                    viewer::drawSurfelOutline(*overlay, displayedCamera, imageMin, imageSize, footprint);
                }
                drawViewportToolRail(imageCanvasMin);
                viewer::drawViewportLabel(*overlay, imageCanvasMin,
                    calibrated ? displayedCamera.name : displayedCamera.orthographic ? "User orthographic" : "User perspective");
                if(overlayMatchesScene)refreshLightMarkerMetadata();
                const auto hoveredLightMarker=drawDisplayedLightMarkers(displayedCamera,imageMin,imageSize,
                    imageHovered&&!navigationInputCaptured&&!navigationMouse&&overlayMatchesScene&&displayedRevision==sceneRevision,
                    sceneSelectionKind,viewportSurfel,selectedLightIndex);

                std::optional<int> transportMarkerPick;
                if (viewImageMode == ViewImageMode::TransportScore && transportXray && !transportScores.empty()) {
                    auto* draw = ImGui::GetWindowDrawList();
                    draw->PushClipRect(imageMin, ImVec2(imageMin.x + imageSize.x, imageMin.y + imageSize.y), true);
                    const auto mouse = ImGui::GetMousePos();
                    float nearest = 36.0f;
                    std::size_t shown = 0;
                    for (const auto& marker : transportMarkers) {
                        if (marker.primitive >= transportScores.size() || transportScores[marker.primitive] >= transportThreshold) continue;
                        const auto projected = viewer::projectViewportPoint(displayedCamera, marker.center,
                            {imageMin.x, imageMin.y}, {imageSize.x, imageSize.y});
                        if (!projected) continue;
                        if (++shown > 20000) break;
                        const ImVec2 screen(projected->x, projected->y);
                        draw->AddCircleFilled(screen, 2.5f, IM_COL32(255, 45, 140, 200));
                        if (marker.editableIndex >= 0 && marker.editableIndex == selectedSurfelEditorIndex)
                            draw->AddCircle(screen, 6.0f, IM_COL32(255, 255, 255, 255), 12, 2.0f);
                        const float distance = (screen.x - mouse.x) * (screen.x - mouse.x) + (screen.y - mouse.y) * (screen.y - mouse.y);
                        if (imageHovered && !navigationMouse && marker.editableIndex >= 0 && distance < nearest) { nearest = distance; transportMarkerPick = marker.editableIndex; }
                    }
                    draw->PopClipRect();
                }
                const bool contextInput = drawViewportActions(displayedCamera,imageMin,imageSize,displayedOrbit.target,
                    imageHovered && !navigationInputCaptured && !navigationMouse, hoveredLightMarker.has_value(),
                    overlayMatchesScene && displayedRevision == sceneRevision,
                    viewportSurfel, selectedSceneCameraIndex, settings.meshDisplay, transportMarkerPick);
                const bool lightMarkerInput = (hoveredLightMarker || pressedLightMarker) && !ImGuizmo::IsUsingAny();
                ImGuizmo::Enable(!lightMarkerInput&&!navigationMouse&&!ImGui::GetTopMostPopupModal());
                bool viewportGizmoHovered = false;
                bool viewportGizmoUsing = false;
                const int firstHandleIndex=ImGui::GetWindowDrawList()->IdxBuffer.Size;
                if(overlayMatchesScene) {
                const bool meshGizmo = meshVisible(selectedMesh) && showMeshGizmo;
                const bool lightGizmo = sceneSelectionKind == viewer::SceneItemKind::Emitter && showLightGizmo &&
                                        meshVisible(selectedLight) && selectedSurfelEditorIndex < 0;
                if (viewImageMode != ViewImageMode::AdjointDerivative && gizmosEnabled && viewportTool != 0 &&
                    !navigationInputCaptured && (meshGizmo || lightGizmo)) {
                    auto& transform = (meshGizmo ? selectedMesh : selectedLight).getComponent<Pale::TransformComponent>();
                    const glm::vec3 localCenter = lightGizmo && lightLocalCenters.size() == areaLights.size()
                        ? lightLocalCenters[static_cast<std::size_t>(selectedLightIndex)] : glm::vec3(0);
                    glm::mat4 objectTransform = glm::translate(transform.getTransform(), localCenter);
                    glm::mat4 view = syclMatrixToGlm(displayedCamera.view);
                    glm::mat4 projection = syclMatrixToGlm(displayedCamera.proj);

                    ImGuizmo::SetOrthographic(displayedCamera.orthographic != 0u);
                    ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
                    ImGuizmo::SetRect(imageMin.x, imageMin.y, imageSize.x, imageSize.y);
                    ImGuizmo::PushID(meshGizmo ? "mesh-gizmo" : "area-light-gizmo");
                    if (ImGuizmo::Manipulate(
                            glm::value_ptr(view),
                            glm::value_ptr(projection),
                            objectGizmoOperation,
                            objectGizmoOperation == ImGuizmo::SCALE ? ImGuizmo::LOCAL : objectGizmoMode,
                            glm::value_ptr(objectTransform))) {
                        if (meshGizmo) recordPose(selectedMesh, gizmoGesture);
                        else recordLight(selectedLight, gizmoGesture);
                        transform.setTransform(glm::translate(objectTransform, -localCenter));
                        if (meshGizmo) {
                            transform.scale = glm::max(transform.scale, glm::vec3(.001f));
                            requestSceneRebuild(selectedTreeEntity);
                        } else requestSceneRebuild();
                    }
                    viewportGizmoHovered = viewportGizmoHovered || ImGuizmo::IsOver();
                    viewportGizmoUsing = viewportGizmoUsing || ImGuizmo::IsUsing() || ImGuizmo::IsUsingAny();
                    ImGuizmo::PopID();
                }

                    if (hasFootprint && gizmosEnabled && viewportTool != 0 && !navigationInputCaptured && showSurfelGizmo) {
                        auto& geometry = *editableSurfel->pointGeometry;
                        const auto i = editableSurfel->localIndex;
                        glm::mat4 local = glm::translate(glm::mat4(1.f), geometry.positions[i]) *
                            glm::mat4_cast(normalizeQuaternionOrIdentity(geometry.quat[i]));
                        if (surfelGizmoOperation == kSurfelScale)
                            local = glm::scale(local, glm::vec3(geometry.scales[i], 1.f));
                        glm::mat4 world = pointCloudTransform * local;
                        const auto view = syclMatrixToGlm(displayedCamera.view);
                        const auto projection = syclMatrixToGlm(displayedCamera.proj);

                        ImGuizmo::SetOrthographic(displayedCamera.orthographic != 0u);
                        ImGuizmo::SetDrawlist(overlay);
                        ImGuizmo::SetRect(imageMin.x, imageMin.y, imageSize.x, imageSize.y);
                        ImGuizmo::PushID("surfel-gizmo");
                        if (ImGuizmo::Manipulate(glm::value_ptr(view), glm::value_ptr(projection), surfelGizmoOperation,
                                surfelGizmoOperation == kSurfelScale ? ImGuizmo::LOCAL : surfelGizmoMode, glm::value_ptr(world))) {
                            local = glm::inverse(pointCloudTransform) * world;
                            const auto range = emitterHierarchy.editRange(geometry, viewportSurfel, i);
                            recordSurfels("Transform surfels", cloud, geometry, range, gizmoGesture);
                            if (surfelGizmoOperation == kSurfelScale) {
                                viewer::resizeSurfels(geometry, range, i, gizmoEllipseRadii(local));
                                surfelEditorStatus = "Scaled ";
                            } else if (surfelGizmoOperation == ImGuizmo::ROTATE) {
                                viewer::rotateSurfels(geometry, range, i, extractRotationQuaternion(local));
                                surfelEditorStatus = "Rotated ";
                            } else {
                                viewer::moveSurfels(geometry, range, i, glm::vec3(local[3]));
                                surfelEditorStatus = "Moved ";
                            }
                            surfelEditorStatus += range.count > 1 ? std::to_string(range.count) + " linked surfels"
                                : "surfel " + std::to_string(viewportSurfel);
                            requestSceneRebuild();
                        }
                        viewportGizmoHovered = viewportGizmoHovered || ImGuizmo::IsOver();
                        viewportGizmoUsing = viewportGizmoUsing || ImGuizmo::IsUsing() || ImGuizmo::IsUsingAny();
                        ImGuizmo::PopID();
                    }

                } else if(gizmosEnabled&&viewportTool!=0) {
                    displayedSelectedHandles.draw(*ImGui::GetWindowDrawList(),imageMin,imageSize);
                    viewportGizmoHovered=displayedSelectedHandles.contains(io.MousePos,imageMin,imageSize);
                }
                if(overlayMatchesScene)displayedSelectedHandles.capture(*ImGui::GetWindowDrawList(),firstHandleIndex,imageMin,imageSize);
                ImGuizmo::Enable(!ImGui::GetTopMostPopupModal());

                if (viewportGizmoUsing ||
                    (viewportGizmoHovered &&
                     (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
                      ImGui::IsMouseClicked(ImGuiMouseButton_Middle) ||
                      ImGui::IsMouseClicked(ImGuiMouseButton_Right)))) {
                    viewportGizmoMouseCapture = true;
                }

                const bool viewportCameraInputBlocked =
                    layout.referenceActive || contextInput || previewNoticeHovered || navigationInputCaptured || navigationMouse || toolsHovered || viewportGizmoUsing ||
                    (!lightMarkerInput && (viewportGizmoHovered || viewportGizmoMouseCapture));
                if (viewImageMode == ViewImageMode::AdjointDerivative && viewerAdjointImageValid &&
                    imageHovered && !viewportCameraInputBlocked && !lightMarkerInput) {
                    const auto mouse = ImGui::GetMousePos();
                    const int x = static_cast<int>((mouse.x - imageMin.x) * texture.width / imageSize.x);
                    const int y = static_cast<int>((mouse.y - imageMin.y) * texture.height / imageSize.y);
                    if (x >= 0 && x < int(texture.width) && y >= 0 && y < int(texture.height)) {
                        const float g = viewerAdjointImage[static_cast<std::size_t>(y) * texture.width + x];
                        ImGui::SetTooltip("Pixel (%d, %d)\nd(R+G+B) / d(%s) = %+.7g",
                                          x, y, adjointProperties[viewerAdjointProperty], g);
                    }
                }
                const ImVec2 imageMax{imageMin.x + imageSize.x, imageMin.y + imageSize.y};
                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    pressedLightMarker = !viewportCameraInputBlocked ? hoveredLightMarker : std::nullopt;
                    viewportPickArmed = !useSelectionMap() && imageHovered && !viewportCameraInputBlocked && !pressedLightMarker;
                }
                if (pressedLightMarker && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                    if (hoveredLightMarker == pressedLightMarker && !navigationInputCaptured &&
                        io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < io.MouseDragThreshold * io.MouseDragThreshold) {
                        if (pressedLightMarker->areaIndex >= 0) {
                            selectedLightIndex = pressedLightMarker->areaIndex;
                            if (std::size_t(selectedLightIndex) < areaLights.size()) selectedTreeEntity = entityName(areaLights[selectedLightIndex]);
                            selectedSurfelEditorIndex = -1;
                            openLightControls = true;
                        } else {
                            selectedSurfelEditorIndex = pressedLightMarker->surfelIndex;
                            surfelEditorStatus = "Selected surfel light " + std::to_string(selectedSurfelEditorIndex);
                            openLightControls = true;
                        }
                    }
                }
                if (viewportPickArmed && ImGui::IsMouseDragging(ImGuiMouseButton_Left, io.MouseDragThreshold)) {
                    viewportPickArmed = false;
                }
                if (viewportPickArmed && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                    const bool releaseInsideImage = ImGui::IsMouseHoveringRect(imageMin, imageMax, false);
                    if (!useSelectionMap() && releaseInsideImage && !viewportCameraInputBlocked && displayedRenderWidth > 0u && displayedRenderHeight > 0u) {
                        const ImVec2 mouse = ImGui::GetMousePos();
                        const auto pickRay = viewer::makePickRay(
                            displayedCamera, {mouse.x, mouse.y},
                            {imageMin.x, imageMin.y}, {imageSize.x, imageSize.y});
                        const auto hit = !transportMarkerPick && pickRay ? pickEditableSurfel(scene, assetAccessor, *pickRay) : std::nullopt;
                        const auto pickedSurfelIndex = hit ? std::optional{hit->surfelIndex} : transportMarkerPick;
                        if (pickedSurfelIndex) {
                            selectedSurfelEditorIndex = *pickedSurfelIndex;
                            surfelEditorStatus = "Picked surfel " + std::to_string(selectedSurfelEditorIndex);
                            openLightControls = std::binary_search(sceneTreeEmitterIndices.begin(), sceneTreeEmitterIndices.end(),
                                static_cast<std::size_t>(selectedSurfelEditorIndex));
                            openSurfelControls = !openLightControls;
                        } else {
                            deselectSurfel();
                        }
                    }
                    viewportPickArmed = false;
                }
                if ((imageHovered || (calibrated && cameraCanvasHovered)) && !viewportCameraInputBlocked && !hoveredLightMarker && !pressedLightMarker && !ImGui::GetTopMostPopupModal()) {
                    const bool orbitDragging = ImGui::IsMouseDragging(ImGuiMouseButton_Left);
                    const bool panDragging =
                        ImGui::IsMouseDragging(ImGuiMouseButton_Middle) ||
                        ImGui::IsMouseDragging(ImGuiMouseButton_Right);
                    const bool mouseMoved = io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f;
                    const float wheel = navigationWheel();
                    if(calibrated && cameraSource == CameraSource::SceneXml && !orbitDragging) {
                        navigateCameraImage(layout, panDragging, wheel);
                    } else if (calibrated || cameraSource == CameraSource::Viewport) {
                        if (calibrated && cameraSource == CameraSource::SceneXml) {
                            orbit = makeOrbitCameraFromSceneCamera(displayedCamera, displayedBounds, orbit);
                            cameraSource = CameraSource::Viewport;
                            renderRequested = true;
                        }
                        if (orbitDragging || panDragging || wheel != 0.f) interactionPreview.record(PreviewEdit::Camera);
                        if (orbitDragging && mouseMoved) {
                            orbit.orbit(io.MouseDelta);
                            cameraDirty = true;
                        }
                        if (panDragging && mouseMoved) {
                            orbit.pan(io.MouseDelta);
                            cameraDirty = true;
                        }
                        if (wheel != 0.f) {
                            orbit.zoom(wheel);
                            cameraDirty = true;
                        }
                    }
                }
                if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) pressedLightMarker.reset();
                ImGui::PopClipRect();viewer::finishViewportCanvas(fullCanvas);
            } else if(!kernelStatus.empty()) {
                drawViewportToolRail(viewportCanvas.min);
                viewer::finishViewportCanvas(fullCanvas);
            } else if (starterPreview.id && currentPointCloudPath == startupPointCloudPath && !training.hasRun()) {
                drawStarterPreview(viewportCanvas);
                viewer::finishViewportCanvas(fullCanvas);
            } else if (previewWork.busy()) {
                viewer::finishViewportCanvas(fullCanvas);
            } else {
                ImGui::TextWrapped("%s", training.openedReconstruction?"Loading saved reconstruction...":modelReadOnly() ? "Waiting for the launched training run to publish a scene. See Run monitor for initialization or errors." : "No preview yet");
                viewer::finishViewportCanvas(fullCanvas);
            }
            navigationGizmo.draw(*ImGui::GetWindowDrawList(), viewportBackgroundColor);
            if (viewImageMode == ViewImageMode::AdjointDerivative && !viewerAdjointImageValid &&
                !renderRequested && kernelStatus.empty())
                drawAdjointKernelStatus(viewportCanvas, viewerAdjointStatus);
            else
                drawAdjointKernelStatus(viewportCanvas,kernelStatus);
            drawViewportActivity(viewportCanvas);
            drawViewportStatus(false, layout.reference != nullptr);
            ImGui::End();

            const bool sceneEditActive = inspectorEditActive || ImGuizmo::IsUsingAny();
            if (!ImGui::IsAnyItemActive() && !ImGuizmo::IsUsingAny()) history.finishGesture();
            if(snapshotEditPending && !sceneEditActive) {
                snapshotEditPending=false;
                // Keep the live objects and their original XML bookkeeping.
                // Reloading the just-saved file would detach the first undo step
                // and discard in-memory attributes not represented in PLY.
                if (saveWorkingSnapshot()) {
                    currentPointCloudPath = workingDirectory / "points.ply";
                    copyPathToBuffer(currentPointCloudPath, pointCloudPathBuffer);
                    plyBrowserDirectory = workingDirectory;
                    loadedTrainingSceneRun.clear();
                    cameraDirty = renderRequested = true;
                }
            }
            if (sceneRebuildPending) {
                // In-flight batches hold a shared snapshot of the transform arrays.
                const bool transformOnly = !meshTransformPending.empty();
                if (transformOnly && !inspectorEditActive && !previewWork.busy() && updateMeshTransform())
                    rebuildSceneGpu(nullptr, true);
                else if (!sceneEditActive && (!transformOnly || !previewWork.busy()))
                    rebuildSceneGpu();
            }
            training.drawProgress(showTrainingProgress, optimizationFolderAnchor, bool(gltf.beforeTrainingMesh));
            viewerConsole->draw(showConsole);
            training.drawReconstructionBrowser();
            drawSurfelChecks();
            if (!closeAfterReconstruction) launchMeshExport(false);

            const bool previousGpuCounterProfilingEnabled = gpuCounterProfilingEnabled;
            const bool profilingSettingsChanged = drawProfilingWindow(
                training,
                showProfilingWindow,
                timerProfilingEnabled,
                gpuCounterProfilingEnabled,
                lastRenderMs,
                renderFrameTimeHistory,
                displayedRenderWidth,
                displayedRenderHeight,
                sceneGpu,
                lastProfilingCounters,
                lastTimerRecords);
            if (profilingSettingsChanged) {
                if (previousGpuCounterProfilingEnabled != gpuCounterProfilingEnabled) {
                    tracerDirty = true;
                }
                renderRequested = true;
            }

            if (navigationInputCaptured) {
                ImGui::EndDisabled();
            }
            if (std::memcmp(settingsBeforeUi.data(), &settings, sizeof(settings)) != 0) {
                targetLossDirty = true;
                transportDirty = true;
                if (viewImageMode == ViewImageMode::TransportScore) renderRequested = true;
                if (viewImageMode == ViewImageMode::TargetLoss) renderRequested = true;
            }
            training.drawStopDialog();
            presentFrame();
            if (showImageInspector) continue;
            if (!previewWork.busy() && !closeAfterReconstruction && orbitVideoRequested && !glfwWindowShouldClose(window)) {
                startOrbitVideo();
                if (previewWork.busy()) continue;
            }
            if(!closeAfterReconstruction && !glfwWindowShouldClose(window)) {
                const auto now=viewer::PreviewRecovery::Clock::now();
                // Queue a retry or the full-quality preview once the current batch finishes.
                if (!previewWork.busy() &&
                    (previewRecovery.retryDue(now) || (lastPreviewInteractive && !interactionPreview.active(now)))) {
                    renderRequested = true;
                }
                const auto shortcut = std::exchange(viewportCheckpointShortcut, std::nullopt);
                if (shortcut && !training.checkpointSelection && !training.checkpointNavigation) {
                    const int direction = *shortcut;
                    if (direction == 0 && training.hasRun() && training.view == viewer::TrainingView::SceneFiles && optimizationFolderAnchor.active())
                        refreshLatestOptimizationPointCloud(optimizationFolderAnchor);
                    else if (useFileShortcuts() && (direction == viewer::kFirstSavedCheckpoint || direction == viewer::kLatestSavedCheckpoint))
                        jumpToOptimizationSnapshotBoundary(direction == viewer::kLatestSavedCheckpoint);
                    else if (direction != 0 && direction != kResetToOutput && useFileShortcuts())
                        stepLatestOptimizationSnapshot(direction, kSnapshotIterationStep);
                    else
                        training.checkpointNavigation = direction;
                }
                if(training.checkpointNavigation||training.checkpointSelection)navigateCheckpoints();
                // Render each accepted scene before accepting another live
                // generation, even if training publishes faster than we draw.
                if (!previewWork.busy() && training.datasetLoadRequest && !holdPreviewForInspector) loadRequestedDataset();
                if(!previewWork.busy()&&viewer::canPollTrainingScene(sceneUploadPending,training.loadedGeneration)&&!holdPreviewForInspector&&previewRecovery.dispatchAllowed(now))pollTrainingScene();
                const bool freshPreview = (autoRender && cameraDirty) || renderRequested;
                const bool moreSamples = settings.meshDisplay == Pale::pbr::Display::Rendered &&
                    !cameraDirty && !lastPreviewInteractive && viewImageMode == ViewImageMode::Rendered &&
                    Pale::usesForwardPaths(settings.integratorKind) && accumulatedPathSamples > 0 &&
                    accumulatedPathSamples < settings.pathSamples;
                const bool denoiseDue = !previewWork.busy() && !freshPreview && !cameraDirty && !interactionPreview.active(now) &&
                    viewportDenoise && denoiseError.empty() && displayedPathGeneration &&
                    displayedPathGeneration == pathGeneration && viewImageMode == ViewImageMode::Rendered &&
                    Pale::usesForwardPaths(settings.integratorKind) &&
                    viewer::viewportDenoiseDue(accumulatedPathSamples, settings.pathSamples, denoiseStartSample,
                        filtered.generation == pathGeneration ? filtered.samples : 0, now - lastDenoise);
                const bool liveRender = settings.meshDisplay == Pale::pbr::Display::Rendered &&
                    viewImageMode == ViewImageMode::Rendered && Pale::usesForwardPaths(settings.integratorKind) &&
                    !settings.sharedHeightEnabled && !runAdjointEveryRender && !runAdjointNextRender &&
                    (!buildProducts.points.empty() || !buildProducts.triangles.empty());
                const bool holdForPreview = holdPreviewForInspector &&
                    (!(liveRender || denoiseDue) || inspectorEditActive || inspectorInput.pending() || inspectorHandoffFrames > 0);
                if(!holdForPreview&&!sceneRebuildPending&&!snapshotEditPending&&!previewWork.busy() &&
                   previewRecovery.dispatchAllowed(now) && (!modelReadOnly() || training.loadedGeneration!=0 || training.stopRequested) &&
                   (freshPreview || moreSamples || denoiseDue)) {
                    if (denoiseDue) {
                        startViewportDenoise();
                        continue;
                    }
                    const bool moving = interactionPreview.active(now);
                    continuePathPreview = !freshPreview;
                    const bool keepFilteredDisplay = moreSamples && continuePathPreview && !moving && viewportDenoise &&
                        denoiseError.empty() && filtered.generation == pathGeneration && filtered.samples > 0;
                    if (liveRender) {
                        startViewportPathBatch(freshPreview, moving, keepFilteredDisplay);
                        continue;
                    }
                    startEnginePreviewJob([&, keepFilteredDisplay, display = makeDisplayTransform(viewImageMode)] {
                        renderNow(keepFilteredDisplay, display);
                    }, [&, keepFilteredDisplay] {
                        if (queuedSceneSource == viewer::TrainingView::Frozen && !sceneMatchesDisplayedPreview()) {
                            previewPublication.finish(false, restorePublishedPreview);
                            renderRequested = true;
                            return;
                        }
                        if (keepFilteredDisplay || busyEngineInspector->edits.requestsRender()) {
                            previewPublication.finish(false, restorePublishedPreview);
                            previewRecovery.succeeded();
                            return;
                        }
                        publishRenderedPreview(interactivePreview, true);
                    }, viewer::renderPreviewActivity);
                }
            }
        }
        meshExport.shutdown();
        cancelOrbitVideo.store(true);
        glfwHideWindow(window);
        if (previewWatchdog.longRunning()) recordLongPreview("preview_closing", "Viewer closing during preview");
        try {previewWork.finish();}catch(const std::exception& error) {Pale::Log::PA_WARN("Preview shutdown: {}",error.what());}
        reclaimViewportWork();
        // The first checkpoint edit creates the copy. Flush subsequent edits after the worker releases the scene.
        if (workspaceEdited && training.editingSnapshot() && !saveWorkingSnapshot())
            Pale::Log::PA_ERROR("Could not save checkpoint edits on close: {}", training.message);

        Pale::Log::PA_INFO("Viewer event loop ended; releasing renderer resources");
        if (hasSensor) {
            destroySensor(queue, sensor);
        }
        Pale::SceneUpload::freeBuffers(sceneGpu, queue);
        if (deviceProfilingCounters != nullptr) {
            sycl::free(deviceProfilingCounters, queue);
            deviceProfilingCounters = nullptr;
        }
        Pale::freeGradientsForScene(queue, viewerAdjointGradients);
        Pale::freeDebugImagesForScene(queue, &viewerAdjointDebugImages, 1u);
        starterPreview.destroy();
        imageInspector.destroy();
        datasetReference.destroy();
        meshOutline.destroy();
        texture.destroy();

        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 0;
    } catch (const std::exception& exception) {
        spdlog::critical("{}", exception.what());
        return 1;
    }
}
