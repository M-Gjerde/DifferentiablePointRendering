#pragma once
#include "TrainingSession.h"
#include "ResponsiveWork.h"
#include "AdjointQuality.h"
#include "OptimizationSnapshots.h"
#include "MeshPaths.h"
#include "DatasetLibrary.h"
#include "DatasetBrowser.h"
#include "WorkspaceUi.h"
#include "TrainingLog.h"
#include "TrainingMetrics.h"
#include "ReconstructionBrowser.h"
#include "../../Pale/Renderer/SurfelLimits.h"
#include <imgui.h>
#include <yaml-cpp/yaml.h>
#include <charconv>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <iterator>
#include <sstream>
#include <string_view>
#include <utility>

namespace viewer {
    template<class Number> YAML::Node jsonNumber(Number value) {
        if (!std::isfinite(static_cast<double>(value))) throw std::runtime_error("JSON numbers must be finite");
        YAML::Node node(value); node.SetTag("tag:yaml.org,2002:float"); return node;
    }
    inline void writeJsonString(std::ostream& stream, const std::string& text) {
        constexpr char hex[] = "0123456789abcdef";
        stream << '"';
        for (unsigned char c : text) {
            if (c == '"' || c == '\\') stream << '\\' << c;
            else if (c < 0x20) stream << "\\u00" << hex[c >> 4] << hex[c & 15];
            else stream << c;
        }
        stream << '"';
    }
    inline void writeJsonValue(std::ostream& stream, const YAML::Node& node) {
        if (!node || node.IsNull()) { stream << "null"; return; }
        if (node.IsScalar()) {
            const auto& value = node.Scalar();
            // YAML nodes erase the C++ scalar type. Mark generated values
            // explicitly; parsed JSON scalars carry the implicit '?' tag.
            if (node.Tag() == "tag:yaml.org,2002:bool") {
                stream << (node.as<bool>() ? "true" : "false"); return;
            }
            if (node.Tag() == "tag:yaml.org,2002:float" || node.Tag() == "?") {
                if (value == "true" || value == "false") { stream << value; return; }
                char* end = nullptr;
                const double number = std::strtod(value.c_str(), &end);
                if (!value.empty() && end == value.c_str() + value.size() && std::isfinite(number)) {
                    stream << value; return;
                }
            }
            writeJsonString(stream, value); return;
        }
        bool first = true;
        stream << (node.IsMap() ? '{' : '[');
        if (node.IsMap()) for (const auto& entry : node) {
            if (!first) stream << ','; first = false;
            writeJsonString(stream, entry.first.as<std::string>()); stream << ':';
            writeJsonValue(stream, entry.second);
        }
        else for (const auto& entry : node) {
            if (!first) stream << ','; first = false; writeJsonValue(stream, entry);
        }
        stream << (node.IsMap() ? '}' : ']');
    }
    inline void writeJsonAtomic(const std::filesystem::path& path, const YAML::Node& node) {
        std::filesystem::create_directories(path.parent_path());
        const auto temporary = path.string() + ".tmp";
        { std::ofstream file(temporary); writeJsonValue(file, node); file.close();
          if (!file) throw std::runtime_error("Cannot write " + temporary); }
        std::filesystem::rename(temporary, path);
    }
    inline YAML::Node readJson(const std::filesystem::path& path) {
        try { return YAML::LoadFile(path.string()); } catch (...) { return {}; }
    }
    inline std::string tailText(const std::filesystem::path& path, std::size_t limit = 12000) {
        std::ifstream file(path, std::ios::binary);
        if (!file) return {};
        file.seekg(0, std::ios::end); const auto size = file.tellg();
        file.seekg(size > static_cast<std::streamoff>(limit) ? size - static_cast<std::streamoff>(limit) : std::streampos(0));
        return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    }
    inline constexpr std::array<const char*, 11> trainingParameterNames{
        "learning_rate_position", "learning_rate_rotation", "learning_rate_scale", "learning_rate_albedo",
        "learning_rate_opacity", "learning_rate_beta", "learning_rate_emission", "alpha_loss_weight", "depth_distort_weight",
        "normal_consistency_weight", "intra_slab_depth_weight"};
    inline constexpr std::array<const char*, 11> trainingParameterLabels{
        "Position LR", "Rotation LR", "Scale LR", "Albedo LR", "Opacity LR", "Beta LR", "Emission LR",
        "Alpha weight", "Depth distortion weight", "Normal consistency weight", "Slab weight"};
    enum class TrainingView { Live, Frozen, Saved, History, Snapshot, Initializer, SceneFiles };
    enum class TrainingLaunch { Primary, New, Emitter };
    struct DatasetLoadRequest {
        std::filesystem::path directory, points;
        bool camerasOnly;
    };
    inline std::string trainingNumber(double value) {
        char buffer[32];
        const auto result = std::to_chars(std::begin(buffer), std::end(buffer), value);
        return {buffer, result.ptr};
    }
    inline std::optional<double> trainingParameterValue(const char* text) {
        char* end = nullptr;
        const double value = std::strtod(text, &end);
        if (end == text || *end || !std::isfinite(value) || value < 0.0) return std::nullopt;
        return value;
    }
    inline void trainingParameterRow(const char* label) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(label);
        ImGui::TableNextColumn();
        ImGui::SetNextItemWidth(-1);
    }

    struct DensificationControls {
        enum class Preset { PythonDefaults, ObjectLevel, SceneLevel };
        inline static constexpr std::array labels{"Python defaults", "Object level", "Scene level"};
        inline static constexpr std::array keys{"python", "object", "scene"};

        struct Settings {
            int interval = 200;
            int start = 0;
            double splitFactor = 1.6;
            double maxNewFraction = 1.0;
            double gradientThreshold = 0.0004;
            bool delayedRefinement = false;
            double cloneScaleFraction = 0.0035;
            double cloneSecondViewRatio = 0.30;
            int cloneSecondViewStart = 4000;
            bool useCloning = true;

            bool operator==(const Settings&) const = default;
        };

        static Settings presetSettings(Preset value) {
            Settings result;
            if (value == Preset::SceneLevel) result.interval = 1000;
            return result;
        }

        Preset preset = Preset::PythonDefaults;
        Settings settings;
        std::array<Settings, 2> profiles{
            presetSettings(Preset::ObjectLevel), presetSettings(Preset::SceneLevel)};

        bool selectPreset(Preset value) {
            if (value == preset) return false;
            preset = value;
            settings = value == Preset::PythonDefaults ? Settings{} : profiles[profileIndex(value)];
            return true;
        }

        static std::size_t profileIndex(Preset value) {
            return static_cast<std::size_t>(value) - 1;
        }

        [[nodiscard]] static const char* validationError(const Settings& settings) {
            if (settings.interval < 0 || settings.start < 0)
                return "Densification interval and start must be non-negative";
            if (!std::isfinite(settings.splitFactor) || settings.splitFactor < 1.0)
                return "Split scale factor must be finite and at least 1";
            if (!std::isfinite(settings.maxNewFraction) || settings.maxNewFraction < 0.0 ||
                settings.maxNewFraction > 1.0)
                return "Max new fraction must be between 0 and 1";
            if (!std::isfinite(settings.gradientThreshold) || settings.gradientThreshold < 0.0)
                return "Position threshold must be finite and non-negative";
            if (!std::isfinite(settings.cloneScaleFraction) || settings.cloneScaleFraction <= 0.0)
                return "Clone scale fraction must be finite and positive";
            if (!std::isfinite(settings.cloneSecondViewRatio) || settings.cloneSecondViewRatio < 0.0 ||
                settings.cloneSecondViewRatio > 1.0)
                return "Clone second-view ratio must be between 0 and 1";
            if (settings.cloneSecondViewStart < 0)
                return "Clone second-view start must be non-negative";
            return nullptr;
        }

        bool rememberCurrentProfile() {
            if (preset == Preset::PythonDefaults || validationError(settings)) return false;
            auto& profile = profiles[profileIndex(preset)];
            if (profile == settings) return false;
            profile = settings;
            return true;
        }

        void appendArguments(std::vector<std::string>& args) const {
            if (preset == Preset::PythonDefaults) return;
            if (const auto* error = validationError(settings)) throw std::runtime_error(error);
            args.insert(args.end(), {
                "--densification-interval", std::to_string(settings.interval),
                "--densify-after", std::to_string(settings.start),
                "--densification-split-scale-factor", trainingNumber(settings.splitFactor),
                "--densification-max-new-fraction", trainingNumber(settings.maxNewFraction),
                "--densification-grad-abs-min", trainingNumber(settings.gradientThreshold),
                "--densification-grad-abs-min-final", trainingNumber(settings.gradientThreshold),
                settings.delayedRefinement ? "--densification-delayed-refinement" : "--no-densification-delayed-refinement",
                "--densification-clone-second-view-ratio", trainingNumber(settings.cloneSecondViewRatio),
                "--densification-clone-second-view-start-iteration", std::to_string(settings.cloneSecondViewStart),
                settings.useCloning ? "--densification-use-cloning" : "--no-densification-use-cloning"
            });
            if (!settings.delayedRefinement)
                args.insert(args.end(), {"--densification-clone-scale-fraction", trainingNumber(settings.cloneScaleFraction)});
        }

        [[nodiscard]] static YAML::Node saveProfile(const Settings& settings) {
            YAML::Node saved;
            saved["interval"] = jsonNumber(settings.interval);
            saved["start"] = jsonNumber(settings.start);
            saved["split_factor"] = jsonNumber(settings.splitFactor);
            saved["max_new_fraction"] = jsonNumber(settings.maxNewFraction);
            saved["gradient_threshold"] = jsonNumber(settings.gradientThreshold);
            saved["delayed_refinement"] = settings.delayedRefinement;
            saved["delayed_refinement"].SetTag("?");
            saved["clone_scale_fraction"] = jsonNumber(settings.cloneScaleFraction);
            saved["clone_second_view_ratio"] = jsonNumber(settings.cloneSecondViewRatio);
            saved["clone_second_view_start"] = jsonNumber(settings.cloneSecondViewStart);
            saved["use_cloning"] = settings.useCloning;
            saved["use_cloning"].SetTag("?");
            return saved;
        }

        [[nodiscard]] YAML::Node preferences() const {
            YAML::Node saved;
            saved["preset"] = keys[static_cast<std::size_t>(preset)];
            for (std::size_t i = 1; i < keys.size(); ++i)
                saved["profiles"][keys[i]] = saveProfile(profiles[i - 1]);
            return saved;
        }

        [[nodiscard]] static Settings loadProfile(const YAML::Node& saved, Preset value,
                                                  bool legacy = false) {
            const Settings defaults = presetSettings(value);
            if (!saved || !saved.IsMap()) return defaults;
            Settings settings = defaults;
            settings.interval = saved["interval"].as<int>(settings.interval);
            settings.start = saved["start"].as<int>(settings.start);
            settings.splitFactor = saved["split_factor"].as<double>(settings.splitFactor);
            settings.maxNewFraction = saved["max_new_fraction"].as<double>(settings.maxNewFraction);
            settings.gradientThreshold = saved["gradient_threshold"].as<double>(settings.gradientThreshold);
            settings.delayedRefinement = saved["delayed_refinement"].as<bool>(settings.delayedRefinement);
            settings.cloneScaleFraction = saved["clone_scale_fraction"].as<double>(settings.cloneScaleFraction);
            settings.cloneSecondViewRatio = saved["clone_second_view_ratio"].as<double>(settings.cloneSecondViewRatio);
            settings.cloneSecondViewStart = saved["clone_second_view_start"].as<int>(settings.cloneSecondViewStart);
            settings.useCloning = saved["use_cloning"].as<bool>(settings.useCloning);
            // Older builds saved the full active profile, including the old Scene level defaults.
            if (legacy && value == Preset::SceneLevel) {
                if (settings.splitFactor == 1.1) settings.splitFactor = defaults.splitFactor;
                if (settings.maxNewFraction == 0.2) settings.maxNewFraction = defaults.maxNewFraction;
            }
            return validationError(settings) ? defaults : settings;
        }

        void restore(const YAML::Node& saved) {
            if (!saved || !saved.IsMap()) return;
            const auto key = saved["preset"].as<std::string>("");
            const auto storedProfiles = saved["profiles"];
            const bool hasProfiles = storedProfiles && storedProfiles.IsMap();
            preset = Preset::PythonDefaults;
            for (std::size_t i = 1; i < keys.size(); ++i) {
                const auto value = static_cast<Preset>(i);
                if (key == keys[i]) preset = value;
                const auto profile = hasProfiles ? storedProfiles[keys[i]] : (key == keys[i] ? saved : YAML::Node{});
                profiles[i - 1] = loadProfile(profile, value, !hasProfiles);
            }
            settings = preset == Preset::PythonDefaults ? Settings{} : profiles[profileIndex(preset)];
        }

        static void drawRecordedSettings(const YAML::Node& config, const char* title) {
            if (!config.IsMap() || !ui::section(title)) return;
            const bool delayed = reconstructionSetting(config, "densification_delayed_refinement").as<bool>(false);
            const std::array fields{
                std::pair{"Interval", "densification_interval"},
                std::pair{"Start iteration", "densify_after"},
                std::pair{"Split scale factor", "densification_split_scale_factor"},
                std::pair{"Max new fraction", "densification_max_new_fraction"},
                std::pair{"Position threshold", "densification_grad_abs_min"},
                std::pair{"Final threshold", "densification_grad_abs_min_final"},
                std::pair{"Clone small surfels", "densification_use_cloning"},
                std::pair{"Delayed refinement", "densification_delayed_refinement"},
                std::pair{"Min surfel area", "min_surfel_area"},
                std::pair{"Min split radius", "densification_scale_min"},
                std::pair{"Clone scale fraction", "densification_clone_scale_fraction"},
                std::pair{"Clone second-view ratio", "densification_clone_second_view_ratio"},
                std::pair{"Clone second-view start", "densification_clone_second_view_start_iteration"},
            };
            if (ImGui::BeginTable("RecordedDensification", 2, ImGuiTableFlags_SizingStretchProp)) {
                for (const auto& [label, key] : fields) {
                    trainingParameterRow(label);
                    const auto value = reconstructionSetting(config, key);
                    const std::string_view name = key;
                    if (delayed && (name == "min_surfel_area" || name == "densification_scale_min" ||
                                    name == "densification_clone_scale_fraction"))
                        ImGui::TextUnformatted("Scheduled");
                    else if (value.IsScalar()) ImGui::TextUnformatted(value.Scalar().c_str());
                    else ImGui::TextUnformatted("Unavailable");
                }
                ImGui::EndTable();
            }
        }

        bool draw(const YAML::Node& runConfig = {}, const char* recordedTitle = "Current run values") {
            if (!ui::section("Densification")) return false;
            bool selectionChanged = false;
            ImGui::TextUnformatted("Profile for new runs");
            const auto index = static_cast<std::size_t>(preset);
            std::string label = labels[index];
            if (settings != presetSettings(preset)) label += " (edited)";
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##DensificationPreset", label.c_str())) {
                for (std::size_t i = 0; i < labels.size(); ++i) {
                    if (ImGui::Selectable(labels[i], i == index))
                        selectionChanged = selectPreset(static_cast<Preset>(i));
                    if (i == index) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            if (preset == Preset::PythonDefaults)
                ImGui::TextWrapped("New runs use the selected YAML and Python defaults. Select a profile to edit values.");
            else ImGui::TextWrapped("Click a value to edit. Valid edits save and apply when you start a new run.");
            if (preset != Preset::PythonDefaults &&
                ImGui::BeginTable("DensificationSettings", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Parameter", ImGuiTableColumnFlags_WidthStretch, .57f);
                ImGui::TableSetupColumn("Edit value", ImGuiTableColumnFlags_WidthStretch, .43f);
                ImGui::TableHeadersRow();
                trainingParameterRow("Interval");
                ImGui::InputInt("##interval", &settings.interval, 0);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Iterations between updates. Zero disables densification.");
                trainingParameterRow("Start iteration");
                ImGui::InputInt("##start", &settings.start, 0);
                trainingParameterRow("Split scale factor");
                ImGui::InputDouble("##split", &settings.splitFactor, 0, 0, "%.7g");
                trainingParameterRow("Max new fraction");
                ImGui::InputDouble("##max_new", &settings.maxNewFraction, 0, 0, "%.7g");
                trainingParameterRow("Position threshold");
                ImGui::InputDouble("##threshold", &settings.gradientThreshold, 0, 0, "%.7g");
                trainingParameterRow("Clone small surfels");
                ImGui::Checkbox("##cloning", &settings.useCloning);
                trainingParameterRow("Delayed refinement");
                ImGui::Checkbox("##delayed_refinement", &settings.delayedRefinement);
                ImGui::SetItemTooltip("Use camera extent and focal length to lower the minimum split radius,\n"
                                      "pruning area, clone boundary and transport threshold over the middle third of training.");
                ImGui::BeginDisabled(!settings.useCloning);
                trainingParameterRow("Clone scale fraction");
                if (settings.delayedRefinement) ImGui::TextUnformatted("Scheduled");
                else ImGui::InputDouble("##clone_fraction", &settings.cloneScaleFraction, 0, 0, "%.7g");
                trainingParameterRow("Clone second-view ratio");
                ImGui::InputDouble("##clone_second_view_ratio", &settings.cloneSecondViewRatio, 0, 0, "%.3g");
                ImGui::SetItemTooltip("Minimum second-strongest camera score as a fraction of the strongest. Zero disables the requirement.");
                trainingParameterRow("Clone second-view start");
                ImGui::InputInt("##clone_second_view_start", &settings.cloneSecondViewStart, 0);
                ImGui::EndDisabled();
                ImGui::EndTable();
            }
            if (preset != Preset::PythonDefaults) {
                const auto defaults = presetSettings(preset);
                ImGui::BeginDisabled(settings == defaults);
                if (ImGui::Button("Reset profile")) settings = defaults;
                ImGui::EndDisabled();
                if (const auto* error = validationError(settings)) ImGui::TextWrapped("%s", error);
            }
            drawRecordedSettings(runConfig, recordedTitle);
            return rememberCurrentProfile() || selectionChanged;
        }
    };

    inline bool drawAdjointQuality(int& samples, bool fullDepth) {
        const auto* current = adjointQuality(samples, fullDepth);
        return ui::property("Adjoint quality", [&] {
            bool selected = false;
            if (ImGui::BeginCombo("##quality", current ? current->label : (samples ? "Custom" : "Inherited"))) {
                for (const auto& preset : kAdjointQualityPresets)
                    if (ImGui::Selectable(preset.label, &preset == current)) {
                        samples = preset.samples;
                        selected = true;
                    }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Match the forward bounce limit and set adjoint SPP independently.");
            return selected;
        });
    }

    // Training settings are independent of the Engine panel's viewport controls.
    struct TrainingTraversal {
        int layers = 0, hits = 0; // Zero inherits the selected configuration or checkpoint.
        bool applyOnContinue = false;

        void appendArguments(std::vector<std::string>& args, bool continuing) const {
            if (continuing && !applyOnContinue) return;
            if (layers < 0 || layers > static_cast<int>(Pale::kMaxSplatEventsPerRay) ||
                hits < 0 || hits > static_cast<int>(Pale::kMaxLocalSurfelHits))
                throw std::runtime_error("Training traversal limits exceed the renderer's supported range.");
            if (layers) args.insert(args.end(), {"--max-splat-events-per-ray", std::to_string(layers)});
            if (hits) args.insert(args.end(), {"--max-local-surfel-hits", std::to_string(hits)});
        }

        [[nodiscard]] YAML::Node preferences() const {
            YAML::Node saved;
            saved["max_splat_events_per_ray"] = jsonNumber(layers);
            saved["max_local_surfel_hits"] = jsonNumber(hits);
            return saved;
        }

        void restore(const YAML::Node& saved) {
            const auto limit = [&](const char* name, int maximum) {
                const int value = saved && saved.IsMap() ? saved[name].as<int>(0) : 0;
                return value > 0 && value <= maximum ? value : 0;
            };
            layers = limit("max_splat_events_per_ray", Pale::kMaxSplatEventsPerRay);
            hits = limit("max_local_surfel_hits", Pale::kMaxLocalSurfelHits);
            applyOnContinue = false;
        }

        bool draw(const YAML::Node& config, const char* recordedTitle, bool continuing) {
            if (!ui::section("Surfel traversal")) return false;
            const auto savedLayers = reconstructionRendererSetting(config, "max_splat_events_per_ray");
            const auto savedHits = reconstructionRendererSetting(config, "max_local_surfel_hits");
            if (savedLayers.IsScalar() && savedHits.IsScalar())
                ImGui::TextWrapped("%s   %s layers per ray, %s hits per layer", recordedTitle,
                                   savedLayers.Scalar().c_str(), savedHits.Scalar().c_str());
            if (continuing)
                ImGui::Checkbox("Apply traversal overrides on Continue", &applyOnContinue);
            ImGui::TextWrapped(continuing && applyOnContinue ?
                "Zero inherits the saved run on Continue." :
                "New runs only. Zero inherits the selected config.");
            const auto slider = [](const char* label, int& value, int maximum, const char* help) {
                return ui::property(label, [&] {
                    const bool changed = ImGui::SliderInt("##limit", &value, 0, maximum,
                        value ? "%d" : "Inherit", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::SetItemTooltip("%s\nMaximum %d. Higher limits can slow training.", help, maximum);
                    return changed;
                });
            };
            bool changed = slider("Surfel layers per ray", layers, Pale::kMaxSplatEventsPerRay,
                                  "Limit on layer visits per ray segment.");
            changed |= slider("Max local surfel hits", hits, Pale::kMaxLocalSurfelHits,
                              "Limit on surfels blended within one layer.");
            return changed;
        }
    };

    struct ReconstructionLighting {
        enum { Inherit, Direct, Hybrid, PathTracing };
        enum { DefaultMaterial, Lambertian, Ggx };
        enum { DefaultObjective, Linear, Target, Huber, RelativeHuber, RelativeL2 };
        enum { DefaultSnapshots, Both, Rendered, Denoised, Neither };
        enum { DefaultSwitch, Off, On };
        int integrator = Inherit, bsdf = DefaultMaterial;
        int trainingOrder = 0;
        int forwardBounces = 0, adjointBounces = -1; // Inherit Python. Adjoint 0 selects full PRB.
        int forwardSamples = 0, adjointSamples = 0; // Each zero independently inherits Python.
        int objective = DefaultObjective;
        std::array<char, 24> huberDelta{}, relativeAnchor{}, relativeFloor{}; // Empty inherits the configured threshold.
        int denoise = DefaultSwitch, denoiseAdjointSource = DefaultSwitch;
        int snapshots = DefaultSnapshots, linearExr = DefaultSwitch;
        std::array<char, 10> imageInterval{}; // Empty inherits save_interval.

        bool multiBounce() const { return integrator == Hybrid || integrator == PathTracing; }
        bool usesRelativeScale() const { return objective == RelativeHuber || objective == RelativeL2; }

        void appendArguments(std::vector<std::string>& args, const std::string& snapshotBsdf) const {
            constexpr std::array names{"", "direct", "hybrid", "path_tracing"};
            if (integrator != Inherit) args.insert(args.end(), {"--integrator", names.at(integrator)});
            if (integrator == PathTracing && trainingOrder) {
                args.insert(args.end(), {"--training-order", std::to_string(trainingOrder)});
            } else if (multiBounce()) {
                if (forwardBounces > 0)
                    args.insert(args.end(), {"--path-bounces", std::to_string(forwardBounces)});
                if (adjointBounces >= 0)
                    args.insert(args.end(), {"--adjoint-bounces", adjointBounces == 0 ? "full" : std::to_string(adjointBounces)});
            }
            if (forwardSamples > 0) args.insert(args.end(), {"--forward-spp", std::to_string(forwardSamples)});
            if (adjointSamples > 0) args.insert(args.end(), {"--adjoint-spp", std::to_string(adjointSamples)});
            std::string material = snapshotBsdf;
            if (bsdf == Lambertian) material = "lambertian";
            if (bsdf == Ggx) material = "ggx";
            if (!material.empty()) args.insert(args.end(), {"--surfel-bsdf", material});
            if (material == "lambertian")
                args.insert(args.end(), {"--lr-roughness", "0", "--lr-metalness", "0"});
            if (objective != DefaultObjective) {
                constexpr std::array objectives{"", "linear", "target", "huber", "relative_huber", "relative_l2"};
                args.insert(args.end(), {"--rgb-objective", objectives.at(objective)});
                if ((objective == Huber || objective == RelativeHuber) && huberDelta[0])
                    args.insert(args.end(), {"--rgb-huber-delta", huberDelta.data()});
                if (usesRelativeScale() && relativeAnchor[0])
                    args.insert(args.end(), {"--rgb-relative-anchor", relativeAnchor.data()});
                if (usesRelativeScale() && relativeFloor[0])
                    args.insert(args.end(), {"--rgb-relative-floor", relativeFloor.data()});
            }
            if (denoise != DefaultSwitch)
                args.push_back(denoise == On ? "--denoise-forward" : "--no-denoise-forward");
            if (denoiseAdjointSource != DefaultSwitch)
                args.push_back(denoiseAdjointSource == On ? "--denoise-adjoint-source" : "--no-denoise-adjoint-source");
            if (snapshots != DefaultSnapshots) {
                args.push_back(snapshots == Both || snapshots == Rendered
                    ? "--save-snapshot-rgb" : "--no-save-snapshot-rgb");
                args.push_back(snapshots == Both || snapshots == Denoised
                    ? "--save-snapshot-rgb-denoised" : "--no-save-snapshot-rgb-denoised");
            }
            if (linearExr != DefaultSwitch)
                args.push_back(linearExr == On ? "--save-snapshot-linear-raw" : "--no-save-snapshot-linear-raw");
            if (imageInterval[0]) {
                const std::string interval(imageInterval.data());
                if (interval.find_first_not_of("0123456789") != std::string::npos)
                    throw std::runtime_error("Image interval must be a nonnegative whole number.");
                args.insert(args.end(), {"--save-interval", interval});
            }
        }

        void draw(bool fromSnapshot) {
            const auto choices = [](const char* label, int& index, const char* items, const char* help) {
                ui::property(label, [&] {
                    const bool changed = ImGui::Combo("##choice", &index, items);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", help);
                    return changed;
                });
            };
            choices("Integrator", integrator, "Python default\0Direct lighting\0Hybrid lighting\0Path tracing\0",
                    "Direct uses one bounce. Hybrid gathers direct light and traces continuations.");
            if (integrator == PathTracing) {
                int choice = trainingOrder ? trainingOrder - 1 : 0;
                choices("Training preset", choice, "Manual\0Order 2\0Order 3\0",
                        "Set matching bounce limits, 1 forward and 1 adjoint SPP, 1 light and 1 rim draw,\n"
                        "no early roulette and a target-weighted OIDN prediction. SPP and loss stay editable.");
                const int order = choice ? choice + 1 : 0;
                if (order && order != trainingOrder) {
                    forwardBounces = order;
                    adjointBounces = 0;
                    forwardSamples = adjointSamples = 1;
                    objective = Target;
                    denoise = denoiseAdjointSource = On;
                }
                trainingOrder = order;
            } else trainingOrder = 0;
            choices("Surfel BSDF", bsdf, fromSnapshot ? "Snapshot\0Lambertian\0GGX\0" : "Python default\0Lambertian\0GGX\0",
                    "Lambertian uses diffuse reflection and freezes roughness and metalness.");
            const auto samples = [](const char* label, int& count, const char* help) {
                ui::property(label, [&] {
                    const bool changed = ImGui::DragInt("##count", &count, .2f, 0, 65536,
                        count == 0 ? "Python default" : "%d", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n0 inherits config.py.", help);
                    return changed;
                });
            };
            samples("Forward SPP", forwardSamples, "Camera paths or direct gathers per pixel per update.");
            if (integrator != Inherit && drawAdjointQuality(adjointSamples, !multiBounce() || adjointBounces == 0))
                adjointBounces = 0;
            samples("Adjoint SPP", adjointSamples, "Gradient samples per pixel per update, independent of forward SPP.");
            if (trainingOrder) {
                ImGui::TextDisabled("Max bounces   Forward %d   Adjoint %d", trainingOrder, trainingOrder);
                ImGui::TextWrapped("Inherited values use this preset. Select Manual to edit bounce limits.");
            } else if (multiBounce()) {
                ui::property("Forward bounces", [&] {
                    const bool changed = ImGui::SliderInt("##depth", &forwardBounces, 0, 12,
                        forwardBounces == 0 ? "Python default" : "%d", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Maximum scattering events per path. 0 inherits config.py.\n"
                                          "1 includes direct lighting. 2 adds one indirect bounce.");
                    return changed;
                });
                const int cap = forwardBounces ? forwardBounces : 12;
                adjointBounces = std::min(adjointBounces, cap);
                const auto full = forwardBounces ? "Full (" + std::to_string(forwardBounces) + ")" : "Full";
                const auto current = adjointBounces < 0 ? "Python default" :
                                     adjointBounces == 0 ? full : std::to_string(adjointBounces);
                ui::property("Adjoint bounces", [&] {
                    if (ImGui::BeginCombo("##depth", current.c_str())) {
                        if (ImGui::Selectable("Python default", adjointBounces < 0)) adjointBounces = -1;
                        if (ImGui::Selectable(full.c_str(), adjointBounces == 0)) adjointBounces = 0;
                        for (int n = 1; n <= cap; ++n)
                            if (ImGui::Selectable(std::to_string(n).c_str(), adjointBounces == n)) adjointBounces = n;
                        ImGui::EndCombo();
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Full matches the forward bounce limit. Replay includes the next hit automatically.\n"
                                          "A smaller cap omits later scattering derivatives.");
                    return false;
                });
            }
            choices("RGB objective", objective, "Python default\0Linear\0Target-weighted\0Huber\0Relative Huber\0Relative L2\0",
                    "Target weighting uses fixed HDR weights from the original reference.\n"
                    "Huber limits each channel's gradient on large radiance errors.\n"
                    "Relative Huber scales each RGB residual before applying Huber.\n"
                    "Relative L2 scales each residual by anchor / hypot(max(predicted RMS, target RMS), floor)\n"
                    "before squaring. The backward pass holds this scale fixed.");
            if (objective == Huber || objective == RelativeHuber) {
                ui::property("Huber delta", [&] {
                    return ImGui::InputTextWithHint("##delta", "From config (default 0.1)",
                        huberDelta.data(), huberDelta.size(), ImGuiInputTextFlags_CharsScientific);
                });
            }
            if (usesRelativeScale()) {
                ui::property("Radiance anchor", [&] {
                    return ImGui::InputTextWithHint("##anchor", "From config (default 0.1)",
                        relativeAnchor.data(), relativeAnchor.size(), ImGuiInputTextFlags_CharsScientific);
                });
                ui::property("Relative floor", [&] {
                    return ImGui::InputTextWithHint("##floor", "From config (default 0.02)",
                        relativeFloor.data(), relativeFloor.size(), ImGuiInputTextFlags_CharsScientific);
                });
                ImGui::TextWrapped("Anchor and floor use the linear radiance units of the training images.");
            }
            choices("Denoise forward", denoise, "Python default\0Off\0On\0",
                    "Use the OIDN prediction to report the forward RGB loss. The adjoint source is independent.");
            choices("Denoise adjoint source", denoiseAdjointSource, "Python default\0Off\0On\0",
                    "Estimate the RGB source from OIDN on the HDR render and the original target.\n"
                    "Independent replay skips the OIDN derivative. Denoising can hide small errors.");
            choices("Save RGB", snapshots, "Python default\0Both\0Rendered only\0Denoised only\0Neither\0",
                    "Choose PNG snapshots independently of the loss. OIDN uses only rendered RGB.");
            choices("Save linear EXR", linearExr, "Python default\0Off\0On\0",
                    "Save raw float32 RGB. Include a filtered EXR when denoised snapshots are selected.");
            ui::property("Image interval", [&] {
                const bool changed = ImGui::InputTextWithHint("##interval", "Python default",
                    imageInterval.data(), imageInterval.size(), ImGuiInputTextFlags_CharsDecimal);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                    "Save selected images every N updates. 0 keeps initial, first-update and final images.");
                return changed;
            });
        }
    };

    struct TrainingControls {
        TrainingSession process;
        std::array<char, 2048> dataset{}, output{}, groundTruth{}, python{}, workingDirectory{}, moduleDirectory{}, datasetRoot{};
        std::vector<DatasetEntry> datasets;
        DatasetBrowser datasetBrowser;
        static constexpr auto emitterConfig = "emitter_default.yaml";
        std::array<char, 2048> emitterDataset{}, emitterPly{};
        std::array<char, 2048> fixedEmitterOutput{};
        bool useFixedEmitters = false;
        bool useMeshEmitter = true;
        const char* emitterRepresentation() const { return useMeshEmitter ? "mesh" : "surfels"; }
        NativeFileDialog emitterFolderPicker;
        YAML::Node emitterPreset;
        std::filesystem::path configDirectory;
        std::vector<std::string> configFiles;
        std::chrono::steady_clock::time_point nextConfigRefresh{};
        std::string selectedConfig;
        bool evaluateGroundTruth=true;
        bool datasetChanged=false;
        std::optional<DatasetLoadRequest> datasetLoadRequest;
        bool loadingInitializer=false;
        int iterations = 30000, snapshotInterval = 100;
        float liveInterval = 1.0f;
        bool useWorkingSnapshot = false;
        bool overrideRunSettings=false,stopRequested=false;
        bool includeCheckpointMesh=false;
        std::filesystem::path requestedFinalMesh;
        std::filesystem::path latestMesh;
        struct MeshToggle {
            std::filesystem::path run;
            bool show;
        };
        std::optional<MeshToggle> requestedMeshToggle;
        DensificationControls densification;
        TrainingTraversal traversal;
        ReconstructionLighting lighting;
        bool overrideSavedLighting = false;
        bool rollingMetrics=false,logMetrics=false;
        int metricWindow=5'000;
        int requestedMonitorTab=-1;
        TrainingMetrics metrics,geometryMetrics,statusLossMetrics;
        std::filesystem::path objectiveRun;
        TrainingMetrics::Series objectiveSeries{{"loss_rgb_mean", "Image loss"}, {"loss_total_mean", "Total loss"}};
        void selectObjectiveRun(const std::filesystem::path& directory) {
            if (directory == objectiveRun) return;
            objectiveRun = directory;
            auto& label = objectiveSeries.front().second;
            label = "Image loss";
            if (directory.empty()) return;
            const auto metadata = readJson(directory / "rgb_objective.json");
            auto objective = metadata.IsMap() ? metadata["objective"].as<std::string>("") : "";
            if (objective.empty()) {
                const auto config = readJson(findRunConfig(directory));
                if (config.IsMap()) {
                    const auto recorded = reconstructionSetting(config, "rgb_objective");
                    // Checkpoints from before HDR objectives used linear half-MSE.
                    objective = recorded.IsScalar() ? recorded.Scalar() : "linear";
                }
            }
            const bool filtered = metadata.IsMap() && metadata["denoise_forward"].as<bool>(false);
            const bool oidn = filtered && metadata["denoiser"].as<std::string>("") == "oidn_rt_hdr";
            const bool legacy = filtered && !oidn;
            if (objective == "linear") label = oidn ? "OIDN linear half-MSE" :
                legacy ? "Filtered linear half-MSE" : "Linear half-MSE";
            if (objective == "target") label = oidn ? "OIDN weighted half-MSE" :
                legacy ? "Filtered weighted half-MSE" : "Weighted half-MSE";
            if (objective == "huber") label = oidn ? "OIDN Huber" : "Huber";
            if (objective == "relative_huber") label = oidn ? "OIDN relative Huber" : "Relative Huber";
            if (objective == "relative_l2") label = oidn ? "OIDN relative L2" : "Relative L2";
        }
        struct FolderHistory {
            std::filesystem::path directory;
            std::string dataset;
            TrainingMetrics loss, geometry;
            std::chrono::steady_clock::time_point nextRead{};

            void update(const std::filesystem::path& source) {
                if (directory != source) {
                    *this = {};
                    directory = source;
                    if (!directory.empty()) {
                        const auto config = readJson(findRunConfig(directory));
                        const auto recorded = reconstructionSetting(config, "dataset_path");
                        dataset = recorded.IsScalar() ? std::filesystem::path(recorded.as<std::string>()).lexically_normal().string()
                                                      : directory.string();
                    }
                }
                const auto now = std::chrono::steady_clock::now();
                if (directory.empty() || now < nextRead) return;
                // Read one chunk per CSV per frame until the plots catch up.
                const bool readLoss = loss.update(directory / "metrics.csv");
                const bool readGeometry = geometry.update(directory / "geometry_metrics.csv", true);
                if (!readLoss && !readGeometry) nextRead = now + std::chrono::milliseconds(500);
            }
        } folderHistory;
        ReconstructionBrowser reconstructionBrowser;
        ReconstructionPurpose browserPurpose = ReconstructionPurpose::Inspect;
        bool loadingBasis = false, basisSelected = false;
        std::map<std::string,std::string> controlRuns;
        std::filesystem::path controlDirectory;
        TrainingMetrics controlMetrics;
        std::chrono::steady_clock::time_point nextControlRead{};
        std::string controlError;
        std::string controlDataset() const {
            if (!folderHistory.directory.empty()) return folderHistory.dataset;
            const auto recorded=reconstructionSetting(recordedConfig(),"dataset_path");
            return (recorded.IsScalar()?std::filesystem::path(recorded.as<std::string>()):
                std::filesystem::path(dataset.data())).lexically_normal().string();
        }
        void rememberControl(const std::filesystem::path& folder) {
            const auto key=controlDataset();
            auto updated=controlRuns;
            if(folder.empty())updated.erase(key);
            else updated[key]=folder.string();
            auto saved=readJson(preferences);
            if(!saved.IsMap())saved=YAML::Node(YAML::NodeType::Map);
            saved["geometry_control_runs"]=updated;
            writeJsonAtomic(preferences,saved);
            controlRuns=std::move(updated);
            nextControlRead={};
            controlError.clear();
        }
        void refreshControlMetrics() {
            const auto at=controlRuns.find(controlDataset());
            const std::filesystem::path folder=at==controlRuns.end()?std::filesystem::path{}:std::filesystem::path(at->second);
            if(folder!=controlDirectory) {
                controlDirectory=folder;
                controlMetrics=TrainingMetrics{};
                nextControlRead={};
                controlError.clear();
            }
            const auto now=std::chrono::steady_clock::now();
            if(!controlDirectory.empty()&&now>=nextControlRead) {
                const auto csv=controlDirectory/"geometry_metrics.csv";
                if(reconstructionFile(csv))controlMetrics.update(csv,true);
                else controlMetrics=TrainingMetrics{};
                nextControlRead=now+std::chrono::seconds(1);
            }
        }
        void drawControlPicker() {
            const auto nextButton = [](const char* label) {
                ImGui::SameLine();
                if (ImGui::GetContentRegionAvail().x < ImGui::CalcTextSize(label, nullptr, true).x + 2 * ImGui::GetStyle().FramePadding.x)
                    ImGui::NewLine();
                return ImGui::SmallButton(label);
            };
            if(ImGui::SmallButton("Select control run"))openReconstructionBrowser(ReconstructionPurpose::Control);
            const auto& run = folderHistory.directory.empty() ? runDirectory() : folderHistory.directory;
            ImGui::BeginDisabled(run.empty());
            if (nextButton("Open last mesh folder")) {
                const auto folder = latestMeshExtractionFolder(run);
                if (folder.empty()) controlError = "No mesh extraction folder found in " + run.string();
                else if (!ui::openFolderInShell(folder)) controlError = "Could not open " + folder.string();
                else controlError.clear();
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Open the latest mesh extraction folder for the displayed run, including failed attempts.");
            if(!controlDirectory.empty()) {
                if(nextButton("Clear##control")) {
                    try {rememberControl({});}catch(const std::exception& ex) {controlError=ex.what();}
                }
                ImGui::TextWrapped("Control: %s",controlDirectory.filename().string().c_str());
                if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",controlDirectory.string().c_str());
                if(controlMetrics.iterations.empty())ImGui::TextDisabled("Waiting for control geometry_metrics.csv");
            }
            if(!controlError.empty())ImGui::TextWrapped("%s",controlError.c_str());
        }
        std::optional<SavedReconstruction> openedReconstruction,preparedReconstruction;
        std::future<SavedReconstruction> reconstructionLoad;
        std::filesystem::path historyPath;
        uint64_t historyIteration=0;
        // Navigation is consumed by the UI at a renderer handoff; it never
        // rewinds or pauses the optimizer. -2/+2 are 1000-iteration jumps.
        std::optional<int> checkpointNavigation;
        std::optional<std::size_t> checkpointSelection;
        using ParameterValues = std::array<double, trainingParameterNames.size()>;
        std::array<std::array<char, 48>, trainingParameterNames.size()> launchParameters{};
        ParameterValues liveParameters{};
        std::optional<ParameterValues> appliedParameters;
        TrainingView view = TrainingView::Snapshot;
        YAML::Node status, live, runConfig;
        bool profileIterations = false;

        void drawIterationProfile() {
            ImGui::Checkbox("Log training iterations on next launch", &profileIterations);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Synchronizes training stages and writes iteration_profile.jsonl in the run directory.\n"
                                  "Turn this off for throughput measurements.");
            if (!status.IsMap()) return;
            const auto stages = std::as_const(status)["profile_ms"];
            if (!stages || !stages.IsMap()) return;
            const auto total = status["iteration_ms"].as<double>(0.);
            ImGui::Text("Training iteration %llu  |  %.2f ms",
                        static_cast<unsigned long long>(integer("iteration")), total);
            if (total > 0. && ImGui::BeginTable("Training stages", 3, ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Stage");
                ImGui::TableSetupColumn("Time (ms)", ImGuiTableColumnFlags_WidthFixed);
                ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthFixed);
                ImGui::TableHeadersRow();
                for (const auto& stage : stages) {
                    const auto ms = stage.second.as<double>(0.);
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn(); ImGui::TextUnformatted(stage.first.as<std::string>().c_str());
                    ImGui::TableNextColumn(); ImGui::Text("%.2f", ms);
                    ImGui::TableNextColumn(); ImGui::Text("%.1f%%", 100. * ms / total);
                }
                ImGui::EndTable();
            }
        }
        std::string message, log, selectableLog;
        std::string stopRequestError;
        std::string failureNotice;
        bool revealFailure = false;
        std::string adjointKernelStatus;
        std::string trainingActivity;
        WorkProgressTimer trainingActivityTimer;
        ImGuiID logScrollInput=0,logScrollWindow=0;
        TrainingLog logReader;
        uint64_t plottedIteration = 0, viewedIteration = 0, loadedGeneration = 0;
        std::chrono::steady_clock::time_point lastPoll{};
        std::filesystem::path preferences;
        std::string detectedPython, detectedModuleDirectory;
        static constexpr int environmentPreferencesVersion = 2;

        static void set(std::array<char, 2048>& buffer, const std::string& value) {
            std::snprintf(buffer.data(), buffer.size(), "%s", value.c_str());
        }
        explicit TrainingControls(const std::filesystem::path& repository)
            : configDirectory(std::filesystem::absolute(repository / "config")) {
            set(output, (repository / "python/OptimizationOutput").string());
            set(workingDirectory, (repository / "python").string());
            set(emitterPly, "emitter_surfels.ply");
            set(datasetRoot, expandedPath("~/ValeDrive/phd/pbdr/datasets/pbdr_synthetic",repository).string());
#ifdef PALE_TRAINING_PYTHON_EXECUTABLE
            set(python,PALE_TRAINING_PYTHON_EXECUTABLE);
#else
            const char* environment = std::getenv("VIRTUAL_ENV");
            set(python,"python3");
            if(environment)set(python,(std::filesystem::path(environment)/"bin/python").string());
            else {
                // Prefer the project's named Conda environment when it exists;
                // a leftover .venv may contain only the virtualenv bootstrap.
                const auto environmentName=repository.filename().string();
                for(const auto& candidate:{
                    expandedPath("~/miniconda3/envs/"+environmentName+"/bin/python",repository),
                    expandedPath("~/anaconda3/envs/"+environmentName+"/bin/python",repository),
                    repository/".venv/bin/python",
                    expandedPath("~/miniconda3/envs/pale/bin/python",repository),
                    expandedPath("~/anaconda3/envs/pale/bin/python",repository)})
                    if(std::filesystem::is_regular_file(candidate)) {set(python,candidate.string());break;}
            }
#endif
#ifdef PALE_TRAINING_MODULE_DIR
            set(moduleDirectory,PALE_TRAINING_MODULE_DIR);
#else
            if(std::filesystem::is_regular_file(repository/"cmake-build-pybind/pale.so"))
                set(moduleDirectory,(repository/"cmake-build-pybind").string());
#endif
            detectedPython=python.data(); detectedModuleDirectory=moduleDirectory.data();
            preferences = repository / "output/viewer_training.json";
            const auto saved = readJson(preferences);
            if (saved.IsMap()) {
                const int environmentVersion = saved["environment_preferences_version"].as<int>(0);
                // Older builds persisted the generic launcher default, which can
                // resolve to a different Python in a desktop app than in a shell.
                const auto pythonPreference = saved["python"].as<std::string>("");
                const bool legacyPython = environmentVersion == 0 &&
                    (pythonPreference == "python3" || pythonPreference == "python");
                if (saved["python"] && !legacyPython) set(python, pythonPreference);
                if (const auto savedModule = saved["module_directory"]; savedModule) {
                    const auto modulePreference = savedModule.as<std::string>();
                    bool useSavedModule = !(legacyPython && modulePreference.empty());
#if defined(PALE_TRAINING_MODULE_DIR) && defined(PALE_TRAINING_PYTHON_EXECUTABLE)
                    // The old default was saved as a path every time training launched.
                    const auto previousDefault = (repository / "cmake-build-pybind").lexically_normal();
                    if (environmentVersion < environmentPreferencesVersion &&
                        std::filesystem::path(modulePreference).lexically_normal() == previousDefault)
                        useSavedModule = false;
#endif
                    if (useSavedModule) set(moduleDirectory, modulePreference);
                }
                for (const auto& [key, buffer] : std::array<std::pair<const char*, std::array<char,2048>*>,8>{
                    {{"dataset", &dataset}, {"output", &output}, {"ground_truth", &groundTruth},
                     {"emitter_dataset", &emitterDataset}, {"emitter_ply", &emitterPly},
                     {"emitter_reconstruction_output", &fixedEmitterOutput},
                     {"working_directory", &workingDirectory}, {"dataset_root", &datasetRoot}}})
                    if (saved[key]) set(*buffer, saved[key].as<std::string>());
                useFixedEmitters = fixedEmitterOutput[0] != 0;
                useMeshEmitter = saved["emitter_representation"].as<std::string>("mesh") == "mesh";
                densification.restore(saved["densification"]);
                traversal.restore(saved["traversal"]);
                const auto filename = saved["training_config"].as<std::string>("");
                if (!filename.empty() && filename == std::filesystem::path(filename).filename() &&
                    isConfigFilename(filename) && filename != emitterConfig) selectedConfig = filename;
                if(const auto records=saved["geometry_control_runs"];records&&records.IsMap())
                    for(const auto& entry:records)if(entry.first.IsScalar()&&entry.second.IsScalar())
                        controlRuns.emplace(entry.first.Scalar(),entry.second.Scalar());
            }
            refreshDatasets();
            emitterPreset = readJson(configDirectory / emitterConfig);
            if (!emitterDataset[0]) {
                if (dataset[0] && reconstructionFile(std::filesystem::path(dataset.data()) / "emitter_surfels.ply"))
                    set(emitterDataset, dataset.data());
                else {
                    auto path = reconstructionSetting(emitterPreset, "dataset_path").as<std::string>("");
                    if (path.starts_with("${HOME}/")) path.replace(0, 7, "~");
                    if (!path.empty()) set(emitterDataset, expandedPath(path, workingDirectory.data()).string());
                }
            }
        }
        static bool isConfigFilename(const std::filesystem::path& path) {
            auto extension = path.extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            return extension == ".yaml" || extension == ".yml";
        }
        void refreshConfigs() {
            emitterPreset = readJson(configDirectory / emitterConfig);
            configFiles.clear();
            std::error_code error;
            for (std::filesystem::directory_iterator it(configDirectory, error), end;
                 !error && it != end; it.increment(error)) {
                std::error_code fileError;
                if (it->path().filename() != emitterConfig && isConfigFilename(it->path()) && it->is_regular_file(fileError))
                    configFiles.push_back(it->path().filename().string());
            }
            std::sort(configFiles.begin(), configFiles.end());
            nextConfigRefresh = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        }
        void drawConfigPicker() {
            ImGui::TextUnformatted("Optimization config");
            if (usingBasis() && !selectedConfig.empty()) {
                ImGui::SameLine();
                const auto path = configDirectory / selectedConfig;
                if (ImGui::SmallButton("Copy path")) ImGui::SetClipboardText(path.c_str());
                ImGui::SetItemTooltip("%s", path.c_str());
            }
            const float buttonSize = ImGui::GetFrameHeight();
            ImGui::SetNextItemWidth(-buttonSize - ImGui::GetStyle().ItemSpacing.x);
            const char* manual = usingBasis() ? "Select a YAML config" : "Manual (config.py defaults)";
            if (ImGui::BeginCombo("##OptimizationConfig", selectedConfig.empty() ? manual : selectedConfig.c_str())) {
                if (ImGui::IsWindowAppearing()) refreshConfigs();
                if (!usingBasis() && ImGui::Selectable(manual, selectedConfig.empty())) selectedConfig.clear();
                for (const auto& file : configFiles) {
                    const bool selected = file == selectedConfig;
                    if (ImGui::Selectable(file.c_str(), selected)) selectedConfig = file;
                    if (selected) ImGui::SetItemDefaultFocus();
                }
                if (configFiles.empty()) ImGui::TextDisabled("No YAML files in config/");
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (ui::iconButton("Refresh config list", ui::Icon::Refresh, false, ImVec2(buttonSize, buttonSize)))
                refreshConfigs();
            if (!selectedConfig.empty()) {
                if (usingBasis())
                    ImGui::TextWrapped("Save edits to config/%s before launching. The saved run stays unchanged.", selectedConfig.c_str());
                else if (unfinishedSavedRun())
                    ImGui::TextWrapped("Choose \"Use current run as basis\" to apply this YAML to the open run.");
            }
        }
        void selectDataset(const DatasetEntry& item) {
            const bool changed=std::filesystem::path(dataset.data())!=item.directory;
            datasetChanged=datasetChanged || changed;
            if(changed) {
                useWorkingSnapshot = useFixedEmitters = false;
                fixedEmitterOutput.fill(0);
            }
            set(dataset,item.directory.string());
            set(groundTruth,item.groundTruth ? item.groundTruth->string() : "");
            evaluateGroundTruth=item.groundTruth.has_value();
        }
        void refreshDatasets() {
            datasets=scanDatasets(expandedPath(datasetRoot.data(),std::filesystem::current_path()));
            const auto input=expandedPath(dataset.data(),expandedPath(workingDirectory.data(),std::filesystem::current_path()));
            auto found=std::find_if(datasets.begin(),datasets.end(),[&](const auto& entry){return entry.directory==std::filesystem::path(dataset.data());});
            if(found!=datasets.end()) {
                const bool evaluation=evaluateGroundTruth;
                selectDataset(*found); evaluateGroundTruth=evaluation&&found->groundTruth.has_value();
            }
            else if(dataset[0]&&isDatasetDirectory(input)) {
                const bool evaluation=evaluateGroundTruth;
                selectDataset(datasetEntry(input));
                evaluateGroundTruth=evaluation&&groundTruth[0];
            }
            else if(!datasets.empty()) {
                auto teapot=std::find_if(datasets.begin(),datasets.end(),[](const auto& entry){return entry.directory.filename()=="teapot_pbdr";});
                selectDataset(teapot!=datasets.end()?*teapot:datasets.front());
            }
        }
        void chooseDatasetFolder() {
            try {
                const auto cwd=expandedPath(workingDirectory.data(),std::filesystem::current_path());
                datasetBrowser.open(expandedPath(dataset[0]?dataset.data():datasetRoot.data(),cwd));
            }catch(const std::exception& error) {message=error.what();}
        }
        void openDatasetLibrary() {
            try {
                if(!datasetRoot[0])throw std::runtime_error("Set the Dataset library folder in Run options first");
                const auto root=expandedPath(datasetRoot.data(),std::filesystem::current_path());
                std::filesystem::create_directories(root);
                if(!ui::openFolderInShell(root))
                    throw std::runtime_error("Could not open dataset folder: "+root.string());
                message="Dataset library: "+root.string();
            }catch(const std::exception& error) {message=error.what();}
        }
        [[nodiscard]] uint64_t integer(const char* name) const {
            try { return status[name].as<uint64_t>(); } catch (...) { return 0; }
        }
        [[nodiscard]] std::string state() const {
            if(stopRequested)return process.active()?"stopping":"stopped";
            try { return status["state"].as<std::string>(); } catch (...) { return process.active() ? "starting" : "idle"; }
        }
        [[nodiscard]] bool pending() const { return process.active() && !stopRequested && process.commandSequence > integer("ack"); }
        [[nodiscard]] bool hasRun() const {return openedReconstruction.has_value()||process.launched();}
        [[nodiscard]] bool initializingDataset() const {return datasetLoadRequest.has_value()||loadingInitializer;}
        [[nodiscard]] bool hasCurrentRun() const {return hasRun()&&view!=TrainingView::Initializer&&view!=TrainingView::SceneFiles&&!initializingDataset();}
        [[nodiscard]] bool viewingEditableScene() const {return view==TrainingView::Snapshot||view==TrainingView::Initializer||view==TrainingView::SceneFiles;}
        [[nodiscard]] bool editingSnapshot() const { return view == TrainingView::Snapshot && hasRun(); }
        [[nodiscard]] const char* sceneStatus() const {
            if (view == TrainingView::Initializer) return "Dataset preview";
            if (editingSnapshot()) return "Editable snapshot";
            if (!hasRun() || view == TrainingView::SceneFiles) return "Editable scene";
            return openedReconstruction ? "Read-only saved reconstruction" : "Read-only training view";
        }
        [[nodiscard]] bool openingSaved() const {return reconstructionLoad.valid()||preparedReconstruction.has_value();}
        [[nodiscard]] bool usingBasis() const {
            return basisSelected && hasCurrentRun() && openedReconstruction.has_value();
        }
        [[nodiscard]] bool unfinishedSavedRun() const {
            return hasCurrentRun() && openedReconstruction && !openedReconstruction->completed();
        }
        [[nodiscard]] bool continuesSavedRun(TrainingLaunch mode=TrainingLaunch::Primary) const {
            return mode == TrainingLaunch::Primary && (usingBasis() || unfinishedSavedRun());
        }
        [[nodiscard]] bool usesWorkingSnapshot(TrainingLaunch mode) const {
            return mode != TrainingLaunch::Emitter && useWorkingSnapshot && !continuesSavedRun(mode);
        }
        [[nodiscard]] const PointCloudSnapshot& continuationCheckpoint() const {
            const auto& saved = openedReconstruction->checkpoints;
            if (usingBasis() && view == TrainingView::History) {
                for (const auto& step : saved)
                    if (step.path == historyPath) return step;
            }
            return saved.back();
        }
        [[nodiscard]] const char* continuationUnavailable() const {
            const auto& saved=*openedReconstruction;
            if(saved.checkpoints.empty()||!saved.checkpointIterationKnown)return "The saved point cloud has no recorded iteration.";
            const auto source = reconstructionSetting(saved.config, "dataset_path");
            if(!source.IsScalar() || source.Scalar().empty())
                return "Continuing requires a saved run config with the original dataset path.";
            if (usingBasis() && selectedConfig.empty()) return "Select a YAML file under Optimization config in Training setup.";
            return nullptr;
        }
        [[nodiscard]] std::string progressState() const {
            if (!openedReconstruction && !stopRequested && process.exitCode.value_or(0) != 0) return "Failed";
            const auto phase=state();
            if((process.active()&&phase!="completed")||!hasRun())return phase;
            const bool completed=openedReconstruction?openedReconstruction->completed():
                std::max(integer("iteration"),reconstructionIteration(metrics.latest("iteration")))>=completionIteration(runConfig);
            return completed?"Completed":phase=="failed"?"Failed":"Unfinished";
        }
        void markSavedRunCompleted() {
            if(!unfinishedSavedRun()||usingBasis()||openingSaved()||process.active())return;
            const auto path=runDirectory()/reconstructionCompletionMarker;
            std::ofstream marker(path,std::ios::app);
            if(!marker) {message="Could not mark reconstruction as completed: "+path.string();return;}
            openedReconstruction->manuallyCompleted=true;
            message="Marked "+openedReconstruction->entry.label+" as completed";
        }
        [[nodiscard]] const std::filesystem::path& runDirectory() const {
            return openedReconstruction?openedReconstruction->entry.directory:process.runDirectory;
        }
        [[nodiscard]] bool canToggleLatestMesh(bool inspecting) const {
            return hasCurrentRun() && !openingSaved() &&
                (inspecting || (process.active() && !latestMesh.empty() && latestMesh.parent_path() == runDirectory()));
        }
        static const char* latestMeshLabel(bool inspecting) {
            return inspecting ? "Remove preview mesh" : "Load latest mesh";
        }
        void drawLatestMeshButton(bool inspecting, float width = 0.f) {
            if (!canToggleLatestMesh(inspecting)) return;
            if (ImGui::Button(latestMeshLabel(inspecting), ImVec2(width, 0)))
                requestedMeshToggle = MeshToggle{runIdentity(), !inspecting};
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s", inspecting ? "Return to the previous training view" :
                    "Preview the last completed mesh in Clay with surfels hidden. Use the Scene Tree to show them.");
        }
        std::optional<bool> takeMeshToggle(bool inspecting) {
            if (!requestedMeshToggle) return {};
            const auto& request = *requestedMeshToggle;
            if (request.show == inspecting || request.run != runIdentity() || !canToggleLatestMesh(inspecting)) {
                requestedMeshToggle.reset();
                return {};
            }
            // A source change resets the generation until its point cloud is
            // loaded. Attach to that cloud, not the outgoing scene.
            if (request.show && !loadedGeneration && !viewingEditableScene()) return {};
            const bool show = request.show;
            requestedMeshToggle.reset();
            if (show && !hasMeshData(latestMesh)) return {};
            return show;
        }
        [[nodiscard]] std::filesystem::path finalMeshRun(const OptimizationFolderAnchor& folder) const {
            if (openingSaved() || initializingDataset() || process.active()) return {};
            if (view == TrainingView::SceneFiles && folder.active()) return folder.runDirectory();
            if (!hasCurrentRun()) return {};
            // A short preset can finish and export well before the library's
            // 30k continuation threshold. Wait for the worker to finish writing.
            if (!openedReconstruction && (process.exitCode != 0 || (state() != "completed" && state() != "stopped")))
                return {};
            return runDirectory();
        }
        bool drawFinalMeshButton(const OptimizationFolderAnchor& folder, float width = 0.f) {
            const auto run = finalMeshRun(folder);
            if (run.empty()) return false;
            const auto file = finalReconstructionMesh(run);
            ImGui::BeginDisabled(file.empty());
            if (ImGui::Button("Load final mesh", ImVec2(width, 0))) requestedFinalMesh = file;
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                if (file.empty()) ImGui::SetTooltip("No final mesh found in %s", (run / "mesh").c_str());
                else ImGui::SetTooltip("Open the final mesh in Clay with companion surfels hidden\n%s", file.c_str());
            }
            return true;
        }
        std::filesystem::path takeFinalMeshRequest(const OptimizationFolderAnchor& folder) {
            // The preview worker may have been busy when the button was clicked.
            auto file = std::exchange(requestedFinalMesh, {});
            if (!file.empty() && meshRunDirectory(file) != finalMeshRun(folder)) return {};
            return file;
        }
        [[nodiscard]] const YAML::Node& recordedConfig() const {
            return openedReconstruction ? openedReconstruction->config : runConfig;
        }
        void openRunOutputFolder() {
            if(!hasCurrentRun()) {
                message="Start a reconstruction to create an output folder for this scene";
                return;
            }
            const auto& folder=runDirectory();
            std::error_code error;
            if(!std::filesystem::is_directory(folder,error)) {
                message="Reconstruction output folder is unavailable: "+folder.string();
                return;
            }
            if(!ui::openFolderInShell(folder))
                message="Could not open reconstruction output folder: "+folder.string();
        }
        [[nodiscard]] const std::filesystem::path& runIdentity() const {
            return openedReconstruction?openedReconstruction->entry.directory:process.directory;
        }
        void openReconstructionBrowser(ReconstructionPurpose purpose = ReconstructionPurpose::Inspect) {
            try {
                const auto cwd=expandedPath(workingDirectory.data(),std::filesystem::current_path());
                browserPurpose=purpose;
                auto selected=purpose==ReconstructionPurpose::Control?controlDirectory:(hasRun()?runDirectory():std::filesystem::path{});
                if (purpose == ReconstructionPurpose::Emitter && fixedEmitterOutput[0])
                    selected = expandedPath(fixedEmitterOutput.data(), cwd);
                reconstructionBrowser.open(expandedPath(output.data(),cwd),selected,useMeshEmitter);
            }catch(const std::exception& error) {message=error.what();}
        }
        void requestOpenReconstruction(const std::filesystem::path& folder, bool asBasis = false) {
            if(process.active())throw std::runtime_error("Stop the current reconstruction before opening a saved run");
            if(openingSaved())throw std::runtime_error("A saved reconstruction is already loading");
            reconstructionLoad=std::async(std::launch::async,[folder] {return loadSavedReconstruction(folder);});
            loadingBasis = asBasis;
            message="Loading saved reconstruction...";
        }
        void requestLatestReconstruction(const std::filesystem::path& folder={}, bool resetToOutput=false) {
            // Repeated R presses coalesce; they never queue scene loads.
            if(openingSaved())return;
            if(process.active()) {checkpointNavigation=0;return;}
            // Only deliberate selections pin R. A previous output search is
            // still a search even after browsing that run's checkpoint history.
            if(!resetToOutput && openedReconstruction && (!openedReconstruction->fromOutputSearch || usingBasis())) {
                requestOpenReconstruction(runDirectory(), usingBasis());
                return;
            }
            const auto cwd=expandedPath(workingDirectory.data(),std::filesystem::current_path());
            const bool global = resetToOutput || folder.empty();
            const auto root=global?expandedPath(output.data(),cwd):folder;
            reconstructionLoad=std::async(std::launch::async,[root, global] {
                auto saved = loadLatestSavedReconstruction(root);
                saved.fromOutputSearch = global;
                return saved;
            });
            loadingBasis = false;
            message="Finding the latest reconstruction...";
        }
        void drawReconstructionBrowser() {
            const bool choosingControl = browserPurpose == ReconstructionPurpose::Control;
            if(const auto folder=reconstructionBrowser.draw(choosingControl||(!process.active()&&!openingSaved()),browserPurpose)) {
                try {
                    if (browserPurpose == ReconstructionPurpose::Emitter) {
                        set(fixedEmitterOutput, folder->string());
                        useFixedEmitters = true;
                        useMeshEmitter = reconstructionBrowser.meshEmitter();
                    } else if(choosingControl)rememberControl(*folder);
                    else requestOpenReconstruction(*folder, browserPurpose == ReconstructionPurpose::Basis);
                }catch(const std::exception& error) {
                    if(choosingControl)controlError=error.what();
                    else message=error.what();
                }
            }
        }
        // The UI calls this only at a renderer handoff, after preserving edits.
        void openPreparedReconstruction() {
            if(!preparedReconstruction||process.active())return;
            const bool sameRun=openedReconstruction&&runDirectory()==preparedReconstruction->entry.directory;
            openedReconstruction=std::move(preparedReconstruction);preparedReconstruction.reset();
            basisSelected = loadingBasis;
            overrideSavedLighting = false;
            traversal.applyOnContinue = false;
            auto& saved=*openedReconstruction;
            metrics=std::move(saved.metrics);geometryMetrics=std::move(saved.geometryMetrics);
            status=YAML::Node(YAML::NodeType::Map);live=YAML::Node();
            status["state"]="saved";status["scene"]=saved.scene.string();status["run_dir"]=runDirectory().string();
            status["iteration"]=jsonNumber(saved.iteration);status["target_iteration"]=jsonNumber(saved.targetIteration);
            status["saved_iteration"]=jsonNumber(saved.checkpoints.back().iteration);
            status["ground_truth"]=reconstructionSetting(saved.config,"ground_truth");
            const float time=metrics.latest("iteration_time_sec");
            if(std::isfinite(time))status["iteration_ms"]=jsonNumber(static_cast<double>(time)*1000.);
            statusLossMetrics.reset();plottedIteration=0;loadedGeneration=0;stopRequested=false;
            checkpointNavigation.reset();checkpointSelection.reset();historyPath.clear();historyIteration=0;
            logReader.reset();log=std::move(saved.log);selectableLog.clear();logScrollInput=logScrollWindow=0;
            failureNotice.clear();revealFailure=false;
            view=TrainingView::Saved;useWorkingSnapshot=false;if(!sameRun)requestedMonitorTab=1;
            message="Opened "+saved.entry.label+" · "+std::to_string(metrics.iterations.size())+" loss samples · "+
                std::to_string(geometryMetrics.iterations.size())+" geometry evaluations";
        }
        [[nodiscard]] std::vector<PointCloudSnapshot> checkpoints() const {
            if(openedReconstruction)return openedReconstruction->checkpoints;
            auto result=listOptimizationPointCloudSnapshots(process.runDirectory/"points");
            if(auto latest=latestSavedSnapshot();latest && (result.empty()||latest->path!=result.back().path))result.push_back(*latest);
            return result;
        }
        [[nodiscard]] std::optional<PointCloudSnapshot> latestSavedSnapshot() const {
            if(openedReconstruction)return openedReconstruction->checkpoints.empty()?std::nullopt:
                std::optional<PointCloudSnapshot>(openedReconstruction->checkpoints.back());
            const auto snapshots = listOptimizationPointCloudSnapshots(process.runDirectory / "points");
            std::optional<PointCloudSnapshot> latest;
            if (!snapshots.empty()) latest = snapshots.back();
            const auto final = process.runDirectory / "points_final.ply";
            const auto currentState = state();
            std::error_code error;
            if ((currentState == "completed" || currentState == "stopped") &&
                std::filesystem::is_regular_file(final, error) &&
                (!latest || integer("iteration") >= latest->iteration))
                latest = PointCloudSnapshot{final, integer("iteration"), lastWriteTimeOrMin(final)};
            return latest;
        }
        void updateAppliedParameters(const YAML::Node& values) {
            if (!values || !values.IsMap()) return;
            ParameterValues next;
            for (std::size_t i = 0; i < next.size(); ++i) {
                const auto value = values[trainingParameterNames[i]];
                if (!value && std::string_view(trainingParameterNames[i]) == "learning_rate_emission") {
                    next[i] = 0.0;
                    continue;
                }
                if (!value || !value.IsScalar()) return;
                const auto parsed = trainingParameterValue(value.Scalar().c_str());
                if (!parsed) return;
                next[i] = *parsed;
            }
            if (!appliedParameters || liveParameters == *appliedParameters) liveParameters = next;
            appliedParameters = next;
        }
        void reportFailure(std::string reason, bool showLog) {
            failureNotice = std::move(reason);
            message = failureNotice;
            requestedMonitorTab = showLog ? 3 : 0;
            revealFailure = true;
        }
        void updateTrainingActivity(WorkProgressTimer::Clock::time_point now) {
            std::string activity;
            if (process.active()) {
                const auto phase = state();
                if (phase == "starting") activity = "Starting reconstruction";
                else if (phase == "initializing" || phase == "running") {
                    activity = std::as_const(status)["activity"].as<std::string>("");
                    if (activity.empty()) activity = phase == "initializing" ? "Initializing training" :
                        "Optimizing · last reported iteration " + std::to_string(integer("iteration"));
                } else if (phase == "finalizing") activity = "Saving final reconstruction";
            }
            if (activity != trainingActivity) {
                trainingActivity = std::move(activity);
                if (trainingActivity.empty()) trainingActivityTimer.finish();
                else trainingActivityTimer.begin(now);
            }
            if (trainingActivityTimer.poll(now) != WorkProgressTimer::Report::None) {
                // The child opens this log with O_APPEND. The viewer can report a
                // wait even while the native optimizer holds Python's GIL.
                std::string line = "\n[training] " + trainingActivity + " · " +
                    std::to_string(trainingActivityTimer.elapsedMilliseconds(now) / 1000) + " s elapsed";
                if (!adjointKernelStatus.empty()) line += " · " + adjointKernelStatus;
                std::ofstream(process.directory / "training.log", std::ios::app) << line << '\n';
            }
        }
        void poll() {
            const auto now = std::chrono::steady_clock::now();
            if (now >= nextConfigRefresh) refreshConfigs();
            try {
                if (const auto folder = emitterFolderPicker.poll()) {
                    if (folder->string().size() >= emitterDataset.size())
                        throw std::runtime_error("Emitter dataset path is too long");
                    set(emitterDataset, folder->string());
                    set(emitterPly, "emitter_surfels.ply");
                    message.clear();
                }
                if(const auto folder=datasetBrowser.poll()) {
                    selectDataset(datasetEntry(*folder));
                    message="Dataset selected for the next reconstruction";
                }
            }catch(const std::exception& error) {message=error.what();}
            const bool wasRunning = process.active();
            process.poll();
            const bool failed = wasRunning && process.exitCode.value_or(0) != 0 && !stopRequested;
            if(reconstructionLoad.valid()&&reconstructionLoad.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
                try {preparedReconstruction=reconstructionLoad.get();}
                catch(const std::exception& error) {message="Could not open reconstruction: "+std::string(error.what());}
            }
            if(openedReconstruction)return;
            if (!process.launched() || (!failed && now - lastPoll < std::chrono::milliseconds(250))) return;
            lastPoll = now;
            if (process.active()) latestMesh = latestTrainingMesh(runDirectory());
            if (const auto next = readJson(process.directory / "status.json"); next.IsMap()) {
                status = next;
                updateAppliedParameters(next["parameters"]);
            }
            if (auto next = readJson(process.directory / "live.json"); next.IsMap()) live = next;
            const auto adjointProgress = readJson(process.directory / "adjoint_progress.json");
            adjointKernelStatus = process.active() && adjointProgress.IsMap()
                ? adjointProgress["message"].as<std::string>("") : "";
            updateTrainingActivity(now);
            if (!runConfig.IsMap()) runConfig = readJson(findRunConfig(process.runDirectory));
            if (integer("iteration") != plottedIteration && status["iteration_ms"].IsScalar()) {
                try {
                    const auto rate=TrainingMetrics::iterationsPerSecond(status["iteration_ms"].as<float>(0.f) * 0.001f);
                    if(std::isfinite(rate)) {
                        statusLossMetrics.iterations.push_back(static_cast<float>(integer("iteration")));
                        statusLossMetrics.columns["loss_rgb_mean"].push_back(status["rgb_loss"].as<float>(std::numeric_limits<float>::quiet_NaN()));
                        statusLossMetrics.columns["loss_total_mean"].push_back(status["loss"].as<float>(std::numeric_limits<float>::quiet_NaN()));
                        statusLossMetrics.columns["iterations_per_second"].push_back(rate);
                    }
                } catch (...) {}
                plottedIteration = integer("iteration");
            }
            if(logReader.update(process.directory / "training.log"))log=logReader.text();
            metrics.update(process.runDirectory/"metrics.csv");
            geometryMetrics.update(process.runDirectory/"geometry_metrics.csv",true);
            if(stopRequested&&process.exitCode)message="Reconstruction stopped";
            else if (failed) {
                std::string detail;
                if (state() == "failed") detail = status["message"].as<std::string>("");
                if (detail.empty()) {
                    TrainingLog tail;
                    tail.append(tailText(process.directory / "training.log"));
                    detail = tail.lastLine();
                }
                auto summary = "Reconstruction failed (exit " + std::to_string(*process.exitCode) + ").";
                if (!detail.empty()) summary += " " + detail;
                reportFailure(std::move(summary), true);
            }
        }
        void request(const char* command, bool tune = false) {
            if (!process.active() || stopRequested) return;
            const bool stopping = std::string_view(command) == "stop";
            if (!stopping && pending()) return;
            YAML::Node request;
            if (tune) {
                if (!appliedParameters || liveParameters == *appliedParameters) return;
                for (std::size_t i = 0; i < liveParameters.size(); ++i) {
                    const double value = liveParameters[i];
                    if (!std::isfinite(value) || value < 0)
                        throw std::runtime_error("Parameters must be finite and non-negative");
                    if (value != (*appliedParameters)[i])
                        request["parameters"][trainingParameterNames[i]] = jsonNumber(value);
                }
            }
            if (std::string_view(command) == "save") {
                request["include_mesh"] = includeCheckpointMesh;
                request["include_mesh"].SetTag("tag:yaml.org,2002:bool");
            }
            request["sequence"] = jsonNumber(++process.commandSequence); request["command"] = command;
            if (stopping) {
                stopRequested = true;
                stopRequestError.clear();
                message = "Stopping reconstruction...";
            }
            try { writeJsonAtomic(process.directory / "command.json", request); }
            catch (const std::exception& error) {
                --process.commandSequence;
                if (stopping) stopRequestError = error.what();
                throw;
            }
        }
        void send(const char* command, bool tune = false) {
            try { request(command, tune); } catch (const std::exception& error) { message = error.what(); }
        }
        [[nodiscard]] std::vector<std::string> trainingCommand(const std::filesystem::path& cwd) const {
            if (!std::isfinite(liveInterval) || liveInterval < .1f)
                throw std::runtime_error("Live interval must be >= 0.1 s");
            std::vector<std::string> args;
            if (moduleDirectory[0]) {
                std::string path = expandedPath(moduleDirectory.data(), cwd).string();
                if (const char* inherited = std::getenv("PYTHONPATH")) path += ":" + std::string(inherited);
                args = {"/usr/bin/env", "PYTHONPATH=" + path};
            }
            const std::string executable = python.data();
            args.push_back(executable.find('/') == std::string::npos ? executable : expandedPath(executable, cwd).string());
            args.insert(args.end(), {"-u", (cwd / "main.py").string(),
                "--viewer-live-interval", std::to_string(liveInterval),
                "--no-metrics", "--no-image-preview"});
            if (profileIterations) args.emplace_back("--profile-iterations");
            return args;
        }
        void addManualRunArguments(std::vector<std::string>& args, const std::filesystem::path& cwd) const {
            if (overrideRunSettings && (iterations < 1 || snapshotInterval < 1))
                throw std::runtime_error("Iterations and snapshot interval must be positive");
            densification.appendArguments(args);
            for (std::size_t i = 0; i < launchParameters.size(); ++i) {
                if (useFixedEmitters && std::string_view(trainingParameterNames[i]) == "learning_rate_emission") continue;
                const char* text = launchParameters[i].data();
                if (!*text) continue;
                if (!trainingParameterValue(text))
                    throw std::runtime_error(std::string(trainingParameterLabels[i]) + " must be finite and non-negative");
                constexpr std::array lrFlags{"pos","rot","scale","albedo","opacity","beta","emission"};
                std::string flag = i < lrFlags.size() ? std::string("--lr-") + lrFlags[i]
                    : std::string("--") + trainingParameterNames[i];
                std::replace(flag.begin(), flag.end(), '_', '-');
                args.insert(args.end(), {flag, text});
            }
            if (overrideRunSettings) {
                args.insert(args.end(), {"--iterations", std::to_string(iterations),
                                         "--save-ply-files-interval", std::to_string(snapshotInterval)});
            }
            if(!evaluateGroundTruth)args.push_back("--no-dataset-ground-truth");
            if (evaluateGroundTruth && groundTruth[0]) {
                const auto truth = expandedPath(groundTruth.data(), cwd);
                if (!std::filesystem::is_regular_file(truth)) throw std::runtime_error("Ground truth file does not exist");
                args.insert(args.end(), {"--gt", truth.string()});
            }
        }
        std::filesystem::path selectedConfigPath() const {
            const auto path = configDirectory / selectedConfig;
            if (!reconstructionFile(path)) throw std::runtime_error("Config file unavailable: " + path.string());
            return path;
        }
        void addContinuationArguments(std::vector<std::string>& args, const std::filesystem::path& cwd) {
            if (const char* reason = continuationUnavailable()) throw std::runtime_error(reason);
            const auto& saved = *openedReconstruction;
            const auto& checkpoint = continuationCheckpoint();
            if (usingBasis()) {
                const auto path = selectedConfigPath();
                // Check the target at click time, before replacing the inspected run. Python
                // reads the preset itself and merges its settings over the checkpoint.
                const auto preset = YAML::LoadFile(path.string());
                if (!preset.IsMap()) throw std::runtime_error("Expected a YAML mapping in " + path.string());
                const auto target = reconstructionSetting(preset, "iterations");
                if (target.IsDefined() && !target.IsNull() && target.as<int64_t>(0) <= static_cast<int64_t>(checkpoint.iteration))
                    throw std::runtime_error("Set iterations in " + selectedConfig + " above the checkpoint iteration " +
                                             std::to_string(checkpoint.iteration) + ".");
                const auto input = expandedPath(reconstructionSetting(saved.config, "dataset_path").Scalar(), cwd);
                if (!std::filesystem::is_directory(input / "images"))
                    throw std::runtime_error("Cannot find the basis dataset's images in " + input.string());
                // A preset may name a completely different dataset. Pin all three inputs.
                args.insert(args.end(), {"--config", path.string(), "-s", input.string()});
            } else {
                if (reconstructionFile(runDirectory() / reconstructionCompletionMarker)) {
                    openedReconstruction->manuallyCompleted = true;
                    throw std::runtime_error("This reconstruction has been marked as completed");
                }
                args.insert(args.end(), {"--iterations", std::to_string(completionIteration(saved.config))});
                if (overrideSavedLighting) lighting.appendArguments(args, {});
            }
            if (!reconstructionFile(checkpoint.path) || !std::filesystem::file_size(checkpoint.path))
                throw std::runtime_error("Missing or empty checkpoint: " + checkpoint.path.string());
            if (!reconstructionFile(saved.scene)) throw std::runtime_error("Missing scene: " + saved.scene.string());
            args.insert(args.end(), {"--checkpoint", runDirectory().string(), "--scene", saved.scene.string(),
                "--ply", checkpoint.path.string(), "--resume-iteration-offset", std::to_string(checkpoint.iteration)});
        }
        [[nodiscard]] DatasetLoadRequest datasetInputs(TrainingLaunch mode, const std::filesystem::path& cwd) const {
            const bool emitter = mode == TrainingLaunch::Emitter;
            const auto directory = expandedPath(emitter ? emitterDataset.data() : dataset.data(), cwd);
            return {directory, emitter ? expandedPath(emitterPly.data(), directory) : directory / "points.ply", emitter};
        }
        void addEmitterArguments(std::vector<std::string>& args, const std::filesystem::path& cwd) const {
            const auto preset = configDirectory / emitterConfig;
            if (!reconstructionSetting(readJson(preset), "emitter_reconstruction").as<bool>(false))
                throw std::runtime_error("Expected an emitter reconstruction preset at " + preset.string());
            if (!emitterDataset[0]) throw std::runtime_error("Choose an emitter dataset first");
            const auto [input, points, camerasOnly] = datasetInputs(TrainingLaunch::Emitter, cwd);
            if (!reconstructionFile(input / "scene.xml") || !std::filesystem::is_directory(input / "images") ||
                !std::filesystem::is_directory(input / "masks"))
                throw std::runtime_error("Emitter reconstruction needs scene.xml, images/ and masks/ in " + input.string());
            if (!reconstructionFile(points))
                throw std::runtime_error("Missing emitter surfels at " + points.string());
            args.insert(args.end(), {"--config", preset.string(), "-s", input.string(), "--ply", points.string()});
        }
        void addNewRunArguments(std::vector<std::string>& args,const std::filesystem::path& cwd,
                                const std::filesystem::path& workspace) const {
            if (!dataset[0]) throw std::runtime_error("Select a dataset before starting reconstruction");
            const auto [input, points, camerasOnly] = datasetInputs(TrainingLaunch::New, cwd);
            if (!std::filesystem::is_directory(input / "images")) throw std::runtime_error("Dataset needs an images/ directory");
            if (workspace.empty() && (!std::filesystem::is_regular_file(input / "scene.xml") ||
                                      !std::filesystem::is_regular_file(points)))
                throw std::runtime_error("Dataset needs scene.xml and points.ply");
            args.insert(args.end(), {"-s", input.string()});
            if (useFixedEmitters) {
                if (!fixedEmitterOutput[0]) throw std::runtime_error("Choose an emitter reconstruction output");
                const auto source = expandedPath(fixedEmitterOutput.data(), cwd);
                if (!std::filesystem::is_directory(source) && !reconstructionFile(source))
                    throw std::runtime_error("Emitter reconstruction output not found: " + source.string());
                args.insert(args.end(), {"--emitter-reconstruction-output", source.string(),
                                         "--emitter-representation", emitterRepresentation()});
            }
            if (selectedConfig.empty()) {
                addManualRunArguments(args, cwd);
            } else {
                args.insert(args.end(), {"--config", selectedConfigPath().string()});
            }
            std::string snapshotBsdf;
            if (!workspace.empty()) {
                const auto seed = reserveDirectory(expandedPath(output.data(), cwd) / ".viewer_seeds", "seed_");
                auto saved = readJson(workspace);
                if (!saved.IsMap()) throw std::runtime_error("Invalid snapshot workspace");
                std::filesystem::copy_file(saved["pointcloud"].as<std::string>(), seed / "points.ply");
                saved["pointcloud"] = (seed / "points.ply").string();
                const std::filesystem::path sourceScene = saved["source_scene"].as<std::string>();
                if (sourceScene.parent_path() == workspace.parent_path()) {
                    std::filesystem::copy_file(sourceScene, seed / "scene.xml");
                    saved["source_scene"] = (seed / "scene.xml").string();
                }
                snapshotBsdf = saved["surfel_bsdf"].as<std::string>("");
                if (saved["emitter_response_matrix"]) {
                    std::ostringstream response;
                    writeJsonValue(response, saved["emitter_response_matrix"]);
                    args.insert(args.end(), {"--emitter-response-matrix", response.str()});
                }
                writeJsonAtomic(seed / "workspace.json", saved);
                args.insert(args.end(), {"--viewer-workspace", (seed / "workspace.json").string()});
            }
            if (selectedConfig.empty()) lighting.appendArguments(args, snapshotBsdf);
        }
        void saveTrainingPreferences() {
            try {
                auto saved = readJson(preferences);
                if (!saved.IsMap()) saved = YAML::Node(YAML::NodeType::Map);
                saved["densification"] = densification.preferences();
                saved["traversal"] = traversal.preferences();
                writeJsonAtomic(preferences, saved);
            } catch (const std::exception& error) {
                message = "Could not save training preferences. " + std::string(error.what());
            }
        }
        void launch(const std::filesystem::path& workspace = {},TrainingLaunch mode=TrainingLaunch::Primary) {
            if(process.active())throw std::runtime_error("A reconstruction is already running");
            if(openingSaved())throw std::runtime_error("Wait for the saved reconstruction to finish loading");
            if(initializingDataset())throw std::runtime_error("Wait for the dataset to finish loading");
            const auto cwd = expandedPath(workingDirectory.data(), std::filesystem::current_path());
            auto args=trainingCommand(cwd);
            const bool continuing=continuesSavedRun(mode);
            if (mode == TrainingLaunch::Emitter) {
                addEmitterArguments(args, cwd);
            } else {
                if (continuing) addContinuationArguments(args, cwd);
                else addNewRunArguments(args,cwd,workspace);
                if (!continuing || !usingBasis()) traversal.appendArguments(args, continuing);
            }
            process.launch(expandedPath(output.data(), cwd), cwd, args);
            latestMesh.clear();
            requestedMeshToggle.reset();
            failureNotice.clear();revealFailure=false;
            openedReconstruction.reset();
            basisSelected = false;
            status = YAML::Node(); live = YAML::Node(); runConfig = YAML::Node();
            appliedParameters.reset();
            metrics.reset();geometryMetrics.reset();statusLossMetrics.reset();stopRequested=false;
            logReader.reset();log.clear();selectableLog.clear();adjointKernelStatus.clear();
            trainingActivity.clear();
            trainingActivityTimer.finish();
            checkpointNavigation.reset();checkpointSelection.reset();historyPath.clear();
            plottedIteration = viewedIteration = loadedGeneration = 0; view = TrainingView::Live;
            YAML::Node saved;
            saved["dataset"] = std::string(dataset.data()); saved["output"] = std::string(output.data());
            saved["emitter_dataset"] = std::string(emitterDataset.data());
            saved["emitter_ply"] = std::string(emitterPly.data());
            saved["emitter_reconstruction_output"] = useFixedEmitters ? fixedEmitterOutput.data() : "";
            saved["emitter_representation"] = emitterRepresentation();
            saved["ground_truth"] = std::string(groundTruth.data());
            saved["working_directory"] = std::string(workingDirectory.data());
            if (detectedPython != python.data()) saved["python"] = std::string(python.data());
            if (detectedModuleDirectory != moduleDirectory.data()) saved["module_directory"] = std::string(moduleDirectory.data());
            saved["dataset_root"]=std::string(datasetRoot.data());
            saved["training_config"] = selectedConfig;
            saved["environment_preferences_version"] = jsonNumber(environmentPreferencesVersion);
            saved["geometry_control_runs"]=controlRuns;
            try {
                densification.rememberCurrentProfile();
                saved["densification"] = densification.preferences();
                saved["traversal"] = traversal.preferences();
                writeJsonAtomic(preferences, saved);
            } catch (...) {} // A launched job must not be reported as a failed launch.
            message = continuing?"Continuing from the saved checkpoint; waiting for the first live scene":
                "Training launched; waiting for the first live scene";
        }

        void drawHyperparameters() {
            if (!ui::section("Hyperparameters")) return;
            const bool running = process.active();
            if (running && !appliedParameters) {
                ImGui::TextWrapped("Waiting for the optimizer to report its values.");
                return;
            }
            ImGui::TextUnformatted(running ? "Current run" : "New reconstruction");
            ImGui::TextWrapped("%s", running ? "Click a value to edit, then apply the changes." :
                "Type a value to use it when you start a new run. Blank fields use config.py.");
            const bool awaiting = running && pending();
            const bool fixed = running ? reconstructionSetting(recordedConfig(), "emitter_reconstruction_output").IsScalar()
                                       : useFixedEmitters;
            ImGui::BeginDisabled(running && (awaiting || stopRequested));
            if (ImGui::BeginTable("HyperparameterValues", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Parameter", ImGuiTableColumnFlags_WidthStretch, .57f);
                ImGui::TableSetupColumn("Edit value", ImGuiTableColumnFlags_WidthStretch, .43f);
                ImGui::TableHeadersRow();
                for (std::size_t i = 0; i < launchParameters.size(); ++i) {
                    trainingParameterRow(trainingParameterLabels[i]);
                    if (fixed && std::string_view(trainingParameterNames[i]) == "learning_rate_emission") {
                        ImGui::TextDisabled("Fixed at 0");
                        continue;
                    }
                    ImGui::PushID(static_cast<int>(i));
                    if (running) {
                        ImGui::InputDouble("##live", &liveParameters[i], 0, 0, "%.9g");
                        if (liveParameters[i] != (*appliedParameters)[i])
                            ImGui::TextDisabled("In use %s", trainingNumber((*appliedParameters)[i]).c_str());
                    } else {
                        auto& text = launchParameters[i];
                        ImGui::InputTextWithHint("##launch", "config.py", text.data(), text.size(),
                            ImGuiInputTextFlags_CharsScientific);
                        if (text[0] && !trainingParameterValue(text.data()))
                            ImGui::TextWrapped("Enter a non-negative number.");
                    }
                    ImGui::PopID();
                }
                ImGui::EndTable();
            }
            ImGui::EndDisabled();
            if (running) {
                const bool changed = liveParameters != *appliedParameters;
                ImGui::BeginDisabled(!changed || awaiting || stopRequested);
                if (ImGui::Button("Apply at next iteration", ImVec2(-1, 0))) send("tune", true);
                ImGui::EndDisabled();
                ImGui::TextDisabled("%s", !changed ? "Shown values are in use." :
                    awaiting ? "Waiting for the optimizer." : "Edits waiting to be applied.");
                const auto error = status["command_error"];
                if (changed && !awaiting && error.IsScalar() && !error.Scalar().empty())
                    ImGui::TextWrapped("%s", error.Scalar().c_str());
            }
            ImGui::TextWrapped("Learning rates are bases for scaling and decay.");
        }
        void drawDatasetPicker() {
            const auto selected=std::find_if(datasets.begin(),datasets.end(),[&](const auto& entry){return entry.directory==std::filesystem::path(dataset.data());});
            const std::filesystem::path path(dataset.data());
            std::string label=selected==datasets.end() ? (dataset[0] ? path.filename().string() : "Choose dataset") : selected->label;
            if (path.filename() == "output" && !path.parent_path().filename().empty())
                label = path.parent_path().filename().string() + " / output";
            const float datasetButtonWidth=28.f;
            ImGui::SetNextItemWidth(-2.f*(datasetButtonWidth+ImGui::GetStyle().ItemSpacing.x));
            if(ImGui::BeginCombo("##Dataset",label.c_str())) {
                for(const auto& entry:datasets) {
                    const bool active=entry.directory==std::filesystem::path(dataset.data());
                    if(ImGui::Selectable((entry.label+(entry.groundTruth?"  ·  GT":"")).c_str(),active))selectDataset(entry);
                    if(active)ImGui::SetItemDefaultFocus();
                }
                if(datasets.empty())ImGui::TextDisabled("No complete datasets found");
                ImGui::Separator();
                if(ImGui::Selectable("Choose dataset folder..."))chooseDatasetFolder();
                ImGui::EndCombo();
            }
            if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",dataset.data());
            ImGui::SameLine();
            if(ui::iconButton("Choose dataset folder",ui::Icon::Folder,false,ImVec2(datasetButtonWidth,ImGui::GetFrameHeight())))chooseDatasetFolder();
            if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)||ImGui::IsItemFocused())
                ImGui::SetTooltip("Choose a dataset from any folder, or paste its path.\nThe folder must contain images/, scene.xml and points.ply.");
            ImGui::SameLine();
            if(ui::iconButton("Refresh dataset library",ui::Icon::Refresh,false,ImVec2(datasetButtonWidth,ImGui::GetFrameHeight())))refreshDatasets();
        }
        static std::string emitterSourceLabel(std::filesystem::path path) {
            if (path.filename().empty()) path = path.parent_path();
            if (path.extension() != ".ply") return path.filename().string();
            auto folder = path.parent_path();
            if (folder.filename() == "points") folder = folder.parent_path();
            return (folder.filename() / path.filename()).string();
        }
        void drawFixedEmitterPicker() {
            if (process.active() || continuesSavedRun()) {
                const auto source = reconstructionSetting(recordedConfig(), "emitter_reconstruction_output");
                if (source.IsScalar()) {
                    const bool mesh = reconstructionSetting(recordedConfig(), "emitter_representation").as<std::string>("surfels") == "mesh";
                    ImGui::TextWrapped("%s from %s", mesh ? "Fixed mesh emitter" : "Fixed surfel emitters",
                                       emitterSourceLabel(source.Scalar()).c_str());
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", source.Scalar().c_str());
                }
                if (process.active()) return;
                ImGui::TextDisabled("Lighting for new reconstructions only");
            }
            ImGui::Checkbox("Use reconstructed emitters", &useFixedEmitters);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Replace the scene's mesh lights and emitter points with fixed lighting from an emitter fit.");
            if (!useFixedEmitters) return;
            drawEmitterType(useMeshEmitter);
            if (ImGui::Button("Choose emitter reconstruction...", ImVec2(-1, 0)))
                openReconstructionBrowser(ReconstructionPurpose::Emitter);
            if (hasCurrentRun() && reconstructionSetting(recordedConfig(), "emitter_reconstruction").as<bool>(false)
                && ImGui::Button("Use current emitter run", ImVec2(-1, 0)))
                set(fixedEmitterOutput, runDirectory().string());
            ui::pathInput("Emitter run folder or PLY", fixedEmitterOutput);
            if (ImGui::IsItemHovered() && fixedEmitterOutput[0]) ImGui::SetTooltip("%s", fixedEmitterOutput.data());
            if (fixedEmitterOutput[0])
                ImGui::TextWrapped("Fixed emitters from %s", emitterSourceLabel(fixedEmitterOutput.data()).c_str());
            else
                ImGui::TextWrapped("Choose a run in the same world coordinates as the dataset.");
        }
        void useCurrentRunAsBasis(const OptimizationFolderAnchor& folder) {
            if (process.active() || openingSaved() || initializingDataset()) return;
            if (hasCurrentRun() && openedReconstruction) {
                basisSelected = true;
                useWorkingSnapshot = false;
            } else if (hasCurrentRun()) {
                // After Stop, the last published preview may be newer than the last saved PLY.
                requestOpenReconstruction(runDirectory(), true);
            } else if (view == TrainingView::SceneFiles && folder.active()) {
                requestOpenReconstruction(folder.runDirectory(), true);
            }
        }
        bool drawBasisActions(bool menu, const OptimizationFolderAnchor& folder) {
            if (process.active()) return false;
            const auto action = [menu](const char* label, float width = -1.f) {
                return menu ? ImGui::MenuItem(label) : ImGui::Button(label, ImVec2(width, 0));
            };
            ImGui::BeginDisabled(openingSaved() || initializingDataset());
            const bool pair = !menu && usingBasis();
            const float width = pair ? (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * .5f : -1.f;
            if (action("Select basis run...", width)) openReconstructionBrowser(ReconstructionPurpose::Basis);
            bool selected = false;
            if (usingBasis()) {
                if (pair) ImGui::SameLine();
                if (action("Clear basis")) basisSelected = false;
            } else if (hasCurrentRun() || (view == TrainingView::SceneFiles && folder.active())) {
                if (action("Use current run as basis")) {
                    useCurrentRunAsBasis(folder);
                    selected = true;
                }
            }
            ImGui::EndDisabled();
            return selected;
        }
        void drawLoadDatasetButton(TrainingLaunch mode) {
            const bool emitter = mode == TrainingLaunch::Emitter;
            const bool ready = emitter ? emitterDataset[0] && emitterPly[0] && !emitterFolderPicker.active()
                                       : dataset[0] && !datasetBrowser.active();
            ImGui::BeginDisabled(!ready || initializingDataset() || openingSaved());
            if (ImGui::Button("Load dataset", ImVec2(-1, 0))) {
                const auto cwd = expandedPath(workingDirectory.data(), std::filesystem::current_path());
                datasetLoadRequest = datasetInputs(mode, cwd);
                message.clear();
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered()) {
                if (emitter) ImGui::SetTooltip("Preview the initial emitter PLY and cameras from scene.xml without starting a fit.");
                else if (useFixedEmitters) ImGui::SetTooltip("Preview points.ply and the original scene. Fixed emitters are applied when training starts.");
                else ImGui::SetTooltip("Preview points.ply, cameras and the rest of scene.xml without starting training.");
            }
        }
        bool drawEmitterSetup() {
            ImGui::SeparatorText("Emitter reconstruction");
            ImGui::TextWrapped("Fit emissive surfels to the HDR images and silhouettes in masks/. Only the cameras from scene.xml are used.");
            ImGui::Spacing();
            auto folder = std::filesystem::path(emitterDataset.data()).lexically_normal();
            if (folder.filename().empty()) folder = folder.parent_path();
            const auto label = folder.parent_path().filename() / folder.filename();
            if (label.empty()) ImGui::TextDisabled("Dataset folder");
            else ImGui::TextDisabled("Dataset folder  ·  %s", label.c_str());
            const float size = ImGui::GetFrameHeight();
            ImGui::SetNextItemWidth(-size - ImGui::GetStyle().ItemSpacing.x);
            if (ImGui::InputText("##EmitterDataset", emitterDataset.data(), emitterDataset.size()))
                message.clear();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", emitterDataset.data());
            ImGui::SameLine();
            if (ui::iconButton("Choose emitter dataset", ui::Icon::Folder, false, ImVec2(size, size))) {
                const auto cwd = expandedPath(workingDirectory.data(), std::filesystem::current_path());
                emitterFolderPicker.open(expandedPath(emitterDataset.data(), cwd), "Choose emitter dataset");
            }
            if (ui::pathInput("Initial emitter PLY", emitterPly)) message.clear();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Use an absolute path or a filename relative to the dataset folder.");
            drawLoadDatasetButton(TrainingLaunch::Emitter);
            ImGui::Spacing();
            ImGui::SeparatorText(emitterConfig);
            if (reconstructionSetting(emitterPreset, "emitter_reconstruction").as<bool>(false)) {
                ImGui::Text("%d iterations  ·  Emission LR %.4g", emitterPreset["iterations"].as<int>(0),
                            emitterPreset["learning_rate_emission"].as<double>(0));
                if (emitterPreset["save_final_mesh"].as<bool>(true))
                    ImGui::TextDisabled("Final emitter mesh  ·  mesh/fuse_post.ply");
                ImGui::TextDisabled("Loss weights and start iterations");
                if (ImGui::BeginTable("EmitterLosses", 3, ImGuiTableFlags_RowBg)) {
                    ImGui::TableSetupColumn("Loss");
                    ImGui::TableSetupColumn("Weight");
                    ImGui::TableSetupColumn("Start");
                    ImGui::TableHeadersRow();
                    const auto row = [&](const char* name, const std::string& key) {
                        ImGui::TableNextColumn(); ImGui::TextUnformatted(name);
                        ImGui::TableNextColumn(); ImGui::Text("%.4g", emitterPreset[key + "_weight"].as<double>(0));
                        ImGui::TableNextColumn(); ImGui::Text("%d", emitterPreset[key + "_start_iteration"].as<int>(0));
                    };
                    row("Depth", "depth_distort");
                    row("Normal", "normal_consistency");
                    row("MLS", "mls");
                    row("Alpha", "alpha_loss");
                    ImGui::EndTable();
                }
            } else ImGui::TextWrapped("Missing or invalid config/%s", emitterConfig);
            if (ImGui::SmallButton("Reload preset")) refreshConfigs();
            ImGui::SameLine();
            if (ImGui::SmallButton("Copy path")) ImGui::SetClipboardText((configDirectory / emitterConfig).c_str());
            if (ui::section("Output")) ui::pathInput("Output root", output);
            if (process.active() && reconstructionSetting(recordedConfig(), "emitter_reconstruction").as<bool>(false))
                drawHyperparameters();
            ImGui::Spacing();
            const bool start = drawRunButtons(ImVec2(-1,32), false, TrainingLaunch::Emitter);
            if (hasCurrentRun() && ImGui::Button("Open output folder", ImVec2(-1,0))) openRunOutputFolder();
            if (!message.empty()) ImGui::TextWrapped("%s", message.c_str());
            return start;
        }
        // Returns true when the user requests a launch; ownership changes live in main.cpp.
        bool drawSetup(bool hasWorkspace, bool previewBusy=false, const OptimizationFolderAnchor& folder = {},
                       bool inspectingMesh = false) {
            bool start = false;
            drawConfigPicker();
            drawBasisActions(false, folder);
            const bool basis = usingBasis();
            const bool manual = !basis && selectedConfig.empty();
            if (basis) {
                const auto& saved = *openedReconstruction;
                ImGui::SeparatorText("Basis run");
                ImGui::TextWrapped("%s", saved.entry.label.c_str());
                ImGui::TextDisabled("%s", runDirectory().filename().string().c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", runDirectory().string().c_str());
                if (const char* reason = continuationUnavailable()) ImGui::TextWrapped("%s", reason);
                else {
                    ImGui::TextWrapped("Checkpoint at iteration %llu. Set a higher total in the YAML's iterations field.",
                                       static_cast<unsigned long long>(continuationCheckpoint().iteration));
                }
            } else if (ui::section("Dataset", ImGuiTreeNodeFlags_DefaultOpen)) {
                drawDatasetPicker();
                drawFixedEmitterPicker();
                drawLoadDatasetButton(TrainingLaunch::New);
                if (manual) {
                    if(groundTruth[0])ImGui::Checkbox("Evaluate with dataset ground truth",&evaluateGroundTruth);
                    else ImGui::TextDisabled("Ground truth optional · not included");
                }
            }
            if (!basis && (manual || hasWorkspace) && ui::section("Run settings", ImGuiTreeNodeFlags_DefaultOpen)) {
                if (manual) {
                    ImGui::Checkbox("Override run settings from config.py",&overrideRunSettings);
                    if(overrideRunSettings) {ImGui::SetNextItemWidth(-1);ImGui::InputInt("##iterations",&iterations);ImGui::TextDisabled("Target iterations");}
                    else ImGui::TextWrapped("Iterations and checkpoint cadence use config.py.");
                }
                if (hasWorkspace)
                    ImGui::Checkbox(hasCurrentRun() ? "Initialize from edited snapshot" : "Initialize from current scene", &useWorkingSnapshot);
            }
            if (!hasWorkspace) useWorkingSnapshot = false;
            if (!basis && (manual || continuesSavedRun()) && ui::section("Lighting & gradients")) {
                const auto& config = recordedConfig();
                if (hasCurrentRun() && config.IsMap()) {
                    const auto method = reconstructionRendererSetting(config, "integrator").as<std::string>("direct");
                    const auto material = reconstructionRendererSetting(config, "surfel_bsdf").as<std::string>("lambertian");
                    ImGui::TextWrapped("%s uses %s with %s.", openedReconstruction ? "Saved run" : "Current run",
                                       method.c_str(), material.c_str());
                    const auto primal = reconstructionRendererSetting(config, "path_samples");
                    const auto adjointSpp = reconstructionRendererSetting(config, "adjoint_spp");
                    if (primal.IsScalar() && adjointSpp.IsScalar())
                        ImGui::Text("SPP   Forward %d   Adjoint %d", primal.as<int>(), adjointSpp.as<int>());
                    if (method != "direct") {
                        const int forward = reconstructionRendererSetting(config, "path_bounces").as<int>(4);
                        const int adjoint = reconstructionRendererSetting(config, "adjoint_bounces").as<int>(forward);
                        ImGui::Text("Max bounces   Forward %d   Adjoint %d", forward, std::min(adjoint, forward));
                    }
                    if (continuesSavedRun())
                        ImGui::Checkbox("Apply these overrides on Continue", &overrideSavedLighting);
                    ImGui::TextDisabled(continuesSavedRun() && overrideSavedLighting ?
                        "Unset fields inherit the saved run." : "New run settings");
                }
                lighting.draw(useWorkingSnapshot);
            }
            if (ui::section("Python environment")) {
                ImGui::SetNextItemWidth(-1);
                ui::pathInput("Python executable",python);
                ui::pathInput("Working directory",workingDirectory);
                ui::pathInput("Native module directory",moduleDirectory);
                if(ImGui::Button("Use detected environment")) {
                    set(python,detectedPython); set(moduleDirectory,detectedModuleDirectory);
                }
                ImGui::TextWrapped("Leave module directory empty to inherit PYTHONPATH. Select the same Python environment used by your training script.");
            }
            if(ui::section("Run options")) {
                if (manual && overrideRunSettings) {
                    ImGui::InputInt("PLY interval", &snapshotInterval);
                }
                ImGui::DragFloat("Live interval (s)", &liveInterval, .1f, .1f, 60.f, "%.1f");
                ui::pathInput("Output root",output);
                if (!basis) {
                    ui::pathInput("Dataset library",datasetRoot);
                    if(ImGui::Button("Rescan library"))refreshDatasets();
                    ImGui::SameLine();if(ImGui::Button("Open library folder"))openDatasetLibrary();
                }
                if (manual) ui::pathInput("GT override",groundTruth);
            }
            if (manual || process.active()) drawHyperparameters();
            const char* recordedTitle = openedReconstruction ? "Saved run values" :
                process.active() ? "Current run values" : "Last run values";
            if (!basis && traversal.draw(recordedConfig(), recordedTitle, continuesSavedRun())) saveTrainingPreferences();
            if (manual && densification.draw(recordedConfig(), recordedTitle)) saveTrainingPreferences();
            if (!basis && !manual) DensificationControls::drawRecordedSettings(recordedConfig(), "Recorded densification settings");
            if(!basis && continuesSavedRun())
                ImGui::TextWrapped("Continue %s to %llu iterations %s.",openedReconstruction->entry.label.c_str(),
                                   static_cast<unsigned long long>(completionIteration(openedReconstruction->config)),
                                   overrideSavedLighting || traversal.applyOnContinue ?
                                       "with the selected overrides" : "using saved settings");
            start=drawRunButtons(ImVec2(-1,32),previewBusy&&useWorkingSnapshot);
            if(!basis && continuesSavedRun()) {
                if(openingSaved())ImGui::BeginDisabled();
                if(ImGui::Button("Mark as completed",ImVec2(-1,0)))markSavedRunCompleted();
                if(openingSaved())ImGui::EndDisabled();
            }
            if(process.active()||openingSaved())ImGui::BeginDisabled();
            if(ImGui::Button("Open previous reconstruction...",ImVec2(-1,0)))openReconstructionBrowser();
            if(process.active()||openingSaved())ImGui::EndDisabled();
            if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("%s",process.active()?
                "Stop the current reconstruction before opening a saved run.":"Restore a saved scene, loss history and GT metrics from an output folder.");
            drawLatestMeshButton(inspectingMesh, -1.f);
            drawFinalMeshButton(folder, -1.f);
            const bool canOpenOutput=hasCurrentRun();
            ImGui::BeginDisabled(!canOpenOutput);
            if(ImGui::Button("Open output folder",ImVec2(-1,0)))openRunOutputFolder();
            ImGui::EndDisabled();
            if(!canOpenOutput&&ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%s",initializingDataset()?"Loading the dataset.":"Start a reconstruction to create an output folder for this scene.");
            if (!message.empty()) ImGui::TextWrapped("%s", message.c_str());
            return start;
        }
        void drawProgress(bool& visible, const OptimizationFolderAnchor& folder = {}, bool inspectingMesh = false) {
            if (revealFailure || requestedMonitorTab >= 0) {
                visible = true;
                ImGui::SetNextWindowCollapsed(false);
                ImGui::SetNextWindowFocus();
                revealFailure = false;
            }
            if (!visible) return;
            if (!ImGui::Begin("Run monitor", &visible)) {
                ImGui::End();
                return;
            }
            folderHistory.update(view == TrainingView::SceneFiles ? folder.runDirectory() : std::filesystem::path{});
            const bool showingFolder = !folderHistory.directory.empty();
            const auto& runLoss = metrics.iterations.empty() && !openedReconstruction ? statusLossMetrics : metrics;
            const auto& lossHistory = showingFolder ? folderHistory.loss : runLoss;
            const auto& geometryHistory = showingFolder ? folderHistory.geometry : geometryMetrics;
            // Training writes the resolved objective before publishing loss samples.
            selectObjectiveRun(lossHistory.iterations.empty() ? std::filesystem::path{} :
                               showingFolder ? folderHistory.directory : runDirectory());
            if (!failureNotice.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, ui::accent);
                ImGui::TextWrapped("%s", failureNotice.c_str());
                ImGui::PopStyleColor();
            }
            if (process.active() && !stopRequested && !trainingActivity.empty()) {
                const auto pos = ImGui::GetCursorScreenPos();
                const float line = ImGui::GetTextLineHeight();
                ui::drawSpinner(ImVec2(pos.x + line * .5f, pos.y + line * .5f), line * .34f);
                ImGui::Dummy(ImVec2(line, line));
                ImGui::SameLine();
                const auto seconds = trainingActivityTimer.elapsedMilliseconds() / 1000;
                if (seconds > 0) ImGui::TextWrapped("%s  ·  %lld s elapsed", trainingActivity.c_str(), seconds);
                else ImGui::TextWrapped("%s", trainingActivity.c_str());
                if (!adjointKernelStatus.empty()) ImGui::TextWrapped("%s", adjointKernelStatus.c_str());
            }
            if (showingFolder) ImGui::TextWrapped("Graphs from %s", folderHistory.directory.string().c_str());
            const int requested=requestedMonitorTab;requestedMonitorTab=-1;
            if(ImGui::BeginTabBar("MonitorTabs")) {
                if(ImGui::BeginTabItem("Progress",nullptr,requested==0?ImGuiTabItemFlags_SetSelected:0)) {
                    const bool disabled=!process.active()||pending()||stopRequested||state()=="finalizing";
                    if(ImGui::BeginTable("RunOverview",3,ImGuiTableFlags_SizingStretchSame|ImGuiTableFlags_BordersInnerV)) {
                        ImGui::TableNextColumn();
                        ImGui::TextDisabled("Reconstruction objective");
                        if(!lossHistory.iterations.empty())lossHistory.plot("Objective",objectiveSeries,rollingMetrics,metricWindow,logMetrics,100,true);
                        else if(showingFolder) ImGui::TextDisabled("Waiting for metrics.csv");
                        else ImGui::TextWrapped("%s", process.active() ? "Waiting for the first objective measurement." :
                            "Start a reconstruction to track its objective here.");
                        ImGui::TableNextColumn();
                        ImGui::Text("Iteration %llu / %llu",static_cast<unsigned long long>(integer("iteration")),static_cast<unsigned long long>(integer("target_iteration")));
                        runLoss.drawRecentRate(runLoss.recentIterationRate());
                        const double elapsed = lossHistory.latest("total_time_sec");
                        if (std::isfinite(elapsed) && elapsed >= 0)
                            ImGui::Text("%s: %.1f s", showingFolder ? "Folder total iteration time" : "Total iteration time", elapsed);
                        const float progress=integer("target_iteration") ? static_cast<float>(integer("iteration"))/integer("target_iteration") : 0;
                        ImGui::ProgressBar(progress,ImVec2(-1,7),"");
                        ImGui::TextDisabled("Viewing %llu  ·  Saved %llu",static_cast<unsigned long long>(viewedIteration),static_cast<unsigned long long>(integer("saved_iteration")));
                        ImGui::TextDisabled("%s", sceneStatus());
                        ImGui::TableNextColumn();
                        ImGui::TextColored(process.active()?ui::green:ui::muted,"%s",progressState().c_str());
                        if(ImGui::IsItemHovered())ImGui::SetTooltip("%s\n%s",runDirectory().string().c_str(),openedReconstruction?"Saved output opened for inspection.":"Closing this viewer stops its reconstruction.");
                        if (!drawFinalMeshButton(folder)) {
                            ImGui::BeginDisabled(disabled);
                            if(ImGui::Button(state()=="paused"?"Continue":"Pause"))send(state()=="paused"?"resume":"pause");
                            ImGui::EndDisabled();
                            if(process.active()) {ImGui::SameLine();drawStopButton(ImVec2(0,0));}
                        }
                        drawLatestMeshButton(inspectingMesh);
                        if(pending())ImGui::TextDisabled("Waiting for iteration boundary");
                        else if(!openedReconstruction&&process.exitCode) {
                            if(stopRequested)ImGui::TextDisabled("Stopped by user");
                            else ImGui::TextDisabled("Process exited: %d",*process.exitCode);
                        }
                        else if(status["iteration_ms"].IsScalar()) {
                            try {
                                const float milliseconds=status["iteration_ms"].as<float>();
                                if(std::isfinite(milliseconds)&&milliseconds>0)
                                    ImGui::TextDisabled("Update %.1f ms  ·  %.2f it/s",milliseconds,1000.f/milliseconds);
                            }catch(...){}
                        }
                        ImGui::EndTable();
                    }
                    if(disabled||stopRequested)ImGui::BeginDisabled();
                    if(ImGui::Button("Save checkpoint"))send("save");
                    ImGui::SameLine();
                    const bool emitterFit = reconstructionSetting(recordedConfig(), "emitter_reconstruction").as<bool>(false);
                    ImGui::Checkbox(emitterFit ? "Include mesh" : "Include mesh + GLB", &includeCheckpointMesh);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", emitterFit
                        ? "Also extract a reusable emitter mesh for this checkpoint."
                        : "Also extract the mesh and bake a textured GLB for this checkpoint.");
                    if(disabled||stopRequested)ImGui::EndDisabled();
                    for(const char* key:{"command_error","preview_error"})if(status[key].IsScalar()&&!status[key].as<std::string>().empty())ImGui::TextWrapped("%s",status[key].as<std::string>().c_str());
                    ImGui::Checkbox("Rolling window",&rollingMetrics);ImGui::SameLine();
                    if(ImGui::SmallButton("Metrics..."))requestedMonitorTab=1;
                    ImGui::SameLine();
                    if(std::isfinite(geometryHistory.latest("cd")))ImGui::Text("CD %.5g  Accuracy %.5g  Completion %.5g",geometryHistory.latest("cd"),geometryHistory.latest("accuracy"),geometryHistory.latest("completion"));
                    ImGui::EndTabItem();
                }
                if(ImGui::BeginTabItem("Metrics",nullptr,requested==1?ImGuiTabItemFlags_SetSelected:0)) {drawMetrics(lossHistory,geometryHistory);ImGui::EndTabItem();}
                if(ImGui::BeginTabItem("Checkpoints",nullptr,requested==2?ImGuiTabItemFlags_SetSelected:0)) {drawCheckpoints();ImGui::EndTabItem();}
                if(ImGui::BeginTabItem("Log",nullptr,requested==3?ImGuiTabItemFlags_SetSelected:0)) {
                    if(ImGui::Button("Copy log"))ImGui::SetClipboardText(log.c_str());
                    ImGui::SameLine();
                    const bool hasCommand=openedReconstruction?!openedReconstruction->launchCommand.empty():!process.arguments.empty();
                    if(!hasCommand)ImGui::BeginDisabled();
                    if(ImGui::Button("Copy launch command"))ImGui::SetClipboardText(openedReconstruction?openedReconstruction->launchCommand.c_str():shellDisplay(process.arguments).c_str());
                    if(!hasCommand)ImGui::EndDisabled();
                    ImGui::SameLine(); ImGui::TextDisabled("%s",runDirectory().filename().string().c_str());
                    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",runDirectory().string().c_str());
                    if (!openedReconstruction && process.launched())
                        ImGui::TextWrapped("Log file: %s", (process.directory / "training.log").string().c_str());
                    if(openedReconstruction&&log.empty())ImGui::TextDisabled("No training log was retained for this reconstruction.");
                    drawLogText(); ImGui::EndTabItem();
                }
                ImGui::EndTabBar();
            }
            ImGui::End();
        }
        void drawLogText() {
            // Focus alone must not stop progress updates. Only an actual text
            // selection holds the buffer steady for copying.
            const auto id=ImGui::GetID("##TrainingLog");
            auto* parent=ImGui::GetCurrentWindow();
            auto* child=logScrollInput==id?ImGui::FindWindowByID(logScrollWindow):nullptr;
            if(child&&(child->ParentWindow!=parent||child->ChildId!=id))child=nullptr;
            auto* state=ImGui::GetInputTextState(id);
            const bool selecting=ImGui::GetActiveID()==id&&state&&state->HasSelection();
            // A wheel gesture can set a pending scroll target before the child
            // begins. Respect that target as well as scrollbar position, so
            // appended output cannot pull someone away from older lines.
            constexpr float tail=1.0e9f;
            if(child) {
                const float requested=child->ScrollTarget.y;
                const float position=requested!=FLT_MAX&&requested!=tail?requested:child->Scroll.y;
                const bool follow=!selecting&&position>=child->ScrollMax.y-1.f;
                if(follow)ImGui::SetScrollY(child,tail);
                else if(child->ScrollTarget.y==tail)child->ScrollTarget.y=FLT_MAX;
            }
            if(!selecting)selectableLog=log;
            ImGui::InputTextMultiline("##TrainingLog",selectableLog.data(),selectableLog.size()+1,
                ImVec2(-1,std::max(ImGui::GetContentRegionAvail().y,ImGui::GetFrameHeight()*2)),
                ImGuiInputTextFlags_ReadOnly);
            if(!child)for(auto* window:parent->DC.ChildWindows)if(window->ChildId==id) {
                logScrollInput=id;logScrollWindow=window->ID;
                if(!selecting)ImGui::SetScrollY(window,tail);
                break;
            }
        }
        static constexpr float stopButtonWidth=60.f;
        bool drawRunButtons(ImVec2 size,bool previewBlocked=false, TrainingLaunch mode=TrainingLaunch::Primary) {
            const bool running=process.active();
            if(running&&size.x<0)size.x=std::max(1.f,ImGui::GetContentRegionAvail().x-stopButtonWidth-ImGui::GetStyle().ItemSpacing.x);
            const bool start=drawStartButton(size,previewBlocked,mode);
            if(running) {ImGui::SameLine();drawStopButton(ImVec2(stopButtonWidth,size.y));}
            return start;
        }
        bool drawStopButton(ImVec2 size) {
            if(!process.active())return false;
            const bool disabled=stopRequested;
            if(disabled)ImGui::BeginDisabled();
            const bool pressed=ImGui::Button("Stop###StopReconstruction",size);
            if(disabled)ImGui::EndDisabled();
            if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%s",stopRequested?"Stopping reconstruction...":
                    "Stop reconstruction and keep the last displayed scene and existing checkpoints.");
            if(pressed&&!disabled)send("stop");
            return pressed&&!disabled;
        }
        void drawStopDialog() {
            constexpr const char* title = "Stopping reconstruction";
            const bool stopping = stopRequested && process.active();
            const bool popupOpen = ImGui::IsPopupOpen(title);
            if (!stopping && !popupOpen) return;
            if (stopping && !popupOpen) ImGui::OpenPopup(title);
            ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(.5f, .5f));
            if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
            if (stopping) {
                const bool forcing = process.shutdownRequested();
                const float lineHeight = ImGui::GetTextLineHeight();
                const auto position = ImGui::GetCursorScreenPos();
                ui::drawSpinner(ImVec2(position.x + lineHeight * .5f, position.y + lineHeight * .5f), lineHeight * .34f);
                ImGui::Dummy(ImVec2(lineHeight, lineHeight));
                ImGui::SameLine();
                ImGui::TextUnformatted(forcing ? "Force shutdown requested." : stopRequestError.empty()
                    ? "Waiting for the optimizer to exit." : "Could not request a clean stop.");
                ImGui::Spacing();
                ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetFontSize() * 24.f);
                if (!forcing && !stopRequestError.empty()) ImGui::TextUnformatted(stopRequestError.c_str());
                ImGui::TextUnformatted("Forcing shutdown can require kernel recompilation on the next run.");
                ImGui::PopTextWrapPos();
                ImGui::Spacing();
                ImGui::BeginDisabled(forcing);
                if (ImGui::Button("Force shutdown")) {
                    process.poll();
                    process.shutdown();
                }
                ImGui::EndDisabled();
            } else {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
        [[nodiscard]] const char* startUnavailable(bool previewBlocked, TrainingLaunch mode=TrainingLaunch::Primary) const {
            if (process.active()) return "A reconstruction is running. You can launch another after it exits.";
            if (openingSaved()) return "A saved reconstruction is loading.";
            if (initializingDataset()) return "Loading the dataset.";
            if (mode == TrainingLaunch::Emitter) {
                if (emitterFolderPicker.active()) return "Finish choosing the emitter dataset.";
                if (!emitterDataset[0] || !emitterPly[0]) return "Choose an emitter dataset and initial PLY.";
                if (!reconstructionSetting(emitterPreset, "emitter_reconstruction").as<bool>(false))
                    return "Reload a valid config/emitter_default.yaml.";
                return nullptr;
            }
            if (continuesSavedRun(mode)) return continuationUnavailable();
            if (useFixedEmitters && !fixedEmitterOutput[0]) return "Choose an emitter reconstruction folder or PLY.";
            return previewBlocked ? "Wait for the current preview before starting from an edited snapshot." : nullptr;
        }
        [[nodiscard]] const char* startLabel() const {
            if (usingBasis()) return "Continue optimizing";
            return continuesSavedRun() ? "Continue with saved settings" : "Start reconstruction";
        }
        void drawStartTooltip(const char* unavailable, TrainingLaunch mode=TrainingLaunch::Primary) const {
            if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) return;
            if (unavailable) ImGui::SetTooltip("%s", unavailable);
            else if (mode == TrainingLaunch::Emitter)
                ImGui::SetTooltip("Start a fresh run from the selected emitter PLY using %s.", emitterConfig);
            else if (continuesSavedRun(mode)) {
                ImGui::SetTooltip("Continue %s from iteration %llu with %s.\nSave to a new run folder. Adam moments and RNG state restart.",
                    openedReconstruction->entry.label.c_str(), static_cast<unsigned long long>(continuationCheckpoint().iteration),
                    usingBasis() ? selectedConfig.c_str() : "the saved settings");
            }
        }
        bool drawRunMenuItem(bool previewBlocked) {
            if (process.active()) {
                if (ImGui::MenuItem("Stop reconstruction", nullptr, false, !stopRequested)) send("stop");
                return false;
            }
            const char* unavailable = startUnavailable(previewBlocked);
            const bool pressed = ImGui::MenuItem(startLabel(), nullptr, false, !unavailable);
            drawStartTooltip(unavailable);
            return pressed;
        }
        bool drawStartButton(ImVec2 size, bool previewBlocked=false, TrainingLaunch mode=TrainingLaunch::Primary) {
            const bool running=process.active();
            const char* unavailable=startUnavailable(previewBlocked, mode);
            const bool disabled=unavailable!=nullptr;
            const auto phase=running?state():std::string{};
            const char* caption=!running?(mode == TrainingLaunch::Emitter ? "Start emitter reconstruction" : startLabel()):
                phase=="stopping"?"Stopping...":
                phase=="finalizing"||phase=="completed"||phase=="stopped"?"Finalizing...":
                phase=="paused"?"Paused":"Reconstructing...";
            const std::string label=std::string(caption)+"###StartReconstruction";
            if(disabled)ImGui::BeginDisabled();
            ImGui::PushStyleColor(ImGuiCol_Button,ui::accent);
            ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(.13f,.11f,.09f,1));
            const bool pressed=ImGui::Button(label.c_str(),size);
            ImGui::PopStyleColor(2);
            const auto min=ImGui::GetItemRectMin(),max=ImGui::GetItemRectMax();
            if(disabled)ImGui::EndDisabled();
            if(running) {
                const float text=ImGui::CalcTextSize(caption).x;
                const ImVec2 center(min.x+std::max(9.f,(max.x-min.x-text)*.5f-12.f),(min.y+max.y)*.5f);
                ui::drawSpinner(center, 5.f);
            }
            drawStartTooltip(unavailable, mode);
            return pressed&&!disabled;
        }
        void drawCheckpoints() {
            if(!hasRun()) {ImGui::TextWrapped("Start or open a reconstruction to browse its saved checkpoints.");return;}
            const auto saved=checkpoints();
            ImGui::Text("Viewing iteration %llu · training %llu",static_cast<unsigned long long>(viewedIteration),static_cast<unsigned long long>(integer("iteration")));
            if(ImGui::Button(process.active()&&!openedReconstruction?"Live (R)":"Latest (R)"))checkpointNavigation=0;
            ImGui::SameLine();if(ImGui::Button("-1000 (N)"))checkpointNavigation=-2;
            ImGui::SameLine();if(ImGui::Button("Previous"))checkpointNavigation=-1;
            ImGui::SameLine();if(ImGui::Button("Next"))checkpointNavigation=1;
            ImGui::SameLine();if(ImGui::Button("+1000 (M)"))checkpointNavigation=2;
            ImGui::SameLine();if(ImGui::Button("Latest saved"))checkpointNavigation=kLatestSavedCheckpoint;
            if(saved.empty())ImGui::TextDisabled("Waiting for the first persistent checkpoint");
            else {
                int index=static_cast<int>(checkpointNavigationIndex(saved,view==TrainingView::History?historyIteration:viewedIteration,-1));
                const auto exact=std::lower_bound(saved.begin(),saved.end(),view==TrainingView::History?historyIteration:viewedIteration,[](const auto& item,uint64_t step){return item.iteration<step;});
                if(exact!=saved.end())index=static_cast<int>(exact-saved.begin());
                ImGui::SetNextItemWidth(std::min(500.f,ImGui::GetContentRegionAvail().x));
                if(ImGui::SliderInt("Checkpoint",&index,0,static_cast<int>(saved.size()-1),std::to_string(saved[index].iteration).c_str()))checkpointSelection=static_cast<std::size_t>(index);
                ImGui::SetNextItemWidth(std::min(320.f,ImGui::GetContentRegionAvail().x));
                if(ImGui::BeginCombo("Saved iteration",std::to_string(viewedIteration).c_str())) {
                    for(std::size_t i=0;i<saved.size();++i)if(ImGui::Selectable((std::to_string(saved[i].iteration)+"###checkpoint"+std::to_string(i)).c_str(),view==TrainingView::History&&historyIteration==saved[i].iteration))checkpointSelection=i;
                    ImGui::EndCombo();
                }
                ImGui::TextDisabled("%zu saved checkpoints · %s",saved.size(),openedReconstruction?"saved output inspection":"browsing leaves optimization running");
            }
        }
        void drawMetrics(const TrainingMetrics& lossHistory, const TrainingMetrics& geometryHistory) {
            const auto recentRate = lossHistory.recentIterationRate();
            if (!lossHistory.iterations.empty()) {
                ImGui::Text("Iteration %.0f", lossHistory.iterations.back());
                lossHistory.drawRecentRate(recentRate);
            }
            const float cameras=lossHistory.latest("loss_average_camera_count");
            const float expected=lossHistory.latest("loss_average_expected_camera_count");
            if(cameras<expected) ImGui::TextDisabled("Waiting for camera coverage (%.0f / %.0f)",cameras,expected);
            ImGui::Checkbox("Rolling window##metrics",&rollingMetrics);ImGui::SameLine();
            ImGui::SetNextItemWidth(100);ImGui::InputInt("Window (iterations)",&metricWindow);metricWindow=std::max(1,metricWindow);
            ImGui::SameLine();ImGui::Checkbox("Log vertical scale",&logMetrics);
            refreshControlMetrics();
            const auto& regularizerSeries = TrainingMetrics::depthNormalSeries;
            const auto regularizerTotal = lossHistory.latestRegularizerTotal();
            static const TrainingMetrics::Series geometrySeries{{"cd","Chamfer"},{"accuracy","Accuracy"},{"completion","Completion"}};
            static const auto comparisonSeries=[] {
                auto series=geometrySeries;
                series.emplace_back("control_cd","Control CD");
                return series;
            }();
            const auto combined=controlMetrics.iterations.empty()?std::nullopt:std::optional{geometryHistory.withControlCD(controlMetrics)};
            const auto& distances=combined?*combined:geometryHistory;
            const auto& distanceSeries=combined?comparisonSeries:geometrySeries;
            const bool showDistances=combined.has_value()||!geometryHistory.iterations.empty();
            constexpr const char* imageTitle="Image loss / objective";
            constexpr const char* regularizerTitle="Weighted depth and normal losses";
            constexpr const char* distanceTitle="Ground truth distances";
            const int count=ImGui::GetContentRegionAvail().x>900?3:2;
            if(ImGui::BeginTable("MetricPanels",count,ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextColumn();lossHistory.drawPlotHeading(imageTitle,objectiveSeries);
                if(std::isfinite(regularizerTotal)) ImGui::TextDisabled("Regularizers included in total  %.5g",regularizerTotal);
                ImGui::TableNextColumn();lossHistory.drawPlotHeading(regularizerTitle,regularizerSeries);
                if(count==3&&showDistances) {
                    ImGui::TableNextColumn();distances.drawPlotHeading(distanceTitle,distanceSeries);
                }
                // A separate row keeps plot tops aligned even when a legend wraps.
                ImGui::TableNextRow();
                ImGui::TableNextColumn();lossHistory.drawPlotArea(imageTitle,objectiveSeries,rollingMetrics,metricWindow,logMetrics,120,true);
                ImGui::TableNextColumn();
                lossHistory.drawPlotArea(regularizerTitle,regularizerSeries,rollingMetrics,metricWindow,logMetrics,120,true);
                ImGui::TableNextColumn();
                if(showDistances) {
                    if(count==2)distances.drawPlotHeading(distanceTitle,distanceSeries);
                    distances.drawPlotArea(distanceTitle,distanceSeries,rollingMetrics,metricWindow,logMetrics);
                }
                if(!geometryHistory.iterations.empty()) {
                    ImGui::TextDisabled("Evaluated mesh at iteration %.0f · evaluation distance units",geometryHistory.iterations.back());
                } else if(!folderHistory.directory.empty() || openedReconstruction)ImGui::TextWrapped("No Chamfer, accuracy or completion evaluations were saved for this reconstruction.");
                else if(status.IsMap()&&status["ground_truth"].IsNull())ImGui::TextWrapped("GT evaluation is disabled for this run.");
                else ImGui::TextWrapped("GT Chamfer, accuracy and completion appear after mesh checkpoint evaluation. Configure mesh_extraction_interval in config.py to control evaluation cadence.");
                drawControlPicker();
                ImGui::EndTable();
            }
            if (lossHistory.columns.contains("loss_mls_raw") && ImGui::TreeNode("Quadratic MLS")) {
                lossHistory.plot("Recorded quadratic MLS loss",
                    {{"loss_mls_raw","Raw (left)"},{"loss_mls_weighted","Weighted (right)"}},
                    rollingMetrics,metricWindow,logMetrics,120,true);
                lossHistory.plot("Valid quadratic fits",{{"mls_valid","Anchors"}},
                    rollingMetrics,metricWindow,false,100,false,true);
                ImGui::TreePop();
            }
            if(ImGui::TreeNodeEx("Geometry / density / runtime",ImGuiTreeNodeFlags_DefaultOpen)) {
                if(ImGui::BeginTable("PopulationPanels",3,ImGuiTableFlags_SizingStretchSame)) {
                    ImGui::TableNextColumn();lossHistory.plot("Primitive population",{{"num_points","Surfels"},{"densification_clone_points_active","Clones"},{"densification_split_points_active","Splits"}},rollingMetrics,metricWindow,false,120,false,true);
                    ImGui::TableNextColumn();
                    const auto& alphaSeries = lossHistory.alphaRegularizers();
                    const bool withMls = alphaSeries.size() == 2;
                    lossHistory.plot(withMls ? "Weighted MLS and alpha losses" : "Weighted alpha loss",
                                     alphaSeries,rollingMetrics,metricWindow,logMetrics,120,withMls);
                    ImGui::TableNextColumn();lossHistory.plotIterationRate(recentRate,rollingMetrics,metricWindow);
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();lossHistory.plot("Cumulative pruning",{{"prune_scale_area_points","Area"},{"prune_opacity_points","Opacity"},{"prune_inactive_transport_points","Transport"}},rollingMetrics,metricWindow,false,120,false,true,true);
                    ImGui::EndTable();
                }
                ImGui::TreePop();
            }
            if(ImGui::TreeNode("Raw regularizers / gradients")) {
                lossHistory.plot("Raw consistency terms",{{"loss_normal_consistency_raw_mean","Normal"},{"loss_depth_distortion_raw_mean","Depth"},{"loss_intra_slab_depth_raw_mean","Slab"}},rollingMetrics,metricWindow,logMetrics);
                lossHistory.plot("Position gradient norms",{{"grad_position_renderer_norm","RGB"},{"grad_position_surface_regularizer_norm","Regularizer"},{"grad_position_total_norm","Total"}},rollingMetrics,metricWindow,logMetrics);
                lossHistory.plot("Opacity gradients",{{"grad_opacity_total_norm","Norm"},{"grad_opacity_total_max","Maximum"}},rollingMetrics,metricWindow,logMetrics);
                ImGui::TreePop();
            }
            if(ImGui::TreeNode("All recorded metrics (latest row)")) {
                if(ImGui::BeginTable("AllMetricValues",2,ImGuiTableFlags_BordersInnerH|ImGuiTableFlags_SizingStretchProp)) {
                    for(const auto& [name,value]:lossHistory.latestText) {ImGui::TableNextRow();ImGui::TableNextColumn();ImGui::TextUnformatted(name.c_str());ImGui::TableNextColumn();ImGui::TextUnformatted(value.c_str());}
                    for(const auto& [name,value]:geometryHistory.latestText) {ImGui::TableNextRow();ImGui::TableNextColumn();ImGui::Text("GT %s",name.c_str());ImGui::TableNextColumn();ImGui::TextUnformatted(value.c_str());}
                    ImGui::EndTable();
                }
                ImGui::TreePop();
            }
        }
    };
}
