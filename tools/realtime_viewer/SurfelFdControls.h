#pragma once
#include "TrainingControls.h"

namespace viewer {
    class SurfelFdControls {
        enum class Job { Idle, Export, Check };
        TrainingSession process_;
        TrainingLog reader_;
        std::filesystem::path repository_, catalogDirectory_, output_;
        std::string python_, module_, log_, message_, current_, lastFollowed_;
        YAML::Node catalog_, progress_;
        Job job_ = Job::Idle;
        size_t selected_ = 0;
        bool follow_ = false, normals_ = true, fullRun_ = false;
        std::array<char,128> probe_{};
        int samples_ = 0, pixels_ = 0, batches_ = 0, seed_ = 0;
        float stepFactor_ = 1.f;
        std::chrono::steady_clock::time_point nextPoll_{};

        static bool hasProbeOptions(const std::string& scene) {
            return scene != "slab_crossing" && scene != "volume_to_plane" && scene != "normal_consistency_beta";
        }

        void start(Job job, const std::string& scene = {}, bool resume = false) {
            try {
                const auto runner = repository_ / "test/surfel_fd.py";
                if (!std::filesystem::is_regular_file(runner))
                    throw std::runtime_error("Cannot find " + runner.string());
                if (job == Job::Check && !std::filesystem::is_regular_file(std::filesystem::path(module_) / "pale.so"))
                    throw std::runtime_error("Cannot find the viewer's pale.so in " + module_);
                const auto directory = resume ? output_ : reserveDirectory(repository_ / "output/surfel_fd_viewer",
                                                                             job == Job::Export ? "fixtures_" : "run_");
                std::vector<std::string> command{"/usr/bin/env", "PYTHONPATH=" + module_,
                    "OPENBLAS_NUM_THREADS=1", python_, "-u", runner.string()};
                if (job == Job::Export) {
                    command.insert(command.end(), {"--export-viewer-scenes", directory.string()});
                } else {
                    command.insert(command.end(), {"--native-fd", "--out", directory.string()});
                    if (scene.empty()) command.emplace_back("--checkpoint");
                    if (!scene.empty()) {
                        command.insert(command.end(), {"--case", scene});
                        if (hasProbeOptions(scene)) {
                            if (probe_[0]) command.insert(command.end(), {"--probe", probe_.data()});
                            if (samples_ > 0) command.insert(command.end(), {"--spp", std::to_string(samples_)});
                            if (pixels_ > 0) command.insert(command.end(), {"--pixels", std::to_string(pixels_)});
                            if (batches_ > 0) command.insert(command.end(), {"--batches", std::to_string(batches_)});
                            if (seed_ > 0) command.insert(command.end(), {"--seed", std::to_string(seed_)});
                            if (stepFactor_ != 1.f)
                                command.insert(command.end(), {"--native-step-factor", std::to_string(stepFactor_)});
                        }
                    }
                }
                process_.launchCommand(repository_, std::move(command), directory / "checks.log");
                if (job == Job::Export) catalogDirectory_ = directory;
                else {
                    output_ = directory;
                    fullRun_ = scene.empty();
                }
                reader_.reset(); log_.clear(); current_.clear(); lastFollowed_.clear();
                progress_.reset(); nextPoll_ = {};
                job_ = job;
                message_ = job == Job::Export ? "Preparing test scenes…" : "Running native finite differences…";
            } catch (const std::exception& e) { message_ = e.what(); }
        }

    public:
        bool visible = false;
        SurfelFdControls(std::filesystem::path repository, const TrainingControls& training)
            : repository_(std::move(repository)), python_(training.detectedPython),
              module_(training.detectedModuleDirectory) {}

        void open() {
            visible = true;
            if (!catalog_.IsSequence() && job_ == Job::Idle) start(Job::Export);
        }
        void poll() {
            const auto now = std::chrono::steady_clock::now();
            if (job_ == Job::Idle || now < nextPoll_) return;
            nextPoll_ = now + std::chrono::milliseconds(200);
            process_.poll();
            const auto& directory = job_ == Job::Export ? catalogDirectory_ : output_;
            if (reader_.update(directory / "checks.log")) log_ = reader_.text();
            if (job_ == Job::Check) {
                progress_ = readJson(directory / "progress.json");
                if (progress_.IsMap()) current_ = progress_["scene"].as<std::string>();
            }
            if (!process_.exitCode) return;
            if (process_.shutdownRequested()) message_ = "Cancelled.";
            else if (*process_.exitCode != 0)
                message_ = "Checks process exited with code " + std::to_string(*process_.exitCode) + ". See the log.";
            else if (job_ == Job::Export) {
                catalog_ = readJson(directory / "catalog.json");
                message_ = catalog_.IsSequence() && catalog_.size() ? "" : "The fixture catalog is missing.";
            } else message_ = "All selected checks passed.";
            job_ = Job::Idle;
        }

        struct View { std::filesystem::path preset; bool normals; };
        std::optional<View> nextFollowedView() {
            if (!follow_ || current_.empty() || current_ == lastFollowed_) return {};
            lastFollowed_ = current_;
            return View{catalogDirectory_ / current_ / "viewer.yaml", normals_};
        }
        std::optional<View> draw(bool canOpenScene) {
            if (!visible) return {};
            std::optional<View> view;
            const auto* screen = ImGui::GetMainViewport();
            ImGui::SetNextWindowPos({screen->WorkPos.x + screen->WorkSize.x - 12, screen->WorkPos.y + 12},
                                    ImGuiCond_FirstUseEver, ImVec2(1,0));
            ImGui::SetNextWindowSize(ImVec2(510,410), ImGuiCond_FirstUseEver);
            if (!ImGui::Begin("Surfel finite differences", &visible)) { ImGui::End(); return {}; }
            if (catalog_.IsSequence() && catalog_.size()) {
                const auto nameAt = [&](size_t i) { return catalog_[i]["name"].as<std::string>(); };
                if (ImGui::BeginCombo("Test scene", nameAt(selected_).c_str())) {
                    for (size_t i = 0; i < catalog_.size(); ++i)
                        if (ImGui::Selectable(nameAt(i).c_str(), i == selected_)) selected_ = i;
                    ImGui::EndCombo();
                }
                const auto item = catalog_[selected_];
                std::string names;
                for (const auto& role : item["surfels"]) {
                    if (!names.empty()) names += ", ";
                    names += role.as<std::string>();
                }
                const bool plane = item["kind"].as<std::string>() == "plane";
                if (plane) ImGui::Text("%d directions · four plane reconstructions", item["directions"].as<int>());
                else if (nameAt(selected_) == "normal_consistency_beta")
                    ImGui::TextUnformatted("Front and rear beta · normal-consistency loss and visible-normal projection");
                else if (const int count = item["directions"].as<int>())
                    ImGui::Text("%d directions · scattering order %d", count, item["order"].as<int>());
                else ImGui::TextUnformatted("Slab membership crossing control");
                ImGui::TextWrapped("Surfels: %s", names.c_str());
                ImGui::Checkbox("Show surface normals", &normals_);
                ImGui::SameLine(); ImGui::Checkbox("Follow running scene", &follow_);
                ImGui::BeginDisabled(!canOpenScene);
                if (ImGui::Button("View selected scene"))
                    view = {catalogDirectory_ / nameAt(selected_) / "viewer.yaml", normals_};
                if (!current_.empty()) {
                    ImGui::SameLine();
                    if (ImGui::Button("View current scene")) {
                        lastFollowed_ = current_;
                        view = {catalogDirectory_ / current_ / "viewer.yaml", normals_};
                    }
                }
                if (plane && !output_.empty() && ImGui::BeginCombo("Plane result", "Inspect geometry…")) {
                    for (const auto& [label, path] : {std::pair{"Target plane", "target_1"},
                             {"One bounce, RGB only", "order1_intra_off/fitted"},
                             {"One bounce, RGB + intra-slab", "order1_intra_on/fitted"},
                             {"Two bounces, RGB only", "order2_intra_off/fitted"},
                             {"Two bounces, RGB + intra-slab", "order2_intra_on/fitted"}}) {
                        const auto preset = output_ / "volume_to_plane" / path / "viewer.yaml";
                        std::error_code error;
                        if (ImGui::MenuItem(label, nullptr, false, std::filesystem::is_regular_file(preset, error)))
                            view = View{preset, normals_};
                    }
                    ImGui::EndCombo();
                }
                ImGui::EndDisabled();
                ImGui::Separator();
                if (hasProbeOptions(nameAt(selected_)) && ImGui::TreeNode("Selected scene rerun options")) {
                    ImGui::InputTextWithHint("Direction", "e.g. indirect.scale_rotation_metalness",
                                             probe_.data(), probe_.size());
                    ImGui::TextDisabled("Zero uses the suite default.");
                    ImGui::InputInt("Samples per pixel", &samples_);
                    ImGui::InputInt("Pixels", &pixels_);
                    ImGui::InputInt("Independent batches", &batches_);
                    ImGui::InputInt("Random seed", &seed_);
                    ImGui::SliderFloat("Native step factor", &stepFactor_, .01f, 1.f, "%.3f",
                                       ImGuiSliderFlags_AlwaysClamp);
                    ImGui::TreePop();
                }
                ImGui::BeginDisabled(job_ != Job::Idle);
                if (ImGui::Button("Run all native checks")) start(Job::Check);
                ImGui::SameLine();
                if (ImGui::Button("Run selected scene")) start(Job::Check, nameAt(selected_));
                if (fullRun_ && job_ == Job::Idle &&
                    (!progress_.IsMap() || progress_["completed"].as<int>() < progress_["total"].as<int>()) &&
                    ImGui::Button("Resume full run"))
                    start(Job::Check, {}, true);
                ImGui::EndDisabled();
            } else if (job_ == Job::Idle && ImGui::Button("Prepare test scenes")) start(Job::Export);
            if (job_ != Job::Idle && ImGui::Button("Cancel")) process_.shutdown();
            if (!message_.empty()) ImGui::TextWrapped("%s", message_.c_str());
            if (progress_.IsMap()) {
                ImGui::Text("%d/%d scenes complete · %s", progress_["completed"].as<int>(),
                            progress_["total"].as<int>(), current_.c_str());
                if (int batches = progress_["batches"].as<int>())
                    ImGui::Text("%s %d/%d", current_ == "volume_to_plane" ? "Optimization step" : "Sample batch",
                                progress_["batch"].as<int>(), batches);
            }
            if (!output_.empty() && ImGui::Button("Open results folder") && !ui::openFolderInShell(output_))
                message_ = "Results saved in " + output_.string();
            if (!log_.empty()) {
                ImGui::BeginChild("Check log", ImVec2(0,0), ImGuiChildFlags_Borders,
                                  ImGuiWindowFlags_HorizontalScrollbar);
                bool atEnd = ImGui::GetScrollY() >= ImGui::GetScrollMaxY();
                ImGui::TextUnformatted(log_.c_str());
                if (atEnd) ImGui::SetScrollHereY(1.f);
                ImGui::EndChild();
            }
            ImGui::End();
            return view;
        }
    };
}
