#pragma once
#include "TrainingControls.h"

namespace viewer {
    // A separate, viewer-owned extractor process. It never replaces the
    // inspected point cloud and cannot queue another export while active.
    struct MeshExportControls {
        TrainingSession process;
        std::filesystem::path repository;
        std::array<char,2048> outputRoot{};
        bool texturedGltf=false,includeLights=true,includeCameras=false;
        int textureSize=1024,uvPartitions=30,uvThreads=8;
        int meshResolution=2048,components=0,minTriangles=50;
        float voxelSize=-1,sdfTrunc=-1,depthTrunc=-1,metersPerUnit=1;
        int depthKind=0, normalKind=0;
        std::string message,log,selectableLog;
        TrainingLog logReader;
        bool cancelled=false,expectedGltf=false;
        std::chrono::steady_clock::time_point lastPoll{};

        explicit MeshExportControls(const std::filesystem::path& root):repository(root) {
            TrainingControls::set(outputRoot,(root/"output/mesh_exports").string());
        }
        static std::filesystem::path freezeWorkspace(const std::filesystem::path& workspace,
                                                     const std::filesystem::path& destination) {
            auto state=readJson(workspace);
            if(!state.IsMap()||!state["pointcloud"].IsScalar()||!state["source_scene"].IsScalar()||!state["asset_root"].IsScalar())
                throw std::runtime_error("Mesh export needs a complete scene snapshot");
            const auto points=std::filesystem::absolute(state["pointcloud"].as<std::string>());
            const auto scene=std::filesystem::absolute(state["source_scene"].as<std::string>());
            if(!std::filesystem::is_regular_file(points)||!std::filesystem::is_regular_file(scene))
                throw std::runtime_error("Mesh export snapshot source is unavailable");
            std::filesystem::create_directories(destination);
            // Viewer PLY files are immutable or atomically replaced. A private
            // hard link freezes that inode even after a live packet is removed.
            std::error_code error;
            std::filesystem::create_hard_link(points,destination/"points.ply",error);
            if(error)std::filesystem::copy_file(points,destination/"points.ply");
            std::filesystem::copy_file(scene,destination/"source_scene.xml");
            state["source_scene_base"]=scene.parent_path().string();
            state["source_scene"]=(destination/"source_scene.xml").string();
            state["pointcloud"]=(destination/"points.ply").string();
            if(!state["entities"].IsSequence())state["entities"]=YAML::Node(YAML::NodeType::Sequence);
            const auto frozen=destination/"workspace.json";
            writeJsonAtomic(frozen,state);
            return frozen;
        }
        [[nodiscard]] std::vector<std::string> extractionOptions() const {
            if(meshResolution<1||components<0||minTriangles<0)
                throw std::runtime_error("Mesh resolution must be positive; component limits must be nonnegative");
            for(const float value:{voxelSize,sdfTrunc,depthTrunc})if(!std::isfinite(value)||value==0)
                throw std::runtime_error("TSDF distances must be positive, or negative for automatic selection");
            std::vector<std::string> args{"--mesh-res",std::to_string(meshResolution),
                "--num-cluster",std::to_string(components),"--min-cluster-triangles",std::to_string(minTriangles),
                "--voxel-size",trainingNumber(voxelSize),"--sdf-trunc",trainingNumber(sdfTrunc),
                "--depth-trunc",trainingNumber(depthTrunc),"--depth-key",
                depthKind==2?"front_depth":depthKind==1?"mean_depth":"median_depth",
                texturedGltf?"--export-gltf":"--no-export-gltf"};
            if(normalKind!=0)args.emplace_back(normalKind==1?"--learned-normals":"--no-learned-normals");
            if(texturedGltf) {
                if(textureSize<16||textureSize>16384||uvPartitions<0||uvThreads<0||
                    !std::isfinite(metersPerUnit)||metersPerUnit<=0)
                    throw std::runtime_error("Texture size must be 16–16384; UV settings nonnegative; scene units positive");
                args.insert(args.end(),{"--texture-size",std::to_string(textureSize),
                    "--uv-partitions",std::to_string(uvPartitions),"--uv-threads",std::to_string(uvThreads),
                    "--meters-per-unit",trainingNumber(metersPerUnit),
                    includeLights?"--export-lights":"--no-export-lights",
                    includeCameras?"--export-cameras":"--no-export-cameras"});
            }
            return args;
        }
        void launch(const TrainingControls& environment,const std::filesystem::path& workspace,
                    const char* surfelBsdf,const std::filesystem::path& runConfig={}) {
            if(process.active())throw std::runtime_error("A mesh export is already running");
            auto options=extractionOptions();
            const auto cwd=expandedPath(environment.workingDirectory.data(),repository);
            const auto output=expandedPath(outputRoot.data(),repository);
            const auto bridge=cwd/"viewer_mesh_export.py";
            if(!std::filesystem::is_regular_file(bridge))throw std::runtime_error("Python working directory needs viewer_mesh_export.py");
            const auto input=reserveDirectory(output/".inputs","snapshot_");
            const auto frozen=freezeWorkspace(workspace,input);
            std::vector<std::string> args;
            if(environment.moduleDirectory[0]) {
                std::string path=expandedPath(environment.moduleDirectory.data(),cwd).string();
                if(const char* inherited=std::getenv("PYTHONPATH"))path+=":"+std::string(inherited);
                args={"/usr/bin/env","PYTHONPATH="+path};
            }
            const std::string python=environment.python.data();
            args.push_back(python.find('/')==std::string::npos?python:expandedPath(python,cwd).string());
            args.insert(args.end(),{"-u",bridge.string(),"--workspace",frozen.string(),"--surfel-bsdf",surfelBsdf});
            if(!runConfig.empty()&&std::filesystem::is_regular_file(runConfig)) {
                auto sourceConfig = input / "source_run_config";
                sourceConfig += runConfig.extension();
                std::filesystem::copy_file(runConfig, sourceConfig);
                args.insert(args.end(),{"--run-config",sourceConfig.string()});
            }
            args.insert(args.end(),options.begin(),options.end());
            process.launch(output,cwd,args);
            cancelled=false;expectedGltf=texturedGltf;logReader.reset();log.clear();selectableLog.clear();lastPoll={};
            message="Extracting the frozen point cloud; the viewport stays on its PLY.";
        }
        void shutdown() {process.shutdown();}
        void poll() {
            const auto now=std::chrono::steady_clock::now();
            if(now-lastPoll<std::chrono::milliseconds(200))return;
            lastPoll=now;process.poll();
            if(process.directory.empty())return;
            if(logReader.update(process.directory/"training.log"))log=logReader.text();
            if(process.exitCode) {
                if(cancelled)message="Mesh export cancelled.";
                else if(*process.exitCode!=0)message="Mesh export failed. See its log below.";
                else if(expectedGltf&&!std::filesystem::is_regular_file(process.runDirectory/"mesh/reconstruction.glb"))message="The requested glTF file was not produced. See the export log below.";
                else if(std::filesystem::is_regular_file(process.runDirectory/"mesh/fuse_post.ply"))message="Mesh exported. The viewport remains on the inspected PLY.";
                else message="Extraction finished without a post-processed mesh. See its log below.";
            }
        }
        void drawOutputFolder() {
            if (process.runDirectory.empty()) return;
            const auto folder = process.runDirectory / "mesh";
            std::error_code error;
            ImGui::BeginDisabled(!std::filesystem::is_directory(folder, error));
            if (ImGui::Button("Open output folder", ImVec2(-1, 0)) && !ui::openFolderInShell(folder))
                message = "Could not open " + folder.string();
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%s", folder.c_str());
            for (const auto* file : {"fuse_post.ply", "reconstruction.glb"})
                if (std::filesystem::is_regular_file(folder / file, error)) ImGui::BulletText("%s", file);
        }

        bool draw(bool canExport, const std::string& sourceLabel = {}) {
            const auto integer = [](const char* label, int& value) {
                ui::property(label, [&] { return ImGui::InputInt("##value", &value); });
            };
            ImGui::TextDisabled("Source point cloud");
            if (canExport) ImGui::TextWrapped("%s", sourceLabel.c_str());
            else ImGui::TextWrapped("Waiting for a point cloud preview.");
            ImGui::Separator();
            ui::property("Vertex normals", [&] {
                return ImGui::Combo("##value", &normalKind, "From run\0Learned surfels\0Mesh faces\0");
            });
            ImGui::Checkbox("Textured glTF (.glb)",&texturedGltf);
            if(texturedGltf) {
                integer("Texture size (px)", textureSize);
                integer("UV partitions", uvPartitions);
                integer("UV threads", uvThreads);
                ImGui::TextDisabled("Set either UV value to 0 for automatic.");
                ui::scalar("Meters per unit", &metersPerUnit, .01f, .000001f, 1000000.f, "%.6g");
                ImGui::Checkbox("Include lights",&includeLights);
                ImGui::Checkbox("Include cameras",&includeCameras);
                ImGui::TextWrapped("UV unwrapping and texture baking increase export time.");
            }
            if(ui::section("TSDF settings")) {
                integer("Mesh resolution", meshResolution);
                ui::property("Depth source", [&] {
                    return ImGui::Combo("##value", &depthKind, "Median depth\0Mean depth\0Front depth (35% / 65%)\0");
                });
                ui::scalar("Voxel size", &voxelSize, .001f, -1.f, 10000.f, "%.6g");
                ui::scalar("SDF truncation", &sdfTrunc, .001f, -1.f, 10000.f, "%.6g");
                ui::scalar("Depth cutoff", &depthTrunc, .01f, -1.f, 1000000.f, "%.6g");
                ImGui::TextWrapped("Negative distances select automatic values.");
                integer("Keep largest components", components);
                integer("Minimum component triangles", minTriangles);
            }
            if (ui::section("Output location")) ui::pathInput("Export root", outputRoot);
            const bool disabled=!canExport||process.active();
            ImGui::BeginDisabled(disabled);
            const bool requested = ImGui::Button("Extract mesh", ImVec2(-1,32));
            ImGui::EndDisabled();
            if(process.active()) {
                const auto p = ImGui::GetCursorScreenPos();
                ui::drawSpinner(ImVec2(p.x+8,p.y+8), 5);
                ImGui::Dummy(ImVec2(18,16));ImGui::SameLine();ImGui::TextUnformatted("Exporting mesh");
                ImGui::SameLine();if(ImGui::SmallButton("Cancel export")) {cancelled=true;process.shutdown();}
            }
            if(!message.empty())ImGui::TextWrapped("%s",message.c_str());
            drawOutputFolder();
            if(!log.empty()&&ImGui::CollapsingHeader("Export log",ImGuiTreeNodeFlags_DefaultOpen)) {
                if (ImGui::SmallButton("Copy export log")) ImGui::SetClipboardText(log.c_str());
                const auto id=ImGui::GetID("##MeshExportLog");auto* input=ImGui::GetInputTextState(id);
                if(!(ImGui::GetActiveID()==id&&input&&input->HasSelection()))selectableLog=log;
                ImGui::InputTextMultiline("##MeshExportLog",selectableLog.data(),selectableLog.size()+1,
                    ImVec2(-1,std::max(80.f,ImGui::GetContentRegionAvail().y)),ImGuiInputTextFlags_ReadOnly);
            }
            return requested && !disabled;
        }
    };
}
