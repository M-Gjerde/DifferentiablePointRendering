#pragma once
#include "OptimizationSnapshots.h"
#include "TrainingMetrics.h"
#include "TrainingLog.h"
#include "FileTimes.h"
#include <yaml-cpp/yaml.h>
#include <fstream>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace viewer {
    struct ReconstructionEntry {
        std::filesystem::path directory;
        std::string label;
        bool hasLoss=false,hasGeometry=false,isEmitter=false,hasEmitterOutput=false;
        FolderTimestamp created;
    };

    inline YAML::Node reconstructionJson(const std::filesystem::path& file) {
        try {return YAML::LoadFile(file.string());}catch(...) {return {};}
    }
    inline YAML::Node reconstructionSetting(const YAML::Node& config,const char* name) {
        if(config.IsMap()) {
            if(const auto direct=config[name];direct)return direct;
            if(const auto optimization=config["optimization_config"];optimization&&optimization.IsMap())
                if(const auto nested=optimization[name];nested)return nested;
        }
        return {};
    }
    // The renderer records effective values after resolving optional Python overrides.
    inline YAML::Node reconstructionRendererSetting(const YAML::Node& config, const char* name) {
        if (config.IsMap()) {
            const auto renderer = config["renderer_settings"];
            if (renderer && renderer.IsMap()) {
                // Translate sample counts only when opening an existing run.
                const std::string_view key{name};
                if (key == "path_samples" && renderer["integrator"].as<std::string>("direct") == "direct" &&
                    renderer["gather_passes"])
                    return renderer["gather_passes"];
                if (renderer[name] && !renderer[name].IsNull()) return renderer[name];
                const char* old = key == "renderer_seed" ? "seed" :
                                  key == "emitter_samples" ? "primal_shadow_rays" :
                                  key == "adjoint_spp" ? "adjoint_passes" : nullptr;
                if (old && renderer[old]) return renderer[old];
            }
            const auto value = reconstructionSetting(config, name);
            if (value && !value.IsNull()) return value;
        }
        return YAML::Node(YAML::NodeType::Undefined);
    }
    inline bool reconstructionFile(const std::filesystem::path& path) {
        std::error_code error;return std::filesystem::is_regular_file(path,error);
    }
    inline std::filesystem::path findRunConfig(const std::filesystem::path& directory) {
        const auto yaml = directory / "run_config.yaml";
        if (reconstructionFile(yaml)) return yaml;
        const auto json = directory / "run_config.json";
        return reconstructionFile(json) ? json : std::filesystem::path{};
    }
    inline constexpr uint64_t reconstructionCompletionIteration=30'000;
    inline constexpr char reconstructionCompletionMarker[]=".viewer_completed";
    inline bool isReconstructionDirectory(const std::filesystem::path& path) {
        return !findRunConfig(path).empty()||reconstructionFile(path/"metrics.csv")||
            reconstructionFile(path/"points_final.ply");
    }
    inline std::filesystem::path reconstructionDirectory(std::filesystem::path path) {
        path=std::filesystem::absolute(path).lexically_normal();
        if(path.filename()=="points"&&isReconstructionDirectory(path.parent_path()))path=path.parent_path();
        return path;
    }
    inline ReconstructionEntry reconstructionEntry(const std::filesystem::path& directory) {
        ReconstructionEntry entry;entry.directory=reconstructionDirectory(directory);
        entry.created=folderTimestamp(entry.directory);
        const auto config=reconstructionJson(findRunConfig(entry.directory));
        entry.isEmitter=reconstructionSetting(config,"emitter_reconstruction").as<bool>(false);
        entry.hasEmitterOutput=entry.isEmitter && (reconstructionFile(entry.directory/"points_final.ply") ||
            !listOptimizationPointCloudSnapshots(entry.directory/"points").empty());
        const auto dataset=reconstructionSetting(config,"dataset_path");
        if (dataset.IsScalar()) {
            auto path = std::filesystem::path(dataset.Scalar()).lexically_normal();
            if (path.filename().empty()) path = path.parent_path();
            entry.label = path.filename().string();
            // The specular datasets share the same two capture variant names.
            if ((entry.label == "visible" || entry.label == "hidden") && !path.parent_path().filename().empty())
                entry.label = path.parent_path().filename().string() + " / " + entry.label;
            if (entry.isEmitter && entry.label == "output" && !path.parent_path().filename().empty())
                entry.label = path.parent_path().filename().string();
        }
        if(entry.label.empty())entry.label=entry.directory.filename().string();
        if(entry.isEmitter)entry.label+=" / emitters";
        entry.hasLoss=reconstructionFile(entry.directory/"metrics.csv");
        entry.hasGeometry=reconstructionFile(entry.directory/"geometry_metrics.csv");
        return entry;
    }
    inline std::vector<std::filesystem::path> reconstructionDirectories(const std::filesystem::path& root) {
        std::vector<std::filesystem::path> entries;
        std::error_code error;
        if(!std::filesystem::is_directory(root,error))return entries;
        if(isReconstructionDirectory(root))entries.push_back(root);
        else {
            std::filesystem::recursive_directory_iterator it(root,std::filesystem::directory_options::skip_permission_denied,error),end;
            while(it!=end) {
                const auto path=it->path();
                if(it->is_directory(error)) {
                    const auto name=path.filename().string();
                    if(name.starts_with('.')||name=="points"||name=="renders"||name=="mesh_checkpoints"||name=="mesh_inputs")
                        it.disable_recursion_pending();
                    else if(isReconstructionDirectory(path)) {
                        entries.push_back(path);it.disable_recursion_pending();
                    }
                }
                error.clear();it.increment(error);
                if(error)error.clear();
            }
        }
        return entries;
    }
    inline std::vector<ReconstructionEntry> scanReconstructions(const std::filesystem::path& root) {
        std::vector<ReconstructionEntry> entries;
        for (const auto& directory : reconstructionDirectories(root))
            entries.push_back(reconstructionEntry(directory));
        std::sort(entries.begin(),entries.end(),[](const auto& a,const auto& b) {
            return a.created.value!=b.created.value?a.created.value>b.created.value:a.directory.string()>b.directory.string();
        });
        return entries;
    }

    inline uint64_t reconstructionIteration(double value) {
        return std::isfinite(value)&&value>=0&&value<static_cast<double>(std::numeric_limits<uint64_t>::max())?
            static_cast<uint64_t>(value):0;
    }
    inline uint64_t configuredTargetIteration(const YAML::Node& config) {
        // A resumed run records its remaining steps and its global starting iteration.
        const auto steps = reconstructionSetting(config, "iterations").as<double>(0);
        const auto offset = reconstructionSetting(config, "resume_iteration_offset").as<double>(0);
        return reconstructionIteration(steps + offset);
    }
    inline uint64_t completionIteration(const YAML::Node& config) {
        if (!reconstructionSetting(config, "emitter_reconstruction").as<bool>(false))
            return reconstructionCompletionIteration;
        const auto target = configuredTargetIteration(config);
        return target ? target : 5'000;
    }
    struct SavedReconstruction {
        ReconstructionEntry entry;
        std::filesystem::path scene,sessionDirectory;
        YAML::Node config;
        std::vector<PointCloudSnapshot> checkpoints;
        TrainingMetrics metrics,geometryMetrics;
        std::string log,launchCommand;
        uint64_t iteration=0,targetIteration=0;
        bool checkpointIterationKnown=false,manuallyCompleted=false;
        bool fromOutputSearch=false;

        [[nodiscard]] bool completed() const {
            return iteration>=completionIteration(config)||manuallyCompleted;
        }
    };
    // Disk/CSV work runs off the UI thread. This is a fixed inspection snapshot:
    // no process is adopted and no commands or changes are written to the run.
    inline SavedReconstruction loadSavedReconstruction(const std::filesystem::path& folder) {
        SavedReconstruction saved;saved.entry=reconstructionEntry(folder);
        const auto& root=saved.entry.directory;
        if(!isReconstructionDirectory(root))throw std::runtime_error("Choose a reconstruction folder containing a saved run config or metrics.csv");
        saved.config=reconstructionJson(findRunConfig(root));
        if(reconstructionFile(root/"scene.xml"))saved.scene=root/"scene.xml";
        else if(const auto scene=reconstructionSetting(saved.config,"scene_xml");scene.IsScalar()) {
            const std::filesystem::path path=scene.as<std::string>();
            const auto candidate=path.is_absolute()?path:root/path;
            if(reconstructionFile(candidate))saved.scene=candidate;
        }
        if(saved.scene.empty())throw std::runtime_error("This reconstruction has no accessible scene.xml. Restore its scene file before opening it.");
        while(saved.metrics.update(root/"metrics.csv")) {}
        while(saved.geometryMetrics.update(root/"geometry_metrics.csv")) {}
        const auto lastMetric=saved.metrics.latest("iteration");
        const auto metricIteration=reconstructionIteration(lastMetric);
        saved.iteration=metricIteration;
        saved.checkpoints=listOptimizationPointCloudSnapshots(root/"points");
        saved.checkpointIterationKnown=!saved.checkpoints.empty();
        if(!saved.checkpoints.empty())saved.iteration=std::max(saved.iteration,saved.checkpoints.back().iteration);
        const auto final=root/"points_final.ply";
        const bool finalIterationKnown=std::isfinite(lastMetric)&&lastMetric>=0&&metricIteration>=saved.iteration;
        if(reconstructionFile(final)&&(saved.checkpoints.empty()||
            (finalIterationKnown&&lastWriteTimeOrMin(final)>=saved.checkpoints.back().writeTime))) {
            // An early stop can also produce a final PLY. Use recorded progress
            // for its iteration and prefer a numbered checkpoint if it is unknown.
            const PointCloudSnapshot snapshot{final,metricIteration,lastWriteTimeOrMin(final)};
            if(!saved.checkpoints.empty()&&saved.checkpoints.back().iteration==metricIteration)saved.checkpoints.back()=snapshot;
            else saved.checkpoints.push_back(snapshot);
            saved.checkpointIterationKnown=finalIterationKnown;
        }
        if(saved.checkpoints.empty())throw std::runtime_error("No saved point cloud found. Expected points/iter_*_points.ply or points_final.ply.");
        saved.targetIteration = std::max({configuredTargetIteration(saved.config), saved.iteration,
                                          completionIteration(saved.config)});
        saved.manuallyCompleted=reconstructionFile(root/reconstructionCompletionMarker);
        auto logPath=root/"training.log";
        auto commandPath=root/"launch_command.txt";
        // Viewer logs live beside outputs in .viewer_sessions. Match by the
        // recorded run path rather than guessing session timestamps or PIDs.
        for(auto parent=root.parent_path();!parent.empty();parent=parent.parent_path()) {
            const auto sessions=parent/".viewer_sessions";
            std::error_code error;
            for(std::filesystem::directory_iterator it(sessions,error),end;it!=end;it.increment(error)) {
                if(error)break;
                const auto status=reconstructionJson(it->path()/"status.json");
                if(!status.IsMap()||!status["run_dir"].IsScalar())continue;
                const auto original=std::filesystem::path(status["run_dir"].as<std::string>()).lexically_normal();
                if(original!=root)continue;
                saved.sessionDirectory=it->path();
                logPath=it->path()/"training.log";commandPath=it->path()/"launch_command.txt";
                break;
            }
            if(!saved.sessionDirectory.empty()||parent==parent.root_path())break;
        }
        TrainingLog log;
        {std::ifstream stream(logPath,std::ios::binary);
            if(stream) {
                stream.seekg(0,std::ios::end);const auto bytes=stream.tellg();
                stream.seekg(bytes>131072?bytes-std::streamoff(131072):std::streampos(0));
                log.append(std::string(std::istreambuf_iterator<char>(stream),{}));
            }
        }
        saved.log=log.text();
        {std::ifstream command(commandPath);std::getline(command,saved.launchCommand);}
        return saved;
    }
    inline std::filesystem::file_time_type reconstructionActivity(const std::filesystem::path& run) {
        // Match folder navigation for training runs. An export can have only PLYs.
        const auto metrics = lastWriteTimeOrMin(run / "metrics.csv");
        if (metrics != std::filesystem::file_time_type::min()) return metrics;
        const auto final = lastWriteTimeOrMin(run / "points_final.ply");
        const auto snapshots = listOptimizationPointCloudSnapshots(run / "points");
        return snapshots.empty() ? final : std::max(final, snapshots.back().writeTime);
    }
    inline SavedReconstruction loadLatestSavedReconstruction(const std::filesystem::path& root) {
        // Capture each timestamp once. A running optimizer may append during the sort.
        std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> runs;
        for (const auto& run : reconstructionDirectories(reconstructionDirectory(root)))
            runs.emplace_back(reconstructionActivity(run), run);
        if(runs.empty())throw std::runtime_error("No saved reconstructions found in "+root.string());
        std::sort(runs.rbegin(), runs.rend());
        std::string error;
        for(const auto& [activity, run]:runs) {
            try {return loadSavedReconstruction(run);}
            catch(const std::runtime_error& failure) {if(error.empty())error=failure.what();}
        }
        throw std::runtime_error("No loadable reconstruction found in "+root.string()+". "+error);
    }
}
