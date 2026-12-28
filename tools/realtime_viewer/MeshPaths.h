#pragma once

#include "OptimizationSnapshots.h"
#include <cctype>
#include <charconv>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <utility>

namespace viewer {
    inline std::string sceneExtension(const std::filesystem::path& path) {
        auto ext = path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return std::tolower(ch); });
        return ext;
    }

    inline bool isPlyPath(const std::filesystem::path& path) {
        return sceneExtension(path) == ".ply";
    }

    inline bool isInspectorImage(const std::filesystem::path& path) {
        const auto ext = sceneExtension(path);
        return ext == ".exr" || ext == ".png";
    }

    inline bool isGltf(const std::filesystem::path& path) {
        const auto ext = sceneExtension(path);
        return ext == ".glb" || ext == ".gltf";
    }

    // A reconstruction may include EXR renders alongside the scene. Only claim
    // directories with a direct EXR file and no scene or checkpoint markers.
    inline bool isExrFolder(const std::filesystem::path& folder) {
        std::error_code ec;
        bool found = false;
        for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            const auto& path = it->path();
            const auto ext = sceneExtension(path);
            std::error_code entryError;
            if (ext == ".exr") {
                if (!found && it->is_regular_file(entryError)) found = true;
                continue;
            }
            const auto name = path.filename();
            if ((ext == ".glb" || ext == ".gltf" || ext == ".ply" || name == "scene.xml" ||
                 name == "run_config.yaml" || name == "metrics.csv") && it->is_regular_file(entryError))
                return false;
            if ((name == "points" || name == "mesh" || name == "mesh_checkpoints") && it->is_directory(entryError))
                return false;
        }
        return found && !ec;
    }

    // A file manager can send the whole export (PLYs, images, GLB) in any order.
    inline std::filesystem::path droppedScene(int count, const char* const* paths,
                                              std::filesystem::path* image = nullptr) {
        std::filesystem::path fallback;
        for (int i = 0; i < count; ++i) {
            const std::filesystem::path path(paths[i]);
            const auto ext = sceneExtension(path);
            if (ext == ".glb") return path;
            if (ext == ".gltf" && !isGltf(fallback)) fallback = path;
            if (!fallback.empty()) continue;
            std::error_code ec;
            const bool folder = std::filesystem::is_directory(path, ec);
            if (ext == ".ply" || (folder && !isExrFolder(path))) fallback = path;
            else if (image && image->empty() && (folder || isInspectorImage(path))) *image = path;
        }
        return fallback;
    }

    struct DropState {
        std::filesystem::path pendingPath, image;

        void receive(int count, const char* const* paths) {
            // A glTF export can include its textures. Prefer the scene in that case.
            std::filesystem::path firstImage;
            if (auto path = droppedScene(count, paths, &firstImage); !path.empty())
                *this = {std::move(path), {}};
            else if (!firstImage.empty()) *this = {{}, std::move(firstImage)};
        }
    };

    // Automatic PLY pairing must never choose an arbitrary neighboring model.
    inline std::filesystem::path reconstructionMesh(const std::filesystem::path& directory) {
        std::error_code ec;
        for (const auto& candidate : {directory / "reconstruction.glb", directory / "mesh/reconstruction.glb",
                                      directory / "reconstruction.gltf", directory / "mesh/reconstruction.gltf"})
            if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
        return {};
    }

    inline bool hasMeshData(const std::filesystem::path& file) {
        std::error_code ec;
        return std::filesystem::is_regular_file(file, ec) && std::filesystem::file_size(file, ec) > 0 && !ec;
    }

    // The trainer atomically replaces this copy after a periodic extraction
    // succeeds. The newest iter_* directory can still be in progress.
    inline std::filesystem::path latestTrainingMesh(const std::filesystem::path& run) {
        if (run.empty()) return {};
        const auto file = run / "fuse_post.ply";
        return hasMeshData(file) ? file : std::filesystem::path{};
    }

    // A failed or in-progress extraction can leave an empty folder.
    inline std::filesystem::path latestMeshExtractionFolder(const std::filesystem::path& run) {
        if (run.empty()) return {};
        std::filesystem::path latest;
        std::pair<std::filesystem::file_time_type, uint64_t> newest;
        const auto consider = [&](const std::filesystem::path& folder, uint64_t iteration) {
            const auto key = std::pair{lastWriteTimeOrMin(folder), iteration};
            if (latest.empty() || key > newest) {
                latest = folder;
                newest = key;
            }
        };
        std::error_code ec;
        constexpr std::string_view prefix = "iter_";
        for (std::filesystem::directory_iterator it(run / "mesh_checkpoints", ec), end; it != end; it.increment(ec)) {
            const auto name = it->path().filename().string();
            if (!name.starts_with(prefix) || !it->is_directory(ec)) continue;
            uint64_t iteration;
            const auto last = name.data() + name.size();
            const auto parsed = std::from_chars(name.data() + prefix.size(), last, iteration);
            if (parsed.ec == std::errc{} && parsed.ptr == last) consider(it->path(), iteration);
        }
        // On filesystems with coarse timestamps the final export wins a tie.
        if (std::filesystem::is_directory(run / "mesh", ec)) consider(run / "mesh", UINT64_MAX);
        return latest;
    }

    // Only the mesh/ directory holds the trainer's final extraction.
    inline std::filesystem::path finalReconstructionMesh(const std::filesystem::path& run) {
        if (run.empty()) return {};
        for (const auto* name : {"reconstruction.glb", "reconstruction.gltf", "fuse_post.ply"}) {
            const auto file = run / "mesh" / name;
            if (hasMeshData(file)) return file;
        }
        return {};
    }

    inline std::filesystem::path gltfPath(const std::filesystem::path& path) {
        if (path.empty()) return {};
        std::error_code ec;
        if (!std::filesystem::is_directory(path, ec)) return isGltf(path) ? path : std::filesystem::path{};
        if (const auto mesh = reconstructionMesh(path); !mesh.empty()) return mesh;

        // A selected folder can also hold a standalone scene with a custom name.
        std::filesystem::path match;
        for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
            if (!isGltf(it->path()) || !it->is_regular_file(ec)) continue;
            if (!match.empty()) return {};
            match = it->path();
        }
        return ec ? std::filesystem::path{} : match;
    }

    inline std::filesystem::path meshRunDirectory(const std::filesystem::path& file) {
        const auto directory = file.parent_path();
        if (directory.filename() == "mesh") return directory.parent_path();
        if (directory.parent_path().filename() == "mesh_checkpoints") return directory.parent_path().parent_path();
        return directory;
    }

    struct MeshCompanions {
        std::filesystem::path xml, cloud;
    };

    inline MeshCompanions meshCompanions(const std::filesystem::path& file) {
        const auto root = meshRunDirectory(file);
        const auto directory = file.parent_path();
        const auto firstFile = [](std::initializer_list<std::filesystem::path> paths) {
            std::error_code ec;
            for (const auto& path : paths)
                if (std::filesystem::is_regular_file(path, ec)) return path;
            return std::filesystem::path{};
        };
        MeshCompanions found;
        if (directory.parent_path().filename() == "mesh_checkpoints") {
            // Never pair a checkpoint with the final cloud.
            const auto step = directory.filename().string();
            found.xml = firstFile({root / "scene.xml", directory / "scene.xml"});
            found.cloud = firstFile({root / "points" / (step + "_points.ply"),
                                     root / "mesh_inputs" / (step + "_before_topology_update.ply")});
        } else {
            // The viewer's mesh exporter freezes its source scene under input/.
            found.xml = firstFile({root / "scene.xml", root / "input/scene.xml", directory / "scene.xml"});
            found.cloud = firstFile({root / "points_final.ply", root / "input/points.ply",
                                     directory / "points_final.ply", root / "points.ply"});
        }
        return found;
    }

    inline std::filesystem::path pairedMesh(const std::filesystem::path& cloud) {
        if (cloud.empty()) return {};
        auto directory = cloud.parent_path();
        if (directory.filename() == "input" && cloud.filename() == "points.ply")
            return reconstructionMesh(directory.parent_path() / "mesh");
        if (directory.filename() == "points" || directory.filename() == "mesh_inputs") {
            if (const auto step = parseIterationPointCloudFilename(cloud)) {
                std::ostringstream checkpoint;
                checkpoint << "iter_" << std::setfill('0') << std::setw(5) << *step;
                const auto match = reconstructionMesh(directory.parent_path() / "mesh_checkpoints" / checkpoint.str());
                if (!match.empty()) return match;
            }
            directory = directory.parent_path();
        }
        if (cloud.filename() == "points_final.ply") return reconstructionMesh(directory);
        return reconstructionMesh(directory / "mesh");
    }

    struct FolderDrop {
        std::filesystem::path folder, mesh, xml, cloud;
    };

    // Dropping the run is a request for its surfels. Dropping mesh/ or a
    // checkpoint's mesh folder explicitly requests the extracted geometry.
    inline FolderDrop resolveFolderDrop(std::filesystem::path folder) {
        if (folder.filename().empty()) folder = folder.parent_path();
        FolderDrop drop{folder, gltfPath(folder), {}, {}};
        if (!drop.mesh.empty() && meshRunDirectory(drop.mesh) != folder) return drop;

        std::error_code ec;
        if (std::filesystem::is_regular_file(folder / "points_final.ply", ec))
            drop.cloud = folder / "points_final.ply";
        else if (!drop.mesh.empty()) {
            const auto snapshots = listOptimizationPointCloudSnapshots(folder / "points");
            if (!snapshots.empty()) {
                drop.cloud = snapshots.back().path;
                if (auto match = pairedMesh(drop.cloud); !match.empty()) drop.mesh = match;
            } else {
                const auto companions = meshCompanions(drop.mesh);
                drop.xml = companions.xml;
                drop.cloud = companions.cloud;
            }
        }
        if (drop.xml.empty() && std::filesystem::is_regular_file(folder / "scene.xml", ec))
            drop.xml = folder / "scene.xml";
        return drop;
    }
}
