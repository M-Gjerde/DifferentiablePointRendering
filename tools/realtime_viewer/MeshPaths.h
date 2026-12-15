#pragma once

#include "OptimizationSnapshots.h"
#include <cctype>
#include <iomanip>
#include <sstream>

namespace viewer {
    inline std::string sceneExtension(const std::filesystem::path& path) {
        auto ext = path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return std::tolower(ch); });
        return ext;
    }

    inline bool isPlyPath(const std::filesystem::path& path) {
        return sceneExtension(path) == ".ply";
    }

    inline bool isGltf(const std::filesystem::path& path) {
        const auto ext = sceneExtension(path);
        return ext == ".glb" || ext == ".gltf";
    }

    // A file manager can send the whole export (PLYs, PNGs, GLB) in any order.
    inline std::filesystem::path droppedScene(int count, const char* const* paths) {
        std::filesystem::path fallback;
        for (int i = 0; i < count; ++i) {
            const std::filesystem::path path(paths[i]);
            const auto ext = sceneExtension(path);
            if (ext == ".glb") return path;
            if (ext == ".gltf" && !isGltf(fallback)) fallback = path;
            std::error_code ec;
            if (fallback.empty() && (ext == ".ply" || std::filesystem::is_directory(path, ec))) fallback = path;
        }
        return fallback;
    }

    // Automatic PLY pairing must never choose an arbitrary neighboring model.
    inline std::filesystem::path reconstructionMesh(const std::filesystem::path& directory) {
        std::error_code ec;
        for (const auto& candidate : {directory / "reconstruction.glb", directory / "mesh/reconstruction.glb",
                                      directory / "reconstruction.gltf", directory / "mesh/reconstruction.gltf"})
            if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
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
