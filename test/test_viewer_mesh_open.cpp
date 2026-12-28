#include "tools/realtime_viewer/DatasetBrowser.h"
#include "tools/realtime_viewer/MeshPaths.h"

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <random>
#include <thread>

namespace fs = std::filesystem;

namespace {
    struct Scratch {
        fs::path root = fs::temp_directory_path() / ("pale mesh " + std::to_string(std::random_device{}()));
        Scratch() {
            if (!fs::create_directory(root)) throw std::runtime_error("Cannot create picker test directory");
        }
        ~Scratch() { std::error_code ec; fs::remove_all(root, ec); }
    };

    fs::path touch(const fs::path& file) {
        fs::create_directories(file.parent_path());
        std::ofstream(file).put('x');
        return file;
    }

    void testMeshExtractionFolders(const fs::path& run) {
        assert(viewer::latestMeshExtractionFolder({}).empty());
        const auto checkpoints = run / "mesh_checkpoints";
        fs::create_directories(checkpoints / "iter_12345_backup");
        touch(checkpoints / "iter_12345");
        assert(viewer::latestMeshExtractionFolder(run).empty());

        const auto previous = checkpoints / "iter_99999";
        const auto failed = checkpoints / "iter_100000";
        touch(previous / "fuse_post.ply");
        fs::create_directory(failed);
        const auto stamp = fs::file_time_type::clock::now();
        fs::last_write_time(previous, stamp);
        fs::last_write_time(failed, stamp);
        assert(viewer::latestMeshExtractionFolder(run) == failed);

        const auto final = run / "mesh";
        fs::create_directory(final);
        fs::last_write_time(final, stamp + std::chrono::seconds(1));
        assert(viewer::latestMeshExtractionFolder(run) == final);
        fs::last_write_time(failed, stamp + std::chrono::seconds(2));
        assert(viewer::latestMeshExtractionFolder(run) == failed);
    }

    void testImageFolders(const fs::path& root) {
        viewer::DropState drop;
        const char* paths[] = {root.c_str(), "cloud.ply", "scene.gltf"};
        assert(!viewer::isExrFolder(root));
        touch(root / "frame.png");
        touch(root / "nested.exr/frame.exr");
        drop.receive(1, paths);
        assert(drop.pendingPath == root && drop.image.empty());

        const auto frame = touch(root / "frame.ExR");
        assert(!viewer::isExrFolder(frame));
        assert(viewer::isExrFolder(root / ""));
        drop.receive(1, paths);
        assert(drop.image == root && drop.pendingPath.empty());
        drop.receive(2, paths);
        assert(drop.pendingPath == paths[1] && drop.image.empty());
        drop.receive(3, paths);
        assert(drop.pendingPath == paths[2] && drop.image.empty());

        int index = 0;
        for (const auto* marker : {"scene.xml", "Model.GLB", "mesh/reconstruction.gltf", "points_final.ply",
                                   "iter_00042_points.ply", "points/iter_00042_points.ply", "run_config.yaml"}) {
            const auto folder = root / ("mixed " + std::to_string(++index));
            touch(folder / "preview.exr");
            touch(folder / marker);
            const char* mixed[] = {folder.c_str()};
            drop.receive(1, mixed);
            assert(drop.pendingPath == folder && drop.image.empty());
        }
    }

    void testPaths(const fs::path& root) {
        const char* files[] = {"map.png", "fuse_post.ply", "other.gltf", "Horse.GLB"};
        assert(viewer::droppedScene(1, files).empty());
        assert(viewer::droppedScene(2, files) == files[1]);
        assert(viewer::droppedScene(3, files) == files[2]);
        assert(viewer::droppedScene(4, files) == files[3]);
        viewer::DropState drop;
        drop.receive(1, files);
        assert(drop.image == "map.png" && drop.pendingPath.empty());
        drop.receive(4, files);
        assert(drop.pendingPath == "Horse.GLB" && drop.image.empty());
        const char* images[] = {"ignore.exr.old", "camera.ExR", "other.PnG"};
        drop.receive(3, images);
        assert(drop.image == "camera.ExR" && drop.pendingPath.empty());
        drop.receive(1, images + 2);
        assert(drop.image == "other.PnG");
        assert(viewer::isPlyPath("Cloud.PLY"));
        const char* folders[] = {root.c_str()};
        assert(viewer::droppedScene(1, folders) == root);
        assert(viewer::gltfPath(root).empty());
        const auto custom = touch(root / "Custom model.Glb");
        assert(viewer::gltfPath(root) == custom);
        assert(viewer::pairedMesh(root / "points_final.ply").empty());
        touch(root / "second.gltf");
        assert(viewer::gltfPath(root).empty());

        touch(root / ".fuse_post.ply.tmp");
        touch(root / "mesh_checkpoints/iter_00042/reconstruction.glb");
        touch(root / "mesh_checkpoints/iter_00042/fuse_post.ply");
        assert(viewer::latestTrainingMesh(root).empty());
        std::ofstream(root / "fuse_post.ply");
        assert(viewer::latestTrainingMesh(root).empty());
        const auto published = touch(root / "fuse_post.ply");
        assert(viewer::latestTrainingMesh(root) == published);
        assert(viewer::finalReconstructionMesh(root).empty());
        const auto ply = touch(root / "mesh/fuse_post.ply");
        assert(viewer::finalReconstructionMesh(root) == ply);
        const auto gltf = touch(root / "mesh/reconstruction.gltf");
        std::ofstream(root / "mesh/reconstruction.glb"); // Empty GLB left by a failed bake.
        assert(viewer::finalReconstructionMesh(root) == gltf);
        const auto model = touch(root / "mesh/reconstruction.glb");
        assert(viewer::finalReconstructionMesh(root) == model);
        assert(viewer::latestTrainingMesh(root) == published);
        assert(viewer::gltfPath(root) == model);
        assert(viewer::gltfPath(model.parent_path()) == model);
        assert(viewer::gltfPath(model) == model);
        const auto meshOnly = viewer::resolveFolderDrop(root);
        assert(meshOnly.cloud.empty() && meshOnly.mesh == model);
        const auto xml = touch(root / "scene.xml");
        const auto final = touch(root / "points_final.ply");
        const auto run = viewer::resolveFolderDrop(root / "");
        assert(run.cloud == final && run.xml == xml && run.mesh == model);
        const auto explicitMesh = viewer::resolveFolderDrop(root / "mesh");
        assert(explicitMesh.cloud.empty() && explicitMesh.mesh == model);
        assert(viewer::meshCompanions(model).xml == xml);
        assert(viewer::meshCompanions(model).cloud == final);
        assert(viewer::pairedMesh(final) == model);

        const auto checkpoint = root / "mesh_checkpoints/iter_00042/reconstruction.glb";
        assert(viewer::meshCompanions(checkpoint).xml == xml);
        assert(viewer::meshCompanions(checkpoint).cloud.empty());
        const auto input = touch(root / "mesh_inputs/iter_00042_before_topology_update.ply");
        assert(viewer::meshCompanions(checkpoint).cloud == input);
        const auto points = touch(root / "points/iter_00042_points.ply");
        assert(viewer::meshCompanions(checkpoint).cloud == points);
        assert(viewer::pairedMesh(points) == checkpoint);
        assert(viewer::resolveFolderDrop(root).cloud == final);
        assert(viewer::resolveFolderDrop(checkpoint.parent_path()).cloud.empty());
        const auto partial = root / "in progress";
        const auto latest = touch(partial / "points/iter_00042_points.ply");
        touch(partial / "points/iter_00020_points.ply");
        touch(partial / "mesh/reconstruction.glb");
        const auto latestMesh = touch(partial / "mesh_checkpoints/iter_00042/reconstruction.glb");
        const auto trainingDrop = viewer::resolveFolderDrop(partial);
        assert(trainingDrop.cloud == latest && trainingDrop.mesh == latestMesh);

        const auto exported = touch(root / "export/mesh/reconstruction.glb");
        const auto frozen = touch(root / "export/input/points.ply");
        const auto scene = touch(root / "export/input/scene.xml");
        assert(viewer::meshCompanions(exported).cloud == frozen);
        assert(viewer::meshCompanions(exported).xml == scene);
        assert(viewer::pairedMesh(frozen) == exported);
        const auto exportDrop = viewer::resolveFolderDrop(root / "export");
        assert(exportDrop.cloud == frozen && exportDrop.xml == scene && exportDrop.mesh == exported);
        const auto onlyCloud = touch(root / "plain/points_final.ply");
        assert(viewer::resolveFolderDrop(root / "plain").cloud == onlyCloud);
    }

    auto selection(auto& dialog) {
        using namespace std::chrono_literals;
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (dialog.active()) {
            if (const auto path = dialog.poll()) return path;
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("Picker did not finish");
            std::this_thread::sleep_for(1ms);
        }
        return std::optional<fs::path>{};
    }

    void testPicker(const fs::path& root) {
        // Exercise the real child process and pipe without opening a desktop window.
        const auto picker = root / "zenity";
        std::ofstream(picker) << R"(#!/bin/sh
[ "$1" = "--file-selection" ] || exit 2
case "$2" in
    --title=Cancel) exit 1 ;;
    "--title=Save mask")
        [ "$3" = "--filename=$TEST_ROOT/Test mask.png" ] || exit 2
        [ "$4" = "--save" ] && [ "$5" = "--confirm-overwrite" ] || exit 2
        [ "$6" = "--file-filter=PNG | *.png" ] || exit 2
        printf '%s\n' "$TEST_ROOT/New mask.png"
        exit 0 ;;
esac
[ "$3" = "--filename=$TEST_ROOT/" ] || exit 2
case "$4" in
    --directory) printf '%s\n' "$TEST_ROOT" ;;
    "--file-filter=Mesh files | *.glb *.gltf *.ply *.GLB *.GLTF *.PLY") printf '%s\n' "$TEST_ROOT/Custom model.Glb" ;;
    *) exit 2 ;;
esac
)";
        fs::permissions(picker, fs::perms::owner_all);
        if (::setenv("PATH", root.c_str(), 1) || ::setenv("TEST_ROOT", root.c_str(), 1))
            throw std::runtime_error("Cannot configure the test picker");
        viewer::NativeFileDialog dialog;
        dialog.open(root, "Open mesh folder");
        assert(selection(dialog) == root);
        dialog.open(root / "missing", "Open mesh file", "Mesh files | *.glb *.gltf *.ply *.GLB *.GLTF *.PLY");
        assert(selection(dialog) == root / "Custom model.Glb");
        dialog.open(root, "Cancel");
        assert(!selection(dialog));
        dialog.save(root / "Test mask.png", "Save mask", "PNG | *.png");
        assert(selection(dialog) == root / "New mask.png");
        viewer::DatasetBrowser dataset;
        dataset.open(root);
        bool rejected = false;
        try { selection(dataset); } catch (const std::runtime_error&) { rejected = true; }
        assert(rejected);
        fs::create_directory(root / "images");
        touch(root / "points.ply");
        dataset.open(root);
        assert(selection(dataset) == root);
    }
}

int main() {
    Scratch scratch;
    testImageFolders(scratch.root / "image sequence");
    testMeshExtractionFolders(scratch.root / "training run");
    testPaths(scratch.root);
    testPicker(scratch.root);
}
