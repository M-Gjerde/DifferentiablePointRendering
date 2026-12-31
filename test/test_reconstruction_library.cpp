#include "tools/realtime_viewer/TrainingControls.h"
#include <cassert>
#include <thread>
#include <iostream>

namespace {
    void assertNoSlabOverrides(const std::vector<std::string>& args) {
        for (auto flag : {"--ggx-slab-shading-normal", "--no-ggx-slab-shading-normal"})
            assert(std::find(args.begin(), args.end(), flag) == args.end());
    }

    void testTrainingTraversal() {
        viewer::TrainingTraversal controls;
        const auto arguments = [&](bool continuing = false) {
            std::vector<std::string> args;
            controls.appendArguments(args, continuing);
            return args;
        };
        assert(arguments().empty());
        controls.layers = Pale::kMaxSplatEventsPerRay;
        const std::vector<std::string> layers{"--max-splat-events-per-ray", std::to_string(controls.layers)};
        assert(arguments() == layers);
        controls.hits = Pale::kMaxLocalSurfelHits;
        auto both = layers;
        both.insert(both.end(), {"--max-local-surfel-hits", std::to_string(controls.hits)});
        assert(arguments() == both);
        assert(arguments(true).empty());
        controls.applyOnContinue = true;
        assert(arguments(true) == both);
        std::ostringstream json;
        viewer::writeJsonValue(json, controls.preferences());
        auto saved = YAML::Load(json.str());
        controls.restore(saved);
        assert(arguments() == both && arguments(true).empty());
        saved["max_local_surfel_hits"] = Pale::kMaxLocalSurfelHits + 1;
        controls.restore(saved);
        assert(arguments() == layers);
        controls.restore({});
        assert(arguments().empty());
        controls.layers = Pale::kMaxSplatEventsPerRay + 1;
        bool rejected = false;
        try { arguments(); } catch (const std::runtime_error&) { rejected = true; }
        assert(rejected);
    }

    void testDelayedRefinement() {
        using Controls = viewer::DensificationControls;
        using Preset = Controls::Preset;
        Controls controls;
        const auto arguments = [&] {
            std::vector<std::string> args;
            controls.appendArguments(args);
            return args;
        };
        const auto flag = "--densification-delayed-refinement";
        const auto cloneFlag = "--densification-clone-scale-fraction";
        assert(arguments().empty());
        controls.selectPreset(Preset::ObjectLevel);
        const auto inherited = arguments();
        assert(std::count(inherited.begin(), inherited.end(), "--no-densification-delayed-refinement") == 1);
        assert(std::count(inherited.begin(), inherited.end(), cloneFlag) == 1);
        controls.settings.delayedRefinement = true;
        controls.settings.useCloning = false;
        const auto args = arguments();
        assert(std::count(args.begin(), args.end(), flag) == 1);
        assert(std::count(args.begin(), args.end(), cloneFlag) == 0);
        assert(std::find(args.begin(), args.end(), "--no-densification-use-cloning") != args.end());
        assert(controls.rememberCurrentProfile());
        std::ostringstream json;
        viewer::writeJsonValue(json, controls.preferences());
        auto saved = YAML::Load(json.str());
        Controls restored;
        restored.restore(saved);
        assert(restored.settings == controls.settings);
        restored.selectPreset(Preset::SceneLevel);
        assert(!restored.settings.delayedRefinement);
        saved["profiles"]["object"].remove("delayed_refinement");
        saved["profiles"]["object"]["min_surfel_scale_fraction"] = .00055;
        restored.restore(saved);
        assert(!restored.settings.useCloning && !restored.settings.delayedRefinement);
        assert(!restored.preferences()["profiles"]["object"]["min_surfel_scale_fraction"]);
        controls.settings.delayedRefinement = false;
        for (double invalid : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
            controls.settings.cloneScaleFraction = invalid;
            assert(Controls::validationError(controls.settings));
            assert(!controls.rememberCurrentProfile());
            bool rejected = false;
            try { arguments(); } catch (const std::runtime_error&) { rejected = true; }
            assert(rejected);
        }
    }

    void waitPrepared(viewer::TrainingControls& controls) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while(!controls.preparedReconstruction&&controls.openingSaved()&&std::chrono::steady_clock::now()<deadline) {
            controls.poll();std::this_thread::yield();
        }
        assert(controls.preparedReconstruction);
    }
    void prepare(viewer::TrainingControls& controls,const std::filesystem::path& path) {
        controls.requestOpenReconstruction(path);waitPrepared(controls);
    }
    void point(const std::filesystem::path& path) {
        std::filesystem::create_directories(path.parent_path());std::ofstream(path)<<"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n";
    }

    void testLatestRefresh(const std::filesystem::path& root) {
        const auto outputs = root / "python/OptimizationOutput";
        const auto first = outputs / "first";
        const auto next = outputs / "nested/next";
        const auto now = std::filesystem::file_time_type::clock::now();
        const auto publish = [&](const auto& run, int iteration, auto stamp) {
            point(run / "points" / ("iter_" + std::to_string(iteration) + "_points.ply"));
            std::ofstream(run / "scene.xml") << "<scene/>";
            std::ofstream(run / "metrics.csv") << "iteration,loss_total_mean\n" << iteration << ",0.1\n";
            std::filesystem::last_write_time(run / "metrics.csv", stamp);
        };
        viewer::TrainingControls controls(root);
        const auto refresh = [&] {
            controls.requestLatestReconstruction();
            waitPrepared(controls);
            controls.openPreparedReconstruction();
        };
        publish(first, 5000, now);
        refresh();
        assert(controls.runDirectory() == first);

        // A run found by R must not pin subsequent R presses to that directory.
        publish(next, 100, now + std::chrono::seconds(1));
        controls.view = viewer::TrainingView::History;
        controls.loadedGeneration = 5001;
        refresh();
        assert(controls.runDirectory() == next && controls.view == viewer::TrainingView::Saved);
        assert(controls.loadedGeneration == 0 && controls.latestSavedSnapshot()->iteration == 100);
        assert(controls.metrics.latest("iteration") == 100);

        // A resumed run can be newer than a more recently created directory.
        publish(first, 6000, now + std::chrono::seconds(2));
        refresh();
        assert(controls.runDirectory() == first && controls.latestSavedSnapshot()->iteration == 6000);

        // Explicit choices stay local, including choosing an automatic result as a basis.
        controls.useCurrentRunAsBasis({});
        publish(next, 200, now + std::chrono::seconds(3));
        refresh();
        assert(controls.usingBasis() && controls.runDirectory() == first);
        prepare(controls, first);
        controls.openPreparedReconstruction();
        refresh();
        assert(!controls.usingBasis() && controls.runDirectory() == first);

        // Shift+R bypasses both an explicit choice and a dropped folder. The
        // selection changes only on a successful handoff, then R searches again.
        controls.requestLatestReconstruction(first, true);
        waitPrepared(controls);
        assert(controls.runDirectory() == first);
        controls.openPreparedReconstruction();
        assert(controls.runDirectory() == next);
        const auto exported = outputs / "export";
        point(exported / "points_final.ply");
        std::ofstream(exported / "scene.xml") << "<scene/>";
        std::filesystem::last_write_time(exported / "points_final.ply", now + std::chrono::seconds(4));
        refresh();
        assert(controls.runDirectory() == exported && controls.latestSavedSnapshot()->path == exported / "points_final.ply");

        viewer::TrainingControls anchored(root);
        anchored.requestLatestReconstruction(first / "points");
        waitPrepared(anchored);
        anchored.openPreparedReconstruction();
        anchored.requestLatestReconstruction();
        waitPrepared(anchored);
        assert(anchored.preparedReconstruction->entry.directory == first);
    }

    void testEmitterCompletion(const std::filesystem::path& root) {
        const auto run = root / "emitter";
        point(run / "points/iter_03200_points.ply");
        std::ofstream(run / "scene.xml") << "<scene/>";
        std::ofstream(run / "run_config.yaml")
            << "dataset_path: /synthetic/desk_lamp/output\noptimization_config:\n"
               "  emitter_reconstruction: true\n  iterations: 5000\n";
        viewer::TrainingControls controls(root);
        prepare(controls, run);
        controls.openPreparedReconstruction();
        assert(controls.openedReconstruction->entry.label == "desk_lamp / emitters");
        assert(controls.openedReconstruction->entry.hasEmitterOutput);
        assert(controls.continuesSavedRun() && controls.integer("target_iteration") == 5000);
        controls.useFixedEmitters = true;
        controls.set(controls.fixedEmitterOutput, "another run");
        std::vector<std::string> args;
        controls.addContinuationArguments(args, root);
        assert(std::find(args.begin(), args.end(), "--emitter-reconstruction-output") == args.end());
        const auto flag = std::find(args.begin(), args.end(), "--iterations");
        assert(flag != args.end() && flag + 1 != args.end() && flag[1] == "5000");

        point(run / "points/iter_05000_points.ply");
        prepare(controls, run);
        controls.openPreparedReconstruction();
        assert(!controls.continuesSavedRun() && controls.progressState() == "Completed");

        // A custom schedule resumed at step 3200 with 2200 steps still to run.
        std::ofstream(run / "run_config.yaml")
            << "emitter_reconstruction: true\niterations: 2200\nresume_iteration_offset: 3200\n";
        const auto resumed = viewer::loadSavedReconstruction(run);
        assert(resumed.targetIteration == 5400 && !resumed.completed());
        assert(viewer::completionIteration(YAML::Load("iterations: 5000")) == 30000);
    }

    void testEmitterSetup(const std::filesystem::path& root) {
        const auto dataset = root / "lamp dataset";
        const auto preset = root / "config/emitter_default.yaml";
        std::filesystem::create_directories(preset.parent_path());
        std::filesystem::create_directories(root / "python");
        std::filesystem::create_directories(dataset / "images");
        std::ofstream(dataset / "scene.xml") << "<scene/>";
        std::ofstream(preset) << "emitter_reconstruction: true\niterations: 5000\n"
            "learning_rate_emission: 0.1\ndataset_path: " << dataset.string() << "\n";
        viewer::TrainingControls controls(root);
        assert(controls.emitterDataset.data() == dataset.string());
        assert(std::string_view(controls.emitterPly.data()) == "emitter_surfels.ply");
        controls.set(controls.python, "/bin/true");
        controls.set(controls.dataset, (root / "ordinary dataset").string());
        controls.set(controls.emitterPly, "clustered lights.ply");
        controls.set(controls.fixedEmitterOutput, "another lamp");
        controls.useFixedEmitters = true;
        point(dataset / controls.emitterPly.data());
        controls.overrideRunSettings = controls.useWorkingSnapshot = true;
        controls.traversal.layers = 4;
        controls.selectedConfig = "ordinary.yaml";
        constexpr auto mode = viewer::TrainingLaunch::Emitter;
        assert(!controls.usesWorkingSnapshot(mode) && !controls.continuesSavedRun(mode));
        std::vector<std::string> command;
        try {
            controls.addEmitterArguments(command, root);
            assert(false);
        } catch (const std::runtime_error& error) {
            assert(std::string_view(error.what()).find("masks/") != std::string_view::npos);
        }
        std::filesystem::create_directories(dataset / "masks");
        bool clicked = false;
        const auto frame = [&](bool locateLoad = false) {
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({0, 0});
            ImGui::SetNextWindowSize({410, 640});
            ImGui::Begin("Emitter setup");
            auto* window = ImGui::GetCurrentWindow();
            if (locateLoad) {
                ImGui::SetNavWindow(window);
                ImGui::SetNavID(ImGui::GetID("Load dataset"), ImGuiNavLayer_Main, ImGui::GetCurrentFocusScope(), ImRect{});
            }
            clicked = controls.drawEmitterSetup();
            const auto pos = locateLoad
                ? ImGui::WindowRectRelToAbs(window, window->NavRectRel[ImGuiNavLayer_Main]).GetCenter()
                : ImGui::GetItemRectMin();
            ImGui::End();
            ImGui::Render();
            return pos;
        };
        auto& io = ImGui::GetIO();
        const auto click = [&](ImVec2 pos) {
            io.AddMousePosEvent(pos.x, pos.y);
            frame();
            io.AddMouseButtonEvent(0, true); frame();
            io.AddMouseButtonEvent(0, false); frame();
        };
        frame();
        const auto load = frame(true);
        assert(!controls.datasetLoadRequest);
        click(load);
        assert(!clicked && !controls.hasRun());
        assert(controls.datasetLoadRequest && controls.datasetLoadRequest->camerasOnly);
        assert(controls.datasetLoadRequest->directory == dataset);
        assert(controls.datasetLoadRequest->points == dataset / "clustered lights.ply");
        assert(controls.startUnavailable(false, mode));
        controls.datasetLoadRequest.reset();

        const auto externalPly = root / "external emitter.ply";
        controls.set(controls.emitterPly, externalPly.string());
        assert(controls.datasetInputs(mode, root).points == externalPly);
        controls.set(controls.emitterPly, "clustered lights.ply");

        const auto pos = frame();
        click({pos.x + 10, pos.y + 10});
        assert(clicked);
        controls.launch(root / "unrelated workspace.json", mode);
        const auto& args = controls.process.arguments;
        for (const auto& file : {preset, dataset, dataset / "clustered lights.ply"})
            assert(std::count(args.begin(), args.end(), file.string()) == 1);
        for (auto flag : {"--iterations", "--checkpoint", "--viewer-workspace", "--max-splat-events-per-ray",
                          "--emitter-reconstruction-output", "--emitter-representation"})
            assert(std::find(args.begin(), args.end(), flag) == args.end());
        viewer::TrainingControls restored(root);
        assert(restored.selectedConfig == "ordinary.yaml" &&
               std::string_view(restored.emitterPly.data()) == controls.emitterPly.data());
    }

    void testFixedEmitterSetup(const std::filesystem::path& root) {
        const auto dataset = root / "lamp dataset";
        const auto outputs = root / "python/OptimizationOutput";
        const auto lamp = outputs / "emitter run";
        const auto ordinary = outputs / "ordinary run";
        const auto preset = root / "config/ordinary.yaml";
        std::filesystem::create_directories(preset.parent_path());
        std::filesystem::create_directories(dataset / "images");
        std::ofstream(preset) << "iterations: 30000\n";
        std::ofstream(dataset / "scene.xml") << "<scene/>";
        point(dataset / "points.ply");
        point(lamp / "points_final.ply");
        point(ordinary / "points_final.ply");
        std::ofstream(lamp / "run_config.yaml") << "optimization_config:\n  emitter_reconstruction: true\n";
        assert(viewer::reconstructionEntry(lamp).hasEmitterOutput);
        assert(!viewer::reconstructionEntry(ordinary).hasEmitterOutput);

        viewer::TrainingControls controls(root);
        controls.selectDataset(viewer::datasetEntry(dataset));
        controls.set(controls.output, outputs.string());
        controls.set(controls.python, "/bin/true");
        controls.useFixedEmitters = true;
        assert(controls.startUnavailable(false));
        controls.openReconstructionBrowser(viewer::ReconstructionPurpose::Emitter);
        const auto frame = [&](const char* chooseType = nullptr) {
            ImGui::NewFrame();
            controls.drawReconstructionBrowser();
            if (chooseType) ImGui::ActivateItemByID(ImGui::GetTopMostPopupModal()->GetID(chooseType));
            ImGui::Render();
        };
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        do {
            frame();
            std::this_thread::yield();
        } while (controls.reconstructionBrowser.scanning() && std::chrono::steady_clock::now() < deadline);
        assert(controls.reconstructionBrowser.selection() == lamp);
        assert(ImGui::GetTopMostPopupModal());
        assert(controls.reconstructionBrowser.meshEmitter());
        frame("Surfels");
        frame();
        assert(!controls.reconstructionBrowser.meshEmitter() && controls.useMeshEmitter);
        auto& tables = ImGui::GetCurrentContext()->Tables;
        for (int i = 0; i < tables.GetMapSize(); ++i)
            if (auto* table = tables.TryGetMapData(i); table && table->ColumnsCount == 5)
                ImGui::FocusWindow(table->InnerWindow);
        auto& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiKey_DownArrow, true); frame();
        io.AddKeyEvent(ImGuiKey_DownArrow, false); frame();
        assert(controls.reconstructionBrowser.selection() == lamp);
        io.AddKeyEvent(ImGuiKey_Enter, true); frame();
        io.AddKeyEvent(ImGuiKey_Enter, false); frame();
        assert(!controls.openingSaved() && !controls.hasRun());
        assert(controls.fixedEmitterOutput.data() == lamp.string() && !controls.startUnavailable(false));
        assert(!controls.useMeshEmitter);
        const auto picker = [&](const char* chooseType = nullptr) {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize({360, 320});
            ImGui::Begin("Fixed lights");
            controls.drawFixedEmitterPicker();
            if (chooseType) ImGui::ActivateItemByID(ImGui::GetID(chooseType));
            ImGui::End();
            ImGui::Render();
        };
        picker("Mesh");
        picker();
        controls.selectedConfig.clear();
        std::snprintf(controls.launchParameters[6].data(), controls.launchParameters[6].size(), "1");
        std::vector<std::string> manual;
        controls.addNewRunArguments(manual, root, {});
        assert(std::find(manual.begin(), manual.end(), "--lr-emission") == manual.end());
        assert(std::count(manual.begin(), manual.end(), lamp.string()) == 1);
        const auto representation = [](const std::vector<std::string>& command) {
            const auto arg = std::find(command.begin(), command.end(), "--emitter-representation");
            assert(arg != command.end() && arg + 1 != command.end());
            return arg[1];
        };
        assert(representation(manual) == "mesh");
        picker("Surfels");
        picker();
        assert(!controls.useMeshEmitter);
        controls.selectedConfig = "ordinary.yaml";
        controls.launch();
        const auto& args = controls.process.arguments;
        assert(representation(args) == "surfels");
        const auto flag = std::find(args.begin(), args.end(), "--emitter-reconstruction-output");
        assert(flag != args.end() && flag + 1 != args.end() && flag[1] == lamp);
        assert(std::count(args.begin(), args.end(), preset.string()) == 1);
        controls.process.shutdown();
        viewer::TrainingControls restored(root);
        assert(restored.useFixedEmitters && restored.fixedEmitterOutput == controls.fixedEmitterOutput);
        assert(!restored.useMeshEmitter);
        restored.selectDataset(viewer::datasetEntry(root / "other dataset"));
        assert(!restored.useFixedEmitters && !restored.fixedEmitterOutput[0]);
    }

    void testMeshButtons(const std::filesystem::path& root) {
        viewer::TrainingControls controls(root);
        assert(controls.finalMeshRun({}).empty());
        controls.process.launch(root / "short runs", root,
            {"/bin/sh", "-c", "while [ ! -e mesh-test-done ]; do sleep 0.02; done", "training"});
        const auto run = controls.runDirectory();
        controls.view = viewer::TrainingView::Live;
        controls.loadedGeneration = 7;
        controls.status["state"] = "running";
        assert(controls.finalMeshRun({}).empty());
        bool inspecting = false;
        enum class Button { Latest, Final, Folder };
        auto button = Button::Latest;
        auto& io = ImGui::GetIO();
        const auto frame = [&] {
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({0, 0});
            ImGui::SetNextWindowSize({320, 100});
            ImGui::Begin("Training mesh");
            if (button == Button::Folder) controls.drawControlPicker();
            else if (button == Button::Final) assert(controls.drawFinalMeshButton({}));
            else controls.drawLatestMeshButton(inspecting);
            const auto position = ImGui::GetItemRectMin();
            ImGui::End();
            ImGui::Render();
            return position;
        };
        const auto click = [&] {
            const auto pos = frame();
            io.AddMousePosEvent(pos.x + 10, pos.y + 8);
            frame();
            io.AddMouseButtonEvent(0, true); frame();
            io.AddMouseButtonEvent(0, false); frame();
        };
        point(run / "mesh_checkpoints/iter_00100/reconstruction.glb");
        controls.poll();
        assert(!controls.canToggleLatestMesh(false));
        point(run / "fuse_post.ply");
        controls.lastPoll = {};
        controls.poll();
        assert(controls.canToggleLatestMesh(false) && controls.latestMesh == run / "fuse_post.ply");
        click();
        assert(controls.takeMeshToggle(false) == true && !controls.takeMeshToggle(false));
        inspecting = true;
        click();
        assert(controls.takeMeshToggle(true) == false);
        assert(controls.view == viewer::TrainingView::Live && controls.loadedGeneration == 7);
        assert(controls.process.active() && controls.process.commandSequence == 0);
        controls.view = viewer::TrainingView::Frozen;
        inspecting = false;
        click();
        controls.loadedGeneration = 0;
        assert(!controls.takeMeshToggle(false));
        controls.loadedGeneration = 8;
        assert(controls.takeMeshToggle(false) == true);
        click();
        const auto session = controls.process.directory;
        controls.process.directory = root / "other session";
        assert(!controls.takeMeshToggle(false));
        controls.process.directory = session;
        inspecting = true;
        controls.status["state"] = "finalizing";
        point(root / "mesh-test-done");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (controls.process.active() && std::chrono::steady_clock::now() < deadline)
            controls.process.poll();
        assert(controls.process.exitCode == 0 && controls.finalMeshRun({}).empty());
        assert(!controls.canToggleLatestMesh(false) && controls.canToggleLatestMesh(true));
        click();
        assert(controls.takeMeshToggle(true) == false && controls.view == viewer::TrainingView::Frozen);
        controls.status["state"] = "completed";
        controls.status["iteration"] = 5000;
        controls.runConfig = YAML::Load("optimization_config: {emitter_reconstruction: true, iterations: 5000}");
        assert(controls.progressState() == "Completed");
        controls.runConfig = {};
        assert(controls.progressState() == "Unfinished");
        controls.status["iteration"] = 153;
        assert(controls.finalMeshRun({}) == run);
        button = Button::Final;
        click();
        assert(controls.takeFinalMeshRequest({}).empty());
        const auto file = run / "mesh/reconstruction.glb";
        point(file);
        click();
        assert(controls.takeFinalMeshRequest({}) == file && controls.takeFinalMeshRequest({}).empty());
        controls.view = viewer::TrainingView::History;
        click();
        controls.view = viewer::TrainingView::SceneFiles;
        viewer::OptimizationFolderAnchor other;
        other.set(root / "different run");
        assert(controls.takeFinalMeshRequest(other).empty());

        // Metrics follows a dropped folder even when the previous run still has a mesh.
        static std::filesystem::path opened;
        auto& open = ImGui::GetPlatformIO().Platform_OpenInShellFn;
        const auto originalOpen = open;
        open = [](ImGuiContext*, const char* path) { opened = path; return true; };
        button = Button::Folder;
        const auto failed = other.runDirectory() / "mesh_checkpoints/iter_00200";
        std::filesystem::create_directories(failed);
        std::ofstream(failed / "extraction.log") << "Extraction failed\n";
        controls.folderHistory.update(other.runDirectory());
        click();
        assert(opened == failed);
        controls.folderHistory.update({});
        controls.view = viewer::TrainingView::Live;
        click();
        assert(opened == run / "mesh");
        open = originalOpen;
    }

    void testBasisLaunch(viewer::TrainingControls& controls, const std::filesystem::path& root) {
        // Simulate a stopped process whose final status is ahead of its last saved PLY.
        const auto run = controls.process.runDirectory;
        const auto dataset = root / "source dataset/dragon/visible";
        const auto checkpoint = run / "points/iter_07100_points.ply";
        std::filesystem::create_directories(dataset / "images");
        point(run / "points/iter_07000_points.ply");
        point(checkpoint);
        std::ofstream(run / "scene.xml") << "<scene/>";
        std::ofstream(run / "metrics.csv") << "iteration,loss_total_mean\n7106,0.1\n";
        std::ofstream(run / "run_config.yaml") << "dataset_path: " << dataset.string() << "\n";
        const auto original = viewer::tailText(run / "run_config.yaml");
        std::filesystem::create_directories(controls.configDirectory);
        controls.selectedConfig = "new settings.yaml";
        const auto preset = controls.configDirectory / controls.selectedConfig;
        std::ofstream(preset) << "iterations: 7100\n";
        controls.useCurrentRunAsBasis({});
        waitPrepared(controls);
        controls.openPreparedReconstruction();
        assert(controls.usingBasis() && controls.openedReconstruction->entry.label == "dragon / visible");
        assert(controls.integer("iteration") == 7106 && controls.continuationCheckpoint().iteration == 7100);
        assert(std::string_view(controls.startLabel()) == "Continue optimizing");
        assert(!controls.continuesSavedRun(viewer::TrainingLaunch::New));
        controls.requestLatestReconstruction();
        waitPrepared(controls);
        controls.openPreparedReconstruction();
        assert(controls.usingBasis());
        bool rejected = false;
        try { controls.launch(); } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()).find("7100") != std::string_view::npos;
        }
        assert(rejected && controls.usingBasis() && !controls.process.active() && controls.runDirectory() == run);

        // Editing the preset after selection is sufficient. A different dataset or
        // lingering launch overrides must not change the checkpoint inputs.
        std::ofstream(preset) << "dataset_path: /another/dataset\niterations: 7200\nlearning_rate: 0.1\n";
        std::vector<std::string> fresh;
        controls.addNewRunArguments(fresh, root, {});
        const auto config = std::find(fresh.begin(), fresh.end(), "--config");
        assert(config != fresh.end() && config + 1 != fresh.end() && *(config + 1) == preset);
        assertNoSlabOverrides(fresh);
        controls.view = viewer::TrainingView::History;
        controls.historyPath = run / "points/iter_07000_points.ply";
        assert(controls.continuationCheckpoint().iteration == 7000);
        controls.basisSelected = false;
        assert(std::string_view(controls.startLabel()) == "Continue with saved settings");
        std::vector<std::string> resume;
        controls.addContinuationArguments(resume, root);
        assertNoSlabOverrides(resume);
        assert(std::find(resume.begin(), resume.end(), "--config") == resume.end());
        assert(std::find(resume.begin(), resume.end(), "30000") != resume.end());
        assert(controls.continuationCheckpoint().iteration == 7100);
        controls.markSavedRunCompleted();
        assert(!controls.continuesSavedRun());
        controls.useCurrentRunAsBasis({});
        assert(controls.continuesSavedRun() && controls.continuationCheckpoint().iteration == 7000);
        controls.view = viewer::TrainingView::Saved;
        controls.traversal.applyOnContinue = true;
        controls.useWorkingSnapshot = true;
        assert(!controls.usesWorkingSnapshot(viewer::TrainingLaunch::Primary));
        controls.launch();
        const auto& args = controls.process.arguments;
        const auto argument = [&](std::string_view flag) {
            const auto next = std::find(args.begin(), args.end(), flag);
            assert(next != args.end() && next + 1 != args.end() && std::count(args.begin(), args.end(), flag) == 1);
            return *(next + 1);
        };
        assert(argument("--config") == preset && argument("-s") == dataset);
        assertNoSlabOverrides(args);
        assert(argument("--checkpoint") == run && argument("--scene") == run / "scene.xml");
        assert(argument("--ply") == checkpoint && argument("--resume-iteration-offset") == "7100");
        assert(argument("-o") == controls.runDirectory() && controls.runDirectory() != run);
        for (auto flag : {"--iterations", "--max-splat-events-per-ray", "--max-local-surfel-hits", "--viewer-workspace"})
            assert(std::find(args.begin(), args.end(), flag) == args.end());
        assert(!controls.usingBasis() && controls.process.active());
        controls.process.shutdown();
        assert(viewer::tailText(run / "run_config.yaml") == original && viewer::reconstructionFile(checkpoint));
        assert(viewer::reconstructionFile(run / viewer::reconstructionCompletionMarker));
    }
}

int main(int argc,char** argv) {
    testTrainingTraversal();
    testDelayedRefinement();
    if(argc==2) {
        const auto saved=viewer::loadSavedReconstruction(argv[1]);
        std::cout<<saved.entry.label<<": "<<saved.metrics.iterations.size()<<" loss rows, "
            <<saved.geometryMetrics.iterations.size()<<" GT evaluations, iteration "<<saved.iteration
            <<", Chamfer "<<saved.geometryMetrics.latest("cd")<<", "<<saved.checkpoints.size()<<" checkpoints\n";
        return 0;
    }
    const auto root=viewer::reserveDirectory(std::filesystem::temp_directory_path(),"pbdr_saved_runs_");
    testLatestRefresh(root / "refresh");
    testEmitterCompletion(root);
    const auto outputs=root/"outputs",a=outputs/"run with spaces",b=outputs/"paper/mug";
    std::filesystem::create_directories(a);
    std::filesystem::create_directories(b);
    YAML::Node config;
    config["dataset_path"]="/old/location/teapot";
    config["scene_xml"]="/old/location/teapot/scene.xml";
    config["optimization_config"]["iterations"]=viewer::jsonNumber(50000);
    config["optimization_config"]["ground_truth"]="/old/location/gt.ply";
    viewer::writeJsonAtomic(a/"run_config.json",config);
    std::ofstream(a/"scene.xml")<<"<scene/>";
    point(a/"points/iter_1000_points.ply");point(a/"points/iter_34000_points.ply");
    point(a/"points_final.ply");
    {
        std::ofstream csv(a/"metrics.csv");
        csv<<"iteration,loss_total_mean,loss_rgb_mean,loss_normal_consistency_weighted_mean,loss_depth_distortion_weighted_mean,num_points,iteration_time_sec\n";
        for(int i=1;i<=35000;++i)csv<<i<<",0.125,0.1,0.0001,0.003,123456,0.25\n";
    }
    assert(std::filesystem::file_size(a/"metrics.csv")>512*1024);
    std::ofstream(a/"geometry_metrics.csv")<<"iteration,cd,accuracy,completion\n1000,0.3,0.1,0.2\n34000,0.03,0.01,0.02\n";
    const auto session=outputs/".viewer_sessions/session_01";
    YAML::Node status;status["run_dir"]=a.string();status["state"]="running";
    viewer::writeJsonAtomic(session/"status.json",status);
    std::ofstream(session/"training.log")<<"progress 1%\rprogress 100%\nFinished\n";
    std::ofstream(session/"launch_command.txt")<<"python main.py -s dataset\n";
    // Hidden session trees and data subfolders must not become library entries.
    viewer::writeJsonAtomic(session/"run_config.json",config);
    viewer::writeJsonAtomic(a/"renders/nested/run_config.json",config);
    std::ofstream(b/"scene.xml")<<"<scene/>";
    point(b/"points/iter_1000_points.ply");point(b/"points/iter_2000_points.ply");
    std::ofstream(b/"metrics.csv")<<"iteration,loss_total_mean,iteration_time_sec\n1000,0.9,1\n2000,0.7,0.5\n";
    const auto stamp=std::filesystem::last_write_time(a/"metrics.csv");
    std::filesystem::last_write_time(b/"metrics.csv",stamp-std::chrono::seconds(5));
    const auto runs=viewer::scanReconstructions(outputs);
    assert(runs.size()==2&&runs[0].created.value>=runs[1].created.value);
    const auto runA=std::find_if(runs.begin(),runs.end(),[&](const auto& run) {return run.directory==a;});
    const auto runB=std::find_if(runs.begin(),runs.end(),[&](const auto& run) {return run.directory==b;});
    assert(runA->label=="teapot"&&runA->hasLoss&&runA->hasGeometry&&!runB->hasGeometry);
    // Changing metadata/mtime must not masquerade as creation time on a
    // filesystem that supplies true birth timestamps.
    const auto creation=viewer::folderTimestamp(a);
    const auto oldModified=std::filesystem::last_write_time(a);
    std::filesystem::last_write_time(a,oldModified+std::chrono::hours(24));
    const auto afterTouch=viewer::folderTimestamp(a);
    if(creation.creation)assert(afterTouch.creation&&creation.value==afterTouch.value);
    else assert(afterTouch.value>creation.value);
    std::filesystem::last_write_time(a,oldModified);
    const auto folders=viewer::reconstructionFolders(outputs);
    assert(folders.size()==2&&folders[0].created.value>=folders[1].created.value);
    auto final=viewer::loadSavedReconstruction(a/"points");
    assert(final.entry.directory==a&&final.scene==a/"scene.xml");
    assert(final.metrics.iterations.size()==35000&&final.metrics.latest("num_points")==123456);
    assert(final.geometryMetrics.iterations.size()==2&&final.geometryMetrics.latest("cd")==.03f);
    assert(final.iteration==35000&&final.targetIteration==50000);
    assert(final.checkpoints.back().path==a/"points_final.ply"&&final.checkpoints.back().iteration==35000);
    assert(final.sessionDirectory==session&&final.log.find("progress 100%")!=std::string::npos);
    assert(final.launchCommand=="python main.py -s dataset");
    // Final-only exports remain inspectable without inventing missing curves.
    const auto finalOnly=root/"final only";
    point(finalOnly/"points_final.ply");std::ofstream(finalOnly/"scene.xml")<<"<scene/>";
    viewer::writeJsonAtomic(finalOnly/"run_config.json",config);
    const auto noMetrics=viewer::loadSavedReconstruction(finalOnly);
    assert(noMetrics.metrics.iterations.empty()&&noMetrics.geometryMetrics.iterations.empty());
    // The configured target is not evidence that the final checkpoint reached it.
    assert(noMetrics.targetIteration==50000 && !noMetrics.checkpointIterationKnown && noMetrics.iteration==0);
    assert(noMetrics.checkpoints.back().path==finalOnly/"points_final.ply");

    // Inspection is committed at handoff, not as a side effect of requesting a
    // load. It never adopts the stale PID/state or writes a session command.
    viewer::TrainingControls controls(root);
    assert(!controls.editingSnapshot() && std::string_view(controls.sceneStatus())=="Editable scene");
    controls.set(controls.output,outputs.string());
    controls.metrics.iterations={7};controls.viewedIteration=77;
    const auto originalStatus=viewer::tailText(session/"status.json");
    prepare(controls,a);
    assert(controls.metrics.iterations.size()==1&&!controls.hasRun()&&controls.viewedIteration==77);
    controls.openPreparedReconstruction();
    assert(controls.hasRun()&&!controls.process.launched()&&!controls.process.active());
    assert(controls.finalMeshRun({}) == a);
    assert(controls.state()=="saved"&&controls.view==viewer::TrainingView::Saved);
    assert(!controls.editingSnapshot() && std::string_view(controls.sceneStatus())=="Read-only saved reconstruction");
    controls.view=viewer::TrainingView::Snapshot;
    assert(controls.editingSnapshot() && std::string_view(controls.sceneStatus())=="Editable snapshot");
    controls.view=viewer::TrainingView::SceneFiles;
    assert(!controls.editingSnapshot() && std::string_view(controls.sceneStatus())=="Editable scene");
    controls.view=viewer::TrainingView::Saved;
    assert(controls.runDirectory()==a&&controls.runIdentity()==a&&controls.latestSavedSnapshot()->iteration==35000);
    assert(controls.metrics.iterations.size()==35000&&controls.geometryMetrics.iterations.size()==2);
    assert(controls.log.find("Finished")!=std::string::npos&&controls.requestedMonitorTab==1);
    controls.send("stop");controls.send("tune",true);controls.poll();
    assert(!std::filesystem::exists(session/"command.json"));
    assert(viewer::tailText(session/"status.json")==originalStatus);
    assert(std::filesystem::last_write_time(a/"metrics.csv")==stamp);
    // Archived data is fixed; opening a saved run does not follow an external
    // optimizer that happens to still be appending to this output directory.
    std::ofstream(a/"metrics.csv",std::ios::app)<<"35001,0.124,0.1,0.0001,0.003,123457,0.25\n";
    controls.poll();assert(controls.metrics.iterations.size()==35000);
    point(a/"points/iter_35001_points.ply");
    controls.requestedMonitorTab=0;
    controls.requestLatestReconstruction();controls.requestLatestReconstruction();
    waitPrepared(controls);controls.openPreparedReconstruction();
    assert(controls.runDirectory()==a&&controls.metrics.iterations.size()==35001);
    assert(controls.latestSavedSnapshot()->path==a/"points/iter_35001_points.ply");
    assert(controls.requestedMonitorTab==0);
    prepare(controls,b);controls.openPreparedReconstruction();
    assert(controls.metrics.iterations.size()==2&&controls.geometryMetrics.iterations.empty());
    assert(controls.log.empty()&&controls.latestSavedSnapshot()->path==b/"points/iter_2000_points.ply");
    assert(controls.integer("iteration")==2000&&std::isnan(controls.geometryMetrics.latest("cd")));
    // Invalid folders leave the currently inspected reconstruction untouched.
    controls.requestOpenReconstruction(outputs/"missing");
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(controls.openingSaved()&&std::chrono::steady_clock::now()<deadline) {controls.poll();std::this_thread::yield();}
    assert(!controls.openingSaved()&&controls.runDirectory()==b);
    assert(controls.message.find("Could not open reconstruction")!=std::string::npos);

    // R at startup selects the newest usable run, skipping an incomplete newer
    // launch. Repeated taps coalesce without starting/adopting any process.
    const auto incomplete=outputs/"incomplete";
    viewer::writeJsonAtomic(incomplete/"run_config.json",config);
    std::ofstream(incomplete/"metrics.csv")<<"iteration\n1\n";
    std::filesystem::last_write_time(incomplete/"metrics.csv",stamp+std::chrono::hours(1));
    viewer::TrainingControls startup(root);startup.set(startup.output,outputs.string());
    startup.requestLatestReconstruction();startup.requestLatestReconstruction();waitPrepared(startup);
    assert(!startup.hasRun()&&!startup.process.launched());
    assert(startup.preparedReconstruction->entry.directory==a);
    startup.openPreparedReconstruction();assert(startup.hasRun()&&startup.runDirectory()==a);
    viewer::TrainingControls empty(root);empty.set(empty.output,(root/"empty outputs").string());
    empty.requestLatestReconstruction();
    const auto emptyDeadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(empty.openingSaved()&&std::chrono::steady_clock::now()<emptyDeadline) {empty.poll();std::this_thread::yield();}
    assert(!empty.hasRun()&&!empty.openingSaved()&&empty.message.find("No saved reconstructions")!=std::string::npos);

    // Exercise monitor tabs and modal rendering using the actual controls.
    ImGui::CreateContext();auto& io=ImGui::GetIO();
    io.DisplaySize=ImVec2(1280,900);io.DeltaTime=1.f/60;io.IniFilename=nullptr;
    io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;io.ConfigInputTrickleEventQueue=false;
    unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    testEmitterSetup(root / "emitter setup");
    testFixedEmitterSetup(root / "fixed emitter setup");
    testMeshButtons(root);
    bool visible=true;
    for(int tab=0;tab<4;++tab) {
        controls.requestedMonitorTab=tab;
        ImGui::NewFrame();controls.drawProgress(visible);ImGui::Render();
    }
    controls.openReconstructionBrowser(viewer::ReconstructionPurpose::Basis);
    const auto browserFrame=[&] {ImGui::NewFrame();controls.drawReconstructionBrowser();ImGui::Render();};
    const auto scanned=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    ImGuiTable* table=nullptr;
    do {
        browserFrame();
        auto& tables=ImGui::GetCurrentContext()->Tables;
        for(int i=0;i<tables.GetMapSize();++i)if(auto* next=tables.TryGetMapData(i);next&&next->ColumnsCount==5)table=next;
        std::this_thread::yield();
    }while((!table||controls.reconstructionBrowser.scanning())&&std::chrono::steady_clock::now()<scanned);
    assert(table&&ImGui::GetTopMostPopupModal());
    assert(controls.reconstructionBrowser.selection()==b);
    ImGui::FocusWindow(table->InnerWindow);
    io.AddKeyEvent(ImGuiKey_DownArrow,true);browserFrame();
    io.AddKeyEvent(ImGuiKey_DownArrow,false);browserFrame();
    assert(controls.reconstructionBrowser.selection()!=b&&!controls.openingSaved());
    assert(ImGui::GetTopMostPopupModal());
    io.AddKeyEvent(ImGuiKey_Enter,true);browserFrame();
    io.AddKeyEvent(ImGuiKey_Enter,false);browserFrame();
    assert(controls.openingSaved());waitPrepared(controls);controls.openPreparedReconstruction();
    assert(controls.usingBasis() && controls.openedReconstruction->completed());
    controls.selectedConfig.clear();
    assert(controls.startUnavailable(false));
    controls.selectedConfig = "ggx_default.yaml";
    assert(!controls.startUnavailable(false));
    ImGui::NewFrame();ImGui::Begin("Basis setup");assert(!controls.drawSetup(false));ImGui::End();ImGui::Render();
    controls.basisSelected = false;
    controls.selectedConfig.clear();
    assert(!controls.continuesSavedRun());
    controls.openReconstructionBrowser();browserFrame();browserFrame();
    auto& bars=ImGui::GetCurrentContext()->TabBars;
    std::optional<ImVec2> folderTab;
    for(int i=0;i<bars.GetMapSize();++i)if(auto* bar=bars.TryGetMapData(i))for(auto& tab:bar->Tabs)
        if(std::string(ImGui::TabBarGetTabName(bar,&tab))=="Choose folder")
            folderTab=ImVec2(bar->BarRect.Min.x+tab.Offset+tab.Width*.5f,bar->BarRect.GetCenter().y);
    assert(folderTab);
    io.AddMousePosEvent(folderTab->x,folderTab->y);browserFrame();
    io.AddMouseButtonEvent(0,true);browserFrame();
    io.AddMouseButtonEvent(0,false);browserFrame();browserFrame();
    ImGuiTable* folderTable=nullptr;
    auto& tables=ImGui::GetCurrentContext()->Tables;
    for(int i=0;i<tables.GetMapSize();++i)if(auto* next=tables.TryGetMapData(i);
        next&&next->ColumnsCount==2&&next->OuterWindow==ImGui::GetTopMostPopupModal())folderTable=next;
    assert(folderTable);
    const ImVec2 firstFolder(folderTable->Columns[0].WorkMinX+12,
        folderTable->InnerRect.Min.y+folderTable->InstanceDataFirst.LastTopHeadersRowHeight+
        ImGui::GetTextLineHeight()*.5f+ImGui::GetStyle().CellPadding.y);
    io.AddMousePosEvent(firstFolder.x,firstFolder.y);io.AddMouseButtonEvent(0,true);browserFrame();
    io.AddMouseButtonEvent(0,false);browserFrame();browserFrame();
    assert(controls.reconstructionBrowser.currentFolder()!=outputs&&ImGui::GetTopMostPopupModal());
    assert(!controls.openingSaved());
    ImGui::DestroyContext();

    // A new launch clears archived inspection; active training still rejects
    // opening another run, without queueing it or replacing process ownership.
    const auto dataset=root/"dataset",python=root/"python";
    std::filesystem::create_directories(dataset/"images");std::filesystem::create_directories(python);
    std::ofstream(dataset/"scene.xml")<<"<scene/>";point(dataset/"points.ply");
    std::ofstream(python/"main.py")<<"import time\ntime.sleep(60)\n";
    controls.set(controls.dataset,dataset.string());controls.set(controls.workingDirectory,python.string());
    controls.set(controls.python,"/usr/bin/python3");controls.set(controls.moduleDirectory,"");
    controls.set(controls.groundTruth,"");controls.evaluateGroundTruth=false;
    controls.traversal.layers=Pale::kMaxSplatEventsPerRay;
    controls.traversal.hits=Pale::kMaxLocalSurfelHits;
    controls.traversal.applyOnContinue=true;
    controls.launch();assert(!controls.openedReconstruction&&controls.process.active()&&controls.metrics.iterations.empty());
    const auto& launched = controls.process.arguments;
    assertNoSlabOverrides(launched);
    assert(std::count(launched.begin(),launched.end(),"--max-splat-events-per-ray")==1);
    assert(std::count(launched.begin(),launched.end(),"--max-local-surfel-hits")==1);
    const viewer::TrainingControls reopened(root);
    assert(reopened.traversal.layers==controls.traversal.layers && reopened.traversal.hits==controls.traversal.hits);
    assert(!reopened.traversal.applyOnContinue);
    controls.requestLatestReconstruction();assert(!controls.openingSaved()&&controls.checkpointNavigation==0);
    bool rejected=false;
    try {controls.requestOpenReconstruction(a);}catch(const std::runtime_error&) {rejected=true;}
    assert(rejected&&!controls.openingSaved());
    controls.process.shutdown();
    const auto stopped=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(controls.process.active()&&std::chrono::steady_clock::now()<stopped) {controls.process.poll();std::this_thread::yield();}
    assert(!controls.process.active());
    controls.checkpointNavigation.reset();
    controls.requestLatestReconstruction();
    waitPrepared(controls);
    assert(!controls.checkpointNavigation && controls.preparedReconstruction->entry.directory == a);
    controls.preparedReconstruction.reset();
    testBasisLaunch(controls, root);
    std::filesystem::remove_all(root);
    std::cout<<"Saved reconstructions: discovery, full histories, GT metrics, checkpoints, UI and launch isolation passed\n";
}
