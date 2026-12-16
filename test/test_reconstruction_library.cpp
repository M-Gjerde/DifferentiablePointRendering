#include "tools/realtime_viewer/TrainingControls.h"
#include <cassert>
#include <thread>
#include <iostream>

namespace {
    void testSlabTrainingSettings() {
        using Lighting = viewer::ReconstructionLighting;
        Lighting lighting;
        const auto arguments = [&](bool manual) {
            std::vector<std::string> args;
            if (manual) lighting.appendArguments(args, {});
            else lighting.appendSlabSettings(args);
            return args;
        };
        assert(arguments(false).empty() && arguments(true).empty());
        lighting.fixedRadiance = Lighting::On;
        assert(arguments(false) == std::vector<std::string>{"--densification-fixed-radiance"});
        lighting.slabNormals = Lighting::On;
        lighting.fixedRadiance = Lighting::Off;
        const std::vector<std::string> expected{"--ggx-slab-shading-normal", "--no-densification-fixed-radiance"};
        assert(arguments(true) == expected && arguments(false) == expected);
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
        controls.view = viewer::TrainingView::History;
        controls.historyPath = run / "points/iter_07000_points.ply";
        assert(controls.continuationCheckpoint().iteration == 7000);
        controls.basisSelected = false;
        assert(std::string_view(controls.startLabel()) == "Continue with saved settings");
        controls.lighting.fixedRadiance = viewer::ReconstructionLighting::On;
        std::vector<std::string> resume;
        controls.addContinuationArguments(resume, root);
        assert(std::find(resume.begin(), resume.end(), "--densification-fixed-radiance") == resume.end());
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
        assert(std::count(args.begin(), args.end(), "--densification-fixed-radiance") == 1);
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
    testSlabTrainingSettings();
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
    const auto expected=viewer::scanReconstructions(outputs).front().directory;
    const auto incomplete=outputs/"incomplete";
    viewer::writeJsonAtomic(incomplete/"run_config.json",config);
    viewer::TrainingControls startup(root);startup.set(startup.output,outputs.string());
    startup.requestLatestReconstruction();startup.requestLatestReconstruction();waitPrepared(startup);
    assert(!startup.hasRun()&&!startup.process.launched());
    assert(startup.preparedReconstruction->entry.directory==expected);
    startup.openPreparedReconstruction();assert(startup.hasRun()&&startup.runDirectory()==expected);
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
    testBasisLaunch(controls, root);
    std::filesystem::remove_all(root);
    std::cout<<"Saved reconstructions: discovery, full histories, GT metrics, checkpoints, UI and launch isolation passed\n";
}
