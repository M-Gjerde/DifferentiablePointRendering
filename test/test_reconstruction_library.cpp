#include "tools/realtime_viewer/TrainingControls.h"
#include <cassert>
#include <thread>
#include <iostream>

namespace {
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
}

int main(int argc,char** argv) {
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
    controls.openReconstructionBrowser();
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
    controls.launch();assert(!controls.openedReconstruction&&controls.process.active()&&controls.metrics.iterations.empty());
    controls.requestLatestReconstruction();assert(!controls.openingSaved()&&controls.checkpointNavigation==0);
    bool rejected=false;
    try {controls.requestOpenReconstruction(a);}catch(const std::runtime_error&) {rejected=true;}
    assert(rejected&&!controls.openingSaved());
    controls.process.shutdown();
    const auto stopped=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(controls.process.active()&&std::chrono::steady_clock::now()<stopped) {controls.process.poll();std::this_thread::yield();}
    assert(!controls.process.active());
    std::filesystem::remove_all(root);
    std::cout<<"Saved reconstructions: discovery, full histories, GT metrics, checkpoints, UI and launch isolation passed\n";
}
