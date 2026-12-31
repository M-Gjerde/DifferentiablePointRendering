#include "tools/realtime_viewer/TrainingControls.h"
#include <cassert>
#include <thread>
#include <iostream>
#include <spdlog/spdlog.h>
#include "tools/realtime_viewer/ResponsiveWork.h"
#include "tools/realtime_viewer/CameraImageView.h"
#include "tools/realtime_viewer/EditorCameras.h"

import Pale.Assets;
import Pale.Assets.Core;
import Pale.Log;

static void checkEmitterCameraScene(const std::filesystem::path& directory) {
    const auto source = directory / "scene.xml";
    std::ofstream(source) << R"(<scene version="3.0">
        <sensor id="one"><float name="fx" value="540"/></sensor>
        <shape id="lamp"/><emitter type="constant"/>
        <sensor id="two"/>
    </scene>)";
    const auto cameras = viewer::emitterCameraScene(source);
    const auto scene = cameras.child("scene");
    assert(scene.attribute("version").as_string() == std::string_view("3.0"));
    assert(scene.select_nodes("sensor").size() == 2 && scene.select_nodes("*").size() == 2);
    assert(scene.child("sensor").child("float").attribute("value").as_int() == 540);
    pugi::xml_document original;
    assert(original.load_file(source.c_str()) && original.child("scene").child("shape"));
    const auto missing = directory / "no cameras.xml";
    std::ofstream(missing) << "<scene><shape/></scene>";
    try { viewer::emitterCameraScene(missing); assert(false); }
    catch (const std::runtime_error& error) {
        assert(std::string_view(error.what()).find("No camera sensors") != std::string_view::npos);
    }
}

static void checkRelativeL2Arguments() {
    viewer::ReconstructionLighting settings;
    settings.objective = viewer::ReconstructionLighting::RelativeL2;
    // Delta can still contain text after switching away from a Huber objective.
    std::snprintf(settings.huberDelta.data(), settings.huberDelta.size(), "0.08");
    std::snprintf(settings.relativeAnchor.data(), settings.relativeAnchor.size(), "0.3");
    std::snprintf(settings.relativeFloor.data(), settings.relativeFloor.size(), "0.06");
    std::vector<std::string> args;
    settings.appendArguments(args, {});
    const std::vector<std::string> expected{
        "--rgb-objective", "relative_l2", "--rgb-relative-anchor", "0.3", "--rgb-relative-floor", "0.06"};
    assert(args == expected);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    checkRelativeL2Arguments();
    const std::filesystem::path repository(argv[1]);
    const auto root = viewer::reserveDirectory(std::filesystem::temp_directory_path(), "pale_integration_");
    checkEmitterCameraScene(root);
    const std::vector<viewer::PointCloudSnapshot> timeline{{"1.ply",1},{"900.ply",900},{"1050.ply",1050},{"2000.ply",2000},{"2500.ply",2500}};
    assert(viewer::checkpointNavigationIndex(timeline,1500,-2)==2);
    assert(viewer::checkpointNavigationIndex(timeline,2000,-2)==2);
    assert(viewer::checkpointNavigationIndex(timeline,1050,2)==3);
    assert(viewer::checkpointNavigationIndex(timeline,1050,-2)==1);
    assert(viewer::checkpointNavigationIndex(timeline,900,2)==2);
    assert(viewer::checkpointNavigationIndex(timeline,2500,2)==4);
    assert(viewer::checkpointNavigationIndex(timeline,1050,-1)==1);
    assert(viewer::checkpointNavigationIndex(timeline,1050,1)==3);
    viewer::TrainingMetrics history;
    const auto csv=root/"metrics.csv";
    {
        std::ofstream stream(csv);
        stream<<"iteration,loss_rgb_mean,loss_normal_consistency_weighted_mean,active_camera_name\n";
        for(int i=1;i<=2100;++i)stream<<i<<","<<1.f/i<<",0.0001,\"Camera,1\"\n";
        stream<<"2101,0.2";
    }
    history.update(csv);
    assert(history.iterations.size()==2100);
    assert(history.columns["loss_rgb_mean"].size()==2100);
    assert(history.latestText["active_camera_name"]=="Camera,1");
    assert(history.latest("iteration")==2100);
    std::ofstream(csv,std::ios::app)<<",0.0002,Camera2\n";
    history.update(csv);assert(history.iterations.size()==2101);
    assert(history.latest("loss_rgb_mean")==.2f);
    const auto geometryCsv=root/"geometry.csv";
    std::ofstream(geometryCsv)<<"iteration,cd,accuracy,completion\n1000,0.3,0.1,0.2\n";
    viewer::TrainingMetrics geometryHistory;
    geometryHistory.update(geometryCsv,true);assert(geometryHistory.latest("cd")==.3f);
    const auto stamp=std::filesystem::last_write_time(geometryCsv);
    std::ofstream(geometryCsv)<<"iteration,cd,accuracy,completion\n2000,0.2,0.1,0.1\n";
    std::filesystem::last_write_time(geometryCsv,stamp+std::chrono::seconds(1));
    geometryHistory.update(geometryCsv,true);
    assert(geometryHistory.iterations.size()==1&&geometryHistory.latest("cd")==.2f);
    // Migrate only legacy generic defaults; preserve explicit/current settings.
    const auto preferenceRepo=root/"preference repository";
    std::filesystem::create_directories(preferenceRepo/".venv/bin");
    std::filesystem::create_directories(preferenceRepo/"cmake-build-pybind");
    std::ofstream(preferenceRepo/".venv/bin/python")<<"test candidate";
    std::ofstream(preferenceRepo/"cmake-build-pybind/pale.so")<<"test candidate";
    YAML::Node oldPreferences;
    oldPreferences["python"]="python3";oldPreferences["module_directory"]="";
    viewer::writeJsonAtomic(preferenceRepo/"output/viewer_training.json",oldPreferences);
    viewer::TrainingControls migrated(preferenceRepo);
    assert(std::string(migrated.python.data())==migrated.detectedPython);
    assert(!migrated.detectedModuleDirectory.empty());
    assert(std::string(migrated.moduleDirectory.data())==migrated.detectedModuleDirectory);
    oldPreferences["python"]="/explicit/environment/bin/python";
    viewer::writeJsonAtomic(preferenceRepo/"output/viewer_training.json",oldPreferences);
    viewer::TrainingControls explicitEnvironment(preferenceRepo);
    assert(std::string(explicitEnvironment.python.data())=="/explicit/environment/bin/python");
    assert(std::string(explicitEnvironment.moduleDirectory.data()).empty());
    oldPreferences["python"]="python3";
    oldPreferences["environment_preferences_version"]=viewer::jsonNumber(1);
    viewer::writeJsonAtomic(preferenceRepo/"output/viewer_training.json",oldPreferences);
    viewer::TrainingControls currentPreferences(preferenceRepo);
    assert(std::string(currentPreferences.python.data())=="python3");
    const auto cwd = root / "python project with spaces";
    std::filesystem::create_directories(cwd);
    // The launcher always executes main.py. This fixture uses the production
    // session bridge, without running an optimization or allocating a GPU.
    std::ofstream(cwd / "main.py") << "import runpy\nrunpy.run_path(" << "'" <<
        (repository / "test/fixtures/viewer_training_worker.py").string() << "',run_name='__main__')\n";
    const auto dataset = root / "dataset with spaces";
    std::filesystem::create_directories(dataset / "images");
    std::ofstream(dataset / "scene.xml") << "<scene/>";
    std::ofstream(dataset / "points.ply") << "placeholder";
    // Keep saved viewer preferences (notably the selected preset) out of the manual launch.
    viewer::TrainingControls controls(root);
    controls.set(controls.workingDirectory, cwd.string());
    controls.set(controls.python,"python3");
    controls.set(controls.dataset, dataset.string());
    controls.set(controls.output, (root / "outputs").string());
    controls.set(controls.groundTruth, "");
    controls.set(controls.moduleDirectory, "");
    // Only complete dataset bundles appear; GT is optional and local.
    std::filesystem::create_directories(root / "incomplete/images");
    controls.set(controls.datasetRoot,root.string()); controls.refreshDatasets();
    assert(controls.datasets.size()==1);
    assert(!controls.datasets.front().groundTruth);
    std::ofstream(dataset / "gt.ply")<<"ground truth";
    controls.refreshDatasets();
    assert(controls.datasets.front().groundTruth==dataset / "gt.ply");
    assert(controls.groundTruth.data()==(dataset/"gt.ply").string());
    // Dataset selection configures the next launch, without changing the
    // currently inspected checkpoint or requesting its initializer implicitly.
    const auto originalDataset=controls.datasets.front();
    controls.view=viewer::TrainingView::History;
    controls.viewedIteration=900;controls.loadedGeneration=17;
    controls.historyPath=root/"inspected checkpoint.ply";
    controls.useWorkingSnapshot=true;
    controls.selectDataset({root/"another dataset",std::nullopt,"Another dataset"});
    assert(controls.datasetChanged&&!controls.useWorkingSnapshot);
    assert(!controls.datasetLoadRequest);
    assert(controls.view==viewer::TrainingView::History&&controls.viewedIteration==900&&controls.loadedGeneration==17);
    assert(controls.historyPath==root/"inspected checkpoint.ply");
    controls.selectDataset(originalDataset);
    controls.evaluateGroundTruth=false;
    std::snprintf(controls.launchParameters[0].data(), controls.launchParameters[0].size(), "1e-9");
    controls.iterations=17; // Ignored until the launch override is explicitly enabled.
    controls.launch();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!controls.live.IsMap() && std::chrono::steady_clock::now() < deadline) {
        controls.lastPoll = {}; controls.poll(); std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(controls.live.IsMap());
    assert(controls.view == viewer::TrainingView::Live);
    // An active run cannot create another run, private seed, or deferred launch.
    const auto firstRun=controls.process.runDirectory,firstSession=controls.process.directory;
    const auto outputRoot=root/"outputs";
    const auto entryCount=[](const std::filesystem::path& directory) {
        return static_cast<std::size_t>(std::distance(std::filesystem::directory_iterator(directory),
            std::filesystem::directory_iterator{}));
    };
    const auto runEntries=entryCount(outputRoot),sessionEntries=entryCount(outputRoot/".viewer_sessions");
    bool duplicateRejected=false;
    try {controls.launch(root/"snapshot that must not be read.json");}
    catch(const std::runtime_error& error) {duplicateRejected=std::string(error.what())=="A reconstruction is already running";}
    assert(duplicateRejected&&controls.process.active());
    assert(controls.process.runDirectory==firstRun&&controls.process.directory==firstSession);
    assert(entryCount(outputRoot)==runEntries&&entryCount(outputRoot/".viewer_sessions")==sessionEntries);
    assert(!std::filesystem::exists(outputRoot/".viewer_seeds"));
    const auto received = viewer::readJson(controls.process.directory / "received.json");
    assert(!received["auto_dataset_ground_truth"].as<bool>());
    assert(!received["override_iterations"].as<bool>());
    assert(!received["override_sampling"].as<bool>());
    assert(!received["override_cadence"].as<bool>());
    bool precise = false;
    for (std::size_t i = 0; i+1 < received["arguments"].size(); ++i)
        if (received["arguments"][i].as<std::string>() == "--lr-pos")
            precise = std::abs(received["arguments"][i+1].as<float>() - 1e-9f) < 1e-15f;
    assert(precise);
    Pale::Log::init(spdlog::level::level_enum::off);
    Pale::PLYPointLoader loader;
    Pale::AssetMeta meta; meta.path = controls.live["pointcloud"].as<std::string>();
    auto points = loader.load(Pale::AssetHandle{}, meta);
    assert(points && !points->points.empty());
    const auto& geometry = points->points.front();
    assert(geometry.positions.size() == controls.live["points"].as<unsigned>());
    assert(geometry.positions[0].x == 1 && geometry.positions[0].y == 2 && geometry.positions[0].z == 3);
    assert(geometry.quat[0].w == 1);
    assert(std::abs(geometry.scales[0].x - .1f) < 1e-6f);
    assert(std::abs(geometry.albedos[0].r - .5f) < 1e-6f);
    controls.liveParameters[0] = .0002;
    controls.request("tune", true);
    const auto wait = [&] {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (controls.pending() && std::chrono::steady_clock::now() < until) {
            controls.lastPoll = {}; controls.poll(); std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        assert(!controls.pending());
    };
    wait();
    assert(std::abs(controls.status["parameters"]["learning_rate_position"].as<float>() - .0002f) < 1e-9f);
    assert(std::filesystem::exists(controls.process.runDirectory / "parameter_changes.jsonl"));
    // Exercise both actual ImGui panels and pending-command disabled scopes.
    ImGui::CreateContext(); auto& io = ImGui::GetIO(); io.DisplaySize = ImVec2(1400, 1000); io.DeltaTime = 1.f/60;
    std::promise<void> finishCompilation;
    const auto compilationGate=finishCompilation.get_future().share();
    viewer::PreviewWork compilation;compilation.start([compilationGate]{compilationGate.wait();});
    io.IniFilename = nullptr;
    unsigned char* pixels; int width, height; io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    controls.request("pause");
    ImGui::NewFrame(); ImGui::Begin("Setup"); controls.drawSetup(false); ImGui::End();
    bool visible = true; controls.drawProgress(visible); ImGui::Render();
    io.ConfigInputTrickleEventQueue=false;
    ImRect initializerRect;
    const auto initializerFrame=[&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(20,20),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(650,950),ImGuiCond_Always);
        ImGui::Begin("Dataset initializer action");
        auto* window=ImGui::GetCurrentWindow();
        const auto id=ImGui::GetID("Load dataset");
        ImGui::SetNavWindow(window);
        ImGui::SetNavID(id,ImGuiNavLayer_Main,ImGui::GetCurrentFocusScope(),ImRect{});
        assert(!controls.drawSetup(false,true));
        initializerRect=ImGui::WindowRectRelToAbs(window,window->NavRectRel[ImGuiNavLayer_Main]);
        ImGui::End();ImGui::Render();
    };
    initializerFrame();initializerFrame();
    assert(!controls.datasetLoadRequest);
    const auto viewedBeforeLoad=controls.viewedIteration,generationBeforeLoad=controls.loadedGeneration;
    io.AddMousePosEvent(initializerRect.GetCenter().x,initializerRect.GetCenter().y);
    io.AddMouseButtonEvent(0,true);initializerFrame();
    io.AddMouseButtonEvent(0,false);initializerFrame();
    assert(controls.datasetLoadRequest && !controls.datasetLoadRequest->camerasOnly);
    assert(controls.datasetLoadRequest->directory == dataset);
    assert(controls.datasetLoadRequest->points == dataset / "points.ply");
    assert(controls.process.runDirectory == firstRun && controls.process.directory == firstSession);
    assert(controls.process.active()&&controls.view==viewer::TrainingView::Live);
    assert(controls.viewedIteration==viewedBeforeLoad&&controls.loadedGeneration==generationBeforeLoad);
    controls.datasetLoadRequest.reset();
    // Run options must keep their geometry and active input when preview work
    // starts/finishes. A live scene is not an editable initialization workspace.
    struct SetupFrame {ImRect interval;ImVec2 content;ImGuiID intervalId;};
    auto setupFrame=[&](bool previewBusy) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(20,20),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(650,950),ImGuiCond_Always);
        ImGui::Begin("Setup stability",nullptr,ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
        auto* window=ImGui::GetCurrentWindow();
        const auto options=ImGui::GetID("Run options");
        ImGui::GetStateStorage()->SetInt(options,1);
        const auto intervalId=ImGui::GetID("Live interval (s)");
        // Navigation records the actual submitted control rectangle, avoiding
        // a duplicate of production widget spacing in this regression check.
        ImGui::SetNavWindow(window);
        ImGui::SetNavID(intervalId,ImGuiNavLayer_Main,ImGui::GetCurrentFocusScope(),ImRect{});
        ImGui::GetCurrentContext()->NavIdIsAlive=false;
        assert(!controls.drawSetup(false,previewBusy));
        assert(ImGui::GetCurrentContext()->NavIdIsAlive);
        const auto rect=ImGui::WindowRectRelToAbs(window,window->NavRectRel[ImGuiNavLayer_Main]);
        const auto content=window->DC.CursorMaxPos;
        assert(!controls.useWorkingSnapshot);
        ImGui::End();ImGui::Render();
        return SetupFrame{rect,content,intervalId};
    };
    controls.useWorkingSnapshot=true;
    setupFrame(false);
    const auto stableSetup=setupFrame(false);
    for(int i=0;i<12;++i) {
        const auto frame=setupFrame(i%2==0);
        assert(frame.intervalId==stableSetup.intervalId);
        assert(std::abs(frame.interval.Min.x-stableSetup.interval.Min.x)<.01f&&std::abs(frame.interval.Min.y-stableSetup.interval.Min.y)<.01f);
        assert(std::abs(frame.interval.Max.x-stableSetup.interval.Max.x)<.01f&&std::abs(frame.interval.Max.y-stableSetup.interval.Max.y)<.01f);
        assert(std::abs(frame.content.x-stableSetup.content.x)<.01f&&std::abs(frame.content.y-stableSetup.content.y)<.01f);
    }
    // Enter the DragFloat's keyboard editor with Ctrl+click, keep editing while
    // alternating work/idle frames, and commit the interval through Enter.
    io.AddMousePosEvent(stableSetup.interval.GetCenter().x,stableSetup.interval.GetCenter().y);
    io.AddKeyEvent(ImGuiMod_Ctrl,true);setupFrame(false);
    io.AddMouseButtonEvent(0,true);setupFrame(false);
    io.AddMouseButtonEvent(0,false);setupFrame(true);
    io.AddKeyEvent(ImGuiMod_Ctrl,false);setupFrame(false);
    for(int i=0;i<8;++i) {
        setupFrame(i%2==0);
        assert(ImGui::GetActiveID()==stableSetup.intervalId);
    }
    io.AddKeyEvent(ImGuiMod_Ctrl,true);io.AddKeyEvent(ImGuiKey_A,true);setupFrame(true);
    io.AddKeyEvent(ImGuiKey_A,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);setupFrame(false);
    io.AddInputCharactersUTF8("2.5");setupFrame(true);
    io.AddKeyEvent(ImGuiKey_Enter,true);setupFrame(false);
    io.AddKeyEvent(ImGuiKey_Enter,false);setupFrame(true);
    assert(std::abs(controls.liveInterval-2.5f)<1e-5f);
    ImGui::ClearActiveID();
    ImVec2 startMin,startMax,stopMin,stopMax;
    bool stopVisible=false,stopPressed=false;
    auto startButtonFrame=[&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(800,30),ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(380,140),ImGuiCond_Always);
        ImGui::Begin("Start reconstruction test");
        const bool pressed=controls.drawStartButton(ImVec2(240,32));
        startMin=ImGui::GetItemRectMin();startMax=ImGui::GetItemRectMax();
        stopVisible=controls.process.active();stopPressed=false;
        if(stopVisible) {
            ImGui::SameLine();stopPressed=controls.drawStopButton(ImVec2(viewer::TrainingControls::stopButtonWidth,32));
            stopMin=ImGui::GetItemRectMin();stopMax=ImGui::GetItemRectMax();
        }
        ImGui::End();ImGui::Render();return pressed;
    };
    startButtonFrame();startButtonFrame();
    const auto clickStartButton=[&] {
        io.AddMousePosEvent((startMin.x+startMax.x)*.5f,(startMin.y+startMax.y)*.5f);
        io.AddMouseButtonEvent(0,true);const bool down=startButtonFrame();
        io.AddMouseButtonEvent(0,false);const bool up=startButtonFrame();
        return down||up;
    };
    assert(controls.process.active()&&!clickStartButton());
    assert(stopVisible&&stopMin.x>startMax.x);
    assert(controls.process.runDirectory==firstRun&&controls.process.directory==firstSession);
    // Use actual keyboard focus/selection/clipboard behavior, including updates
    // arriving while text is selected. The underlying log stays read-only.
    io.ConfigInputTrickleEventQueue=false;
    std::string clipboard;
    ImGui::GetPlatformIO().Platform_ClipboardUserData=&clipboard;
    ImGui::GetPlatformIO().Platform_SetClipboardTextFn=[](ImGuiContext*,const char* text) {
        *static_cast<std::string*>(ImGui::GetPlatformIO().Platform_ClipboardUserData)=text;
    };
    ImGui::GetPlatformIO().Platform_GetClipboardTextFn=[](ImGuiContext*) -> const char* {
        return static_cast<std::string*>(ImGui::GetPlatformIO().Platform_ClipboardUserData)->c_str();
    };
    controls.log="Traceback:\nModuleNotFoundError: No module named 'numpy'\n";
    const auto selectedText=controls.log;
    ImVec2 logMin,logMax;
    ImGuiWindow* logChild=nullptr;
    auto logFrame=[&](bool focus=false) {
        ImGui::NewFrame(); ImGui::SetNextWindowSize(ImVec2(600,300),ImGuiCond_Always);
        ImGui::Begin("Selectable log test");
        if(focus)ImGui::SetKeyboardFocusHere();
        const auto logId=ImGui::GetID("##TrainingLog");
        controls.drawLogText();logMin=ImGui::GetItemRectMin();logMax=ImGui::GetItemRectMax();
        logChild=nullptr;
        for(auto* child:ImGui::GetCurrentWindow()->DC.ChildWindows)if(child->ChildId==logId)logChild=child;
        assert(logChild);
        ImGui::End(); ImGui::Render();
    };
    logFrame(); logFrame();
    io.AddMousePosEvent(logMin.x+20,logMin.y+15);io.AddMouseButtonEvent(0,true);logFrame();
    io.AddMouseButtonEvent(0,false);logFrame();
    io.AddKeyEvent(ImGuiMod_Ctrl,true); io.AddKeyEvent(ImGuiKey_A,true); logFrame();
    io.AddKeyEvent(ImGuiKey_A,false); logFrame();
    controls.log+="Another update while selecting\n";
    io.AddKeyEvent(ImGuiKey_C,true); logFrame();
    if(clipboard!=selectedText)std::cerr<<"Clipboard: ["<<clipboard<<"] expected ["<<selectedText<<"]\n";
    assert(clipboard==selectedText);
    io.AddKeyEvent(ImGuiKey_C,false); io.AddKeyEvent(ImGuiMod_Ctrl,false);
    io.AddInputCharactersUTF8("Should not edit training output"); logFrame();
    assert(controls.selectableLog==selectedText);
    ImGui::ClearActiveID(); logFrame();
    assert(controls.selectableLog==controls.log);
    // Follow appended output at the bottom, but retain the reader's position
    // after an actual wheel-up gesture. Returning to the bottom resumes follow.
    controls.log.clear();
    for(int i=0;i<120;++i)controls.log+="Training update "+std::to_string(i)+"\n";
    logFrame();logFrame();logFrame();
    assert(logChild->ScrollMax.y>0&&logChild->Scroll.y>=logChild->ScrollMax.y-1.f);
    controls.log+="New tail while following\n";
    logFrame();logFrame();logFrame();
    assert(logChild->Scroll.y>=logChild->ScrollMax.y-1.f);
    io.AddMousePosEvent(logMin.x+80,logMin.y+80);logFrame();logFrame();
    io.AddMouseWheelEvent(0,2);logFrame();logFrame();
    assert(logChild->Scroll.y<logChild->ScrollMax.y-1.f);
    const float readingScroll=logChild->Scroll.y;
    for(int i=0;i<20;++i)controls.log+="Output arriving while reading earlier lines\n";
    logFrame();logFrame();logFrame();
    assert(std::abs(logChild->Scroll.y-readingScroll)<1.f);
    ImGui::SetScrollY(logChild,logChild->ScrollMax.y);logFrame();logFrame();
    controls.log+="Output after returning to tail\n";
    logFrame();logFrame();logFrame();
    assert(logChild->Scroll.y>=logChild->ScrollMax.y-1.f);
    // Tail following must not move the caret or replace selected text needed
    // for copying while the optimizer continues writing behind it.
    io.AddMousePosEvent(logMin.x+30,logMin.y+60);io.AddMouseButtonEvent(0,true);logFrame();
    io.AddMouseButtonEvent(0,false);logFrame();
    io.AddKeyEvent(ImGuiMod_Ctrl,true);io.AddKeyEvent(ImGuiKey_A,true);logFrame();
    io.AddKeyEvent(ImGuiKey_A,false);logFrame();
    const auto selectedHistory=controls.selectableLog;
    const float selectionScroll=logChild->Scroll.y;
    controls.log+="Output arriving during selection\n";
    io.AddKeyEvent(ImGuiKey_C,true);logFrame();
    assert(clipboard==selectedHistory&&controls.selectableLog==selectedHistory);
    assert(std::abs(logChild->Scroll.y-selectionScroll)<1.f);
    io.AddKeyEvent(ImGuiKey_C,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);logFrame();
    ImGui::ClearActiveID();logFrame();logFrame();
    assert(controls.selectableLog==controls.log);
    assert(compilation.busy()&&!compilation.ready());
    finishCompilation.set_value();compilation.finish();
    // Camera framing and zoom preserve the pixel under the pointer and never
    // alter the reconstruction camera's calibration.
    viewer::CameraImageView image;
    const ImVec2 origin(100,50),area(1000,700),mouse(300,300);
    const auto fit=image.placement(origin,area,400,600);
    assert(std::abs(fit.min.x-(origin.x+(area.x-fit.size.x)*.5f))<1e-4f);
    assert(std::abs(fit.min.y-(origin.y+(area.y-fit.size.y)*.5f))<1e-4f);
    const ImVec2 uv((mouse.x-fit.min.x)/fit.size.x,(mouse.y-fit.min.y)/fit.size.y);
    image.zoomAt(mouse,origin,area,3);
    const auto zoomed=image.placement(origin,area,400,600);
    assert(std::abs((mouse.x-zoomed.min.x)/zoomed.size.x-uv.x)<1e-5f);
    assert(std::abs((mouse.y-zoomed.min.y)/zoomed.size.y-uv.y)<1e-5f);
    image.reset();assert(image.zoom==1&&image.pan.x==0&&image.pan.y==0);
    wait(); assert(controls.state() == "paused");
    // Stop must remain available during mesh/glTF finalization and while a
    // prior command is unacknowledged. It does not wait for a Python boundary.
    controls.status["state"]="finalizing";
    ++controls.process.commandSequence;
    assert(controls.pending());
    startButtonFrame();startButtonFrame();
    const auto clickStopButton=[&] {
        io.AddMousePosEvent((stopMin.x+stopMax.x)*.5f,(stopMin.y+stopMax.y)*.5f);
        io.AddMouseButtonEvent(0,true);startButtonFrame();const bool down=stopPressed;
        io.AddMouseButtonEvent(0,false);startButtonFrame();return down||stopPressed;
    };
    const auto beforeStop=std::chrono::steady_clock::now();
    assert(clickStopButton()&&controls.stopRequested&&!controls.pending());
    assert(std::chrono::steady_clock::now()-beforeStop<std::chrono::milliseconds(250));
    const auto stopSequence=controls.process.commandSequence;
    assert(!clickStopButton()&&controls.process.commandSequence==stopSequence);
    wait();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (controls.process.active() && std::chrono::steady_clock::now() < until) {
        controls.lastPoll = {}; controls.poll(); std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(controls.process.exitCode == 0 && controls.integer("ack") == stopSequence);
    assert(controls.state() == "stopped");
    assert(controls.message=="Reconstruction stopped");
    startButtonFrame();startButtonFrame();
    assert(!stopVisible);
    assert(clickStartButton()); // Only an explicit click after exit can request another run.
    assert(controls.process.runDirectory==firstRun&&controls.process.directory==firstSession);
    ImGui::DestroyContext();

    // Following or editing a completed run must include its unscheduled final PLY.
    std::filesystem::create_directories(controls.process.runDirectory / "points");
    std::ofstream(controls.process.runDirectory / "points/iter_00100_points.ply") << "checkpoint";
    std::ofstream(controls.process.runDirectory / "points_final.ply") << "final";
    controls.status["iteration"] = 153;
    controls.status["state"] = "completed";
    assert(controls.latestSavedSnapshot()->iteration == 153);
    assert(controls.latestSavedSnapshot()->path.filename() == "points_final.ply");

    // A new launch freezes edits. Also verify numeric JSON stays numeric across
    // C++ -> Python, including transforms, and a numeric entity name stays text.
    YAML::Node workspace, entity;
    const auto editedPoints = root / "edited.ply";
    std::ofstream(editedPoints) << "frozen initialization";
    workspace["source_scene"] = (dataset / "scene.xml").string();
    workspace["pointcloud"] = editedPoints.string(); workspace["asset_root"] = root.string();
    entity["name"] = "123"; entity["mesh_file"] = (root / "lamp.obj").string();
    for (float value : {1.25f, 2.f, 3.f}) entity["translation"].push_back(viewer::jsonNumber(value));
    for (int axis = 0; axis < 3; ++axis) entity["scale"].push_back(viewer::jsonNumber(1.f));
    for (float value : {0.f, 0.f, 0.f, 1.f}) entity["rotation_xyzw"].push_back(viewer::jsonNumber(value));
    for (float value : {.2f, .4f, .8f}) entity["emitter"]["color"].push_back(viewer::jsonNumber(value));
    entity["emitter"]["power"] = viewer::jsonNumber(7.f);
    workspace["entities"].push_back(entity);
    viewer::writeJsonAtomic(root / "workspace.json", workspace);
    controls.overrideRunSettings=true;controls.lighting.adjointSamples=2;controls.snapshotInterval=10;
    controls.launch(root / "workspace.json");
    std::ofstream(editedPoints) << "subsequent edits";
    const auto nextDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!controls.live.IsMap() && std::chrono::steady_clock::now() < nextDeadline) {
        controls.lastPoll = {}; controls.poll(); std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(controls.live.IsMap());
    const auto seeded = viewer::readJson(controls.process.directory / "received.json");
    assert(seeded["seed_points"].as<std::string>() != editedPoints.string());
    assert(seeded["seed_contents"].as<std::string>() == "frozen initialization");
    assert(seeded["iterations"].as<int>()==17);
    assert(seeded["samples"].as<int>()==2);
    assert(seeded["cadence"].as<int>()==10);
    const auto sceneXml = viewer::tailText(controls.process.directory / "initial_scene.xml");
    assert(sceneXml.find("id=\"123\"") != std::string::npos);
    assert(sceneXml.find("<translate x=\"1.25\"") != std::string::npos);
    controls.request("stop"); wait();
    const auto stopDeadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (controls.process.active() && std::chrono::steady_clock::now()<stopDeadline) {
        controls.lastPoll = {}; controls.poll(); std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(controls.process.exitCode == 0 && controls.integer("ack") == controls.process.commandSequence);
    std::filesystem::remove_all(root);
    std::cout << "Viewer launch -> live PLY -> native loader -> tune/pause/stop integration passed\n";
}
