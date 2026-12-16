#include "tools/realtime_viewer/MeshExportControls.h"
#include <cassert>
#include <iostream>
#include <thread>

static void checkOutputFolder(viewer::MeshExportControls& controls) {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {500, 300};
    unsigned char* pixels;
    int width, height;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    static std::filesystem::path opened;
    ImGui::GetPlatformIO().Platform_OpenInShellFn = [](ImGuiContext*, const char* path) {
        opened = path;
        return true;
    };
    const auto frame = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("Export", nullptr, ImGuiWindowFlags_NoTitleBar);
        controls.drawOutputFolder();
        ImGui::End();
        ImGui::Render();
    };
    const auto click = [&] {
        io.AddMousePosEvent(140, 16);
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        io.AddMouseButtonEvent(0, false);
        frame();
    };
    const auto run = controls.process.runDirectory;
    controls.process.runDirectory = run / "pending";
    frame();
    click();
    assert(opened.empty());
    controls.process.runDirectory = run;
    click();
    assert(opened == run / "mesh");
    ImGui::DestroyContext();
}

int main(int argc,char** argv) {
    const auto repository=argc>1?std::filesystem::path(argv[1]):std::filesystem::current_path();
    const auto root=viewer::reserveDirectory(std::filesystem::temp_directory_path(),"pale_export_controls_");
    viewer::MeshExportControls controls(root);
    auto options=controls.extractionOptions();
    assert(std::find(options.begin(),options.end(),"--no-export-gltf")!=options.end());
    assert(std::find(options.begin(),options.end(),"--texture-size")==options.end());
    controls.texturedGltf=true;controls.textureSize=2048;controls.uvPartitions=1;controls.uvThreads=4;
    options=controls.extractionOptions();
    assert(std::find(options.begin(),options.end(),"--export-gltf")!=options.end());
    auto value=[&](const char* name) {const auto it=std::find(options.begin(),options.end(),name);assert(it!=options.end()&&it+1!=options.end());return *(it+1);};
    assert(value("--texture-size")=="2048"&&value("--uv-partitions")=="1"&&value("--uv-threads")=="4");
    assert(value("--depth-key")=="median_depth");
    controls.depthKind=2;controls.normalKind=1;
    options=controls.extractionOptions();
    assert(value("--depth-key")=="front_depth");
    assert(std::find(options.begin(),options.end(),"--learned-normals")!=options.end());
    controls.depthKind=1;controls.normalKind=2;
    options=controls.extractionOptions();
    assert(value("--depth-key")=="mean_depth");
    assert(std::find(options.begin(),options.end(),"--no-learned-normals")!=options.end());
    controls.depthKind=controls.normalKind=0;
    controls.voxelSize=0;bool rejected=false;
    try {(void)controls.extractionOptions();}catch(const std::runtime_error&) {rejected=true;}
    assert(rejected);
    const auto source=root/"source";std::filesystem::create_directories(source);
    std::ofstream(source/"points.ply")<<"frozen point data";
    std::ofstream(source/"scene.xml")<<"<scene/>";
    YAML::Node manifest;
    manifest["pointcloud"]=(source/"points.ply").string();manifest["source_scene"]=(source/"scene.xml").string();manifest["asset_root"]=root.string();
    viewer::writeJsonAtomic(source/"workspace.json",manifest);
    const auto frozen=viewer::MeshExportControls::freezeWorkspace(source/"workspace.json",root/"private");
    std::ofstream(source/"points.tmp")<<"subsequent editable update";
    std::filesystem::rename(source/"points.tmp",source/"points.ply");
    const auto state=viewer::readJson(frozen);
    std::ifstream input(state["pointcloud"].as<std::string>());std::string contents((std::istreambuf_iterator<char>(input)),{});
    assert(contents=="frozen point data");
    assert(state["source_scene_base"].as<std::string>()==source.string());
    assert(state["entities"].IsSequence());
    // Exercise the owned supervisor and real export preparation bridge against
    // a lightweight extractor fixture, without loading a renderer or GPU.
    const auto project=root/"python project";std::filesystem::create_directories(project);
    std::filesystem::copy_file(repository/"python/viewer_mesh_export.py",project/"viewer_mesh_export.py");
    std::ofstream(project/"extract_mesh.py")<<R"PY(import argparse,json
from pathlib import Path
from run_config import load_run_config
p=argparse.ArgumentParser()
p.add_argument('--run-dir',type=Path)
p.add_argument('--ply',type=Path)
p.add_argument('--mesh-output-subdir',type=Path)
a,extra=p.parse_known_args()
a.mesh_output_subdir.mkdir(parents=True)
(a.mesh_output_subdir/'fuse_post.ply').write_text('mesh fixture')
(a.mesh_output_subdir/'received.json').write_text(json.dumps(dict(extra=extra,points=a.ply.read_text(),config=load_run_config(a.run_dir))))
if '--export-gltf' in extra:(a.mesh_output_subdir/'reconstruction.glb').write_text('glTF fixture')
print('Fixture extractor completed',flush=True)
)PY";
    std::ofstream(source/"points.ply")<<"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n3\n";
    manifest["entities"]=YAML::Node(YAML::NodeType::Sequence);viewer::writeJsonAtomic(source/"workspace.json",manifest);
    YAML::Node config;config["renderer_settings"]["renderer_seed"]=viewer::jsonNumber(17);viewer::writeJsonAtomic(source/"run_config.json",config);
    viewer::TrainingControls environment(repository);
    viewer::TrainingControls::set(environment.python,"python3");
    viewer::TrainingControls::set(environment.workingDirectory,project.string());
    viewer::TrainingControls::set(environment.moduleDirectory,(repository/"python").string());
    controls.voxelSize=-1;controls.texturedGltf=false;
    controls.launch(environment,source/"workspace.json","lambertian",source/"run_config.json");
    const auto firstRun=controls.process.runDirectory;
    bool busyRejected=false;try {controls.launch(environment,source/"workspace.json","lambertian");}catch(const std::runtime_error&) {busyRejected=true;}
    assert(busyRejected);
    const auto wait=[&] {
        const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while(controls.process.active()&&std::chrono::steady_clock::now()<end) {controls.lastPoll={};controls.poll();std::this_thread::sleep_for(std::chrono::milliseconds(10));}
        if(controls.process.exitCode!=0)std::cerr<<controls.log<<'\n';
        assert(controls.process.exitCode==0);
    };
    wait();
    auto received=viewer::readJson(firstRun/"mesh/received.json");
    assert(received.IsMap());
    bool noGltf=false;for(const auto& item:received["extra"])noGltf|=item.as<std::string>()=="--no-export-gltf";
    assert(noGltf&&!std::filesystem::exists(firstRun/"mesh/reconstruction.glb"));
    assert(received["config"]["renderer_settings"]["renderer_seed"].as<int>()==17);
    assert(received["config"]["renderer_settings"]["surfel_bsdf"].as<std::string>()=="lambertian");
    controls.texturedGltf=true;controls.launch(environment,source/"workspace.json","ggx",source/"run_config.json");wait();
    assert(controls.process.runDirectory!=firstRun);
    assert(std::filesystem::is_regular_file(controls.process.runDirectory/"mesh/reconstruction.glb"));
    assert(std::filesystem::is_regular_file(firstRun/"mesh/fuse_post.ply"));
    checkOutputFolder(controls);
    std::filesystem::remove_all(root);
    std::cout<<"Mesh export defaults, explicit atlas options and immutable input snapshot checks passed\n";
}
