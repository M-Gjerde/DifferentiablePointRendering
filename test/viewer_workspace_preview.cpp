// Render the production workspace components to PNG with Mesa EGL, without a
// window system or reconstruction device. Scene contents below are UI fixtures.
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <imgui_impl_opengl3.h>
#include "tools/realtime_viewer/MeshExportControls.h"
#include "tools/realtime_viewer/SceneTree.h"
#include "tools/realtime_viewer/ViewerConsole.h"
#include "tools/realtime_viewer/ViewportControls.h"
#include "tools/realtime_viewer/ViewportLayout.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <cassert>
#include <iostream>
#include <thread>

int main(int argc,char** argv) {
    assert(argc>=3);
    const int width=argc>4?std::atoi(argv[4]):1680,height=argc>5?std::atoi(argv[5]):1050;
    const bool selection=argc>3 && std::string(argv[3])=="selection";
    const bool exportMesh=argc>3 && std::string(argv[3])=="export";
    const bool emitters=argc>3 && std::string(argv[3])=="emitters";
    const bool metrics=argc>3 && std::string(argv[3])=="metrics";
    const bool progress=argc>3 && std::string(argv[3])=="progress";
    const bool history=argc>3 && std::string(argv[3])=="history";
    const bool finalizing=argc>3 && std::string(argv[3])=="finalizing";
    const bool running=finalizing||(argc>3&&std::string(argv[3])=="running");
    const bool views=argc>3 && std::string(argv[3])=="views";
    const bool reconstruction=argc>3 && std::string(argv[3])=="reconstruction";
    const bool hover=argc>6 && std::string(argv[6])=="hover";
    const bool folderPreview=argc>6 && std::string(argv[6])=="folders";
    const bool plotHover=argc>6 && std::string(argv[6])=="plot_hover";
    const auto getPlatform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    assert(getPlatform);
    EGLDisplay display=getPlatform(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,nullptr);
    assert(eglInitialize(display,nullptr,nullptr)); assert(eglBindAPI(EGL_OPENGL_API));
    const EGLint attributes[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,EGL_BLUE_SIZE,8,EGL_ALPHA_SIZE,8,EGL_NONE};
    EGLConfig config; EGLint count=0; assert(eglChooseConfig(display,attributes,&config,1,&count)&&count);
    const EGLint dimensions[]={EGL_WIDTH,width,EGL_HEIGHT,height,EGL_NONE};
    EGLSurface surface=eglCreatePbufferSurface(display,config,dimensions);
    const EGLint version[]={EGL_CONTEXT_MAJOR_VERSION,3,EGL_CONTEXT_MINOR_VERSION,0,EGL_NONE};
    EGLContext context=eglCreateContext(display,config,EGL_NO_CONTEXT,version);
    assert(context!=EGL_NO_CONTEXT&&surface!=EGL_NO_SURFACE);
    assert(eglMakeCurrent(display,surface,surface,context));
    ImGui::CreateContext(); auto& io=ImGui::GetIO();
    io.DisplaySize=ImVec2(width,height); io.DeltaTime=1.f/60; io.IniFilename=nullptr;
    io.ConfigFlags|=ImGuiConfigFlags_DockingEnable|ImGuiConfigFlags_NavEnableKeyboard;
    viewer::ui::applyStyle(); viewer::ui::loadFont();
    assert(ImGui_ImplOpenGL3_Init("#version 130"));
    viewer::TrainingControls training(argv[1]);
    viewer::ViewerConsole console;
    viewer::MeshExportControls exporter(argv[1]);
    using Tab = viewer::ui::ReconstructionTab;
    std::optional<Tab> requestedTab;
    std::filesystem::path fixtureRun;
    if(running) {
        fixtureRun=viewer::reserveDirectory(std::filesystem::temp_directory_path(),"pbdr_ui_run_");
        training.process.launch(fixtureRun/"outputs",fixtureRun,{"python3","-c","import time;time.sleep(60)"});
        training.status["state"]=finalizing?"finalizing":"running";
    }
    if(metrics||progress) {
        training.requestedMonitorTab=metrics?1:0;
        for(int i=1;i<=2400;++i) {
            training.metrics.iterations.push_back(i);
            const float decay=std::exp(-i/600.f);
            for(const auto& key:{"loss_total_mean","loss_rgb_mean","loss_rgb_l2_mean"})training.metrics.columns[key].push_back(.15f*decay+.002f);
            training.metrics.columns["loss_normal_consistency_weighted_mean"].push_back(.003f*decay);
            training.metrics.columns["loss_depth_distortion_weighted_mean"].push_back(.006f*std::exp(-i/950.f));
            training.metrics.columns["loss_mls_weighted"].push_back(.00001f*std::exp(-i/1300.f));
            training.metrics.columns["loss_alpha_weighted_mean"].push_back(.1f*decay);
            training.metrics.columns["loss_intra_slab_depth_weighted_mean"].push_back(.002f*decay);
            training.metrics.columns["num_points"].push_back(4000+i*7);
            const float seconds = .12f+.01f*std::sin(i*.02f);
            training.metrics.columns["iteration_time_sec"].push_back(seconds);
            training.metrics.columns["iterations_per_second"].push_back(viewer::TrainingMetrics::iterationsPerSecond(seconds));
            training.metrics.columns["prune_scale_area_points"].push_back(i%120==0?43:0);
            training.metrics.columns["prune_opacity_points"].push_back(i%80==0?16:0);
            training.metrics.columns["prune_inactive_transport_points"].push_back(i%160==0?27:0);
        }
        for(int i=100;i<=2400;i+=100) {
            training.geometryMetrics.iterations.push_back(i);
            training.geometryMetrics.columns["cd"].push_back(.04f*std::exp(-i/600.f));
            training.geometryMetrics.columns["accuracy"].push_back(.025f*std::exp(-i/600.f));
            training.geometryMetrics.columns["completion"].push_back(.015f*std::exp(-i/600.f));
        }
    }
    viewer::SceneTree tree;
    bool treeVisible=true,monitorVisible=true,consoleVisible=true;
    auto page=selection?viewer::ui::Inspector::Selection:viewer::ui::Inspector::Reconstruction;
    std::vector<viewer::SceneTreeGroup> groups{
        {"Geometry",viewer::SceneItemKind::AllGeometry,{{viewer::SceneItemKind::Geometry,0,"Surfels","5 reconstruction primitives",viewer::ui::Icon::Cube,false}}},
        {"Emitters",viewer::SceneItemKind::AllEmitters,{{viewer::SceneItemKind::Emitter,0,"Key area","Mesh area emitter",viewer::ui::Icon::Light,selection},{viewer::SceneItemKind::Emitter,1,"Fill area","Mesh area emitter",viewer::ui::Icon::Light,false}}},
        {"Cameras",viewer::SceneItemKind::AllCameras,{{viewer::SceneItemKind::Camera,0,"Camera.001","Calibrated camera",viewer::ui::Icon::Camera,false},{viewer::SceneItemKind::Camera,1,"Camera.002","Calibrated camera",viewer::ui::Icon::Camera,false}}}};
    ImVec2 railHover;
    bool autoRender=true;
    auto mode=views?viewer::ViewImageMode::AdjointDerivative:viewer::ViewImageMode::Rendered;
    ImVec2 selectorPos{}, menuPos{};
    for(int frame=0;frame<(history||plotHover?90:hover?45:views||reconstruction?10:5);++frame) {
        if (views || reconstruction) {
            const auto point=views?selectorPos:menuPos;
            if (frame==5) io.AddMousePosEvent(point.x,point.y);
            if (frame==6 || frame==7) io.AddMouseButtonEvent(0,frame==6);
        }
        if(hover&&frame>2)io.AddMousePosEvent(railHover.x,railHover.y);
        if(folderPreview&&frame==4) {
            auto& bars=ImGui::GetCurrentContext()->TabBars;
            for(int i=0;i<bars.GetMapSize();++i)if(auto* bar=bars.TryGetMapData(i))for(auto& tab:bar->Tabs)
                if(std::string(ImGui::TabBarGetTabName(bar,&tab))=="Choose folder") {
                    io.AddMousePosEvent(bar->BarRect.Min.x+tab.Offset+tab.Width*.5f,bar->BarRect.GetCenter().y);
                }
        }
        if(folderPreview&&frame==5)io.AddMouseButtonEvent(0,true);
        if(folderPreview&&frame==6)io.AddMouseButtonEvent(0,false);
        if(plotHover&&frame>2)if(const auto* monitor=ImGui::FindWindowByName("Run monitor"))
            io.AddMousePosEvent(monitor->Pos.x+monitor->Size.x*.84f,monitor->Pos.y+160);
        ImGui_ImplOpenGL3_NewFrame(); ImGui::NewFrame();
        if(ImGui::BeginMainMenuBar()) {
            ImGui::TextColored(viewer::ui::accent,"%s",viewer::ui::appName);
            if(ImGui::BeginMenu("File"))ImGui::EndMenu();
            if(ImGui::BeginMenu("Reconstruction")) {
                ImGui::MenuItem("Training setup");
                ImGui::MenuItem("Emitter reconstruction");
                training.drawRunMenuItem(false);
                ImGui::Separator();
                ImGui::MenuItem("Export mesh");
                ImGui::MenuItem("Open previous reconstruction...");
                ImGui::MenuItem("Open output folder",nullptr,false,training.hasCurrentRun());
                ImGui::EndMenu();
            }
            menuPos=ImGui::GetItemRectMin();
            menuPos.x+=10;menuPos.y+=8;
            for(auto label:{"Tests","Window"})if(ImGui::BeginMenu(label))ImGui::EndMenu();
            ImGui::EndMainMenuBar();
        }
        auto* viewport=ImGui::GetMainViewport(); const auto dock=ImHashStr("PaleRealtimeViewerDockSpace");
        if(frame==0) {
            viewer::ui::defaultDockLayout(dock,viewport);
            if(metrics) {
                ImGui::DockBuilderDockWindow("Run monitor",0);
                ImGui::SetNextWindowPos(ImVec2(15,height*.40f));
                ImGui::SetNextWindowSize(ImVec2(width*.74f,height*.57f));
                ImGui::Begin("Run monitor");ImGui::End();
            }
        }
        ImGui::DockSpaceOverViewport(dock,viewport,ImGuiDockNodeFlags_PassthruCentralNode);
        tree.draw("teapot_pbdr",groups,treeVisible,1);
        ImGui::Begin("Properties",nullptr,ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::BeginChild("InspectorRail",ImVec2(32,0),ImGuiChildFlags_None,ImGuiWindowFlags_NoScrollbar);
        const auto railStart=ImGui::GetCursorScreenPos(); railHover=ImVec2(railStart.x+15,railStart.y+15);
        viewer::ui::inspectorRail(page); ImGui::EndChild(); ImGui::SameLine(0,8);
        ImGui::BeginChild(viewer::ui::inspectorName(page),ImVec2(0,0));
        ImGui::SeparatorText(viewer::ui::inspectorName(page));
        if(page==viewer::ui::Inspector::Reconstruction) {
            if (exportMesh && frame == 1) requestedTab = Tab::ExportMesh;
            if (emitters && frame == 1) requestedTab = Tab::Emitters;
            std::optional<Tab> visibleTab;
            viewer::ui::reconstructionTabs(requestedTab, [&](Tab tab) {
                visibleTab = tab;
                if (tab == Tab::TrainingSetup) training.drawSetup(false);
                else if (tab == Tab::Emitters) training.drawEmitterSetup();
                else exporter.draw(true, "iter_06000_points.ply");
            });
            if (frame >= 3) assert(visibleTab == (exportMesh ? Tab::ExportMesh : emitters ? Tab::Emitters : Tab::TrainingSetup));
            assert(!ImGui::FindWindowByName("Export mesh"));
        }
        else {
            ImGui::TextColored(viewer::ui::accent,"EDIT SELECTION");
            ImGui::SeparatorText("Key area");
            float position[]={1.259f,-.85f,2.4f},rotation[]={0,-28,-36},scale[]={1,1,1},color[]={1,.88f,.74f},power=100;
            ImGui::SeparatorText("Transform");
            viewer::ui::float3("Location",position,.01f,-10000,10000,"%.3f");
            viewer::ui::float3("Rotation",rotation,.25f,-360,360,"%.1f");
            viewer::ui::float3("Scale",scale,.01f,.001f,10000,"%.3f");
            ImGui::SeparatorText("Emitter");
            viewer::ui::color3("Color",color); viewer::ui::scalar("Power",&power,.1f,0,1e6f,"%.3f");
        }
        ImGui::EndChild(); ImGui::End();
        ImGui::PushStyleColor(ImGuiCol_WindowBg,viewer::ui::canvas);
        ImGui::Begin("Viewport",nullptr,ImGuiWindowFlags_NoCollapse);
        selectorPos=ImGui::GetCursorScreenPos();
        selectorPos.x+=10;selectorPos.y+=8;
        ImGui::SetNextItemWidth(18.f * ImGui::GetFontSize());
        if (auto selected=viewer::drawViewSelector("##ViewportMode",mode)) mode=*selected;
        ImGui::SameLine(); ImGui::SetCursorPosX(ImGui::GetWindowWidth()-176); ImGui::Button("Gizmos & overlays",ImVec2(164,0));
        ImGui::Separator();
        const auto canvas=viewer::viewportCanvas();
        const auto min=canvas.min; const auto available=canvas.size; auto* draw=ImGui::GetWindowDrawList();
        draw->AddText(ImVec2(min.x+12,min.y+10),ImGui::GetColorU32(viewer::ui::muted),"User perspective");
        // A neutral canvas makes layout and control contrast reviewable. This is
        // deliberately not a stand-in image of a reconstructed scientific result.
        for(float y=min.y+150;y<min.y+available.y;y+=35)draw->AddLine(ImVec2(min.x,y),ImVec2(min.x+available.x,y),IM_COL32(60,66,75,80));
        ImGui::SetCursorScreenPos(ImVec2(min.x+8,min.y+42));
        for(const auto& [kind,label]:std::array<std::pair<viewer::ui::Icon,const char*>,4>{{{viewer::ui::Icon::Select,"Select"},{viewer::ui::Icon::Move,"Move selection"},{viewer::ui::Icon::Rotate,"Rotate selection"},{viewer::ui::Icon::Scale,"Scale mesh emitter"}}})viewer::ui::iconButton(label,kind,kind==viewer::ui::Icon::Move);
        draw->AddText(ImVec2(min.x+available.x*.40f,min.y+available.y*.45f),ImGui::GetColorU32(viewer::ui::muted),"Viewport · UI verification fixture");
        viewer::finishViewportCanvas(canvas);
        viewer::drawPreviewControls(autoRender);
        ImGui::SameLine();ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);ImGui::SameLine();
        ImGui::TextDisabled("Editable scene  ·  5 surfels  ·  Drag orbit · RMB pan · Wheel zoom");
        ImGui::End(); ImGui::PopStyleColor();
        training.drawProgress(monitorVisible);
        console.draw(consoleVisible);
        if (frame == 3 && !metrics) {
            const auto* monitor = ImGui::FindWindowByName("Run monitor");
            const auto* output = ImGui::FindWindowByName(viewer::ui::consoleTitle);
            assert(monitor && output && monitor->DockNode && monitor->DockNode == output->DockNode);
            assert(monitor->DockTabIsVisible && !output->DockTabIsVisible);
        }
        if(history&&frame==1)training.openReconstructionBrowser();
        training.drawReconstructionBrowser();
        ImGui::Render(); glViewport(0,0,width,height); glClearColor(.114f,.125f,.141f,1); glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData()); glFinish();
    }
    if (views || reconstruction) assert(!ImGui::GetCurrentContext()->OpenPopupStack.empty());
    if(hover||plotHover) {
        bool tooltip=false;
        for(auto* window:ImGui::GetCurrentContext()->Windows)
            tooltip=tooltip||(window->Active&&(window->Flags&ImGuiWindowFlags_Tooltip));
        assert(tooltip&&"Inspector icons must expose their labels on hover");
    }
    std::vector<unsigned char> pixels(width*height*4),flipped(pixels.size());
    glReadPixels(0,0,width,height,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    for(int y=0;y<height;++y)std::copy_n(pixels.data()+(height-1-y)*width*4,width*4,flipped.data()+y*width*4);
    assert(stbi_write_png(argv[2],width,height,4,flipped.data(),width*4));
    std::cout<<"Rendered production workspace components: "<<argv[2]<<'\n';
    if(running) {
        training.process.shutdown();
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
        while(training.process.active()&&std::chrono::steady_clock::now()<deadline) {
            training.process.poll();std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        assert(!training.process.active());std::filesystem::remove_all(fixtureRun);
    }
    ImGui_ImplOpenGL3_Shutdown(); ImGui::DestroyContext();
    eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT); eglDestroyContext(display,context);eglDestroySurface(display,surface);eglTerminate(display);
}
