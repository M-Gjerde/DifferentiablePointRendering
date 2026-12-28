#pragma once
#include <imgui.h>
#include <imgui_internal.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>
#include <tuple>

namespace viewer::ui {
    inline constexpr const char* appName="PBdR";
    inline constexpr const char* sceneTreeTitle = "Scene Tree";
    inline constexpr const char* consoleTitle = "Console";
    // PBdR workspace tokens from the approved Figma / supplied SVG.
    inline constexpr ImVec4 canvas{.145f, .157f, .176f, 1};
    inline constexpr ImVec4 panel{.114f, .125f, .141f, 1};
    inline constexpr ImVec4 bar{.145f, .161f, .180f, 1};
    inline constexpr ImVec4 surface{.188f, .208f, .235f, 1};
    inline constexpr ImVec4 border{.235f, .259f, .294f, 1};
    inline constexpr ImVec4 text{.882f, .898f, .922f, 1};
    inline constexpr ImVec4 muted{.639f, .678f, .725f, 1};
    inline constexpr ImVec4 accent{.925f, .714f, .427f, 1};
    inline constexpr ImVec4 selection{.286f, .235f, .169f, 1};
    inline constexpr ImVec4 blue{.478f, .663f, .910f, 1};
    inline constexpr ImVec4 green{.569f, .737f, .553f, 1};
    inline void editorTabs(bool& showImageInspector) {
        ImGui::TextColored(accent, "%s", appName);
        ImGui::Spacing();
        const bool current = showImageInspector;
        for (bool image : {false, true}) {
            ImGui::PushStyleColor(ImGuiCol_Text, image == current ? accent : muted);
            if (ImGui::MenuItem(image ? "Image Inspector" : "3D Viewport")) showImageInspector = image;
            ImGui::PopStyleColor();
        }
        ImGui::Separator();
    }

    inline void drawSpinner(ImVec2 center, float radius) {
        const float angle = static_cast<float>(ImGui::GetTime()) * 5.f;
        auto* draw = ImGui::GetWindowDrawList();
        draw->PathArcTo(center, radius, angle, angle + 4.8f, 18);
        draw->PathStroke(ImGui::GetColorU32(accent), 0, 2.f);
    }
    enum class Icon { Select, Tune, View, Camera, Folder, Light, Cube, Material, Tools, Grid, Move, Rotate, Scale, Refresh, Play, Save, Maximize };
    enum class Inspector { Reconstruction, Selection, View, Camera, Files, Engine, Material, Count };
    inline constexpr const char* inspectorName(Inspector page) {
        constexpr std::array names{"Reconstruction", "Selection", "View", "Camera", "Files", "Engine", "Material"};
        return names[static_cast<std::size_t>(page)];
    }

    // Use a full-width neutral disclosure for every property section.
    inline bool section(const char* label, ImGuiTreeNodeFlags flags = 0) {
        ImGui::PushStyleColor(ImGuiCol_Header, bar);
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, surface);
        const bool open = ImGui::CollapsingHeader(label, flags);
        ImGui::PopStyleColor(2);
        return open;
    }
    inline void applyStyle() {
        ImGui::StyleColorsDark();
        auto& s = ImGui::GetStyle();
        s.WindowPadding = ImVec2(12, 10); s.FramePadding = ImVec2(7, 4);
        s.ItemSpacing = ImVec2(7, 6); s.ItemInnerSpacing = ImVec2(5, 4);
        s.IndentSpacing = 12; s.ScrollbarSize = 10; s.GrabMinSize = 8;
        s.FrameRounding = 4; s.ChildRounding = 4; s.PopupRounding = 6;
        s.ScrollbarRounding = 6; s.GrabRounding = 3; s.TabRounding = 3;
        s.WindowBorderSize = 0; s.ChildBorderSize = 0; s.FrameBorderSize = 0;
        s.PopupBorderSize = 1; s.DockingSeparatorSize = 2;
        auto& c = s.Colors;
        c[ImGuiCol_WindowBg] = panel; c[ImGuiCol_ChildBg] = panel;
        c[ImGuiCol_PopupBg] = panel; c[ImGuiCol_Text] = text; c[ImGuiCol_TextDisabled] = muted;
        c[ImGuiCol_Border] = border; c[ImGuiCol_Separator] = border;
        c[ImGuiCol_FrameBg] = surface; c[ImGuiCol_FrameBgHovered] = ImVec4(.24f,.27f,.31f,1);
        c[ImGuiCol_FrameBgActive] = selection;
        c[ImGuiCol_Button] = surface; c[ImGuiCol_ButtonHovered] = ImVec4(.27f,.29f,.33f,1);
        c[ImGuiCol_ButtonActive] = selection;
        c[ImGuiCol_Header] = selection; c[ImGuiCol_HeaderHovered] = surface; c[ImGuiCol_HeaderActive] = selection;
        c[ImGuiCol_TitleBg] = bar; c[ImGuiCol_TitleBgActive] = bar; c[ImGuiCol_TitleBgCollapsed] = bar;
        c[ImGuiCol_MenuBarBg] = panel; c[ImGuiCol_Tab] = panel; c[ImGuiCol_TabHovered] = surface;
        c[ImGuiCol_TabSelected] = selection; c[ImGuiCol_TabSelectedOverline] = accent;
        c[ImGuiCol_TabDimmed] = panel; c[ImGuiCol_TabDimmedSelected] = surface;
        c[ImGuiCol_TabDimmedSelectedOverline] = border;
        c[ImGuiCol_CheckMark] = accent; c[ImGuiCol_SliderGrab] = accent; c[ImGuiCol_SliderGrabActive] = accent;
#if IMGUI_VERSION_NUM >= 19297
        c[ImGuiCol_CheckboxSelectedBg] = selection;
#endif
        c[ImGuiCol_TableHeaderBg] = bar;
        c[ImGuiCol_PlotLines] = green; c[ImGuiCol_PlotHistogram] = accent;
        c[ImGuiCol_SeparatorHovered] = accent; c[ImGuiCol_SeparatorActive] = accent;
        c[ImGuiCol_ResizeGrip] = panel; c[ImGuiCol_ResizeGripHovered] = border; c[ImGuiCol_ResizeGripActive] = accent;
        c[ImGuiCol_DockingPreview] = ImVec4(accent.x,accent.y,accent.z,.35f);
        c[ImGuiCol_TextSelectedBg] = selection; c[ImGuiCol_NavCursor] = accent;
        c[ImGuiCol_ModalWindowDimBg] = ImVec4(.02f,.025f,.03f,.65f);
    }
    inline void loadFont() {
        // Prefer the mockup family when installed; use a readable system family otherwise.
        for (const auto& path : {"/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-Regular.ttf",
                                 "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"}) {
            if (std::filesystem::is_regular_file(path)) {
                ImGui::GetIO().Fonts->AddFontFromFileTTF(path, 13.f); return;
            }
        }
        ImGui::GetIO().Fonts->AddFontDefault();
    }
    template<class Draw> bool property(const char* label,Draw draw) {
        bool changed=false;
        ImGui::PushID(label);
        if(ImGui::BeginTable("##property",2,ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Label",ImGuiTableColumnFlags_WidthStretch,.44f);
            ImGui::TableSetupColumn("Value",ImGuiTableColumnFlags_WidthStretch,.56f);
            ImGui::TableNextColumn(); ImGui::AlignTextToFramePadding();
            ImGui::PushStyleColor(ImGuiCol_Text, muted); ImGui::TextWrapped("%s",label); ImGui::PopStyleColor();
            ImGui::TableNextColumn(); ImGui::SetNextItemWidth(-1); changed=draw();
            ImGui::EndTable();
        }
        ImGui::PopID(); return changed;
    }
    inline bool float3(const char* label,float* value,float speed,float min,float max,const char* format) {
        return property(label,[&]{return ImGui::DragFloat3("##value",value,speed,min,max,format);});
    }
    inline bool scalar(const char* label,float* value,float speed,float min,float max,const char* format) {
        return property(label,[&]{return ImGui::DragFloat("##value",value,speed,min,max,format);});
    }
    inline bool color3(const char* label,float* value) {
        return property(label,[&]{return ImGui::ColorEdit3("##value",value,ImGuiColorEditFlags_NoInputs|ImGuiColorEditFlags_Float);});
    }
    inline bool openFolderInShell(const std::filesystem::path& folder) {
        const auto open=ImGui::GetPlatformIO().Platform_OpenInShellFn;
        return open&&open(ImGui::GetCurrentContext(),folder.c_str());
    }
    template<std::size_t N> bool pathInput(const char* label,std::array<char,N>& buffer) {
        ImGui::TextDisabled("%s",label); ImGui::SetNextItemWidth(-1);
        ImGui::PushID(label); const bool changed=ImGui::InputText("##path",buffer.data(),buffer.size()); ImGui::PopID(); return changed;
    }
    inline void icon(ImDrawList* d, Icon kind, ImVec2 p, ImU32 color, float size = 16) {
        auto pt = [&](float x, float y) { return ImVec2(p.x+x*size, p.y+y*size); };
        auto line = [&](float x,float y,float a,float b) { d->AddLine(pt(x,y),pt(a,b),color,1.2f); };
        auto box = [&](float x,float y,float a,float b) { d->AddRect(pt(x,y),pt(a,b),color,1,0,1.2f); };
        switch (kind) {
            case Icon::Select: line(.25,.12,.25,.85); line(.25,.12,.8,.6); line(.25,.85,.45,.62); line(.45,.62,.8,.6); break;
            case Icon::Tune: for (int i=0;i<3;++i) { float y=.22f+i*.28f, x=i==1?.65f:.35f; line(.12,y,.88,y); box(x-.07f,y-.09f,x+.07f,y+.09f); } break;
            case Icon::View: for (float y : {.25f,.5f,.75f}) { line(.12,y,.5,y+.16); line(.5,y+.16,.88,y); if(y==.25f) {line(.12,y,.5,y-.16);line(.5,y-.16,.88,y);} } break;
            case Icon::Camera: box(.12,.28,.68,.78); line(.68,.42,.9,.25);line(.9,.25,.9,.8);line(.9,.8,.68,.64);break;
            case Icon::Folder: line(.1,.25,.4,.25); line(.4,.25,.5,.4); line(.5,.4,.9,.4);line(.9,.4,.9,.8);line(.9,.8,.1,.8);line(.1,.8,.1,.25);break;
            case Icon::Light: d->AddCircle(pt(.5,.5),size*.18f,color,12,1.2f); for(int i=0;i<8;++i){float a=i*3.141593f/4;line(.5f+.29f*std::cos(a),.5f+.29f*std::sin(a),.5f+.43f*std::cos(a),.5f+.43f*std::sin(a));} break;
            case Icon::Cube: line(.5,.08,.9,.3);line(.9,.3,.9,.72);line(.9,.72,.5,.94);line(.5,.94,.1,.72);line(.1,.72,.1,.3);line(.1,.3,.5,.08);line(.1,.3,.5,.52);line(.5,.52,.9,.3);line(.5,.52,.5,.94);break;
            case Icon::Material:
                d->AddCircle(pt(.5,.5),size*.39f,color,24,1.2f);
                d->PathArcTo(pt(.5,.5),size*.33f,-.79f,2.35f,12);
                d->PathFillConvex(color);
                d->AddCircleFilled(pt(.36,.36),size*.08f,color,10);
                break;
            case Icon::Grid: box(.12,.12,.88,.88);for(float v:{.37f,.63f}){line(v,.12,v,.88);line(.12,v,.88,v);}break;
            case Icon::Move: line(.5,.08,.5,.92);line(.08,.5,.92,.5);line(.5,.08,.35,.25);line(.5,.08,.65,.25);line(.92,.5,.75,.35);line(.92,.5,.75,.65);break;
            case Icon::Rotate: case Icon::Refresh: d->PathArcTo(pt(.5,.5),size*.33f,-1.5f,3.9f,18);d->PathStroke(color,0,1.2f);line(.5,.16,.75,.1);line(.5,.16,.64,.36);break;
            case Icon::Scale: box(.13,.57,.42,.86);line(.38,.63,.87,.14);line(.87,.14,.55,.14);line(.87,.14,.87,.46);break;
            case Icon::Play: line(.28,.15,.85,.5);line(.85,.5,.28,.85);line(.28,.85,.28,.15);break;
            case Icon::Save: box(.15,.12,.85,.88);box(.32,.12,.67,.42);box(.32,.62,.68,.88);break;
            case Icon::Maximize: line(.12,.4,.12,.12);line(.12,.12,.4,.12);line(.6,.12,.88,.12);line(.88,.12,.88,.4);line(.12,.6,.12,.88);line(.12,.88,.4,.88);line(.6,.88,.88,.88);line(.88,.88,.88,.6);break;
            case Icon::Tools:
                box(.22f,.22f,.78f,.78f); box(.36f,.36f,.64f,.64f);
                for (float v : {.32f,.5f,.68f}) {
                    line(v,.08f,v,.22f); line(v,.78f,v,.92f);
                    line(.08f,v,.22f,v); line(.78f,v,.92f,v);
                }
                break;
        }
    }
    inline bool iconButton(const char* label, Icon kind, bool selected = false, ImVec2 size = ImVec2(30,30)) {
        ImGui::PushID(label);
        ImGui::PushStyleColor(ImGuiCol_Button, selected ? selection : panel);
        bool clicked = ImGui::Button("##icon", size);
        const auto min = ImGui::GetItemRectMin();
        icon(ImGui::GetWindowDrawList(),kind,ImVec2(min.x+(size.x-16)/2,min.y+(size.y-16)/2),ImGui::GetColorU32(selected?accent:muted));
        if(selected) ImGui::GetWindowDrawList()->AddRectFilled(min,ImVec2(min.x+2,min.y+size.y),ImGui::GetColorU32(accent),1);
        if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort|ImGuiHoveredFlags_AllowWhenDisabled)||ImGui::IsItemFocused()) ImGui::SetTooltip("%s",label);
        ImGui::PopStyleColor(); ImGui::PopID(); return clicked;
    }
    inline void inspectorRail(Inspector& selected, bool hasMaterial = false) {
        if (!hasMaterial && selected == Inspector::Material) selected = Inspector::Selection;
        for (const auto& [page, symbol, label] : std::array<std::tuple<Inspector,Icon,const char*>,7>{{
            {Inspector::Selection,Icon::Select,"Selection properties"},
            {Inspector::Material,Icon::Material,"Mesh material"},
            {Inspector::Engine,Icon::Tools,"Engine · render quality, traversal and debugging"},
            {Inspector::Reconstruction,Icon::Tune,"3D reconstruction, emitter reconstruction & mesh export"},
            {Inspector::View,Icon::View,"Viewport appearance & diagnostics"},
            {Inspector::Camera,Icon::Camera,"Viewport & calibrated cameras"},
            {Inspector::Files,Icon::Folder,"Scene files & saved snapshots"}}}) {
            if (page == Inspector::Material && !hasMaterial) continue;
            if(iconButton(label,symbol,selected==page)) selected=page;
        }
    }
    enum class ReconstructionTab { TrainingSetup, Emitters, ExportMesh };
    template<class Draw>
    void reconstructionTabs(std::optional<ReconstructionTab>& requested, Draw draw) {
        if (!ImGui::BeginTabBar("ReconstructionTabs")) return;
        for (const auto tab : {ReconstructionTab::TrainingSetup, ReconstructionTab::Emitters, ReconstructionTab::ExportMesh}) {
            const char* label = tab == ReconstructionTab::TrainingSetup ? "Training setup" :
                                tab == ReconstructionTab::Emitters ? "Emitters" : "Export mesh";
            if (!ImGui::BeginTabItem(label, nullptr, requested == tab ? ImGuiTabItemFlags_SetSelected : 0)) continue;
            // Keep the tabs visible and give each tool its own scroll position.
            if (ImGui::BeginChild(label)) {
                ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .52f);
                draw(tab);
                ImGui::PopItemWidth();
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        requested.reset();
        ImGui::EndTabBar();
    }
    inline void defaultDockLayout(ImGuiID id, ImGuiViewport* viewport) {
        ImGui::DockBuilderRemoveNode(id); ImGui::DockBuilderAddNode(id,ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodePos(id,viewport->WorkPos); ImGui::DockBuilderSetNodeSize(id,viewport->WorkSize);
        ImGuiID right=0, main=0, tree=0, inspector=0, monitor=0;
        const float rightFraction=std::clamp(374.f/viewport->WorkSize.x,.20f,.30f);
        ImGui::DockBuilderSplitNode(id,ImGuiDir_Right,rightFraction,&right,&main);
        ImGui::DockBuilderSplitNode(right,ImGuiDir_Up,.30f,&tree,&inspector);
        const float monitorFraction=std::clamp(280.f/viewport->WorkSize.y,.20f,.33f);
        ImGui::DockBuilderSplitNode(main,ImGuiDir_Down,monitorFraction,&monitor,&main);
        ImGui::DockBuilderDockWindow(sceneTreeTitle,tree); ImGui::DockBuilderDockWindow("Properties",inspector);
        ImGui::DockBuilderDockWindow("Run monitor",monitor); ImGui::DockBuilderDockWindow(consoleTitle,monitor);
        ImGui::DockBuilderDockWindow("Viewport",main);
        ImGui::DockBuilderGetNode(main)->LocalFlags |= ImGuiDockNodeFlags_HiddenTabBar;
        ImGui::DockBuilderFinish(id);
    }
}
