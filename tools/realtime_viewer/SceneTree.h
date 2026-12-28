#pragma once
#include "WorkspaceUi.h"
#include <string>
#include <vector>
#include <optional>
#include <cctype>
#include <charconv>
#include <cstdint>

namespace viewer {
    enum class SceneItemKind { Geometry, Surfel, SurfelGroup, Mesh, Emitter, SurfelEmitter, Camera, AllGeometry, AllEmitters, AllCameras };
    struct SceneTreeItem {
        SceneItemKind kind;
        int index=0;
        std::string name, detail;
        ui::Icon icon=ui::Icon::Cube;
        bool selected=false;
        int surfelCount=0, selectedSurfel=-1;
        std::optional<bool> visible;
    };
    struct SceneTreeGroup {
        std::string name;
        SceneItemKind kind;
        std::vector<SceneTreeItem> items;
        std::size_t total=0;
        std::optional<bool> visible;
    };
    struct SceneTreeVisibility { SceneItemKind kind; int index; uint64_t revision; bool visible; };
    struct SceneTreeDeletion { SceneItemKind kind; int index; uint64_t revision; };
    struct MeshCenterRequest { std::string name; uint64_t revision; };
    struct SceneTree {
        std::array<char,160> search{};
        std::optional<SceneItemKind> revealSelection;
        std::optional<SceneTreeDeletion> deletion;
        std::optional<SceneTreeVisibility> visibility;
        std::optional<MeshCenterRequest> centerMesh;
        static std::string lower(std::string s) {
            for(char& c:s)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s;
        }
        static bool eyeButton(bool shown, float x, float width) {
            ImGui::SameLine();
            const float height = ImGui::GetCurrentWindow()->DC.CurrLineSize.y;
            ImGui::SetCursorScreenPos({x, ImGui::GetCursorScreenPos().y});
            const bool clicked = ImGui::InvisibleButton("##visibility", {width, height}, ImGuiButtonFlags_EnableNav);
            if (!ImGui::IsItemVisible()) return clicked;
            const auto start = ImGui::GetItemRectMin();
            const float cx = start.x + width * .5f, cy = start.y + height * .5f;
            const auto color = ImGui::GetColorU32(ImGui::IsItemHovered() ? ui::accent : shown ? ui::text : ui::muted);
            auto* draw = ImGui::GetWindowDrawList();
            for (float dy : {-6.f, 6.f})
                draw->AddBezierCubic({cx-7,cy}, {cx-3,cy+dy}, {cx+3,cy+dy}, {cx+7,cy}, color, 1.3f);
            if (shown) draw->AddCircleFilled({cx,cy}, 2.f, color);
            else draw->AddLine({cx-6,cy-6}, {cx+6,cy+6}, color, 1.5f);
            ImGui::SetItemTooltip("%s", shown ? "Hide in viewport" : "Show in viewport");
            return clicked;
        }
        std::optional<SceneTreeItem> draw(const std::string& sceneName,const std::vector<SceneTreeGroup>& groups,bool& visible,
                                          uint64_t revision) {
            if(!visible)return {};
            std::optional<SceneTreeItem> picked;
            auto itemMenu = [&](SceneItemKind kind, int index, const char* label, const SceneTreeItem* item = nullptr) {
                // A popup opened on an old generation must not follow a reused row index.
                ImGui::PushID(static_cast<int>(revision));
                if (ImGui::BeginPopupContextItem("##deleteMenu")) {
                    if (kind == SceneItemKind::Mesh && item && ImGui::MenuItem("Geometry to Origin")) {
                        picked = *item;
                        centerMesh = MeshCenterRequest{item->name, revision};
                    }
                    if (ImGui::MenuItem(label)) deletion = SceneTreeDeletion{kind, index, revision};
                    ImGui::EndPopup();
                }
                ImGui::PopID();
            };
            ImGui::Begin(ui::sceneTreeTitle,&visible);
            if (revealSelection) search[0] = '\0';
            ImGui::SetNextItemWidth(-1);
            ImGui::InputTextWithHint("##sceneSearch","Search scene...",search.data(),search.size());
            const float eyeWidth = ImGui::GetFrameHeight() + 4.f;
            const float eyeX = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x - eyeWidth;
            // Clip both rendering and hit testing so a long label cannot steal an eye click.
            const auto beginLabel = [&](std::optional<bool> shown) {
                if (!shown) return;
                auto* draw = ImGui::GetWindowDrawList();
                ImGui::PushClipRect(draw->GetClipRectMin(), {eyeX, draw->GetClipRectMax().y}, true);
                if (!*shown) ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * .55f);
            };
            const auto endLabel = [](std::optional<bool> shown) {
                if (!shown) return;
                if (!*shown) ImGui::PopStyleVar();
                ImGui::PopClipRect();
            };
            const auto query=lower(search.data());
            int searchedSurfel = -1;
            if (query.starts_with("surfel ")) {
                const auto end = query.data() + query.size();
                const auto parsed = std::from_chars(query.data() + 7, end, searchedSurfel);
                if (parsed.ec != std::errc{} || parsed.ptr != end) searchedSurfel = -1;
            }
            const auto matches = [&](const SceneTreeItem& item) {
                return query.empty() || lower(item.name).find(query) != std::string::npos ||
                    (searchedSurfel >= 0 && searchedSurfel < item.surfelCount);
            };
            ImGui::SetNextItemOpen(true,revealSelection ? ImGuiCond_Always : ImGuiCond_Once);
            if(ImGui::TreeNodeEx(sceneName.c_str(),ImGuiTreeNodeFlags_SpanAvailWidth)) {
                for(const auto& group:groups) {
                    if (std::none_of(group.items.begin(), group.items.end(), matches)) continue;
                    ImGui::PushID(group.name.c_str());
                    const bool revealGroup = revealSelection && std::any_of(group.items.begin(), group.items.end(),
                        [&](const auto& item) { return item.selected && item.kind == *revealSelection; });
                    ImGui::SetNextItemOpen(true,query.empty() && !revealGroup ? ImGuiCond_Once : ImGuiCond_Always);
                    beginLabel(group.visible);
                    const bool open = ImGui::TreeNodeEx("##group",ImGuiTreeNodeFlags_SpanAvailWidth,"%s  ·  %zu",group.name.c_str(),group.total?group.total:group.items.size());
                    endLabel(group.visible);
                    itemMenu(group.kind, -1, ("Delete all " + lower(group.name)).c_str());
                    if (group.visible && eyeButton(*group.visible, eyeX, eyeWidth))
                        visibility = SceneTreeVisibility{group.kind, -1, revision, !*group.visible};
                    if(open) {
                        for(const auto& item:group.items) {
                            if(!matches(item))continue;
                            ImGui::PushID(static_cast<int>(item.kind));
                            ImGui::PushID(item.index);
                            bool showSurfels = false;
                            const bool foundSurfel = searchedSurfel >= 0 && searchedSurfel < item.surfelCount;
                            beginLabel(item.visible);
                            if (item.surfelCount > 1 || foundSurfel) {
                                if (foundSurfel) ImGui::SetNextItemOpen(true);
                                const auto flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                                    ImGuiTreeNodeFlags_NoTreePushOnOpen | (item.selected ? ImGuiTreeNodeFlags_Selected : 0);
                                showSurfels = ImGui::TreeNodeEx("##cloud", flags, "%s", item.name.c_str());
                                if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) picked=item;
                            } else {
                                const auto start=ImGui::GetCursorScreenPos();
                                if(ImGui::Selectable("##row",item.selected,ImGuiSelectableFlags_None,ImVec2(0,21)))picked=item;
                                auto* draw=ImGui::GetWindowDrawList();
                                ui::icon(draw,item.icon,ImVec2(start.x+2,start.y+2),ImGui::GetColorU32(item.selected?ui::accent:ui::muted));
                                draw->AddText(ImVec2(start.x+24,start.y+2),ImGui::GetColorU32(item.selected?ui::accent:ui::text),item.name.c_str());
                            }
                            endLabel(item.visible);
                            if (revealGroup && item.selected && item.kind == *revealSelection)
                                ImGui::SetScrollHereY(.35f);
                            if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s%s%s",item.name.c_str(),item.detail.empty()?"":"\n",item.detail.c_str());
                            itemMenu(item.kind, item.index, item.kind == SceneItemKind::Geometry ? "Delete all surfels" : "Delete", &item);
                            if (item.visible && eyeButton(*item.visible, eyeX, eyeWidth))
                                visibility = SceneTreeVisibility{item.kind, item.index, revision, !*item.visible};
                            if (showSurfels) {
                                ImGui::Indent();
                                ImGuiListClipper clipper;
                                clipper.Begin(foundSurfel ? 1 : item.surfelCount);
                                while (clipper.Step()) {
                                    for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                                        const int index = foundSurfel ? searchedSurfel : row;
                                        const auto name = "Surfel " + std::to_string(index);
                                        ImGui::PushID(index);
                                        if (ImGui::Selectable(name.c_str(), item.selectedSurfel == index))
                                            picked = SceneTreeItem{SceneItemKind::Surfel, index, name, {}};
                                        itemMenu(SceneItemKind::Surfel, index, "Delete");
                                        ImGui::PopID();
                                    }
                                }
                                ImGui::Unindent();
                            }
                            ImGui::PopID();
                            ImGui::PopID();
                        }
                        ImGui::TreePop();
                    }
                    ImGui::PopID();
                }
                ImGui::TreePop();
            }
            revealSelection.reset();
            ImGui::End(); return picked;
        }
    };
}
