#pragma once
#include "LinearCompositing.h"
#include <imgui.h>
#include <imgui_internal.h>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>

namespace viewer {
    // Consume the wheel even at the EV limits so it cannot also move the camera.
    [[nodiscard]] inline bool consumeExposureWheel(const ImGuiIO& io, bool enabled, float& exposureEV) {
        if (!enabled || io.KeyMods != ImGuiMod_Shift || io.MouseWheel == 0.f || io.WantTextInput) return false;
        scrollExposure(exposureEV, io.MouseWheel);
        return true;
    }

    // Consume actual press events in order, on both idle and rendering frames.
    // Looking at held keys or scanning 1..0 by priority loses fast sequences
    // such as 1, 2, 1. Relative shortcuts start from the latest queued choice.
    class ViewportModeShortcuts {
        ImGuiKeyChord modifiers_=ImGuiMod_None;
    public:
        std::optional<std::size_t> readFrame(std::size_t current,std::size_t count,
                                             const std::function<void(bool redo)>& history = {},
                                             const std::function<void(ImGuiKey, bool shifted)>& shortcut = {}) {
            const auto& io=ImGui::GetIO();
            const bool typing=io.WantTextInput||(io.ConfigFlags&ImGuiConfigFlags_NoKeyboard)||ImGui::GetTopMostPopupModal();
            const bool allowHistory = history && !ImGui::IsAnyItemActive() &&
                                      !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
            std::optional<std::size_t> requested;
            for(const auto& event:ImGui::GetCurrentContext()->InputEventsTrail) {
                if(event.Type==ImGuiInputEventType_Focus&&!event.AppFocused.Focused) {
                    modifiers_=ImGuiMod_None;
                    continue;
                }
                if(event.Type!=ImGuiInputEventType_Key)continue;
                const auto key=event.Key.Key;
                if(key==ImGuiMod_Ctrl||key==ImGuiMod_Alt||key==ImGuiMod_Super||key==ImGuiMod_Shift) {
                    if(event.Key.Down)modifiers_|=key;else modifiers_&=~key;
                    continue;
                }
                if (!event.Key.Down || typing) continue;
                if (allowHistory) {
                    const ImGuiKeyChord chord = modifiers_ | key;
                    if (chord == (ImGuiMod_Ctrl | ImGuiKey_Z)) history(false);
                    else if (chord == (ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z) ||
                             chord == (ImGuiMod_Ctrl | ImGuiKey_Y)) history(true);
                }
                if(modifiers_&(ImGuiMod_Ctrl|ImGuiMod_Alt|ImGuiMod_Super))continue;
                if (shortcut) shortcut(key, (modifiers_ & ImGuiMod_Shift) != 0);
                if (count == 0) continue;
                if(key>=ImGuiKey_0&&key<=ImGuiKey_9) {
                    const auto index=key==ImGuiKey_0?9u:static_cast<std::size_t>(key-ImGuiKey_1);
                    if(index<count)requested=current=index;
                } else if(key==ImGuiKey_KeypadAdd||
                          (key==ImGuiKey_Equal&&(modifiers_&ImGuiMod_Shift))) {
                    requested=current=(std::min(current,count-1)+1)%count;
                } else if(key==ImGuiKey_KeypadSubtract||key==ImGuiKey_Minus) {
                    requested=current=(std::min(current,count-1)+count-1)%count;
                }
            }
            // ImGui can clear held modifiers on focus loss without key events.
            modifiers_=io.KeyMods;
            return requested;
        }
    };
}
