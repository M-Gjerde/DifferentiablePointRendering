#pragma once

#include "WorkspaceUi.h"
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/base_sink.h>
#include <algorithm>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace viewer {
    class ViewerConsole final : public spdlog::sinks::base_sink<std::mutex> {
    public:
        ViewerConsole() : base_sink(std::make_unique<spdlog::pattern_formatter>(
            "[%T] [%l] %v", spdlog::pattern_time_type::local, "")) {}

        void draw(bool& visible) {
            if (!visible) return;
            // Leave Run monitor selected on startup. Reopening Console from Window selects it.
            const auto flags = ImGui::GetFrameCount() == 1 ? ImGuiWindowFlags_NoFocusOnAppearing : ImGuiWindowFlags_None;
            if (ImGui::Begin(ui::consoleTitle, &visible, flags)) {
                collectLines();
                const bool copy = ImGui::SmallButton("Copy log");
                if (ImGui::BeginChild("Output", ImVec2(0, 0), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar)) {
                    if (copy) ImGui::LogToClipboard();
                    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 1));
                    ImGuiListClipper clipper;
                    clipper.Begin(static_cast<int>(lines_.size()));
                    while (clipper.Step()) {
                        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                            const auto& line = lines_[i];
                            const auto color = line.level >= spdlog::level::err ? ImVec4(1.f, .50f, .45f, 1.f) :
                                               line.level == spdlog::level::warn ? ui::accent : ui::text;
                            ImGui::TextColored(color, "%s", line.text.c_str());
                        }
                    }
                    ImGui::PopStyleVar();
                    if (copy) ImGui::LogFinish();
                    if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY())
                        ImGui::SetScrollHereY(1.f);
                }
                ImGui::EndChild();
            }
            ImGui::End();
        }

    private:
        struct Line {
            spdlog::level::level_enum level;
            std::string text;
        };
        static constexpr std::size_t maxLines = 2000;
        std::deque<Line> pending_;
        std::deque<Line> lines_; // UI thread only

        void sink_it_(const spdlog::details::log_msg& message) override {
            spdlog::memory_buf_t formatted;
            formatter_->format(message, formatted);
            std::string_view remaining(formatted.data(), formatted.size());
            do {
                const auto newline = remaining.find('\n');
                auto line = remaining.substr(0, newline);
                if (line.ends_with('\r')) line.remove_suffix(1);
                if (pending_.size() == maxLines) pending_.pop_front();
                pending_.push_back({message.level, std::string(line)});
                if (newline == std::string_view::npos) break;
                remaining.remove_prefix(newline + 1);
            } while (!remaining.empty());
        }

        void flush_() override {}

        void collectLines() {
            std::lock_guard lock(mutex_);
            while (lines_.size() + pending_.size() > maxLines) lines_.pop_front();
            std::move(pending_.begin(), pending_.end(), std::back_inserter(lines_));
            pending_.clear();
        }
    };
}
