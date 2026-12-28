#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace viewer {
    // For editor fields that live for the entire workspace. Scene components
    // and cloud elements can move and must instead be resolved on replay.
    inline auto rememberValues(auto&... values) {
        return [&values..., saved = std::make_tuple(values...)]() mutable {
            std::apply([&](auto&... old) { (std::swap(values, old), ...); }, saved);
        };
    }

    // Each change exchanges saved values with the current scene. The same
    // operation therefore works in both directions, including after a drag.
    class EditHistory {
    public:
        using Change = std::function<void()>;
        static constexpr std::size_t maxSteps = 32;

        void clear() {
            steps_.clear();
            deferred_.clear();
            current_ = requested_ = bytes_ = gesture_ = 0;
        }

        // Capture only on the first changed frame of a continuous control.
        // Discrete actions have no gesture ID, even on consecutive frames.
        void record(const char* label, auto capture, std::uint32_t gesture = 0, std::size_t bytes = 0) {
            if (gesture && gesture_ == gesture && current_ && steps_.back().label == label) return;
            auto change = capture();
            while (steps_.size() > current_) {
                bytes_ -= steps_.back().bytes;
                steps_.pop_back();
            }
            steps_.push_back({label, std::move(change), bytes});
            bytes_ += bytes;
            // Keep at least the most recent operation, even for a very large deletion.
            while (steps_.size() > maxSteps || (steps_.size() > 1 && bytes_ > bulkBudget)) {
                bytes_ -= steps_.front().bytes;
                steps_.pop_front();
            }
            gesture_ = gesture;
            current_ = requested_ = steps_.size();
        }
        void finishGesture() { gesture_ = 0; }

        std::size_t size() const { return steps_.size(); }
        std::size_t position() const { return requested_; }
        const char* label(std::size_t position) const {
            return position ? steps_.at(position - 1).label.c_str() : "Start of history";
        }
        bool canUndo() const { return requested_ > 0; }
        bool canRedo() const { return requested_ < steps_.size(); }
        void request(bool redo, bool editPending = false) {
            // A gizmo or context action may itself be queued behind a render.
            // Resolve subsequent shortcuts only when that edit has a step.
            if (editPending || !deferred_.empty()) {
                deferred_.push_back(redo);
                return;
            }
            if (redo && canRedo()) ++requested_;
            if (!redo && canUndo()) --requested_;
        }
        void seek(std::size_t position) {
            deferred_.clear();
            if (position <= steps_.size()) requested_ = position;
        }

        // A preview worker may still own the scene when the user presses Z.
        // Replay on the UI thread once, before building the next scene tree.
        bool apply() {
            for (bool redo : std::exchange(deferred_, {})) request(redo);
            if (current_ == requested_) return false;
            finishGesture();
            while (current_ > requested_) {
                steps_[current_ - 1].change();
                --current_;
            }
            while (current_ < requested_) {
                steps_[current_].change();
                ++current_;
            }
            return true;
        }

    private:
        struct Step {
            std::string label;
            Change change;
            std::size_t bytes;
        };
        static constexpr std::size_t bulkBudget = 256u * 1024u * 1024u;
        std::deque<Step> steps_;
        std::vector<bool> deferred_;
        std::size_t current_ = 0, requested_ = 0, bytes_ = 0;
        std::uint32_t gesture_ = 0;
    };
}
