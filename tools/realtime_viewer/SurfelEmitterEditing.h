#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace viewer {
    inline bool surfelVisible(const auto& geometry, std::size_t index) {
        return index >= geometry.hidden.size() || !geometry.hidden[index];
    }

    // Keep source indices stable for the editor and GPU picks. Only allocate a
    // mask when a subset of a block has a different visibility.
    inline void setSurfelVisibility(auto& geometry, bool cloudVisible, bool show, const auto& matches) {
        if (!cloudVisible && !show) return;
        const auto count = geometry.positions.size();
        if (!cloudVisible) geometry.hidden.assign(count, 1);
        else geometry.hidden.resize(count, 0);
        for (std::size_t i = 0; i < count; ++i)
            if (matches(i)) geometry.hidden[i] = !show;
        if (std::none_of(geometry.hidden.begin(), geometry.hidden.end(), [](auto value) { return value; }))
            geometry.hidden.clear();
    }

    inline float emissionBrightness(glm::vec3 amplitudes) {
        return std::max({amplitudes.r, amplitudes.g, amplitudes.b});
    }

    inline glm::vec3 areaNormalizedAmplitudes(glm::vec3 amplitudes, glm::vec2 previous, glm::vec2 next) {
        // At fixed beta and opacity, the integral of each lobe scales with su * sv.
        const double ratio = (double(previous.x)*previous.y) / (double(next.x)*next.y);
        for (int c = 0; c < 3; ++c)
            amplitudes[c] = static_cast<float>(std::min(amplitudes[c]*ratio, double(std::numeric_limits<float>::max())));
        return amplitudes;
    }

    // PLY groups are half-open ranges in source order, independent of GPU ordering.
    struct SurfelEditRange {
        std::size_t first, count;

        void each(const auto& edit) const {
            for (std::size_t i = first; i < first + count; ++i) edit(i);
        }

        template<class T> void assign(std::vector<T>& values, T value) const {
            std::fill_n(values.begin() + first, count, value);
        }
    };

    // Keep every source ID for picking, but present each all-emitter range
    // once. The marker list uses the same source order as the compacted lights.
    struct EmitterHierarchy {
        std::vector<std::size_t> emitters;
        std::vector<int> groupByLight;
        std::vector<std::size_t> standalone;
        std::vector<bool> isCluster;

        // Fill emitters with the sorted source IDs before rebuilding the groups.
        void build(const auto& groups) {
            groupByLight.assign(emitters.size(), -1);
            isCluster.assign(groups.size(), false);
            standalone.clear();
            for (std::size_t id = 0; id < groups.size(); ++id) {
                const auto& group = groups[id];
                if (group.count <= 1) continue;
                const auto start = std::lower_bound(emitters.begin(), emitters.end(), group.first);
                if (group.count > static_cast<std::size_t>(emitters.end() - start) ||
                    start[group.count - 1] - group.first != group.count - 1) continue;
                auto slot = groupByLight.begin() + (start - emitters.begin());
                if (std::any_of(slot, slot + group.count, [](int value) { return value >= 0; })) continue;
                std::fill_n(slot, group.count, static_cast<int>(id));
                isCluster[id] = true;
            }
            for (std::size_t i = 0; i < emitters.size(); ++i)
                if (groupByLight[i] < 0) standalone.push_back(emitters[i]);
        }

        int groupFor(std::size_t index) const {
            const auto it = std::lower_bound(emitters.begin(), emitters.end(), index);
            return it != emitters.end() && *it == index ? groupByLight[it - emitters.begin()] : -1;
        }

        SurfelEditRange editRange(const auto& geometry, std::size_t index, std::size_t local) const {
            const int id = groupFor(index);
            if (id >= 0 && std::size_t(id) < geometry.groups.size()) {
                const auto& group = geometry.groups[id];
                if (local >= group.first && local - group.first < group.count &&
                    group.count <= geometry.positions.size() - group.first)
                    return {group.first, group.count};
            }
            return {local, 1};
        }
    };

    // Use the same change in peak amplitude for every member, retaining each
    // spectrum even when a drag crosses zero and comes back up.
    inline void setBrightness(auto& geometry, SurfelEditRange range, std::size_t anchor,
                              float target, std::vector<glm::vec3>& colors) {
        if (colors.size() != range.count) colors.assign(range.count, glm::vec3(1.f));
        target = std::max(target, 0.f);
        const float delta = target - emissionBrightness(geometry.emission[anchor]);
        range.each([&](std::size_t i) {
            auto& amplitude = geometry.emission[i];
            const float previous = emissionBrightness(amplitude);
            auto& color = colors[i - range.first];
            if (previous > 0.f) color = amplitude / previous;
            amplitude = color * (i == anchor ? target : std::max(0.f, previous + delta));
        });
    }

    inline void moveSurfels(auto& geometry, SurfelEditRange range, std::size_t anchor, glm::vec3 target) {
        const auto delta = target - geometry.positions[anchor];
        range.each([&](std::size_t i) { geometry.positions[i] += delta; });
        geometry.positions[anchor] = target;
    }

    inline void rotateSurfels(auto& geometry, SurfelEditRange range, std::size_t anchor, glm::quat target) {
        const auto pivot = geometry.positions[anchor];
        const auto rotation = glm::normalize(target * glm::inverse(geometry.quat[anchor]));
        range.each([&](std::size_t i) {
            geometry.positions[i] = pivot + rotation * (geometry.positions[i] - pivot);
            geometry.quat[i] = glm::normalize(rotation * geometry.quat[i]);
        });
    }

    inline void resizeSurfel(auto& geometry, std::size_t index, glm::vec2 radii) {
        radii = glm::max(radii, glm::vec2(1.e-6f));
        if (geometry.powers[index] > 0 && geometry.areaNormalizedEmitters.contains(index))
            geometry.emission[index] = areaNormalizedAmplitudes(geometry.emission[index], geometry.scales[index], radii);
        geometry.scales[index] = radii;
    }

    inline void resizeSurfels(auto& geometry, SurfelEditRange range, std::size_t anchor, glm::vec2 target) {
        const auto ratio = glm::max(target, glm::vec2(1.e-6f)) / glm::max(geometry.scales[anchor], glm::vec2(1.e-6f));
        range.each([&](std::size_t i) {
            resizeSurfel(geometry, i, i == anchor ? target : geometry.scales[i] * ratio);
        });
    }
}
