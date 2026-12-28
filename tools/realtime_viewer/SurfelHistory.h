#pragma once

#include "SurfelEmitterEditing.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace viewer {
    // Keep compaction and history in sync, including optional optimizer metadata.
    inline auto surfelStreams(auto& g) {
        return std::tie(g.positions, g.quat, g.scales, g.albedos, g.roughnesses, g.metalnesses,
                        g.transmissions, g.diffuseTransmissions, g.indicesOfRefraction, g.opacities,
                        g.betas, g.powers, g.emission, g.emissionConeDegrees, g.densificationOrigins,
                        g.primitiveAges, g.densificationPositionSignals, g.densificationPositionSampleCounts,
                        g.densificationPositionThresholds);
    }

    // kept[i] is the new index of the boundary immediately before old vertex i.
    // Use the same mapping for attribute streams, named ranges, and emitter flags.
    inline void eraseSurfels(auto& geometry, const auto& shouldErase) {
        const auto count = geometry.positions.size();
        std::vector<std::size_t> kept(count + 1);
        for (std::size_t i = 0; i < count; ++i)
            kept[i + 1] = kept[i] + !shouldErase(i);
        if (kept.back() == count) return;

        const auto compact = [&](auto& values) {
            const auto size = std::min(values.size(), count);
            for (std::size_t i = 0; i < size; ++i)
                if (kept[i] < i && kept[i] != kept[i + 1]) values[kept[i]] = std::move(values[i]);
            values.resize(kept[size]);
        };
        std::apply([&](auto&... values) { (compact(values), ...); }, surfelStreams(geometry));
        compact(geometry.hidden);
        for (auto& group : geometry.groups) {
            group.count = kept[group.first + group.count] - kept[group.first];
            group.first = kept[group.first];
        }
        std::erase_if(geometry.groups, [](const auto& group) { return !group.count; });
        std::set<std::size_t> normalized;
        for (auto index : geometry.areaNormalizedEmitters)
            if (index < count && kept[index] != kept[index + 1]) normalized.insert(kept[index]);
        geometry.areaNormalizedEmitters = std::move(normalized);
    }

    namespace surfel_history {
        // A splice has an invariant prefix and suffix. Only the middle changes
        // length (add/delete) or value (edit). A previously absent stream can
        // become a full array of defaults, which we can swap in constant time.
        template<class T> struct Slice {
            std::size_t prefix, suffix;
            std::vector<T> saved;

            Slice(const std::vector<T>& values, std::size_t count, SurfelEditRange range)
                : prefix(std::min(range.first, values.size())),
                  suffix(values.size() == count ? count - range.first - range.count : 0),
                  saved(values.begin() + prefix, values.end() - suffix) {}

            void toggle(std::vector<T>& values) {
                if (prefix == 0 && suffix == 0) {
                    values.swap(saved);
                    return;
                }
                const auto first = values.begin() + prefix, last = values.end() - suffix;
                if (values.size() - prefix - suffix == saved.size()) {
                    std::swap_ranges(first, last, saved.begin());
                    return;
                }
                std::vector<T> previous(first, last);
                values.insert(values.erase(first, last), saved.begin(), saved.end());
                saved.swap(previous);
            }
        };

        template<class Cloud, class Geometry, class Metadata>
        std::function<void()> remember(std::shared_ptr<Cloud> cloud, const Geometry& geometry,
                                       SurfelEditRange range, Metadata metadata) {
            // Blocks and vectors can be reallocated between an action and its undo.
            const auto block = &geometry - cloud->points.data();
            return std::apply([&](const auto&... values) {
                return [cloud, block, metadata = std::move(metadata),
                        ...slices = Slice(values, geometry.positions.size(), range)]() mutable {
                    auto& current = cloud->points.at(block);
                    std::apply([&](auto&... streams) { (slices.toggle(streams), ...); }, surfelStreams(current));
                    metadata(current);
                };
            }, surfelStreams(geometry));
        }
    }

    template<class Cloud, class Geometry>
    std::function<void()> rememberSurfels(std::shared_ptr<Cloud> cloud, const Geometry& g, SurfelEditRange range) {
        std::vector<bool> normalized(range.count);
        range.each([&](std::size_t i) { normalized[i - range.first] = g.areaNormalizedEmitters.contains(i); });
        return surfel_history::remember(cloud, g, range, [range, normalized = std::move(normalized)](auto& current) mutable {
            auto& flags = current.areaNormalizedEmitters;
            range.each([&](std::size_t i) {
                const bool present = flags.contains(i);
                if (present == normalized[i - range.first]) return;
                if (present) flags.erase(i);
                else flags.insert(i);
                normalized[i - range.first] = present;
            });
        });
    }

    template<class Cloud, class Geometry>
    std::function<void()> rememberSurfelErase(std::shared_ptr<Cloud> cloud, const Geometry& g, SurfelEditRange range) {
        // Only topology changes move visibility bits. A viewport toggle can
        // allocate or clear the mask independently of the undo stack.
        std::vector<std::uint8_t> hidden;
        if (!g.hidden.empty())
            hidden.assign(g.hidden.begin() + range.first, g.hidden.begin() + range.first + range.count);
        return surfel_history::remember(cloud, g, range,
            [groups = g.groups, normalized = g.areaNormalizedEmitters, range,
             hidden = std::move(hidden), restore = true](auto& current) mutable {
                current.groups.swap(groups);
                current.areaNormalizedEmitters.swap(normalized);
                auto& mask = current.hidden;
                if (restore && (!mask.empty() || !hidden.empty())) {
                    if (mask.empty()) mask.resize(current.positions.size() - range.count, 0);
                    hidden.resize(range.count, 0);
                    mask.insert(mask.begin() + range.first, hidden.begin(), hidden.end());
                } else if (!restore && !mask.empty()) {
                    auto first = mask.begin() + range.first;
                    mask.erase(first, first + range.count);
                }
                restore = !restore;
            });
    }

    template<class Cloud>
    std::function<void()> rememberSurfelMaterials(const std::vector<std::shared_ptr<Cloud>>& clouds) {
        std::vector<std::pair<std::vector<float>, std::vector<float>>> saved;
        for (const auto& cloud : clouds)
            for (const auto& g : cloud->points)
                saved.emplace_back(g.roughnesses, g.metalnesses);
        return [clouds, saved = std::move(saved)]() mutable {
            auto next = saved.begin();
            for (const auto& cloud : clouds) {
                for (auto& g : cloud->points) {
                    g.roughnesses.swap(next->first);
                    g.metalnesses.swap(next->second);
                    ++next;
                }
            }
        };
    }

    template<class Cloud>
    std::function<void()> rememberSurfelAppend(std::shared_ptr<Cloud> cloud) {
        if (cloud->points.empty())
            return [cloud, saved = decltype(cloud->points){}]() mutable { cloud->points.swap(saved); };
        // Appending leaves earlier groups and flags in place.
        const auto& g = cloud->points.back();
        return surfel_history::remember(cloud, g, {g.positions.size(), 0}, [](auto& block) {
            if (!block.hidden.empty()) block.hidden.resize(block.positions.size(), 0);
        });
    }
}
