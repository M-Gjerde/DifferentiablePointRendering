#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace viewer {
    // Inclusive GPU primitive IDs. Hierarchy entries and viewport picks use
    // cloud-local PLY indices, independent of the BVH traversal permutation.
    struct AdjointRange {
        uint32_t first, last;
        bool operator==(const AdjointRange&) const = default;
    };

    struct AdjointCloud {
        uint32_t first = 0, count = 0;

        std::optional<AdjointRange> globalRange(std::size_t local, std::size_t length) const {
            if (!length || local >= count || length > count - local) return std::nullopt;
            const auto start = first + static_cast<uint32_t>(local);
            return AdjointRange{start, start + static_cast<uint32_t>(length - 1)};
        }
    };

    struct AdjointTarget {
        enum Kind { All, Group, Surfel, Range } kind = All;
        int firstId = 0, lastId = 0;
        int groupId = -1;
        std::string groupName;

        void selectGroup(int id, const std::string& name) {
            kind = Group;
            groupId = id;
            groupName = name;
        }

        // Resolve again after edits. A removed or renumbered group must never
        // silently turn into the next group or a scene-wide derivative.
        std::optional<AdjointRange> resolve(uint32_t sceneCount, AdjointCloud cloud,
                                             const auto& groups) const {
            if (!sceneCount) return std::nullopt;
            if (kind == All) return AdjointRange{0, sceneCount - 1};
            if (kind == Group) {
                if (groupId < 0 || static_cast<std::size_t>(groupId) >= groups.size() ||
                    cloud.first > sceneCount || cloud.count > sceneCount - cloud.first)
                    return std::nullopt;
                const auto& group = groups[groupId];
                if (group.name != groupName) return std::nullopt;
                return cloud.globalRange(group.first, group.count);
            }
            const int last = kind == Range ? lastId : firstId;
            if (firstId < 0 || last < firstId || static_cast<uint32_t>(last) >= sceneCount)
                return std::nullopt;
            return AdjointRange{static_cast<uint32_t>(firstId), static_cast<uint32_t>(last)};
        }
    };
}
