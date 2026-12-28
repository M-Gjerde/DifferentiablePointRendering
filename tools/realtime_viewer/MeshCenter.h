#pragma once

#include <glm/glm.hpp>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <map>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <vector>

namespace viewer {
    struct MeshCenter {
        glm::dvec3 local;
        bool volume;
    };

    // Offset only this instance. Its editable pivot and its geometry center
    // then coincide, even after subsequent rotations and nonuniform scales.
    inline void geometryToOrigin(auto& pose, glm::mat4& primitiveTransform, const MeshCenter& center) {
        const auto offset = glm::dmat3(primitiveTransform) * -center.local;
        primitiveTransform[3] = glm::vec4(glm::vec3(offset), 1.f);
        pose.translation = glm::vec3(0.f);
    }

    // Work in the original mesh coordinates. An affine transform preserves the
    // volume centroid, but nonuniform scaling changes relative surface areas.
    inline std::optional<MeshCenter> meshCenter(const auto& products, uint32_t instanceIndex,
                                                glm::dmat3 linear = glm::dmat3(1.0)) {
        if (instanceIndex >= products.instances.size()) return std::nullopt;
        const auto& instance = products.instances[instanceIndex];
        if (instance.geometryType != decltype(instance.geometryType)::Mesh ||
            instance.geometryIndex >= products.meshRanges.size()) return std::nullopt;
        const auto& range = products.meshRanges[instance.geometryIndex];
        if (!range.vertCount || !range.triCount || range.firstVert > products.vertices.size() ||
            range.vertCount > products.vertices.size() - range.firstVert ||
            range.firstTri > products.triangles.size() ||
            range.triCount > products.triangles.size() - range.firstTri) return std::nullopt;

        const auto point = [&](uint32_t i) {
            const auto& p = products.vertices[i].pos;
            return glm::dvec3(p[0], p[1], p[2]);
        };
        const auto face = [&](uint32_t i) -> const auto& { return products.triangles[range.firstTri + i]; };

        // A shared position may have distinct vertex IDs across UV or normal seams.
        std::vector<uint32_t> welded(range.vertCount);
        {
            std::map<std::array<float, 3>, uint32_t> positions;
            for (uint32_t i = 0; i < range.vertCount; ++i) {
                const auto& p = products.vertices[range.firstVert + i].pos;
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return std::nullopt;
                welded[i] = positions.try_emplace({p[0], p[1], p[2]}, i).first->second;
            }
        }

        double area = 0;
        glm::dvec3 surfaceMoment(0);
        const auto origin = point(range.firstVert);
        std::unordered_map<uint64_t, uint32_t> edges;
        edges.reserve(3ull * range.triCount);
        bool closed = true;
        for (uint32_t i = 0; i < range.triCount; ++i) {
            const auto& t = face(i);
            const uint32_t ids[] = {t.v0 - range.firstVert, t.v1 - range.firstVert, t.v2 - range.firstVert};
            for (auto v : ids) if (v >= range.vertCount) return std::nullopt;
            const auto a = point(t.v0), b = point(t.v1), c = point(t.v2);
            const double weight = glm::length(glm::cross(linear * (b - a), linear * (c - a)));
            if (weight == 0) continue;
            area += weight;
            surfaceMoment += weight * ((a - origin) + (b - origin) + (c - origin));
            if (!closed) continue;
            for (int j = 0; j < 3; ++j) {
                const uint64_t edge = (uint64_t(welded[ids[j]]) << 32) | welded[ids[(j + 1) % 3]];
                if (!edges.emplace(edge, i).second) closed = false;
            }
        }
        if (!(area > 0) || !std::isfinite(area)) return std::nullopt;
        const MeshCenter surface{origin + surfaceMoment / (3.0 * area), false};
        if (!closed) return surface;

        // Each directed edge must have exactly one reverse. Group adjacent
        // triangles so differently wound disconnected solids cannot cancel.
        std::vector<uint32_t> parent(range.triCount);
        std::iota(parent.begin(), parent.end(), 0u);
        const auto root = [&](uint32_t i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        for (auto [edge, i] : edges) {
            const auto reverse = edges.find(std::rotl(edge, 32));
            if (reverse == edges.end()) return surface;
            parent[root(i)] = root(reverse->second);
        }

        // Integrate signed tetrahedra about a nearby vertex of each shell.
        // Factors of 1/6 cancel, and each tetrahedron's centroid is (a+b+c)/4.
        struct Shell {
            double volume = 0, bound = 0;
            glm::dvec3 moment{0};
            glm::dvec3 low{std::numeric_limits<double>::max()}, high{-std::numeric_limits<double>::max()};
            std::vector<uint32_t> faces;
        };
        std::unordered_map<uint32_t, Shell> shells;
        for (uint32_t i = 0; i < range.triCount; ++i) {
            const auto& t = face(i);
            const auto id = root(i);
            const auto ref = point(face(id).v0);
            const auto a = point(t.v0) - ref, b = point(t.v1) - ref, c = point(t.v2) - ref;
            const auto n = glm::cross(b - a, c - a);
            if (n == glm::dvec3(0)) continue;
            const double v = glm::dot(a, n);
            auto& shell = shells[id];
            shell.volume += v;
            shell.bound += glm::length(a) * glm::length(n);
            shell.moment += v * (a + b + c);
            shell.low = glm::min(shell.low, ref + glm::min(a, glm::min(b, c)));
            shell.high = glm::max(shell.high, ref + glm::max(a, glm::max(b, c)));
            shell.faces.push_back(i);
        }
        // A reversed shell is a cavity only inside another solid. For disjoint
        // boundaries one vertex suffices. The sum of half solid angles is ±2π
        // inside and zero outside, including in concavities of the outer shell.
        const auto contains = [&](const Shell& outer, const Shell& inner, glm::dvec3 p) {
            if (glm::any(glm::lessThan(inner.low, outer.low)) ||
                glm::any(glm::greaterThan(inner.high, outer.high))) return false;
            double angle = 0;
            for (const auto i : outer.faces) {
                const auto& t = face(i);
                const auto a = point(t.v0) - p, b = point(t.v1) - p, c = point(t.v2) - p;
                const auto x = glm::length(a), y = glm::length(b), z = glm::length(c);
                angle += std::atan2(glm::dot(a, glm::cross(b,c)),
                    x*y*z + x*glm::dot(b,c) + y*glm::dot(c,a) + z*glm::dot(a,b));
            }
            return std::abs(angle) > std::numbers::pi;
        };
        bool positive = false, negative = false;
        for (const auto& [id, shell] : shells) {
            positive |= shell.volume > 0;
            negative |= shell.volume < 0;
        }
        double volume = 0, magnitude = 0;
        glm::dvec3 moment(0);
        for (const auto& [id, shell] : shells) {
            if (shell.bound == 0) continue;
            if (std::abs(shell.volume) <= 64 * std::numeric_limits<double>::epsilon() * shell.bound)
                return surface;
            const auto ref = point(face(id).v0);
            double outerVolume = shell.volume;
            if (positive && negative) {
                for (const auto& [other, candidate] : shells)
                    if (std::abs(candidate.volume) > std::abs(outerVolume) && contains(candidate, shell, ref))
                        outerVolume = candidate.volume;
            }
            const double weight = shell.volume * std::copysign(1., outerVolume);
            volume += weight;
            magnitude += std::abs(weight);
            moment += weight * ((ref - origin) + shell.moment / (4.0 * shell.volume));
        }
        if (volume <= 64 * std::numeric_limits<double>::epsilon() * magnitude) return surface;
        return MeshCenter{origin + moment / volume, true};
    }
}
