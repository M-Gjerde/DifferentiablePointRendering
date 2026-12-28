#pragma once

#include "Renderer/Kernels/MlsNeighbors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace viewer {
    struct MlsAnchor {
        Pale::Mls::Status status = Pale::Mls::InvalidGeometry;
        float loss = 0.f;
        float support = 0.f;
        float radius = 0.f;
    };

    inline const char* mlsStatus(Pale::Mls::Status status) {
        using namespace Pale::Mls;
        switch (status) {
            case Valid: return "Fitted";
            case Emitter: return "Emitter";
            case InvalidGeometry: return "Invalid geometry";
            case Sparse: return "Fewer than six members";
            case LowSupport: return "Low effective support";
            case Collinear: return "Nearly collinear";
            case IllConditioned: return "Ill-conditioned fit";
            default: return "Unavailable";
        }
    }

    struct QuadraticMlsView {
        std::vector<MlsAnchor> anchors;
        std::array<std::size_t, Pale::Mls::StatusCount> counts{};
        double mean = 0., radiusWeightedMean = 0.;
        float peak = 0.f;

        [[nodiscard]] const MlsAnchor* at(uint32_t primitive) const {
            return primitive < anchors.size() ? &anchors[primitive] : nullptr;
        }
    };

    // The host and the optimizer use the same cloud-local BLAS, candidate order,
    // support tests, quadratic solve and residuals. Rebuild candidates for this
    // snapshot without allocating training buffers or touching optimizer state.
    template<class Scene>
    QuadraticMlsView evaluateQuadraticMls(const Scene& scene, const Pale::Mls::Options& options = {}) {
        using namespace Pale::Mls;
        if (options.candidates < 6 || options.candidates > maxCandidates ||
            !(options.radiusScale > 0.f) || !std::isfinite(options.radiusScale) ||
            !(options.eta > 0.f) || !std::isfinite(options.eta))
            throw std::invalid_argument("Invalid quadratic MLS preview settings");
        QuadraticMlsView result;
        result.anchors.resize(scene.points.size());
        // Standalone emitter checkpoints may be opened without a run config.
        // Ordinary mixed scenes still exclude the known lights from the fit.
        std::size_t visibleCount = 0;
        for (const auto& range : scene.pointCloudRanges) visibleCount += range.visibleCount();
        if (scene.pointPermutation.size() != visibleCount)
            throw std::runtime_error("Missing point acceleration data for quadratic MLS");
        const bool includeEmitters = options.includeEmitters ||
            std::all_of(scene.pointPermutation.begin(), scene.pointPermutation.end(),
                [&](auto i) { return scene.points.at(i).isEmissive(); });
        std::vector<Frame> frames;
        frames.reserve(scene.points.size());
        for (const auto& point : scene.points) frames.push_back(frame(point, options.radiusScale, includeEmitters));
        std::vector<bool> visited(scene.pointCloudRanges.size());
        double sumRadius = 0.;
        for (const auto& instance : scene.instances) {
            if (instance.geometryType != Pale::GeometryType::PointCloud || visited.at(instance.geometryIndex)) continue;
            // Copies of an instance share local coordinates. Never mix independent clouds.
            visited[instance.geometryIndex] = true;
            const auto& range = scene.pointCloudRanges.at(instance.geometryIndex);
            if (!range.pointCount) continue;
            const auto& tree = scene.bottomLevelRanges.at(instance.blasRangeIndex);
            if (!tree.nodeCount || std::size_t(tree.firstNode) + tree.nodeCount > scene.bottomLevelNodes.size() ||
                std::size_t(range.firstPoint) + range.pointCount > frames.size())
                throw std::runtime_error("Missing point acceleration data for quadratic MLS");
            const auto* nodes = scene.bottomLevelNodes.data() + tree.firstNode;
            const auto count = range.visibleCount();
            #pragma omp parallel for schedule(static) if(count >= 4096)
            for (uint32_t slot = 0; slot < count; ++slot) {
                const auto i = range.firstPoint + range.localIndex(slot);
                auto& row = result.anchors[i];
                if (!includeEmitters && scene.points[i].isEmissive()) {
                    row.status = Emitter;
                    continue;
                }
                row.radius = frames[i].radius;
                if (!row.radius) continue;
                unsigned ids[maxCandidates];
                gather(nodes, scene.pointPermutation.data(), scene.points.data(), i, options.candidates, ids, includeEmitters);
                const Patch patch = fit(frames.data(), ids, options);
                row.status = patch.status;
                row.support = patch.support;
                if (patch.status != Valid) continue;
                for (unsigned j = 0; j < options.candidates && ids[j] != UINT32_MAX; ++j) {
                    Member member;
                    if (!sample(frames[i], frames[ids[j]], options.alignSigns, member)) continue;
                    decltype(member.x) gx, gm;
                    row.loss += member.weight * patch.invWeight *
                        residuals(patch.theta, member, options.eta, gx, gm);
                }
                if (!std::isfinite(row.loss)) row.status = IllConditioned;
            }
            for (uint32_t slot = 0; slot < count; ++slot) {
                const auto& row = result.anchors[range.firstPoint + range.localIndex(slot)];
                ++result.counts[row.status];
                if (row.status != Valid) continue;
                result.mean += row.loss;
                result.peak = std::max(result.peak, row.loss);
                sumRadius += row.radius;
                result.radiusWeightedMean += double(row.radius) * row.loss;
            }
        }
        if (result.counts[Valid]) {
            result.mean /= result.counts[Valid];
            result.radiusWeightedMean /= sumRadius;
        }
        return result;
    }

    inline float mlsColorLevel(float loss, float maximum, bool logarithmic) {
        const float t = std::clamp(loss / std::max(maximum, 1.e-12f), 0.f, 1.f);
        return logarithmic ? std::log1p(100.f * t) / std::log1p(100.f) : t;
    }
}
