#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "Renderer/GPUDataStructures.h"

namespace viewer {
    struct RenderQuality {
        uint32_t samples;
        uint32_t bounces;
        uint32_t lightSamples;
        uint32_t rouletteStart;
        uint32_t directSamples = 0;

        static RenderQuality from(const Pale::PathTracerSettings& settings) {
            return {settings.pathSamples, settings.pathBounces, settings.pathLightSamples,
                    settings.pathRouletteStart,
                    settings.integratorKind == Pale::IntegratorKind::hybrid ? settings.emitterSamples : 0u};
        }

        void apply(Pale::PathTracerSettings& settings) const {
            settings.pathSamples = samples;
            settings.pathBounces = bounces;
            settings.pathLightSamples = lightSamples;
            settings.pathRouletteStart = rouletteStart;
            if (settings.integratorKind == Pale::IntegratorKind::hybrid) settings.emitterSamples = directSamples;
        }

        bool operator==(const RenderQuality&) const = default;
    };

    struct RenderQualityPreset {
        std::string_view key;
        const char* label;
        RenderQuality path;
        RenderQuality hybrid;

        constexpr const RenderQuality& forIntegrator(Pale::IntegratorKind kind) const {
            return kind == Pale::IntegratorKind::hybrid ? hybrid : path;
        }
    };

    inline constexpr std::array<RenderQualityPreset, 4> kRenderQualityPresets{{
        {"draft", "Draft", {1, 2, 2, 1}, {1, 2, 2, 1, Pale::kDefaultHybridDirectSamplesPerLight}},
        {"preview", "Preview", {8, 4, 2, 2}, {8, 4, 2, 2, Pale::kDefaultHybridDirectSamplesPerLight}},
        {"balanced", "Balanced", {32, 6, 2, 3}, {24, 6, 2, 3, 8}},
        {"final", "Final", {128, 8, 4, 4}, {96, 8, 4, 4, 16}},
    }};

    class IntegratorRenderQuality {
    public:
        void switchIntegrator(Pale::PathTracerSettings& settings, Pale::IntegratorKind next) {
            using Pale::IntegratorKind;
            const auto previous = settings.integratorKind;
            if (Pale::usesForwardPaths(previous))
                (previous == IntegratorKind::hybrid ? hybrid_ : path_) = RenderQuality::from(settings);
            if (previous == IntegratorKind::direct) {
                directSamples_ = settings.emitterSamples;
                directSpp_ = settings.pathSamples;
            }

            settings.integratorKind = next;
            if (Pale::usesForwardPaths(next))
                (next == IntegratorKind::hybrid ? hybrid_ : path_).apply(settings);
            if (next == IntegratorKind::direct) {
                settings.emitterSamples = directSamples_;
                settings.pathSamples = directSpp_;
            }
        }

    private:
        RenderQuality path_ = kRenderQualityPresets.front().path;
        RenderQuality hybrid_ = kRenderQualityPresets.front().hybrid;
        uint32_t directSpp_ = 1;
        uint32_t directSamples_ = Pale::kDefaultHybridDirectSamplesPerLight;
    };
}
