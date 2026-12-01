#pragma once

#include "Renderer/RenderPackage.h"
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace viewer {
    // The preview worker owns the film. The UI receives only completed host images.
    class ViewportPathFilm {
    public:
        explicit ViewportPathFilm(sycl::queue queue);
        ~ViewportPathFilm();
        ViewportPathFilm(const ViewportPathFilm&) = delete;
        ViewportPathFilm& operator=(const ViewportPathFilm&) = delete;

        void resize(uint32_t width, uint32_t height);
        void accumulate(const Pale::float4* sample, uint32_t previousSpp, uint32_t batchSpp,
                        int subpixel, int subpixels);
        std::vector<float> readRaw();

        void prepareDenoiser(int subpixels);
        void releaseDenoiser();
        Pale::DenoiseGuides* guideTarget(int subpixels);
        void accumulateGuides(int subpixel, int subpixels);
        std::vector<float> denoise();
        const char* backend() const;

    private:
        struct OidnState;
        sycl::queue queue_;
        std::unique_ptr<OidnState> oidn_;
        Pale::float4* mean_ = nullptr;
        uint32_t width_ = 0, height_ = 0;
        std::vector<float> download(const Pale::float4* pixels);
    };

    inline bool viewportDenoiseDue(uint32_t samples, uint32_t target, uint32_t start,
                                   uint32_t filteredSamples, std::chrono::steady_clock::duration sinceFilter) {
        if (samples == 0 || samples == filteredSamples) return false;
        if (samples >= target) return true;
        return samples >= start && (filteredSamples == 0 || sinceFilter >= std::chrono::milliseconds(250));
    }
}
