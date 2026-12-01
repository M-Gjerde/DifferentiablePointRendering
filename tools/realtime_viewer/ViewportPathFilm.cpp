#include "ViewportPathFilm.h"
#include <stdexcept>

#ifdef PALE_VIEWER_OIDN
#include <OpenImageDenoise/oidn.hpp>
#endif

namespace viewer {
    struct ViewportPathFilm::OidnState {
#ifdef PALE_VIEWER_OIDN
        oidn::DeviceRef device;
        oidn::BufferRef guides, subpixelGuides, output;
        oidn::FilterRef filter; // Destroy the filter before its bound buffers.
        const char* backend = nullptr;

        void check() {
            const char* message = nullptr;
            const auto error = device ? device.getError(message) : oidn::getError(message);
            if (error != oidn::Error::None)
                throw std::runtime_error(std::string("OIDN: ") + (message ? message : "device error"));
        }
#endif
    };

    ViewportPathFilm::ViewportPathFilm(sycl::queue queue) : queue_(std::move(queue)) {}

    ViewportPathFilm::~ViewportPathFilm() {
        queue_.wait();
        oidn_.reset();
        if (mean_) sycl::free(mean_, queue_);
    }

    void ViewportPathFilm::resize(uint32_t width, uint32_t height) {
        if (width_ == width && height_ == height && mean_) return;
        if (!width || !height) throw std::invalid_argument("Empty viewport path film");
        queue_.wait_and_throw();
        oidn_.reset();
        if (mean_) sycl::free(mean_, queue_);
        mean_ = nullptr;
        mean_ = sycl::malloc_device<Pale::float4>(size_t(width) * height, queue_);
        if (!mean_) throw std::bad_alloc();
        width_ = width;
        height_ = height;
    }

    void ViewportPathFilm::accumulate(const Pale::float4* sample, uint32_t previousSpp, uint32_t batchSpp,
                                      int subpixel, int subpixels) {
        auto* mean = mean_;
        const bool first = previousSpp == 0 && subpixel == 0;
        // Each subpixel contributes batchSpp independent paths. The old mean already
        // represents previousSpp paths at every subpixel of the same AA grid.
        const float weight = float(batchSpp) / (float(previousSpp) * subpixels + float(batchSpp) * (subpixel + 1));
        queue_.parallel_for(sycl::range<1>(size_t(width_) * height_), [=](sycl::id<1> i) {
            // Coverage is deterministic across path batches. Use the same subpixel sum
            // as a raw capture, including at the half-alpha PNG rounding boundary.
            const float coverage = subpixel == 0 ? sample[i].w() : mean[i].w() + sample[i].w();
            mean[i].v = first ? sample[i].v : mean[i].v + weight * (sample[i].v - mean[i].v);
            mean[i].w() = subpixel + 1 == subpixels ? coverage / subpixels : coverage;
        });
    }

    std::vector<float> ViewportPathFilm::download(const Pale::float4* pixels) {
        std::vector<float> host(size_t(width_) * height_ * 4);
        queue_.memcpy(host.data(), pixels, host.size() * sizeof(float)).wait_and_throw();
        return host;
    }

    std::vector<float> ViewportPathFilm::readRaw() { return download(mean_); }

    void ViewportPathFilm::releaseDenoiser() {
        if (oidn_) {
            queue_.wait();
            oidn_.reset();
        }
    }

    void ViewportPathFilm::prepareDenoiser(int subpixels) {
#ifdef PALE_VIEWER_OIDN
        const size_t count = size_t(width_) * height_;
        if (!oidn_) {
            auto state = std::make_unique<OidnState>();
            const auto device = queue_.get_device();
            const int ordinal = device.AdaptiveCpp_device_id().get_id();
            // AdaptiveCpp's in-order executor owns this native stream for the lifetime
            // of our queue. With no dedicated executor we synchronize at the API boundary.
            auto* executor = queue_.AdaptiveCpp_inorder_executor();
            void* stream = executor ? executor->get_queue()->get_native_type() : nullptr;
            if (device.get_backend() == sycl::backend::cuda && oidn::isCUDADeviceSupported(ordinal)) {
                state->device = oidn::newCUDADevice(ordinal, static_cast<cudaStream_t>(stream));
                state->backend = "CUDA";
            } else if (device.get_backend() == sycl::backend::hip && oidn::isHIPDeviceSupported(ordinal)) {
                state->device = oidn::newHIPDevice(ordinal, static_cast<hipStream_t>(stream));
                state->backend = "HIP";
            } else {
                throw std::runtime_error("OIDN GPU denoising is unavailable on " + device.get_info<sycl::info::device::name>());
            }
            state->check();
            if (!state->device) throw std::runtime_error("OIDN could not create the GPU device");
            state->device.commit();
            state->check();
            state->guides = state->device.newBuffer(count * sizeof(Pale::DenoiseGuides), oidn::Storage::Device);
            state->output = state->device.newBuffer(count * sizeof(Pale::float4), oidn::Storage::Device);
            state->filter = state->device.newFilter("RT");
            state->check();
            auto& filter = state->filter;
            filter.setImage("color", mean_, oidn::Format::Float3, width_, height_, 0, sizeof(Pale::float4));
            filter.setImage("output", state->output, oidn::Format::Float3, width_, height_, 0, sizeof(Pale::float4));
            filter.setImage("albedo", state->guides, oidn::Format::Float3, width_, height_,
                            offsetof(Pale::DenoiseGuides, albedo), sizeof(Pale::DenoiseGuides));
            filter.setImage("normal", state->guides, oidn::Format::Float3, width_, height_,
                            offsetof(Pale::DenoiseGuides, normal), sizeof(Pale::DenoiseGuides));
            filter.set("hdr", true);
            filter.set("cleanAux", true);
            filter.set("quality", oidn::Quality::Balanced);
            filter.commit();
            state->check();
            oidn_ = std::move(state);
        }
        if (subpixels > 1 && !oidn_->subpixelGuides) {
            oidn_->subpixelGuides = oidn_->device.newBuffer(count * sizeof(Pale::DenoiseGuides), oidn::Storage::Device);
            oidn_->check();
        }
#else
        throw std::runtime_error("This viewer was built without Open Image Denoise");
#endif
    }

    Pale::DenoiseGuides* ViewportPathFilm::guideTarget(int subpixels) {
#ifdef PALE_VIEWER_OIDN
        auto& buffer = subpixels > 1 ? oidn_->subpixelGuides : oidn_->guides;
        return static_cast<Pale::DenoiseGuides*>(buffer.getData());
#else
        return nullptr;
#endif
    }

    void ViewportPathFilm::accumulateGuides(int subpixel, int subpixels) {
        if (subpixels == 1) return;
        auto* mean = guideTarget(1);
        const auto* sample = guideTarget(subpixels);
        const float weight = 1.f / (subpixel + 1);
        queue_.parallel_for(sycl::range<1>(size_t(width_) * height_), [=](sycl::id<1> i) {
            if (subpixel == 0) mean[i] = sample[i];
            else {
                mean[i].albedo.v += weight * (sample[i].albedo.v - mean[i].albedo.v);
                mean[i].normal.v += weight * (sample[i].normal.v - mean[i].normal.v);
            }
        });
    }

    std::vector<float> ViewportPathFilm::denoise() {
#ifdef PALE_VIEWER_OIDN
        queue_.wait_and_throw();
        oidn_->filter.execute();
        oidn_->check();
        auto* pixels = static_cast<Pale::float4*>(oidn_->output.getData());
        const auto* guides = guideTarget(1);
        const auto* raw = mean_;
        queue_.parallel_for(sycl::range<1>(size_t(width_) * height_), [=](sycl::id<1> i) {
            const auto source = raw[i];
            // Keep physical coverage. Convolution can spread radiance onto empty rays.
            if (source.w() == 0.f && source.x() == 0.f && source.y() == 0.f && source.z() == 0.f)
                pixels[i] = Pale::float4{0.f};
            else {
                // Retain the source radiance of directly visible lights, weighted at their edges.
                const float emitter = sycl::clamp(guides[i].albedo.w(), 0.f, 1.f);
                if (emitter > 0.f) {
                    for (int c = 0; c < 3; ++c)
                        pixels[i][c] = (1.f - emitter) * pixels[i][c] + emitter * source[c];
                }
                pixels[i].w() = source.w();
            }
        });
        return download(pixels);
#else
        throw std::runtime_error("This viewer was built without Open Image Denoise");
#endif
    }

    const char* ViewportPathFilm::backend() const {
#ifdef PALE_VIEWER_OIDN
        if (oidn_) return oidn_->backend;
#endif
        return "Unavailable";
    }
}
