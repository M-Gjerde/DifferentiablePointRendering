#pragma once

#include "Renderer/RenderPackage.h"
#include <OpenImageDenoise/oidn.hpp>
#include <stdexcept>
#include <string>

namespace Pale {
    // One color-only HDR filter per renderer, shared by its training cameras.
    // The target, coverage and camera cotangent never enter OIDN.
    class TrainingDenoiser {
    public:
        explicit TrainingDenoiser(const sycl::device& renderer) {
            const int ordinal = renderer.AdaptiveCpp_device_id().get_id();
            if (renderer.get_backend() == sycl::backend::cuda && oidn::isCUDADeviceSupported(ordinal))
                device_ = oidn::newCUDADevice(ordinal, nullptr);
            else if (renderer.get_backend() == sycl::backend::hip && oidn::isHIPDeviceSupported(ordinal))
                device_ = oidn::newHIPDevice(ordinal, nullptr);
            else if (renderer.is_cpu())
                device_ = oidn::newDevice(oidn::DeviceType::CPU);
            else
                throw std::runtime_error("Training OIDN is unavailable on " +
                    renderer.get_info<sycl::info::device::name>() +
                    ". Disable denoising with --no-denoise-forward --no-denoise-adjoint-source --no-save-snapshot-rgb-denoised.");
            check();
            device_.commit();
            check();
            filter_ = device_.newFilter("RT");
            check();
            filter_.set("hdr", true);
            filter_.set("quality", oidn::Quality::High);
        }

        const float* predict(sycl::queue& queue, const SensorGPU& sensor) {
            // OIDN uses its own stream. Finish the render and any previous
            // loss kernel reading our output before rebinding or reusing it.
            queue.wait_and_throw();
            bind(sensor.width, sensor.height, sensor.framebuffer);
            filter_.execute(); // Blocking. The next SYCL kernel can read the RGB directly.
            check();
            return static_cast<const float*>(output_.getData());
        }

        // Initial/final reports and snapshots start with packed host RGB.
        void predictHost(size_t width, size_t height, const float* input, float* result) {
            bind(width, height, nullptr);
            const size_t bytes = width * height * 3 * sizeof(float);
            output_.write(0, bytes, input);
            filter_.execute();
            output_.read(0, bytes, result);
            check();
        }

    private:
        void check() {
            const char* message = nullptr;
            if (device_.getError(message) != oidn::Error::None)
                throw std::runtime_error(std::string("Training OIDN: ") + (message ? message : "device error"));
        }

        void bind(size_t width, size_t height, float4* framebuffer) {
            if (width == width_ && height == height_ && framebuffer == framebuffer_) return;
            const bool resize = width != width_ || height != height_;
            width_ = 0; // A failed commit must not leave a valid-looking cache entry.
            if (resize) {
                output_ = device_.newBuffer(width * height * 3 * sizeof(float), oidn::Storage::Device);
                check();
                filter_.setImage("output", output_, oidn::Format::Float3, width, height);
            }
            if (framebuffer)
                filter_.setImage("color", framebuffer, oidn::Format::Float3, width, height, 0, sizeof(float4));
            else
                filter_.setImage("color", output_, oidn::Format::Float3, width, height);
            filter_.commit();
            check();
            width_ = width;
            height_ = height;
            framebuffer_ = framebuffer;
        }

        oidn::DeviceRef device_;
        oidn::BufferRef output_;
        oidn::FilterRef filter_;
        size_t width_ = 0, height_ = 0;
        float4* framebuffer_ = nullptr;
    };
}
