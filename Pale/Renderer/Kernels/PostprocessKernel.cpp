//
// Created by magnus on 11/21/25.
//

#include "Renderer/Kernels/PostprocessKernel.h"

#include "KernelHelpers.h"
#include "Core/ScopedTimer.h"

namespace Pale {

    void launchPostProcessKernel(RenderPackage& pkg) {
        auto& queue = pkg.queue;
        auto sensor = pkg.sensors;
        for (size_t cameraIndex = 0; cameraIndex < pkg.numSensors; ++cameraIndex) {
            SensorGPU sensor = pkg.sensors[cameraIndex];
            const uint32_t imageWidth = sensor.camera.width;
            const uint32_t imageHeight = sensor.camera.height;
            const uint32_t raysPerSet = imageWidth * imageHeight;


            sycl::event postprocessEvent = queue.submit([=](sycl::handler& commandGroupHandler) {
                const float exposureCorrection = sensor.exposureCorrection;
                const float gammaCorrection = sensor.gammaCorrection;
                const float inverseGamma =
                    (gammaCorrection > 0.0f) ? (1.0f / gammaCorrection) : 1.0f;
                const bool useSrgbEncoding = sensor.useSrgbEncoding;

                commandGroupHandler.parallel_for<class PostProcessKernelTag>(
                    sycl::range<1>(raysPerSet),
                    // ReSharper disable once CppDFAUnusedValue
                    [=](sycl::id<1> globalId) {
                        const uint32_t globalRayIndex = static_cast<uint32_t>(globalId[0]);

                        // Map to pixel (linear index; X/Y only needed if you want them)
                        const uint32_t linearIndex = globalRayIndex;

                        // ------------------------------------------------------------
                        // 2. Compute flipped Y coordinate for LDR output
                        // ------------------------------------------------------------
                        //const uint32_t linearIndexFlipped = flippedYLinearIndex(linearIndex, sensor.width, sensor.height);


                        // Read HDR color
                        const uint32_t pixelIndex = linearIndex;
                        const float4 hdrRgba = sensor.framebuffer[pixelIndex];

                        float alphaLinear = sycl::clamp(hdrRgba.w(), 0.0f, 1.0f);
                        const float inverseAlpha = alphaLinear > 1.0e-6f ? 1.0f / alphaLinear : 0.0f;
                        float redLinear = hdrRgba.x();
                        float greenLinear = hdrRgba.y();
                        float blueLinear = hdrRgba.z();

                        // Apply exposure
                        redLinear *= exposureCorrection;
                        greenLinear *= exposureCorrection;
                        blueLinear *= exposureCorrection;

                        // Clamp to [0, +inf) before gamma
                        redLinear = sycl::fmax(redLinear, 0.0f);
                        greenLinear = sycl::fmax(greenLinear, 0.0f);
                        blueLinear = sycl::fmax(blueLinear, 0.0f);

                        // Convert linear renderer output to display space. Exact
                        // IEC 61966-2-1 sRGB is the default; the legacy power
                        // gamma remains available as an explicit viewer opt-out.
                        auto encodeDisplayChannel = [=](float linearValue) -> float {
                            if (!useSrgbEncoding) {
                                return sycl::pow(linearValue, inverseGamma);
                            }
                            if (linearValue <= 0.0031308f) {
                                return 12.92f * linearValue;
                            }
                            return 1.055f * sycl::pow(linearValue, 1.0f / 2.4f) - 0.055f;
                        };
                        redLinear = encodeDisplayChannel(redLinear);
                        greenLinear = encodeDisplayChannel(greenLinear);
                        blueLinear = encodeDisplayChannel(blueLinear);

                        // Clamp to [0,1] before quantization
                        redLinear = sycl::clamp(redLinear, 0.0f, 1.0f);
                        greenLinear = sycl::clamp(greenLinear, 0.0f, 1.0f);
                        blueLinear = sycl::clamp(blueLinear, 0.0f, 1.0f);

                        auto convertChannelToUint8 = [](float channelValue) -> unsigned char {
                            // scale to [0,255] with simple rounding
                            const float scaledValue =
                                sycl::clamp(channelValue * 255.0f + 0.5f, 0.0f, 255.0f);
                            return static_cast<unsigned char>(scaledValue);
                        };

                        const unsigned char redU8 = convertChannelToUint8(redLinear);
                        const unsigned char greenU8 = convertChannelToUint8(greenLinear);
                        const unsigned char blueU8 = convertChannelToUint8(blueLinear);
                        const unsigned char alphaU8 = convertChannelToUint8(alphaLinear);

                        sycl::uchar4 outputPixel(
                            redU8,
                            greenU8,
                            blueU8,
                            alphaU8
                        );

                        // 4 floats per pixel, packed RGBA
                        const uint32_t ldrBase = linearIndex * 4u;
                        sensor.ldrFramebuffer[ldrBase + 0u] = redLinear;
                        sensor.ldrFramebuffer[ldrBase + 1u] = greenLinear;
                        sensor.ldrFramebuffer[ldrBase + 2u] = blueLinear;
                        sensor.ldrFramebuffer[ldrBase + 3u] = alphaLinear;


                        sensor.outputFramebuffer[linearIndex] = outputPixel;
                    }
                );
            });
            // All captured sensor data are values; device buffers outlive this
            // submission and the renderer waits before exposing host results.
            if (ScopedTimerDetail::isProfilingEnabled() ||
                ScopedTimerDetail::isLogLevelEnabled(spdlog::level::debug)) {
                postprocessEvent.wait();
            }
        }
    }
}
