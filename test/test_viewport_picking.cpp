#include "tools/realtime_viewer/ViewportPicking.h"
#include "Renderer/Kernels/KernelHelpers.h"

#include <glm/ext/matrix_transform.hpp>
#include <cassert>
#include <iostream>
#include <limits>

void near(glm::vec3 actual, glm::vec3 expected) {
    assert(glm::length(actual - expected) < 1.0e-5f);
}

int main() {
    Pale::CameraGPU camera{};
    camera.width = 800; camera.height = 400;
    camera.fx = 600; camera.fy = 500; camera.cx = 350; camera.cy = 180;
    camera.hasPinholeIntrinsics = 1;
    const glm::mat4 worldFromCamera =
        glm::translate(glm::mat4{1.0f}, glm::vec3{2, 3, 4}) *
        glm::rotate(glm::mat4{1.0f}, 0.7f, glm::vec3{0, 1, 0});
    camera.invView = Pale::glm2sycl(worldFromCamera);
    camera.pos = Pale::float3{-100, -100, -100}; // Renderer uses invView, not pos.
    const glm::vec2 imageMin{100, 50}, imageSize{400, 200};

    // Compare rays with the actual renderer, including shifted principal point,
    // unequal focal lengths, a rotated camera, and a resized/offset viewport.
    for (bool intrinsics : {true, false}) {
        camera.hasPinholeIntrinsics = intrinsics;
        camera.fovy = 60;
        for (glm::vec2 uv : {glm::vec2{0.0f, 0.0f}, glm::vec2{0.5f, 0.5f},
                             glm::vec2{0.9f, 0.8f}, glm::vec2{0.2f, 0.7f}}) {
            const auto pick = viewer::makePickRay(camera, imageMin + uv * imageSize, imageMin, imageSize);
            assert(pick);
            const auto render = Pale::makePrimaryRayFromPixelJitteredFov(
                camera, uv.x * camera.width, uv.y * camera.height, 0, 0);
            near(pick->origin, Pale::sycl2glm(render.origin));
            near(pick->direction, glm::normalize(Pale::sycl2glm(render.direction)));
        }
    }
    camera.hasPinholeIntrinsics = 1;
    const auto principal = viewer::makePickRay(
        camera, imageMin + imageSize * glm::vec2{camera.cx / camera.width, camera.cy / camera.height},
        imageMin, imageSize);
    assert(principal);
    near(principal->origin, {2, 3, 4});
    near(principal->direction, glm::vec3(worldFromCamera * glm::vec4{0, 0, -1, 0}));

    const glm::vec2 center = imageMin + imageSize * 0.5f;
    camera.primaryNearClip = 4.5f;
    const auto clipped = viewer::makePickRay(camera, center, imageMin, imageSize);
    const auto trace = Pale::makePrimaryRayFromPixelJitteredFov(camera, 400, 200, 0, 0);
    assert(clipped && trace.minimumT > camera.primaryNearClip);
    near(Pale::sycl2glm(trace.origin), {2, 3, 4});
    const auto cameraSpaceStart = glm::inverse(worldFromCamera) * glm::vec4(clipped->origin, 1);
    assert(std::abs(cameraSpaceStart.z + camera.primaryNearClip) < 1.0e-5f);
    camera.primaryNearClip = 0.0f;

    assert(!viewer::makePickRay(camera, imageMin - glm::vec2{1, 0}, imageMin, imageSize));
    assert(!viewer::makePickRay(camera, imageMin + imageSize, imageMin, imageSize));
    assert(!viewer::makePickRay(camera, center, imageMin, {0, 200}));
    assert(!viewer::makePickRay(camera, center, imageMin, {-400, 200}));
    assert(!viewer::makePickRay(camera, {std::numeric_limits<float>::quiet_NaN(), 50}, imageMin, imageSize));
    auto invalid = camera;
    invalid.width = 0;
    assert(!viewer::makePickRay(invalid, center, imageMin, imageSize));
    invalid = camera;
    invalid.invView = Pale::glm2sycl(glm::mat4{0.0f});
    assert(!viewer::makePickRay(invalid, center, imageMin, imageSize));
    invalid = camera;
    invalid.fx = std::numeric_limits<float>::infinity();
    assert(!viewer::makePickRay(invalid, center, imageMin, imageSize));
    invalid = camera;
    invalid.hasPinholeIntrinsics = 0;
    invalid.fovy = 180;
    assert(!viewer::makePickRay(invalid, center, imageMin, imageSize));
    std::cout << "Viewport picking regressions passed\n";
}
