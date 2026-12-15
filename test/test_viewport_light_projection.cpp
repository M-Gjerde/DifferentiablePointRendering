#include "tools/realtime_viewer/ViewportPicking.h"
#include "tools/realtime_viewer/ViewportGrid.h"
#include <glm/ext/matrix_transform.hpp>
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    Pale::CameraGPU camera{};
    camera.width = 800; camera.height = 400;
    camera.fx = 600; camera.fy = 500; camera.cx = 350; camera.cy = 180;
    camera.fovy = 60;
    const auto pose = glm::translate(glm::mat4(1), glm::vec3(2, 3, 4)) *
        glm::rotate(glm::mat4(1), 0.7f, glm::vec3(0, 1, 0));
    camera.invView = Pale::glm2sycl(pose);
    camera.view = Pale::glm2sycl(glm::inverse(pose));
    const glm::vec2 imageMin(100, 50), imageSize(400, 200);
    for (bool intrinsics : {false, true}) {
        camera.hasPinholeIntrinsics = intrinsics;
        const float focal=.5f*camera.height/std::tan(.5f*glm::radians(camera.fovy));
        const viewer::GridProjection grid{pose,intrinsics?camera.fx:focal,intrinsics?camera.fy:focal,
            intrinsics?camera.cx:.5f*camera.width,intrinsics?camera.cy:.5f*camera.height};
        // A point on the renderer's ray must project back to that displayed pixel.
        for (glm::vec2 pixel : {glm::vec2(40, 20), glm::vec2(400, 200), glm::vec2(720, 340)}) {
            const auto ray = Pale::makePrimaryRayFromPixelJitteredFov(camera, pixel.x, pixel.y, 0, 0);
            assert(glm::length(glm::normalize(viewer::gridRayDirection(grid,pixel.x,pixel.y))-
                Pale::sycl2glm(ray.direction))<1e-6f);
            const auto point = Pale::sycl2glm(ray.origin) + 7.0f * Pale::sycl2glm(ray.direction);
            const auto screen = viewer::projectViewportPoint(camera, point, imageMin, imageSize);
            assert(screen);
            assert(glm::length(*screen - (imageMin + pixel * imageSize / glm::vec2(800, 400))) < .001f);
        }
    }
    const auto world = [&](glm::vec3 p) { return glm::vec3(pose * glm::vec4(p, 1)); };
    assert(!viewer::projectViewportPoint(camera, world({0, 0, 1}), imageMin, imageSize));
    assert(!viewer::projectViewportPoint(camera, world({0, 0, 0}), imageMin, imageSize));
    assert(!viewer::projectViewportPoint(camera, world({100, 0, -1}), imageMin, imageSize));
    assert(!viewer::projectViewportPoint(camera, world({0, 0, -1}), imageMin, {0, 200}));
    assert(!viewer::projectViewportPoint(camera, {std::numeric_limits<float>::quiet_NaN(), 0, 0}, imageMin, imageSize));
    camera.width = 0;
    assert(!viewer::projectViewportPoint(camera, world({0, 0, -1}), imageMin, imageSize));
    std::cout << "Viewport light projection regressions passed\n";
}
