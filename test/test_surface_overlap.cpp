// Run: c++ -std=c++20 -I Pale -I vendor/glm test/test_surface_overlap.cpp -o /tmp/test_surface_overlap && /tmp/test_surface_overlap
#include "Renderer/SurfaceOverlap.h"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace Pale;

static SurfaceFootprint plane(float z) {
    return {{0, 0, z}, {2, 0, 0}, {0, 2, 0}};
}

static void expectCenters(const std::vector<SurfaceOverlapScore>& scores, float members) {
    for (const auto& score : scores) {
        assert(std::abs(score.centerMembers - members) < 1e-5f);
        assert(score.observations == 64);
    }
}

int main() {
    SurfaceOverlapSettings settings;
    assert(settings.normalDistance);
    settings.depthTolerance = 0.05f;
    const std::vector<SurfaceFootprint> stack{plane(0), plane(0.04f)};
    // Both the front and rear anchor see their neighbor, from either side.
    // At grazing incidence the normal gap fits h but the ray gap does not.
    for (float cameraZ : {-1.0f, 1.0f}) {
        const std::vector<SurfaceOverlapView> views{{{10, 0, cameraZ}}};
        settings.normalDistance = true;
        expectCenters(SurfaceOverlap(stack, settings).evaluate(views), 2);
        settings.normalDistance = false;
        expectCenters(SurfaceOverlap(stack, settings).evaluate(views), 1);
    }
    // Head-on, both distance modes agree.
    for (bool normalDistance : {false, true}) {
        settings.normalDistance = normalDistance;
        expectCenters(SurfaceOverlap(stack, settings).evaluate({{{0, 0, 1}}}), 2);
    }
    // Very shallow rays must not inherit the renderer's 0.05 cosine clamp.
    settings.normalDistance = true;
    settings.depthTolerance = 0.005f;
    const std::vector<SurfaceOverlapView> grazing{{{100, 0, 1}}};
    expectCenters(SurfaceOverlap({plane(0), plane(0.004f)}, settings).evaluate(grazing), 2);
    expectCenters(SurfaceOverlap({plane(0), plane(0.006f)}, settings).evaluate(grazing), 1);
    // Footprint intersections and normal agreement still constrain membership.
    auto displaced = plane(0);
    displaced.center.x = 10;
    expectCenters(SurfaceOverlap({plane(0), displaced}, settings).evaluate({{{0, 0, 1}}}), 1);
    auto tilted = plane(0);
    tilted.v = {0, 1, std::sqrt(3.0f)};
    settings.normalCosine = 0.9f;
    expectCenters(SurfaceOverlap({plane(0), tilted}, settings).evaluate({{{0, 0, 1}}}), 1);
    settings.normalCosine = -1;
    expectCenters(SurfaceOverlap({plane(0), tilted}, settings).evaluate({{{0, 0, 1}}}), 2);
    // All three diagnostic metrics remain uncapped and include the anchor.
    for (bool normalDistance : {false, true}) {
        settings.normalDistance = normalDistance;
        const auto scores = SurfaceOverlap(std::vector<SurfaceFootprint>(10, plane(0)), settings)
            .evaluate({{{0, 0, 1}}});
        expectCenters(scores, 10);
        for (const auto& score : scores) {
            assert(score.meanMembers == 10);
            assert(score.crowdedPercent == 100);
        }
    }
    assert(std::isnan(SurfaceOverlap({plane(0)}, settings).evaluate({})[0].meanMembers));
    std::cout << "Surface overlap geometry checks passed\n";
}
