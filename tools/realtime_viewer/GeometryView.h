#pragma once

namespace viewer {
    // Interactive scenes use Combined. Headless comparisons can isolate
    // either set of receivers while keeping the scene's emitters.
    enum class GeometryView { Combined, Surfels, Mesh };
}
