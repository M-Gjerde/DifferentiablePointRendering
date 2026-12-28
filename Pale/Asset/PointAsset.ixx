module;
#include <cstdint>
#include <set>
#include <string>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/gtc/quaternion.hpp>

#include "glm/fwd.hpp"


export module Pale.Assets:Point;


import Pale.Assets.Core;


export namespace Pale {


    struct SurfelGroup {
        std::string name;
        std::size_t first = 0, count = 0;
    };

    struct PointGeometry {
        std::vector<glm::vec3> positions{};
        std::vector<glm::quat> quat{};
        std::vector<glm::vec2> scales{};
        std::vector<glm::vec3> albedos{};
        std::vector<float>     roughnesses{};
        std::vector<float>     metalnesses{};
        std::vector<float>     transmissions{}, diffuseTransmissions{}, indicesOfRefraction{};
        std::vector<float>     opacities{};
        std::vector<float>     betas{};
        std::vector<float>     powers{}; // positive designates an emitter
        std::vector<glm::vec3> emission{}; // R, G, B spectral basis amplitudes
        std::vector<float> emissionConeDegrees{}; // Full angle; omitted values emit over 180 degrees.
        std::set<std::size_t> areaNormalizedEmitters{}; // Preserve flux when resizing these surfels in the editor.
        std::vector<SurfelGroup> groups{}; // Named ranges in original PLY vertex order.
        // 0=initial/unknown, 1=clone, 2=position-gradient split.
        // This is diagnostic metadata; rendering does not use it.
        std::vector<std::uint8_t> densificationOrigins{};
        // Number of optimization iterations since this primitive was created
        // or last split. Diagnostic metadata only.
        std::vector<std::uint32_t> primitiveAges{};
        // Exact optimizer position-densification statistics at snapshot time.
        // These are diagnostic metadata and are not consumed by rendering.
        std::vector<float> densificationPositionSignals{};
        std::vector<std::uint32_t> densificationPositionSampleCounts{};
        std::vector<float> densificationPositionThresholds{};
        // Viewport visibility in source vertex order. Missing entries are visible.
        std::vector<std::uint8_t> hidden{};
    };


    struct PointAsset : IAsset {
        std::vector<PointGeometry> points{};
    };


} // namespace Pale
