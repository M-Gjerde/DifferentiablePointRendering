// =====================================
// File: Pale.Assets.PLYPointLoader.ixx
// =====================================
module;

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/norm.hpp>
#include "tinyply.h"
#include "Renderer/OptimizationConstraints.h"
#include "Renderer/EmitterSpectrum.h"

export module Pale.Assets:PLYPointLoader;

import Pale.Assets.Core;
import :Point;
import Pale.Log;

namespace Pale::ply_detail {
    inline bool copyScalarsToFloatVector(const tinyply::PlyData &plyData, std::vector<float> &outFloats, std::size_t componentsPerItem) {
        const std::size_t elementCount = plyData.count;
        if (elementCount == 0 || componentsPerItem == 0) return false;
        outFloats.resize(elementCount * componentsPerItem);
        switch (plyData.t) {
            case tinyply::Type::FLOAT32: {
                const auto *src = reinterpret_cast<const float *>(plyData.buffer.get_const());
                std::memcpy(outFloats.data(), src, outFloats.size() * sizeof(float));
                return true;
            }
            case tinyply::Type::FLOAT64: {
                const auto *src = reinterpret_cast<const double *>(plyData.buffer.get_const());
                for (std::size_t i = 0; i < outFloats.size(); ++i) outFloats[i] = static_cast<float>(src[i]);
                return true;
            }
            default:
                Log::PA_ERROR("PLYPointLoader: unsupported scalar type {}. Expected float32/float64.", static_cast<int>(plyData.t));
                return false;
        }
    }

    inline std::unordered_set<std::string> collectVertexPropertyNames(const tinyply::PlyFile &plyFile) {
        std::unordered_set<std::string> names;
        for (const auto &element: plyFile.get_elements()) {
            if (element.name != "vertex") continue;
            for (const auto &prop: element.properties) names.insert(prop.name);
        }
        return names;
    }

    inline bool hasAll(const std::unordered_set<std::string> &properties, std::initializer_list<const char *> keys) {
        for (const char *key: keys) if (!properties.count(key)) return false;
        return true;
    }

    inline glm::quat normalizeQuaternionOrIdentity(glm::quat q) {
        const bool finite =
            std::isfinite(q.w) &&
            std::isfinite(q.x) &&
            std::isfinite(q.y) &&
            std::isfinite(q.z);

        const float lengthSquared =
            q.w * q.w +
            q.x * q.x +
            q.y * q.y +
            q.z * q.z;

        if (!finite || lengthSquared <= 1.0e-20f) {
            return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        }

        q *= 1.0f / std::sqrt(lengthSquared);

        if (q.w < 0.0f) {
            q.w = -q.w;
            q.x = -q.x;
            q.y = -q.y;
            q.z = -q.z;
        }

        return q;
    }
}

export namespace Pale {
    struct PLYPointLoader : IAssetLoader<PointAsset> {
        AssetPtr<PointAsset> load(const AssetHandle & /*id*/, const AssetMeta &meta) override {
            Log::PA_INFO("PLYPointLoader: loading '{}'", meta.path.string());
            std::ifstream inputFile(meta.path, std::ios::binary);
            if (!inputFile) {
                Log::PA_ERROR("PLYPointLoader: cannot open file '{}'", meta.path.string());
                return {};
            }
            tinyply::PlyFile plyFile;
            try { plyFile.parse_header(inputFile); } catch (const std::exception &e) {
                Log::PA_ERROR("PLYPointLoader: header parse failed: {}", e.what());
                return {};
            }

            const auto vertexProps = ply_detail::collectVertexPropertyNames(plyFile);
            const bool looksQuaternionSurfel = ply_detail::hasAll(vertexProps, {
                "x", "y", "z", "rot_w", "rot_x", "rot_y", "rot_z", "su", "sv", "albedo_r", "albedo_g", "albedo_b", "opacity", "beta"
            });
            const bool hasEmission = ply_detail::hasAll(vertexProps, {"emission_r", "emission_g", "emission_b"});
            if (!hasEmission && (vertexProps.contains("emission_r") || vertexProps.contains("emission_g") ||
                                 vertexProps.contains("emission_b") || !vertexProps.contains("power"))) {
                Log::PA_ERROR("Expected emission_r/g/b or legacy power in surfel PLY");
                return {};
            }
            const bool hasDensificationOrigin =
                vertexProps.contains("densification_origin");
            const bool hasPrimitiveAge = vertexProps.contains("primitive_age");
            const bool hasPositionDensificationSignal =
                vertexProps.contains("densification_position_signal");
            const bool hasPositionDensificationSampleCount =
                vertexProps.contains("densification_position_sample_count");
            const bool hasPositionDensificationThreshold =
                vertexProps.contains("densification_position_threshold");
            const bool hasPositionDensificationMetadata =
                hasPositionDensificationSignal &&
                hasPositionDensificationSampleCount &&
                hasPositionDensificationThreshold;
            if ((hasPositionDensificationSignal ||
                 hasPositionDensificationSampleCount ||
                 hasPositionDensificationThreshold) &&
                !hasPositionDensificationMetadata) {
                Log::PA_ERROR(
                    "PLYPointLoader: incomplete position densification metadata");
                return {};
            }
            if (!looksQuaternionSurfel) {
                Log::PA_ERROR("PLYPointLoader: unsupported vertex schema. Expected quaternion surfel format: x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b opacity beta plus emission or power.");
                return {};
            }

            std::shared_ptr<tinyply::PlyData> posData = plyFile.request_properties_from_element("vertex", {"x", "y", "z"});
            std::shared_ptr<tinyply::PlyData> rotData = plyFile.request_properties_from_element("vertex", {"rot_w", "rot_x", "rot_y", "rot_z"});
            std::shared_ptr<tinyply::PlyData> scaleData = plyFile.request_properties_from_element("vertex", {"su", "sv"});
            std::shared_ptr<tinyply::PlyData> colorData = plyFile.request_properties_from_element("vertex", {"albedo_r", "albedo_g", "albedo_b"});
            std::shared_ptr<tinyply::PlyData> opacityData = plyFile.request_properties_from_element("vertex", {"opacity"});
            std::shared_ptr<tinyply::PlyData> betaData = plyFile.request_properties_from_element("vertex", {"beta"});
            std::shared_ptr<tinyply::PlyData> powerData = vertexProps.contains("power")
                ? plyFile.request_properties_from_element("vertex", {"power"}) : nullptr;
            const auto emissionData = hasEmission ? plyFile.request_properties_from_element("vertex", {"emission_r", "emission_g", "emission_b"}) : nullptr;
            const auto roughnessData = vertexProps.contains("roughness")
                ? plyFile.request_properties_from_element("vertex", {"roughness"}) : nullptr;
            const auto metalnessData = vertexProps.contains("metalness")
                ? plyFile.request_properties_from_element("vertex", {"metalness"}) : nullptr;
            const auto optionalField = [&](const char* name) {
                return vertexProps.contains(name) ? plyFile.request_properties_from_element("vertex", {name}) : nullptr;
            };
            const auto transmissionData = optionalField("transmission");
            const auto diffuseTransmissionData = optionalField("diffuse_transmission");
            const auto iorData = optionalField("ior");
            const auto emissionConeData = optionalField("emission_cone_deg");
            std::shared_ptr<tinyply::PlyData> densificationOriginData;
            std::shared_ptr<tinyply::PlyData> primitiveAgeData;
            std::shared_ptr<tinyply::PlyData> positionDensificationSignalData;
            std::shared_ptr<tinyply::PlyData> positionDensificationSampleCountData;
            std::shared_ptr<tinyply::PlyData> positionDensificationThresholdData;
            if (hasDensificationOrigin) {
                densificationOriginData =
                    plyFile.request_properties_from_element("vertex", {"densification_origin"});
            }
            if (hasPrimitiveAge) {
                primitiveAgeData =
                    plyFile.request_properties_from_element("vertex", {"primitive_age"});
            }
            if (hasPositionDensificationMetadata) {
                positionDensificationSignalData = plyFile.request_properties_from_element(
                    "vertex", {"densification_position_signal"});
                positionDensificationSampleCountData = plyFile.request_properties_from_element(
                    "vertex", {"densification_position_sample_count"});
                positionDensificationThresholdData = plyFile.request_properties_from_element(
                    "vertex", {"densification_position_threshold"});
            }

            try { plyFile.read(inputFile); } catch (const std::exception &e) {
                Log::PA_ERROR("PLYPointLoader: read failed: {}", e.what());
                return {};
            }
            // tinyply can leave the stream in a failed state without throwing.
            if (inputFile.fail()) {
                Log::PA_ERROR("PLYPointLoader: truncated or invalid data in '{}'", meta.path.string());
                return {};
            }

            const std::size_t vertexCount = posData ? posData->count : 0;
            if (posData && vertexCount == 0) {
                auto empty = std::make_shared<PointAsset>();
                empty->points.emplace_back();
                return empty;
            }
            auto sameCount = [&](const char *name, const std::shared_ptr<tinyply::PlyData> &data) -> bool {
                if (!data || data->count != vertexCount) {
                    Log::PA_ERROR("PLYPointLoader: '{}' count mismatch. expected {}, got {}", name, vertexCount, data ? data->count : 0);
                    return false;
                }
                return true;
            };
            if (!(sameCount("rot_*", rotData) && sameCount("su,sv", scaleData) && sameCount("albedo_*", colorData) && sameCount("opacity", opacityData) && sameCount("beta", betaData) && (!powerData || sameCount("power", powerData)))) return {};
            if (hasDensificationOrigin && !sameCount("densification_origin", densificationOriginData)) return {};
            if (hasPrimitiveAge && !sameCount("primitive_age", primitiveAgeData)) return {};
            if (hasPositionDensificationMetadata &&
                !(sameCount("densification_position_signal", positionDensificationSignalData) &&
                  sameCount("densification_position_sample_count", positionDensificationSampleCountData) &&
                  sameCount("densification_position_threshold", positionDensificationThresholdData))) return {};

            std::vector<float> posFloats, rotFloats, scaleFloats, colorFloats, opacityFloats,
                betaFloats, powerFloats, densificationOriginFloats,
                primitiveAgeFloats, positionDensificationSignalFloats,
                positionDensificationSampleCountFloats, positionDensificationThresholdFloats;
            bool ok = true;
            std::vector<float> roughnessFloats, metalnessFloats;
            if (roughnessData) {
                ok &= sameCount("roughness", roughnessData) &&
                    ply_detail::copyScalarsToFloatVector(*roughnessData, roughnessFloats, 1);
            }
            if (metalnessData) {
                ok &= sameCount("metalness", metalnessData) &&
                    ply_detail::copyScalarsToFloatVector(*metalnessData, metalnessFloats, 1);
            }
            ok &= ply_detail::copyScalarsToFloatVector(*posData, posFloats, 3);
            ok &= ply_detail::copyScalarsToFloatVector(*rotData, rotFloats, 4);
            ok &= ply_detail::copyScalarsToFloatVector(*scaleData, scaleFloats, 2);
            ok &= ply_detail::copyScalarsToFloatVector(*colorData, colorFloats, 3);
            ok &= ply_detail::copyScalarsToFloatVector(*opacityData, opacityFloats, 1);
            ok &= ply_detail::copyScalarsToFloatVector(*betaData, betaFloats, 1);
            powerFloats.assign(vertexCount, 0.0f);
            if (powerData) ok &= ply_detail::copyScalarsToFloatVector(*powerData, powerFloats, 1);
            std::vector<float> amplitudes;
            if (emissionData) ok &= sameCount("emission", emissionData) &&
                ply_detail::copyScalarsToFloatVector(*emissionData, amplitudes, 3);
            if (hasDensificationOrigin) {
                ok &= ply_detail::copyScalarsToFloatVector(
                    *densificationOriginData, densificationOriginFloats, 1);
            }
            if (hasPrimitiveAge) {
                ok &= ply_detail::copyScalarsToFloatVector(
                    *primitiveAgeData, primitiveAgeFloats, 1);
            }
            if (hasPositionDensificationMetadata) {
                ok &= ply_detail::copyScalarsToFloatVector(
                    *positionDensificationSignalData, positionDensificationSignalFloats, 1);
                ok &= ply_detail::copyScalarsToFloatVector(
                    *positionDensificationSampleCountData,
                    positionDensificationSampleCountFloats,
                    1);
                ok &= ply_detail::copyScalarsToFloatVector(
                    *positionDensificationThresholdData,
                    positionDensificationThresholdFloats,
                    1);
            }
            if (!ok) {
                Log::PA_ERROR("PLYPointLoader: failed to unpack quaternion surfel streams");
                return {};
            }

            // Some older point lights were position-only placeholders with zero
            // radii, opacity and quaternion. Give only those a finite footprint.
            glm::vec3 lower(std::numeric_limits<float>::max()), upper(-std::numeric_limits<float>::max());
            bool hasReceiver = false;
            if (!hasEmission) {
                for (std::size_t i = 0; i < vertexCount; ++i) {
                    if (powerFloats[i] > 0) continue;
                    const glm::vec3 p(posFloats[3*i], posFloats[3*i+1], posFloats[3*i+2]);
                    lower = glm::min(lower,p);
                    upper = glm::max(upper,p);
                    hasReceiver = true;
                }
            }
            const glm::vec3 target = hasReceiver ? .5f*(lower+upper) : glm::vec3(0.f);
            std::size_t inferredFootprints = 0;
            auto pointAsset = std::make_shared<PointAsset>();
            pointAsset->points.emplace_back();
            PointGeometry &geometry = pointAsset->points.back();
            for (const auto& comment : plyFile.get_comments()) {
                if (comment.starts_with("normalize_emitter_area ")) {
                    std::istringstream input(comment.substr(sizeof("normalize_emitter_area ") - 1));
                    std::size_t index;
                    if (input >> index && index < vertexCount) geometry.areaNormalizedEmitters.insert(index);
                    continue;
                }
                if (!comment.starts_with("group ")) continue;
                std::istringstream input(comment.substr(6));
                SurfelGroup group;
                if (!(input >> group.first >> group.count) || group.count == 0 ||
                    group.first > vertexCount || group.count > vertexCount - group.first) continue;
                std::getline(input >> std::ws, group.name);
                if (!group.name.empty()) geometry.groups.push_back(std::move(group));
            }
            geometry.positions.resize(vertexCount);
            geometry.quat.resize(vertexCount);
            geometry.scales.resize(vertexCount);
            geometry.albedos.resize(vertexCount);
            geometry.roughnesses = std::move(roughnessFloats);
            geometry.roughnesses.resize(vertexCount, kDefaultSurfelRoughness);
            geometry.metalnesses = std::move(metalnessFloats);
            geometry.metalnesses.resize(vertexCount, kDefaultSurfelMetalness);
            const auto loadMaterialField = [&](const auto& data, std::vector<float>& values, float lo, float hi, float fallback) {
                if (!data) return true;
                if (data->count != vertexCount || !ply_detail::copyScalarsToFloatVector(*data, values, 1)) return false;
                for (auto& value : values) value = std::isfinite(value) ? std::clamp(value, lo, hi) : fallback;
                return true;
            };
            if (!loadMaterialField(transmissionData, geometry.transmissions, 0.f, 1.f, 0.f) ||
                !loadMaterialField(diffuseTransmissionData, geometry.diffuseTransmissions, 0.f, 1.f, 0.f) ||
                !loadMaterialField(iorData, geometry.indicesOfRefraction, 1.f, 4.f, 1.5f) ||
                !loadMaterialField(emissionConeData, geometry.emissionConeDegrees, 0.f, 180.f, 180.f)) return {};
            geometry.opacities.resize(vertexCount);
            geometry.betas.resize(vertexCount);
            geometry.powers.resize(vertexCount);
            geometry.emission.resize(vertexCount);
            geometry.densificationOrigins.resize(vertexCount, 0u);
            if (hasPrimitiveAge) {
                geometry.primitiveAges.resize(vertexCount, 0u);
            }
            if (hasPositionDensificationMetadata) {
                geometry.densificationPositionSignals.resize(vertexCount, 0.0f);
                geometry.densificationPositionSampleCounts.resize(vertexCount, 0u);
                geometry.densificationPositionThresholds.resize(vertexCount, 0.0f);
            }

            for (std::size_t i = 0; i < vertexCount; ++i) {
                const std::size_t i2 = i * 2, i3 = i * 3, i4 = i * 4;
                geometry.positions[i] = glm::vec3(posFloats[i3 + 0], posFloats[i3 + 1], posFloats[i3 + 2]);
                geometry.quat[i] = ply_detail::normalizeQuaternionOrIdentity(glm::quat(rotFloats[i4 + 0], rotFloats[i4 + 1], rotFloats[i4 + 2], rotFloats[i4 + 3]));
                geometry.scales[i] = glm::vec2(scaleFloats[i2 + 0], scaleFloats[i2 + 1]);
                geometry.albedos[i] = glm::clamp(glm::vec3(colorFloats[i3 + 0], colorFloats[i3 + 1], colorFloats[i3 + 2]), 0.0f, 1.0f);
                float& roughness = geometry.roughnesses[i];
                roughness = std::isfinite(roughness)
                    ? std::clamp(roughness, 0.0f, 1.0f) : kDefaultSurfelRoughness;
                float& metalness = geometry.metalnesses[i];
                metalness = std::isfinite(metalness)
                    ? std::clamp(metalness, 0.0f, 1.0f) : kDefaultSurfelMetalness;
                geometry.opacities[i] = opacityFloats[i];
                geometry.betas[i] = capSurfelBeta(betaFloats[i]);
                if (!hasEmission && powerFloats[i] > 0 &&
                    !(geometry.scales[i].x > 0 && geometry.scales[i].y > 0)) {
                    const auto delta = target - geometry.positions[i];
                    const float distance = glm::length(delta);
                    const float radius = 0.01f * (distance > 0 ? distance : 1.f);
                    geometry.scales[i] = glm::vec2(radius);
                    geometry.opacities[i] = 1.f;
                    if (glm::length2(glm::vec4(rotFloats[i4], rotFloats[i4+1], rotFloats[i4+2], rotFloats[i4+3])) < 1e-12f && distance > 0) {
                        const glm::quat aim(glm::vec3(0,0,1), delta/distance);
                        // Use the same representative as the tangent-frame round trip at 180 degrees.
                        geometry.quat[i] = ply_detail::normalizeQuaternionOrIdentity(glm::quat_cast(glm::mat3_cast(aim)));
                    }
                    ++inferredFootprints;
                }
                const glm::vec3 emission = hasEmission ? glm::vec3(amplitudes[i3], amplitudes[i3+1], amplitudes[i3+2])
                    : geometry.albedos[i] * spectrum::legacyRadiance(powerFloats[i], geometry.scales[i].x, geometry.scales[i].y, geometry.betas[i]);
                for (int k = 0; k < 3; ++k) {
                    if (!std::isfinite(emission[k]) || emission[k] < 0.0f) {
                        Log::PA_ERROR("Invalid emission amplitude at PLY vertex {}", i);
                        return {};
                    }
                }
                geometry.emission[i] = emission;
                geometry.powers[i] = (powerFloats[i] > 0 || glm::any(glm::greaterThan(emission, glm::vec3(0)))) ? 1.f : 0.f;
                if (hasDensificationOrigin &&
                    std::isfinite(densificationOriginFloats[i])) {
                    geometry.densificationOrigins[i] = static_cast<std::uint8_t>(
                        std::clamp(std::lround(densificationOriginFloats[i]), 0l, 3l));
                }
                if (hasPrimitiveAge && std::isfinite(primitiveAgeFloats[i])) {
                    const double age = std::clamp(
                        static_cast<double>(primitiveAgeFloats[i]),
                        0.0,
                        static_cast<double>(std::numeric_limits<std::uint32_t>::max()));
                    geometry.primitiveAges[i] = static_cast<std::uint32_t>(std::llround(age));
                }
                if (hasPositionDensificationMetadata) {
                    if (std::isfinite(positionDensificationSignalFloats[i])) {
                        geometry.densificationPositionSignals[i] =
                            std::max(positionDensificationSignalFloats[i], 0.0f);
                    }
                    if (std::isfinite(positionDensificationSampleCountFloats[i])) {
                        const double sampleCount = std::clamp(
                            static_cast<double>(positionDensificationSampleCountFloats[i]),
                            0.0,
                            static_cast<double>(std::numeric_limits<std::uint32_t>::max()));
                        geometry.densificationPositionSampleCounts[i] =
                            static_cast<std::uint32_t>(std::llround(sampleCount));
                    }
                    if (std::isfinite(positionDensificationThresholdFloats[i]) &&
                        positionDensificationThresholdFloats[i] > 0.0f) {
                        geometry.densificationPositionThresholds[i] =
                            positionDensificationThresholdFloats[i];
                    }
                }
            }

            if (inferredFootprints)
                Log::PA_WARN("Assigned finite beta discs to {} legacy lights with missing radii in {}", inferredFootprints, meta.path.string());
            Log::PA_INFO("PLYPointLoader: loaded {} quaternion surfels", vertexCount);
            return pointAsset;
        }
    };
}
