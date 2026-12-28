//
// Created by magnus on 8/29/25.
//

module;

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <glm/glm.hpp>

#define GLM_ENABLE_EXPERIMENTAL
#include "glm/gtx/quaternion.hpp"
#include "glm/gtx/string_cast.hpp"
#include "Asset/PbrScene.h"
#include "Renderer/GPUDataStructures.h"
#include "Renderer/Kernels/KernelHelpers.h"


module Pale.Render.SceneBuild;
import Pale.Scene.Components;
import Pale.Render.BVH;
import Pale.Log;

namespace Pale {
    namespace {
        glm::quat normalizeOrIdentity(glm::quat q) {
            if (glm::length2(q) <= 1.0e-20f) {
                return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            }
            q = glm::normalize(q);
            if (q.w < 0.0f) {
                q = -q;
            }
            return q;
        }

        void surfelFrameFromQuaternion(
            const glm::quat &inputQuaternion,
            glm::vec3 &tangentU,
            glm::vec3 &tangentV) {
            const glm::quat q = normalizeOrIdentity(inputQuaternion);
            const glm::mat3 rotation = glm::mat3_cast(q);

            tangentU = glm::normalize(glm::vec3(rotation[0]));
            tangentV = glm::normalize(glm::vec3(rotation[1]));

            // Clean tiny numerical drift while preserving the quaternion orientation.
            tangentV = tangentV - glm::dot(tangentV, tangentU) * tangentU;

            if (glm::length2(tangentV) <= 1.0e-20f) {
                const glm::vec3 fallback =
                    glm::abs(tangentU.y) < 0.9f
                        ? glm::vec3(0.0f, 1.0f, 0.0f)
                        : glm::vec3(1.0f, 0.0f, 0.0f);

                tangentV = fallback - glm::dot(fallback, tangentU) * tangentU;
            }

            tangentV = glm::normalize(tangentV);
        }

        void writePackedPointBvhChild(PackedPointBVHNode &packedNode,
                                      bool writeLeftChild,
                                      const std::vector<BVHNode> &nodes,
                                      uint32_t childNodeIndex) {
            const BVHNode &childNode = nodes[childNodeIndex];
            const uint32_t childIndex = childNode.isLeaf() ? childNode.leftFirst : childNodeIndex;
            const uint32_t childCount = childNode.isLeaf() ? childNode.triCount : 0u;

            if (writeLeftChild) {
                packedNode.leftAabbMin = childNode.aabbMin;
                packedNode.leftAabbMax = childNode.aabbMax;
                packedNode.leftIndex = childIndex;
                packedNode.leftCount = childCount;
            } else {
                packedNode.rightAabbMin = childNode.aabbMin;
                packedNode.rightAabbMax = childNode.aabbMax;
                packedNode.rightIndex = childIndex;
                packedNode.rightCount = childCount;
            }
        }

        std::vector<PackedPointBVHNode> makePackedPointBvhNodes(const std::vector<BVHNode> &nodes) {
            std::vector<PackedPointBVHNode> packedNodes(nodes.size());

            for (uint32_t nodeIndex = 0u; nodeIndex < nodes.size(); ++nodeIndex) {
                const BVHNode &node = nodes[nodeIndex];
                PackedPointBVHNode &packedNode = packedNodes[nodeIndex];

                if (node.isLeaf()) {
                    writePackedPointBvhChild(packedNode, true, nodes, nodeIndex);
                    continue;
                }

                writePackedPointBvhChild(packedNode, true, nodes, node.leftFirst);
                writePackedPointBvhChild(packedNode, false, nodes, node.leftFirst + 1u);
            }

            return packedNodes;
        }

        void addCollapsedQbvhChild(const std::vector<BVHNode> &nodes,
                                   uint32_t childNodeIndex,
                                   uint32_t (&childSourceNodes)[4],
                                   uint32_t &childSourceCount) {
            const BVHNode &childNode = nodes[childNodeIndex];
            if (childNode.isLeaf()) {
                childSourceNodes[childSourceCount++] = childNodeIndex;
                return;
            }

            childSourceNodes[childSourceCount++] = childNode.leftFirst;
            childSourceNodes[childSourceCount++] = childNode.leftFirst + 1u;
        }

        void writePackedPointQbvhChild(PackedPointQBVHNode &qbvhNode,
                                       uint32_t slot,
                                       const std::vector<BVHNode> &nodes,
                                       uint32_t childSourceNodeIndex,
                                       uint32_t childQbvhNodeIndex) {
            const BVHNode &childNode = nodes[childSourceNodeIndex];

            qbvhNode.minX[slot] = childNode.aabbMin.x();
            qbvhNode.minY[slot] = childNode.aabbMin.y();
            qbvhNode.minZ[slot] = childNode.aabbMin.z();
            qbvhNode.maxX[slot] = childNode.aabbMax.x();
            qbvhNode.maxY[slot] = childNode.aabbMax.y();
            qbvhNode.maxZ[slot] = childNode.aabbMax.z();

            if (childNode.isLeaf()) {
                qbvhNode.childIndex[slot] = childNode.leftFirst;
                qbvhNode.childCount[slot] = childNode.triCount;
            } else {
                qbvhNode.childIndex[slot] = childQbvhNodeIndex;
                qbvhNode.childCount[slot] = 0u;
            }
        }

        uint32_t buildPackedPointQbvhNode(std::vector<PackedPointQBVHNode> &qbvhNodes,
                                          const std::vector<BVHNode> &nodes,
                                          uint32_t sourceNodeIndex,
                                          std::vector<PointQBVHRefitSources>& sources) {
            const uint32_t qbvhNodeIndex = static_cast<uint32_t>(qbvhNodes.size());
            qbvhNodes.emplace_back();
            sources.emplace_back();

            const BVHNode &sourceNode = nodes[sourceNodeIndex];
            uint32_t childSourceNodes[4]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
            uint32_t childSourceCount = 0u;

            if (sourceNode.isLeaf()) {
                childSourceNodes[childSourceCount++] = sourceNodeIndex;
            } else {
                addCollapsedQbvhChild(nodes, sourceNode.leftFirst, childSourceNodes, childSourceCount);
                addCollapsedQbvhChild(nodes, sourceNode.leftFirst + 1u, childSourceNodes, childSourceCount);
            }

            for (uint32_t slot = 0u; slot < childSourceCount; ++slot) {
                const uint32_t childSourceNodeIndex = childSourceNodes[slot];
                const BVHNode &childNode = nodes[childSourceNodeIndex];
                const uint32_t childQbvhNodeIndex = childNode.isLeaf()
                                                        ? UINT32_MAX
                                                        : buildPackedPointQbvhNode(
                                                            qbvhNodes,
                                                            nodes,
                                                            childSourceNodeIndex, sources);
                sources[qbvhNodeIndex].childSourceNodeIndex[slot] = childSourceNodeIndex;
                writePackedPointQbvhChild(
                    qbvhNodes[qbvhNodeIndex],
                    slot,
                    nodes,
                    childSourceNodeIndex,
                    childQbvhNodeIndex);
            }

            return qbvhNodeIndex;
        }

        std::vector<PackedPointQBVHNode> makePackedPointQbvhNodes(const std::vector<BVHNode> &nodes,
                                                                std::vector<PointQBVHRefitSources>& sources) {
            std::vector<PackedPointQBVHNode> qbvhNodes;
            if (nodes.empty()) {
                return qbvhNodes;
            }

            qbvhNodes.reserve(nodes.size());
            buildPackedPointQbvhNode(qbvhNodes, nodes, 0u, sources);
            return qbvhNodes;
        }
    }

    SceneBuild::BuildProducts SceneBuild::build(const std::shared_ptr<Scene> &scene, IAssetAccess &assetAccess,
                                                const BuildOptions &buildOptions) {
        BuildProducts buildProducts;

        collectGeometry(scene, assetAccess, buildProducts);
        collectInstances(scene,
                         assetAccess,
                         buildProducts.meshIndexById,
                         buildProducts);
        collectPointCloudGeometry(scene, assetAccess, buildProducts);
        collectPointCloudInstances(scene, buildProducts);
        collectCameras(scene, buildProducts);

        buildBottomLevelBVHs(buildProducts, buildOptions);
        buildTopLevelBVH(buildProducts, buildOptions);
        // Emissive triangle areas must correspond to the final BVH triangle ordering.
        collectLights(scene, assetAccess, buildProducts);

        buildProducts.diffuseSurfaceArea = computeDiffuseSurfaceAreaWorld(buildProducts);

        return buildProducts;
    }

    bool SceneBuild::updateMeshTransform(BuildProducts& products, const BuildOptions& options,
                                         const std::string& name, const Transform& transform) {
        const auto& names = products.meshInstanceNames;
        const auto found = std::find(names.begin(), names.end(), name);
        if (name.empty() || found == names.end()) return false;
        const auto& instance = products.instances[found - names.begin()];
        if (products.materials[instance.materialIndex].isEmissive()) return false;
        products.transforms[instance.transformIndex] = transform;
        buildTopLevelBVH(products, options);
        products.diffuseSurfaceArea = computeDiffuseSurfaceAreaWorld(products);
        return true;
    }

    void SceneBuild::rebuildBVHs(const std::shared_ptr<Scene> &scene, IAssetAccess &assetAccess,
                                 BuildProducts &buildProducts,
                                 const BuildOptions &buildOptions) {
        buildProducts.instances.clear();
        buildProducts.meshInstanceNames.clear();
        buildProducts.transforms.clear();
        buildProducts.materials.clear();

        collectInstances(scene,
                         assetAccess,
                         buildProducts.meshIndexById,
                         buildProducts);

        collectPointCloudInstances(scene, buildProducts);

        // Clear all BVH-related state
        buildProducts.bottomLevelNodes.clear();
        buildProducts.bottomLevelRanges.clear();
        buildProducts.topLevelNodes.clear();
        buildProducts.pointTraversalData.clear();
        buildProducts.pointPackedBvhNodes.clear();
        buildProducts.pointPackedBvhRanges.clear();
        buildProducts.pointQbvhNodes.clear();
        buildProducts.pointQbvhSources.clear();
        buildProducts.pointQbvhRanges.clear();
        buildProducts.pointPermutation.clear();
        // Preserve the native point frames; a frame -> quaternion -> frame
        // round trip is not an identity in float32.
        buildBottomLevelBVHs(buildProducts, buildOptions);
        buildTopLevelBVH(buildProducts, buildOptions);
        collectLights(scene, assetAccess, buildProducts);

        buildProducts.diffuseSurfaceArea = computeDiffuseSurfaceAreaWorld(buildProducts);
    }

    // ==== Geometry collector ====
    void SceneBuild::collectGeometry(const std::shared_ptr<Scene> &scene,
                                     IAssetAccess &assetAccess,
                                     BuildProducts &outBuildProducts) {
        std::vector<Vertex> vertices;
        std::vector<Triangle> triangles;
        auto &attributes = outBuildProducts.pbrVertices;
        // Build one shared BLAS per asset or per glTF primitive.
        std::unordered_set<UUID> seen;
        for (auto [e, component] : scene->getAllEntitiesWith<MeshComponent>().each()) {
            if (!component.visible) continue;
            const auto &meshId = component.meshID;
            if (!seen.insert(meshId).second) continue;
            const uint32_t vertexBaseIndex = static_cast<uint32_t>(vertices.size());
            const uint32_t triangleBaseIndex = static_cast<uint32_t>(triangles.size());

            constexpr float oneThird = 1.0f / 3.0f;
            const auto append = [&](const auto &mesh) {
                if (vertices.size() + mesh.positions.size() > UINT32_MAX ||
                    triangles.size() + mesh.indices.size() / 3 > UINT32_MAX)
                    throw std::overflow_error("Mesh exceeds GPU index range");
                const uint32_t submeshVertexBaseIndex = static_cast<uint32_t>(vertices.size());
                for (size_t i = 0; i < mesh.positions.size(); ++i) {
                    const glm::vec3 normal =
                        i < mesh.normals.size() ? mesh.normals[i] : glm::vec3(0.0f, 0.0f, 1.0f);
                    Vertex gpuVertex{};
                    gpuVertex.pos = float3{mesh.positions[i].x, mesh.positions[i].y, mesh.positions[i].z};
                    gpuVertex.norm = float3{normal.x, normal.y, normal.z};
                    vertices.push_back(gpuVertex);
                }
                for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
                    if (mesh.indices[i] >= mesh.positions.size() || mesh.indices[i+1] >= mesh.positions.size() ||
                        mesh.indices[i+2] >= mesh.positions.size())
                        throw std::runtime_error("Mesh vertex index out of bounds");
                    const uint32_t i0 = mesh.indices[i + 0] + submeshVertexBaseIndex;
                    const uint32_t i1 = mesh.indices[i + 1] + submeshVertexBaseIndex;
                    const uint32_t i2 = mesh.indices[i + 2] + submeshVertexBaseIndex;
                    Triangle tri{};
                    tri.v0 = i0;
                    tri.v1 = i1;
                    tri.v2 = i2;
                    const float3 p0 = vertices[i0].pos;
                    const float3 p1 = vertices[i1].pos;
                    const float3 p2 = vertices[i2].pos;
                    tri.centroid = (p0 + p1 + p2) * oneThird;
                    triangles.push_back(tri);
                }
            };
            if (const auto &primitive = component.primitive) {
                if (primitive->indices.empty()) continue;
                append(*primitive);
                if (primitive->vertices.size() != primitive->positions.size())
                    throw std::runtime_error("Mismatched glTF vertex attribute count");
                attributes.resize(vertexBaseIndex);
                attributes.insert(attributes.end(), primitive->vertices.begin(), primitive->vertices.end());
            } else {
                const auto meshAsset = assetAccess.getMesh(meshId);
                if (!meshAsset)
                    throw std::runtime_error("Mesh asset does not exist. Mesh id: " + std::string(meshId));
                for (const auto &submesh : meshAsset->submeshes) append(submesh);
            }
            MeshRange meshRange{};
            meshRange.firstVert = vertexBaseIndex;
            meshRange.vertCount = static_cast<uint32_t>(vertices.size()) - vertexBaseIndex;
            meshRange.firstTri = triangleBaseIndex;
            meshRange.triCount = static_cast<uint32_t>(triangles.size()) - triangleBaseIndex;
            if (meshRange.triCount == 0u) {
                vertices.resize(vertexBaseIndex);
                triangles.resize(triangleBaseIndex);
                continue;
            }
            const uint32_t rangeIndex = static_cast<uint32_t>(outBuildProducts.meshRanges.size());
            outBuildProducts.meshRanges.push_back(meshRange);
            outBuildProducts.meshIndexById[meshId] = rangeIndex;
        }
        if (!attributes.empty()) attributes.resize(vertices.size());
        outBuildProducts.vertices = std::move(vertices);
        outBuildProducts.triangles = std::move(triangles);
    }

    namespace {
        // The texture table stores tightly packed RGBA8 levels. Filtering must
        // happen in linear space, including when generating lower resolutions.
        void appendImage(const pbr::Image &image, pbr::Texture &texture, bool srgb,
                         std::vector<uint32_t> &texels) {
            const auto width = image.width, height = image.height;
            if (!width || !height || image.pixels.size() != size_t(width) * height)
                throw std::runtime_error("Invalid glTF image dimensions");
            size_t count = image.pixels.size();
            texture.width = width;
            texture.height = height;
            texture.levels = 1;
            texture.offset = static_cast<uint32_t>(texels.size());
            if (texture.minFilter >= 9984) {
                for (uint32_t w = width, h = height; w > 1 || h > 1;) {
                    w = std::max(1u, w / 2);
                    h = std::max(1u, h / 2);
                    count += size_t(w) * h;
                    ++texture.levels;
                }
            }
            if (count > UINT32_MAX - texels.size())
                throw std::overflow_error("Texture table exceeds GPU index range");
            texels.resize(texels.size() + count);
            uint32_t *source = texels.data() + texture.offset;
            std::copy(image.pixels.begin(), image.pixels.end(), source);
            if (texture.levels == 1) return;

            static const auto decoded = [] {
                std::array<float, 256> lut{};
                for (unsigned i = 0; i < lut.size(); ++i) {
                    const float t = float(i) / 255.f;
                    lut[i] = t <= .04045f ? t / 12.92f : std::pow((t + .055f) / 1.055f, 2.4f);
                }
                return lut;
            }();
            uint32_t w = width, h = height;
            for (uint32_t level = 1; level < texture.levels; ++level) {
                const uint32_t nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
                auto *dest = source + size_t(w) * h;
                for (uint32_t y = 0; y < nh; ++y) {
                    const uint32_t endY = y + 1 == nh ? h : 2 * y + 2;
                    for (uint32_t x = 0; x < nw; ++x) {
                        // Include the last row/column for odd-sized images.
                        const uint32_t endX = x + 1 == nw ? w : 2 * x + 2;
                        const float weight = 1.f / float((endX - 2*x) * (endY - 2*y));
                        uint32_t result = 0;
                        for (unsigned shift = 0; shift < 32; shift += 8) {
                            const bool decode = srgb && shift < 24;
                            float sum = 0.f;
                            for (uint32_t j = 2*y; j < endY; ++j)
                                for (uint32_t i = 2*x; i < endX; ++i) {
                                    const auto b = (source[j*w + i] >> shift) & 255u;
                                    sum += decode ? decoded[b] : float(b) / 255.f;
                                }
                            float t = weight * sum;
                            if (decode)
                                t = t <= .0031308f ? 12.92f * t : 1.055f * std::pow(t, 1.f/2.4f) - .055f;
                            result |= uint32_t(t * 255.f + .5f) << shift;
                        }
                        dest[y*nw + x] = result;
                    }
                }
                source = dest;
                w = nw;
                h = nh;
            }
        }

        struct PbrTable {
            SceneBuild::BuildProducts &out;
            explicit PbrTable(SceneBuild::BuildProducts &products) : out(products) {}

            std::unordered_map<const pbr::MaterialAsset *, uint32_t> materials;
            std::unordered_map<const pbr::TextureAsset *, uint32_t> textures[2];
            // Same image with distinct samplers can share one texel allocation.
            // Only mipmapped images need separate color and data pyramids.
            std::unordered_map<const pbr::Image *, uint32_t> images[3];

            uint32_t textureIndex(const pbr::TextureAsset &asset, bool srgb) {
                if (!asset.image) throw std::runtime_error("Missing glTF image");
                const auto [it, added] = textures[srgb].emplace(&asset, out.pbrTextures.size());
                if (added) {
                    auto desc = asset.sampler;
                    const unsigned kind = desc.minFilter >= 9984 ? (srgb ? 2u : 1u) : 0u;
                    auto [prev, fresh] = images[kind].emplace(asset.image.get(), it->second);
                    if (fresh) appendImage(*asset.image, desc, srgb, out.pbrTexels);
                    else {
                        const auto &shared = out.pbrTextures.at(prev->second);
                        desc.offset = shared.offset;
                        desc.width = shared.width;
                        desc.height = shared.height;
                        desc.levels = shared.levels;
                    }
                    out.pbrTextures.push_back(desc);
                }
                return it->second;
            }

            uint32_t materialIndex(const pbr::MaterialAsset &asset) {
                const auto [it, added] = materials.emplace(&asset, out.materials.size());
                if (!added) return it->second;
                auto m = asset.data;
                const auto bind = [&](pbr::Slot &slot, bool srgb = false) {
                    if (!m.texturesEnabled) slot.texture = UINT32_MAX;
                    if (slot.texture == UINT32_MAX) return;
                    if (!asset.textures || slot.texture >= asset.textures->size())
                        throw std::runtime_error("Missing texture for material " + asset.name);
                    slot.texture = textureIndex((*asset.textures)[slot.texture], srgb);
                };
                bind(m.baseColorTex, true);
                bind(m.metallicRoughnessTex);
                bind(m.normalTex);
                bind(m.occlusionTex);
                bind(m.emissiveTex, true);
                bind(m.specularTex);
                bind(m.specularColorTex, true);
                bind(m.clearcoatTex);
                bind(m.clearcoatRoughnessTex);
                bind(m.clearcoatNormalTex);
                bind(m.transmissionTex);
                bind(m.thicknessTex);
                bind(m.sheenColorTex, true);
                bind(m.sheenRoughnessTex);
                bind(m.anisotropyTex);

                GPUMaterial material{};
                material.baseColor = float3{m.baseColor[0], m.baseColor[1], m.baseColor[2]};
                material.pbrIndex = static_cast<uint32_t>(out.pbrMaterials.size());
                if (!m.unlit && m.emissiveStrength > 0.f &&
                    (m.emissive[0] > 0.f || m.emissive[1] > 0.f || m.emissive[2] > 0.f))
                    material.power = 1.f; // mark as sampled emitter, retain scattering
                out.pbrMaterials.push_back(m);
                out.materials.push_back(material);
                return it->second;
            }
        };
    }

    void SceneBuild::collectInstances(const std::shared_ptr<Pale::Scene> &scene,
                                      IAssetAccess &assetAccess,
                                      const std::unordered_map<UUID, uint32_t> &meshIndexById,
                                      BuildProducts &outBuildProducts) {
        std::unordered_map<UUID, uint32_t> materialIndexByUuid;
        outBuildProducts.pbrMaterials.clear();
        outBuildProducts.pbrTextures.clear();
        outBuildProducts.pbrTexels.clear();
        PbrTable pbrTable{outBuildProducts};
        std::optional<uint32_t> defaultMaterialIndex;
        auto getDefaultMaterialIndex = [&]() -> uint32_t {
            if (!defaultMaterialIndex.has_value()) {
                GPUMaterial gpuMaterial{};
                gpuMaterial.baseColor = float3{0.72f, 0.72f, 0.72f};
                gpuMaterial.specular = 0.0f;
                gpuMaterial.diffuse = 0.65f;
                gpuMaterial.power = 0.0f;
                defaultMaterialIndex = static_cast<uint32_t>(outBuildProducts.materials.size());
                outBuildProducts.materials.push_back(gpuMaterial);
            }
            return *defaultMaterialIndex;
        };

        auto view = scene->getAllEntitiesWith<MeshComponent, TransformComponent, TagComponent>();
        for (auto [entityId, meshComponent, transformComponent, tagComponent]: view.each()) {
            if (!meshComponent.visible) continue;
            auto it = meshIndexById.find(meshComponent.meshID);
            if (it == meshIndexById.end()) continue;
            const uint32_t geometryIndex = it->second;
            // material de-dup
            uint32_t materialIndex;
            Entity entity(entityId, scene.get());
            const auto* area = entity.hasComponent<AreaLightComponent>() ?
                               &entity.getComponent<AreaLightComponent>() : nullptr;
            const auto *primitive = meshComponent.primitive.get();
            if (primitive) {
                if (!primitive->material)
                    throw std::runtime_error("Missing glTF material for " + tagComponent.tag);
                materialIndex = pbrTable.materialIndex(*primitive->material);
            } else if (area && area->radianceSpecified) {
                GPUMaterial material{};
                material.baseColor = float3{area->radiance.x, area->radiance.y, area->radiance.z};
                material.power = 1.f; // terminal emitter, including a black lamp
                materialIndex = static_cast<uint32_t>(outBuildProducts.materials.size());
                outBuildProducts.materials.push_back(material);
            } else if (!entity.hasComponent<MaterialComponent>()) {
                materialIndex = getDefaultMaterialIndex();
            } else {
                const MaterialComponent &materialComponent = entity.getComponent<MaterialComponent>();
                if (auto mit = materialIndexByUuid.find(materialComponent.materialID); mit != materialIndexByUuid.end()) {
                    materialIndex = mit->second;
                } else {
                    const auto materialAsset = assetAccess.getMaterial(materialComponent.materialID);
                    if (!materialAsset) {
                        std::ostringstream errorStream;
                        errorStream
                            << "Material does not exist. Entity tag: " << tagComponent.tag << "\n";

                        throw std::runtime_error(errorStream.str());
                    }
                    GPUMaterial gpuMaterial{};
                    gpuMaterial.baseColor = materialAsset->baseColor;
                    gpuMaterial.specular = materialAsset->metallic;
                    gpuMaterial.diffuse = materialAsset->roughness;
                    gpuMaterial.power = materialAsset->power;
                    materialIndex = static_cast<uint32_t>(outBuildProducts.materials.size());
                    outBuildProducts.materials.push_back(gpuMaterial);
                    materialIndexByUuid.emplace(materialComponent.materialID, materialIndex);
                }
            }
            // transform
            Transform gpuTransform{};
            const auto objectToWorldGLM = transformComponent.getTransform() * meshComponent.primitiveTransform;
            gpuTransform.objectToWorld = glm2sycl(objectToWorldGLM);
            gpuTransform.worldToObject = glm2sycl(glm::inverse(objectToWorldGLM));
            const uint32_t transformIndex = static_cast<uint32_t>(outBuildProducts.transforms.size());
            outBuildProducts.transforms.push_back(gpuTransform);

            InstanceRecord record{
                .geometryType = GeometryType::Mesh,
                .geometryIndex = geometryIndex,
                .materialIndex = materialIndex,
                .transformIndex = transformIndex,
                .radianceSpecified = primitive ? outBuildProducts.materials[materialIndex].isEmissive()
                                               : area && area->radianceSpecified,
                .twoSided = primitive ? primitive->material->data.doubleSided : area && area->twoSided,
                .cameraVisible = !area || area->cameraVisible,
            };
            copyName(record.name, tagComponent.tag);


            outBuildProducts.instances.push_back(record);
            outBuildProducts.meshInstanceNames.push_back(area ? std::string{} : tagComponent.tag);

            // Print entity name and index
            uint32_t instanceIndex = static_cast<uint32_t>(outBuildProducts.instances.size() - 1);
            Log::PA_INFO("Instance [{}]: {}", instanceIndex, tagComponent.tag);
        }
    }

    void SceneBuild::collectPointCloudGeometry(const std::shared_ptr<Scene> &scene,
                                               IAssetAccess &assetAccess,
                                               BuildProducts &outBuildProducts) {
        std::vector<Point> collectedPoints;
        std::vector<UUID> uniquePointCloudIds;
        std::unordered_map<UUID, bool> emittersOnly;
        {
            // de-dup assets
            for (auto [e, pc]: scene->getAllEntitiesWith<PointCloudComponent>().each()) {
                if (!pc.visible) continue;
                const auto [it, inserted] = emittersOnly.emplace(pc.pointCloudID, pc.emittersOnly);
                if (inserted)
                    uniquePointCloudIds.push_back(pc.pointCloudID);
                else if (it->second != pc.emittersOnly)
                    throw std::runtime_error("Instances of one point cloud need the same emitter filter");
            }
        }

        for (const UUID &pointCloudID: uniquePointCloudIds) {
            const auto pointCloudAsset = assetAccess.getPointCloud(pointCloudID);
            if (!pointCloudAsset || pointCloudAsset->points.empty()) {
                throw std::runtime_error("Failed to load point cloud " + static_cast<std::string>(pointCloudID));
            }
            // assuming one geometry block per asset for now
            const PointGeometry &pointGeometry = pointCloudAsset->points.front();
            // An empty editable cloud has no BLAS or TLAS instance. The scene
            // entity remains available for adding the next surfel.
            if (pointGeometry.positions.empty()) continue;

            const uint32_t firstPointIndex = static_cast<uint32_t>(collectedPoints.size());
            const bool filter = emittersOnly.at(pointCloudID);
            PointCloudRange range{firstPointIndex, 0};
            const auto &hidden = pointGeometry.hidden;
            if (!hidden.empty()) {
                // The emitter filter compacts the cloud. Visibility uses the original
                // PLY indices, but the BLAS needs indices in the filtered cloud.
                uint32_t local = 0;
                for (size_t i = 0; i < pointGeometry.positions.size(); ++i) {
                    if (filter && !(pointGeometry.powers.at(i) > 0.f)) continue;
                    if (i >= hidden.size() || !hidden[i]) range.visibleIndices.push_back(local);
                    ++local;
                }
                if (range.visibleIndices.empty()) continue;
            }
            if (!filter) collectedPoints.reserve(firstPointIndex + pointGeometry.positions.size());

            for (size_t i = 0; i < pointGeometry.positions.size(); ++i) {
                if (filter && !(pointGeometry.powers.at(i) > 0.f)) continue;
                Point gpuPoint{};
                gpuPoint.position = pointGeometry.positions[i];
                if (pointGeometry.quat.size() != pointGeometry.positions.size()) {
                    throw std::runtime_error(
                        "SceneBuild::collectPointCloudGeometry: pointGeometry.quat size mismatch");
                }

                glm::vec3 tangentU;
                glm::vec3 tangentV;
                surfelFrameFromQuaternion(pointGeometry.quat[i], tangentU, tangentV);

                gpuPoint.tanU = tangentU;
                gpuPoint.tanV = tangentV;
                gpuPoint.scale = {pointGeometry.scales[i].x, pointGeometry.scales[i].y};
                gpuPoint.albedo = glm::clamp(pointGeometry.albedos[i], 0.0f, 1.0f);
                if (i < pointGeometry.roughnesses.size()) gpuPoint.roughness = pointGeometry.roughnesses[i];
                if (i < pointGeometry.metalnesses.size()) gpuPoint.metalness = pointGeometry.metalnesses[i];
                gpuPoint.opacity = glm::clamp(pointGeometry.opacities[i], 0.0f, 1.0f);
                gpuPoint.alpha_r = 1.0f;
                if (i < pointGeometry.transmissions.size()) gpuPoint.alpha_t = pointGeometry.transmissions[i];
                if (i < pointGeometry.diffuseTransmissions.size()) gpuPoint.diffuseTransmission = pointGeometry.diffuseTransmissions[i];
                if (i < pointGeometry.indicesOfRefraction.size()) gpuPoint.ior = pointGeometry.indicesOfRefraction[i];
                gpuPoint.beta = capSurfelBeta(pointGeometry.betas[i]);
                gpuPoint.emitter = pointGeometry.powers[i] > 0;
                gpuPoint.emission = pointGeometry.emission.at(i);
                if (i < pointGeometry.emissionConeDegrees.size()) {
                    const float degrees = pointGeometry.emissionConeDegrees[i];
                    gpuPoint.emissionConeDegrees = degrees;
                    if (degrees < 180.f)
                        gpuPoint.minEmissionCosine = std::cos(glm::radians(degrees * 0.5f));
                }

                //Log::PA_INFO("Point [{}]: {}, {}, {}", i, gpuPoint.position.x(), gpuPoint.position.y(), gpuPoint.position.z());
                collectedPoints.push_back(gpuPoint);
            }

            range.pointCount = static_cast<uint32_t>(collectedPoints.size()) - firstPointIndex;
            if (!range.pointCount) continue;
            const uint32_t rangeIndex = static_cast<uint32_t>(outBuildProducts.pointCloudRanges.size());
            outBuildProducts.pointCloudRanges.push_back(std::move(range));
            outBuildProducts.pointCloudIndexById.emplace(pointCloudID, rangeIndex);
        }

        outBuildProducts.points = std::move(collectedPoints);
    }

    void SceneBuild::collectPointCloudInstances(const std::shared_ptr<Scene> &scene,
                                                BuildProducts &outBuildProducts) {
        auto view = scene->getAllEntitiesWith<PointCloudComponent, TransformComponent, TagComponent>();
        for (auto [entityId, pointCloudComponent, transformComponent, tagComponent]: view.each()) {
            if (!pointCloudComponent.visible) continue;
            auto it = outBuildProducts.pointCloudIndexById.find(pointCloudComponent.pointCloudID);
            if (it == outBuildProducts.pointCloudIndexById.end()) continue;

            Transform gpuTransform{};
            const glm::mat4 objectToWorldGLM = transformComponent.getTransform();
            gpuTransform.objectToWorld = glm2sycl(objectToWorldGLM);
            gpuTransform.worldToObject = glm2sycl(glm::inverse(objectToWorldGLM));
            const uint32_t transformIndex = static_cast<uint32_t>(outBuildProducts.transforms.size());
            outBuildProducts.transforms.push_back(gpuTransform);

            InstanceRecord record{
                .geometryType = GeometryType::PointCloud,
                .geometryIndex = it->second,
                .materialIndex = kInvalidMaterialIndex,
                .transformIndex = transformIndex,
            };
            copyName(record.name, tagComponent.tag);
            outBuildProducts.instances.push_back(record);
        }
    }

    inline float SceneBuild::triangleArea(const float3 &p0,
                                          const float3 &p1,
                                          const float3 &p2) {
        const float3 e0 = p1 - p0;
        const float3 e1 = p2 - p0;
        return 0.5f * length(cross(e0, e1));
    }


    void SceneBuild::collectLights(const std::shared_ptr<Pale::Scene> &scene,
                                   IAssetAccess &assetAccess,
                                   BuildProducts &out) {
        out.lights.clear();
        out.shadowGroupCount = 0;
        out.emissiveTriangles.clear();
        out.pbrLights.clear();
        for (auto [id, source] : scene->getAllEntitiesWith<PbrLightComponent>().each())
            out.pbrLights.push_back(source.light);

        out.pbrEnvironment.clear();
        out.pbrEnvironmentWidth = out.pbrEnvironmentHeight = 0;
        out.pbrEnvironmentIntensity = 0.f;
        for (auto [id, source] : scene->getAllEntitiesWith<PbrEnvironmentComponent>().each()) {
            out.pbrEnvironmentIntensity = source.intensity;
            if (const auto &env = source.environment) {
                if (size_t(env->width) * env->height != env->pixels.size() || env->pixels.size() > UINT32_MAX)
                    throw std::runtime_error("Invalid environment map dimensions");
                out.pbrEnvironmentWidth = env->width;
                out.pbrEnvironmentHeight = env->height;
                out.pbrEnvironment.reserve(env->pixels.size());
                for (const auto &pixel : env->pixels)
                    out.pbrEnvironment.emplace_back(pixel.r, pixel.g, pixel.b);
            }
            break;
        }

        for (InstanceRecord &instanceRecord: out.instances) {
            instanceRecord.firstLight = 0;
            instanceRecord.lightCount = 0;
            if (instanceRecord.geometryType == GeometryType::PointCloud)
                continue;

            const GPUMaterial &gpuMaterial = out.materials[instanceRecord.materialIndex];
            if (!gpuMaterial.isEmissive())
                continue;

            const MeshRange &meshRange = out.meshRanges[instanceRecord.geometryIndex];
            if (meshRange.triCount == 0)
                continue;

            const Transform &transform = out.transforms[instanceRecord.transformIndex];

            const uint32_t triangleOffset = static_cast<uint32_t>(out.emissiveTriangles.size());
            out.emissiveTriangles.reserve(out.emissiveTriangles.size() + meshRange.triCount);

            // Compute WORLD-space triangle areas and total WORLD area
            double totalAreaWorld = 0.0;

            for (uint32_t localTri = 0; localTri < meshRange.triCount; ++localTri) {
                const uint32_t globalTriIndex = meshRange.firstTri + localTri;
                const Triangle &tri = out.triangles[globalTriIndex];

                const float3 p0_obj = out.vertices[tri.v0].pos;
                const float3 p1_obj = out.vertices[tri.v1].pos;
                const float3 p2_obj = out.vertices[tri.v2].pos;

                const float3 p0_world = toWorldPoint(p0_obj, transform);
                const float3 p1_world = toWorldPoint(p1_obj, transform);
                const float3 p2_world = toWorldPoint(p2_obj, transform);

                const float worldArea = triangleArea(p0_world, p1_world, p2_world);
                totalAreaWorld += worldArea;

                GPUEmissiveTriangle emissiveTriangle{};
                emissiveTriangle.globalTriangleIndex = globalTriIndex;
                emissiveTriangle.worldArea = worldArea;
                emissiveTriangle.cdf = 0.0f; // filled below
                out.emissiveTriangles.push_back(emissiveTriangle);
            }

            if (totalAreaWorld <= 0.0f) {
                // Degenerate (or fully collapsed) emitter after transform
                out.emissiveTriangles.resize(triangleOffset);
                continue;
            }

            // Build per-light CDF over WORLD areas (inclusive CDF in [0,1])
            double runningArea = 0.0;
            for (uint32_t localTri = 0; localTri < meshRange.triCount; ++localTri) {
                GPUEmissiveTriangle &emissiveTriangle = out.emissiveTriangles[triangleOffset + localTri];
                runningArea += emissiveTriangle.worldArea;
                emissiveTriangle.cdf = runningArea / totalAreaWorld;
            }
            // Ensure last entry is exactly 1 to avoid edge-case misses in binary search
            out.emissiveTriangles[triangleOffset + meshRange.triCount - 1].cdf = 1.0f;

            GPULightRecord light{};
            light.lightType = LightType::Mesh; // mesh area
            light.shadowGroup = out.shadowGroupCount++;
            light.geometryIndex = instanceRecord.geometryIndex;
            light.transformIndex = instanceRecord.transformIndex;
            light.materialIndex = instanceRecord.materialIndex;
            light.triangleOffset = triangleOffset;
            light.triangleCount = meshRange.triCount;

            light.twoSided = instanceRecord.twoSided;
            if (gpuMaterial.pbrIndex != UINT32_MAX) {
                // Used as a power estimate for light selection. The kernel
                // evaluates emission textures and alpha at the sampled hit.
                const auto &m = out.pbrMaterials.at(gpuMaterial.pbrIndex);
                light.radiance = float3{m.emissive[0], m.emissive[1], m.emissive[2]} * m.emissiveStrength;
            } else {
                light.radiance = instanceRecord.radianceSpecified ? gpuMaterial.baseColor :
                    gpuMaterial.baseColor * float(gpuMaterial.power / (M_PI * totalAreaWorld * (light.twoSided ? 2.0 : 1.0)));
            }

            // IMPORTANT: WORLD area, not object area.
            light.totalAreaWorld = totalAreaWorld;

            instanceRecord.firstLight = static_cast<uint32_t>(out.lights.size());
            instanceRecord.lightCount = 1;
            out.lights.push_back(light);
        }

        // Keep the sampling CDF and primitive lookup in their original order.
        // Nearby shadow rays to the same emitter cloud share a sorting grid,
        // even if the cloud contains many independently sampled surfels.
        for (auto& instance : out.instances) {
            if (instance.geometryType != GeometryType::PointCloud) continue;
            instance.firstLight = static_cast<uint32_t>(out.lights.size());
            const auto &range = out.pointCloudRanges.at(instance.geometryIndex);
            for (uint32_t slot = 0; slot < range.visibleCount(); ++slot) {
                const uint32_t i = range.firstPoint + range.localIndex(slot);
                if (!out.points[i].isEmissive()) continue;
                GPULightRecord light{};
                light.lightType = LightType::Surfel;
                light.shadowGroup = out.shadowGroupCount;
                light.primitiveIndex = i;
                light.transformIndex = instance.transformIndex;
                out.lights.push_back(light);
            }
            instance.lightCount = static_cast<uint32_t>(out.lights.size()) - instance.firstLight;
            if (instance.lightCount) ++out.shadowGroupCount;
        }
        // Integrated emitted power in all three bands. A small uniform mixture
        // preserves support when an editable lamp changes between scene builds.
        double sum = 0.0;
        for (auto& light : out.lights) {
            double power = M_PI * light.totalAreaWorld * (light.twoSided ? 2.0 : 1.0) *
                           (double(light.radiance.x()) + light.radiance.y() + light.radiance.z());
            if (light.lightType == LightType::Surfel) {
                const auto& p = out.points[light.primitiveIndex];
                const auto& transform = out.transforms[light.transformIndex].objectToWorld;
                const auto u = transformDisplacement(transform, p.scale.x() * p.tanU);
                const auto v = transformDisplacement(transform, p.scale.y() * p.tanV);
                const double minCosine = p.minEmissionCosine;
                const double angularFraction = 1.0 - minCosine * minCosine;
                power = angularFraction * M_PI * M_PI * length(cross(u,v)) * p.opacity /
                        (1.0 + 4.0 * std::exp(double(p.beta))) *
                        (double(p.emission.x()) + p.emission.y() + p.emission.z());
            }
            sum += std::isfinite(power) ? std::max(0.0, power) : 0.0;
            light.selectionCdf = sum;
        }
        for (size_t i = 0; i < out.lights.size(); ++i) {
            double uniform = double(i + 1) / out.lights.size();
            auto& cdf = out.lights[i].selectionCdf;
            cdf = sum > 0.0 ? 0.95 * cdf / sum + 0.05 * uniform : uniform;
        }
        if (!out.lights.empty()) out.lights.back().selectionCdf = 1.0;
    }


    void SceneBuild::collectCameras(const std::shared_ptr<Scene> &scene,
                                    BuildProducts &outBuildProducts) {
        auto view = scene->getAllEntitiesWith<TagComponent, CameraComponent, TransformComponent>();

        for (auto [entityId, tagComponent, cameraComponent, transformComponent]: view.each()) {
            CameraGPU gpuCam{};

            const glm::mat4 worldFromCamera = transformComponent.getTransform();
            const glm::mat4 viewMat = glm::inverse(worldFromCamera);
            const glm::mat4 projMat = cameraComponent.camera.getProjectionMatrix();

            gpuCam.view = glm2sycl(viewMat);
            gpuCam.proj = glm2sycl(projMat);
            gpuCam.invView = glm2sycl(worldFromCamera);
            gpuCam.invProj = glm2sycl(glm::inverse(projMat));

            const glm::vec3 cameraPosition = transformComponent.getPosition();
            gpuCam.pos = float3{cameraPosition.x, cameraPosition.y, cameraPosition.z};

            glm::vec3 forward = glm::mat3(worldFromCamera) * glm::vec3(0.0f, 0.0f, -1.0f);
            forward = glm::normalize(forward);
            gpuCam.forward = float3{forward.x, forward.y, forward.z};

            gpuCam.width = static_cast<uint32_t>(cameraComponent.camera.width);
            gpuCam.height = static_cast<uint32_t>(cameraComponent.camera.height);

            gpuCam.fovy = cameraComponent.fovy;
            gpuCam.orthographic = cameraComponent.projectionType == CameraComponent::Type::Orthographic;
            gpuCam.primaryNearClip = cameraComponent.primaryNearClip;

            // New: pinhole intrinsics
            if (cameraComponent.pinholeIntrinsics.isValid) {
                gpuCam.hasPinholeIntrinsics = 1u;
                gpuCam.fx = cameraComponent.pinholeIntrinsics.fx;
                gpuCam.fy = cameraComponent.pinholeIntrinsics.fy;
                gpuCam.cx = cameraComponent.pinholeIntrinsics.cx;
                gpuCam.cy = cameraComponent.pinholeIntrinsics.cy;
            } else {
                gpuCam.hasPinholeIntrinsics = 0u;
                gpuCam.fx = gpuCam.fy = gpuCam.cx = gpuCam.cy = 0.0f;
            }

            gpuCam.useForAdjointPass = cameraComponent.useForAdjointPass ? 1u : 0u;

            const auto &cameraName = tagComponent.getTag();
            if (cameraName.size() >= sizeof(gpuCam.name)) {
                throw std::invalid_argument("Camera ID exceeds " + std::to_string(sizeof(gpuCam.name) - 1)
                                            + " bytes: " + cameraName);
            }
            copyName(gpuCam.name, cameraName);
            outBuildProducts.cameraGPUs.push_back(gpuCam);
        }
    }


    inline AABB surfelObjectAabbBeta(const Point &surfel,
                                     const SceneBuild::BuildOptions &buildOptions) {
        const float3 tangentU = normalize(surfel.tanU);
        const float3 tangentV = normalize(surfel.tanV);
        const float3 normalDirection = normalize(cross(tangentU, tangentV));

        // Bound the complete compact support, independently of opacity and beta.
        const float supportRadiusU = std::max(surfel.scale.x(), 0.0f);
        const float supportRadiusV = std::max(surfel.scale.y(), 0.0f);
        const float normalExtent = std::max(0.0f, buildOptions.pointBvhNormalThickness);

        auto computeAxisExtent = [&](int axisIndex) -> float {
            const float tangentUComponent =
                    (axisIndex == 0)
                        ? tangentU.x()
                        : (axisIndex == 1)
                              ? tangentU.y()
                              : tangentU.z();

            const float tangentVComponent =
                    (axisIndex == 0)
                        ? tangentV.x()
                        : (axisIndex == 1)
                              ? tangentV.y()
                              : tangentV.z();

            const float normalComponent =
                    (axisIndex == 0)
                        ? std::fabs(normalDirection.x())
                        : (axisIndex == 1)
                              ? std::fabs(normalDirection.y())
                              : std::fabs(normalDirection.z());

            const float projectedInPlane =
                    std::sqrt((supportRadiusU * tangentUComponent) * (supportRadiusU * tangentUComponent) +
                              (supportRadiusV * tangentVComponent) * (supportRadiusV * tangentVComponent));

            return projectedInPlane + normalExtent * normalComponent;
        };

        float3 halfExtent{
            computeAxisExtent(0),
            computeAxisExtent(1),
            computeAxisExtent(2)
        };

        return {surfel.position - halfExtent, surfel.position + halfExtent};
    }


    inline AABB surfelObjectAabb(const Point &surfel,
                                 float kStdDevs = 2.8f, // Should be similar to the same kSigmas as in intersect surfels
                                 float sigmaNormal = 0.1f) // set >0 model thickness
    {
        const float3 tangentU = normalize(surfel.tanU);
        const float3 tangentV = normalize(surfel.tanV);
        const float3 normalObject = normalize(cross(tangentU, tangentV));

        const float suK = kStdDevs * std::fmax(surfel.scale.x(), 1e-8f);
        const float svK = kStdDevs * std::fmax(surfel.scale.y(), 1e-8f);
        const float snK = kStdDevs * std::fmax(sigmaNormal, 0.0f);

        auto axisExtent = [&](int axis)-> float {
            const float tu = axis == 0 ? tangentU.x() : axis == 1 ? tangentU.y() : tangentU.z();
            const float tv = axis == 0 ? tangentV.x() : axis == 1 ? tangentV.y() : tangentV.z();
            const float nn = axis == 0
                                 ? std::fabs(normalObject.x())
                                 : axis == 1
                                       ? std::fabs(normalObject.y())
                                       : std::fabs(normalObject.z());
            const float projInPlane = sycl::sqrt((suK * tu) * (suK * tu) + (svK * tv) * (svK * tv));
            return projInPlane + snK * nn; // add normal thickness if used
        };

        const float3 halfExtent{axisExtent(0), axisExtent(1), axisExtent(2)};
        return {surfel.position - halfExtent, surfel.position + halfExtent};
    }

    // ---- BLAS build: localize -> build -> return nodes + permutation ----
    SceneBuild::BLASResult SceneBuild::buildPointCloudBLAS(uint32_t pointCloudIndex,
                                                           const PointCloudRange &pointCloudRange,
                                                           const std::vector<Point> &allPoints,
                                                           const BuildOptions &buildOptions) {
        // 1) Localize only the visible points.
        std::vector<Point> localPoints;
        localPoints.reserve(pointCloudRange.visibleCount());
        for (uint32_t slot = 0; slot < pointCloudRange.visibleCount(); ++slot)
            localPoints.push_back(allPoints[pointCloudRange.firstPoint + pointCloudRange.localIndex(slot)]);

        // 2) Build AABBs and centroids
        std::vector<AABB> localAabbs(localPoints.size());
        std::vector<float3> localCentroids(localPoints.size());
        for (uint32_t i = 0; i < localPoints.size(); ++i) {
            const AABB aabb = surfelObjectAabbBeta(localPoints[i], buildOptions);
            localAabbs[i] = aabb;
            localCentroids[i] = localPoints[i].position;
        }

        // 3) Build BVH over boxes
        std::vector<BVHNode> localNodes;
        std::vector<uint32_t> localPointOrder; // permutation: new_order[i] = old_local_index
        BasicBVH::buildFromBoxes(localAabbs,
                                 localCentroids,
                                 localNodes,
                                 localPointOrder,
                                 buildOptions.bvhMaxLeafPoints,
                                 buildOptions.pointBvhUseBinnedSah);
        if (!pointCloudRange.visibleIndices.empty())
            for (auto &index : localPointOrder) index = pointCloudRange.localIndex(index);

        // 4) Package
        BLASResult result{};
        result.localPoints = std::move(localPoints);
        result.pointPermutation = std::move(localPointOrder);
        result.nodes = std::move(localNodes);
        result.range = {0u, 0u}; // filled when appended
        result.pointCloudIndex = pointCloudIndex;
        return result;
    }

    // ---- BLAS build: localize -> build -> return nodes + permutation ----
    SceneBuild::BLASResult
    SceneBuild::buildMeshBLAS(uint32_t meshIndex,
                              const MeshRange &meshRange,
                              const std::vector<Triangle> &allTriangles,
                              const std::vector<Vertex> &allVertices,
                              const BuildOptions &buildOptions) {
        // 1) local vertices
        std::vector<Vertex> localVertices;
        localVertices.reserve(meshRange.vertCount);
        for (uint32_t v = 0; v < meshRange.vertCount; ++v)
            localVertices.push_back(allVertices[meshRange.firstVert + v]);
        // 2) local triangles with re-indexed vertices
        std::vector<Triangle> localTriangles;
        localTriangles.reserve(meshRange.triCount);
        for (uint32_t t = 0; t < meshRange.triCount; ++t) {
            Triangle tri = allTriangles[meshRange.firstTri + t];
            tri.v0 -= meshRange.firstVert;
            tri.v1 -= meshRange.firstVert;
            tri.v2 -= meshRange.firstVert;
            localTriangles.push_back(tri);
        }
        // 3) build BVH over local data
        std::vector<BVHNode> localNodes;
        std::vector<uint32_t> localTriangleOrder; // permutation: new_order[i] = old_local_index
        BasicBVH::build(localTriangles,
                        localVertices,
                        localNodes,
                        localTriangleOrder,
                        buildOptions.bvhMaxLeafTriangles);
        // range.firstNode is filled in appendBLAS
        BLASResult result{};
        result.localTriangles = std::move(localTriangles);
        result.nodes = std::move(localNodes);
        result.range = {0u, 0u};
        result.triPermutation = std::move(localTriangleOrder);
        result.meshIndex = meshIndex;
        return result;
    }


    SceneBuild::TLASResult
    SceneBuild::buildTLAS(const std::vector<InstanceRecord> &instances,
                          const std::vector<BLASRange> &blasRanges,
                          const std::vector<BVHNode> &blasNodes,
                          const std::vector<Transform> &transforms,
                          const BuildOptions &opts) {
        struct Box {
            float3 bmin, bmax;
            uint32_t inst;
        };
        std::vector<Box> boxes;
        boxes.reserve(instances.size());
        // 1) gather world-space AABBs per instance
        for (uint32_t i = 0; i < instances.size(); ++i) {
            const auto &inst = instances[i];
            const auto &xf = transforms[inst.transformIndex];
            uint32_t blasRangeIndex = inst.blasRangeIndex;
            const BLASRange br = blasRanges[blasRangeIndex];
            const BVHNode &root = blasNodes[br.firstNode];
            float3 wmin{FLT_MAX, FLT_MAX, FLT_MAX};
            float3 wmax{-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (int c = 0; c < 8; ++c) {
                const bool bx = c & 4, by = c & 2, bz = c & 1;
                const float3 pObj{
                    bx ? root.aabbMax.x() : root.aabbMin.x(),
                    by ? root.aabbMax.y() : root.aabbMin.y(),
                    bz ? root.aabbMax.z() : root.aabbMin.z()
                };
                float3 pW = toWorldPoint(pObj, xf);
                wmin = min(wmin, pW);
                wmax = max(wmax, pW);
            }
            boxes.push_back({wmin, wmax, i});
        }
        // 2) median-split build
        TLASResult R{};
        R.nodes.clear();
        R.nodes.reserve(std::max<size_t>(1, boxes.size() * 2));
        std::function<uint32_t(uint32_t, uint32_t)>
                build = [&](uint32_t start, uint32_t end)-> uint32_t {
                    const uint32_t n = static_cast<uint32_t>(R.nodes.size());
                    R.nodes.emplace_back();
                    TLASNode &N = R.nodes.back();
                    float3 bmin{FLT_MAX, FLT_MAX, FLT_MAX}, bmax{-FLT_MAX, -FLT_MAX, -FLT_MAX};
                    for (uint32_t i = start; i < end; ++i) {
                        bmin = min(bmin, boxes[i].bmin);
                        bmax = max(bmax, boxes[i].bmax);
                    }
                    N.aabbMin = bmin;
                    N.aabbMax = bmax;
                    const uint32_t count = end - start;
                    if (count == 1) {
                        N.count = 1; // leaf
                        N.leftChild = boxes[start].inst; // points to Instance index
                        N.rightChild = 0;
                    } else {
                        N.count = 0; // internal

                        float3 cmin{FLT_MAX, FLT_MAX, FLT_MAX}, cmax{-FLT_MAX, -FLT_MAX, -FLT_MAX};
                        for (uint32_t i = start; i < end; ++i) {
                            float3 cent = (boxes[i].bmin + boxes[i].bmax) * 0.5f;

                            cmin = min(cmin, cent);
                            cmax = max(cmax, cent);
                        }
                        float3 ext = cmax - cmin;
                        int axis = (ext.x() > ext.y() && ext.x() > ext.z()) ? 0 : (ext.y() > ext.z()) ? 1 : 2;
                        float pivot = (cmin[axis] + cmax[axis]) * 0.5f;

                        auto midIter = std::partition(boxes.begin() + start, boxes.begin() + end,
                                                      [&](const Box &b) {
                                                          float3 cc = (b.bmin + b.bmax) * 0.5f;
                                                          return cc[axis] < pivot;
                                                      });
                        int mid = int(midIter - boxes.begin());
                        if (mid == start || mid == end) mid = start + count / 2;

                        N.leftChild = build(start, mid);
                        N.rightChild = build(mid, end);
                    }
                    return n;
                };
        R.rootIndex = boxes.empty() ? UINT32_MAX : build(0, static_cast<uint32_t>(boxes.size()));
        return R;
    }

    void SceneBuild::buildBottomLevelBVHs(BuildProducts &buildProducts,
                                          const BuildOptions &buildOptions) {
        const std::size_t meshCount = buildProducts.meshRanges.size();
        const std::size_t pointCloudCount = buildProducts.pointCloudRanges.size();

        std::vector<uint32_t> meshRangeToBlasRange(meshCount, UINT32_MAX);
        std::vector<uint32_t> pointRangeToBlasRange(pointCloudCount, UINT32_MAX);

        // Mesh BLAS
        for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
            const MeshRange &meshRange = buildProducts.meshRanges[meshIndex];

            BLASResult blasResult = buildMeshBLAS(
                meshIndex,
                meshRange,
                buildProducts.triangles,
                buildProducts.vertices,
                buildOptions
            );

            const uint32_t globalTriStart = meshRange.firstTri;

            // Reorder triangles into BVH order
            std::vector<Triangle> reorderedTriangles;
            reorderedTriangles.reserve(blasResult.localTriangles.size());

            for (uint32_t localTriangleIndex: blasResult.triPermutation) {
                Triangle triangle = blasResult.localTriangles[localTriangleIndex];
                // Convert vertex indices back to global space
                triangle.v0 += meshRange.firstVert;
                triangle.v1 += meshRange.firstVert;
                triangle.v2 += meshRange.firstVert;
                reorderedTriangles.push_back(triangle);
            }

            std::copy(reorderedTriangles.begin(), reorderedTriangles.end(),
                      buildProducts.triangles.begin() + globalTriStart);

            const uint32_t firstNode = static_cast<uint32_t>(buildProducts.bottomLevelNodes.size());

            // Patch leaf node triangle indices into global space
            for (BVHNode &node: blasResult.nodes) {
                if (node.isLeaf()) {
                    node.leftFirst += globalTriStart;
                }
            }

            // Append nodes and record BLAS range
            buildProducts.bottomLevelNodes.insert(buildProducts.bottomLevelNodes.end(),
                                                  blasResult.nodes.begin(),
                                                  blasResult.nodes.end());

            const uint32_t nodeCount = static_cast<uint32_t>(blasResult.nodes.size());
            const uint32_t blasRangeIndex = static_cast<uint32_t>(buildProducts.bottomLevelRanges.size());

            buildProducts.bottomLevelRanges.push_back({firstNode, nodeCount});
            buildProducts.pointPackedBvhRanges.push_back({0u, 0u});
            buildProducts.pointQbvhRanges.push_back({0u, 0u});
            meshRangeToBlasRange[meshIndex] = blasRangeIndex;

            //{
            //    // One file per mesh BLAS (by mesh index)
            //    std::string meshBlasPath = "mesh_blas_" + std::to_string(meshIndex) + ".csv";
            //    write_blas_csv(buildProducts.bottomLevelNodes,
            //                   buildProducts.bottomLevelRanges[blasRangeIndex],
            //                   meshBlasPath.c_str());
            //}
        }

        // Point cloud BLAS
        for (uint32_t pointCloudIndex = 0; pointCloudIndex < pointCloudCount; ++pointCloudIndex) {
            const PointCloudRange &pointCloudRange = buildProducts.pointCloudRanges[pointCloudIndex];

            BLASResult blasResult = buildPointCloudBLAS(
                pointCloudIndex,
                pointCloudRange,
                buildProducts.points,
                buildOptions
            );

            const uint32_t globalPointStart = pointCloudRange.firstPoint;

            // Append global primitive indices in BVH order.
            // pointPermutation[bvhSlot] = primitiveIndex into buildProducts.points[]
            const uint32_t globalPermutationStart =
                static_cast<uint32_t>(buildProducts.pointPermutation.size());

            buildProducts.pointPermutation.reserve(
                buildProducts.pointPermutation.size() + blasResult.pointPermutation.size());
            buildProducts.pointTraversalData.reserve(
                buildProducts.pointTraversalData.size() + blasResult.pointPermutation.size());

            for (uint32_t localPointIndex : blasResult.pointPermutation) {
                const uint32_t primitiveIndex = globalPointStart + localPointIndex;
                buildProducts.pointPermutation.push_back(primitiveIndex);
                buildProducts.pointTraversalData.push_back(
                    makeSurfelTraversalData(buildProducts.points[primitiveIndex], primitiveIndex));
            }

            const uint32_t firstNode = static_cast<uint32_t>(buildProducts.bottomLevelNodes.size());

            for (BVHNode &node : blasResult.nodes) {
                if (node.isLeaf()) {
                    node.leftFirst += globalPermutationStart;
                }
            }

            // Append nodes and record BLAS range
            buildProducts.bottomLevelNodes.insert(buildProducts.bottomLevelNodes.end(),
                                                  blasResult.nodes.begin(),
                                                  blasResult.nodes.end());

            const uint32_t nodeCount = static_cast<uint32_t>(blasResult.nodes.size());
            const uint32_t blasRangeIndex = static_cast<uint32_t>(buildProducts.bottomLevelRanges.size());

            buildProducts.bottomLevelRanges.push_back({firstNode, nodeCount});
            buildProducts.pointPackedBvhRanges.push_back({0u, 0u});
            buildProducts.pointQbvhRanges.push_back({0u, 0u});
            pointRangeToBlasRange[pointCloudIndex] = blasRangeIndex;

            const std::vector<PackedPointBVHNode> packedNodes = makePackedPointBvhNodes(blasResult.nodes);
            const uint32_t packedFirstNode = static_cast<uint32_t>(buildProducts.pointPackedBvhNodes.size());
            buildProducts.pointPackedBvhNodes.insert(buildProducts.pointPackedBvhNodes.end(),
                                                     packedNodes.begin(),
                                                     packedNodes.end());
            buildProducts.pointPackedBvhRanges[blasRangeIndex] = {
                packedFirstNode,
                static_cast<uint32_t>(packedNodes.size())
            };

            std::vector<PointQBVHRefitSources> sources;
            const auto qbvhNodes = makePackedPointQbvhNodes(blasResult.nodes, sources);
            buildProducts.pointQbvhSources.insert(buildProducts.pointQbvhSources.end(), sources.begin(), sources.end());
            const uint32_t qbvhFirstNode = static_cast<uint32_t>(buildProducts.pointQbvhNodes.size());
            buildProducts.pointQbvhNodes.insert(buildProducts.pointQbvhNodes.end(),
                                                qbvhNodes.begin(),
                                                qbvhNodes.end());
            buildProducts.pointQbvhRanges[blasRangeIndex] = {
                qbvhFirstNode,
                static_cast<uint32_t>(qbvhNodes.size())
            };
            //{
            //    // One file per point cloud BLAS (by point cloud index)
            //    std::string pointCloudBlasPath =
            //        "pointcloud_blas_" + std::to_string(pointCloudIndex) + ".csv";
            //    write_blas_csv(buildProducts.bottomLevelNodes,
            //                   buildProducts.bottomLevelRanges[blasRangeIndex],
            //                   pointCloudBlasPath.c_str());
            //}
        }

        // Map instances to BLAS ranges
        for (InstanceRecord &instanceRecord: buildProducts.instances) {
            if (instanceRecord.geometryType == GeometryType::Mesh) {
                instanceRecord.blasRangeIndex = meshRangeToBlasRange[instanceRecord.geometryIndex];
            } else {
                instanceRecord.blasRangeIndex = pointRangeToBlasRange[instanceRecord.geometryIndex];
            }
        }
    }

    void SceneBuild::buildTopLevelBVH(BuildProducts &buildProducts,
                                      const BuildOptions &buildOptions) {
        TLASResult tlasResult = buildTLAS(
            buildProducts.instances,
            buildProducts.bottomLevelRanges,
            buildProducts.bottomLevelNodes,
            buildProducts.transforms,
            buildOptions
        );

        buildProducts.topLevelNodes = std::move(tlasResult.nodes);

        // Optional debug:
        //write_tlas_dot(buildProducts.topLevelNodes, "tlas.dot");
        //write_tlas_csv(buildProducts.topLevelNodes, "tlas.csv");
    }

    float SceneBuild::computeDiffuseSurfaceAreaWorld(const BuildProducts &buildProducts) {
        float totalDiffuseArea = 0.0f;

        for (const InstanceRecord &instanceRecord: buildProducts.instances) {
            if (instanceRecord.geometryType != GeometryType::Mesh)
                continue;

            const GPUMaterial &material = buildProducts.materials[instanceRecord.materialIndex];
            if (material.isEmissive())
                continue;

            const MeshRange &meshRange = buildProducts.meshRanges[instanceRecord.geometryIndex];
            const Transform &xf = buildProducts.transforms[instanceRecord.transformIndex];

            for (uint32_t localTri = 0; localTri < meshRange.triCount; ++localTri) {
                const uint32_t triIndex = meshRange.firstTri + localTri;
                const Triangle &tri = buildProducts.triangles[triIndex];

                const float3 p0W = toWorldPoint(buildProducts.vertices[tri.v0].pos, xf);
                const float3 p1W = toWorldPoint(buildProducts.vertices[tri.v1].pos, xf);
                const float3 p2W = toWorldPoint(buildProducts.vertices[tri.v2].pos, xf);

                totalDiffuseArea += triangleArea(p0W, p1W, p2W);
            }
        }
        return totalDiffuseArea;
    }
}
