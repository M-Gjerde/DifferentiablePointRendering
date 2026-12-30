// IntersectionKernels.h
#pragma once

#include <sycl/sycl.hpp>
#include <limits>
#include <type_traits>

#include <Renderer/GPUDataStructures.h>
#include "KernelHelpers.h"

namespace Pale {
    // -----------------------------------------------------------------------------
    // Utilities
    // -----------------------------------------------------------------------------

    SYCL_EXTERNAL inline void addRenderProfileCounter(uint64_t *counter, uint64_t amount) {
        if (amount == 0u) {
            return;
        }

        sycl::atomic_ref<
            uint64_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space> atomicCounter(*counter);
        atomicCounter.fetch_add(amount);
    }

    SYCL_EXTERNAL inline void incrementPrimalActivityCounter(uint32_t &counter) {
        sycl::atomic_ref<
            uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space> atomicCounter(counter);
        atomicCounter.fetch_add(1u);
    }

    SYCL_EXTERNAL inline void accumulatePrimalActivityScore(float &score, float contribution) {
        if (!(contribution > 0.0f) || !sycl::isfinite(contribution)) return;
        sycl::atomic_ref<
            float,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space> atomicScore(score);
        atomicScore.fetch_add(contribution);
    }

    SYCL_EXTERNAL inline void flushMeshBvhProfile(
        const GPUSceneBuffers &scene,
        uint64_t nodeTests,
        uint64_t nodeHits,
        uint64_t triangleTests,
        uint64_t triangleHits) {
        RenderProfilingCounters *counters = scene.profileCounters;
        if (counters == nullptr) {
            return;
        }

        addRenderProfileCounter(&counters->blasMeshNodeTests, nodeTests);
        addRenderProfileCounter(&counters->blasMeshNodeHits, nodeHits);
        addRenderProfileCounter(&counters->triangleTests, triangleTests);
        addRenderProfileCounter(&counters->triangleHits, triangleHits);
    }

    SYCL_EXTERNAL inline void flushPointBvhProfile(
        const GPUSceneBuffers &scene,
        uint64_t nodeTests,
        uint64_t nodeHits,
        uint64_t primitiveTests,
        uint64_t planeTests,
        uint64_t profileTests,
        uint64_t acceptedHits) {
        RenderProfilingCounters *counters = scene.profileCounters;
        if (counters == nullptr) {
            return;
        }

        addRenderProfileCounter(&counters->blasPointNodeTests, nodeTests);
        addRenderProfileCounter(&counters->blasPointNodeHits, nodeHits);
        addRenderProfileCounter(&counters->pointLeafPrimitiveTests, primitiveTests);
        addRenderProfileCounter(&counters->surfelPlaneTests, planeTests);
        addRenderProfileCounter(&counters->surfelProfileTests, profileTests);
        addRenderProfileCounter(&counters->surfelAcceptedHits, acceptedHits);
    }

    SYCL_EXTERNAL inline void flushTlasProfile(
        const GPUSceneBuffers &scene,
        uint64_t rayQueries,
        uint64_t nodeTests,
        uint64_t nodeHits,
        uint64_t leafInstances) {
        RenderProfilingCounters *counters = scene.profileCounters;
        if (counters == nullptr) {
            return;
        }

        addRenderProfileCounter(&counters->sceneRayQueries, rayQueries);
        addRenderProfileCounter(&counters->tlasNodeTests, nodeTests);
        addRenderProfileCounter(&counters->tlasNodeHits, nodeHits);
        addRenderProfileCounter(&counters->tlasLeafInstances, leafInstances);
    }


    struct ChildEntry {
        uint32_t nodeIndex;
        float tEntry;
    };

    template<int MaxN = 256>
    struct TraversalEntryStack {
        ChildEntry data[MaxN];
        int sp = 0;

        bool push(uint32_t nodeIndex, float tEntry) {
            if (sp >= MaxN) return false;
            data[sp++] = ChildEntry{nodeIndex, tEntry};
            return true;
        }

        ChildEntry pop() {
            if (sp <= 0) return ChildEntry{0u, 0.0f};
            return data[--sp];
        }

        bool empty() const { return sp == 0; }
    };

    template<int MaxN>
    SYCL_EXTERNAL inline void pushNearFarEntries(TraversalEntryStack<MaxN> &traversalStack,
                                                 uint32_t leftIndex, float leftTEntry,
                                                 uint32_t rightIndex, float rightTEntry) {
        if (leftTEntry <= rightTEntry) {
            traversalStack.push(rightIndex, rightTEntry);
            traversalStack.push(leftIndex, leftTEntry);
        } else {
            traversalStack.push(leftIndex, leftTEntry);
            traversalStack.push(rightIndex, rightTEntry);
        }
    }

    SYCL_EXTERNAL inline bool tryGetSinglePointCloudInstance(
        const GPUSceneBuffers &scene,
        uint32_t &instanceIndexOut) {
        if (scene.triangleCount != 0u || scene.tlasNodeCount != 1u) {
            return false;
        }

        const TLASNode &root = scene.tlasNodes[0];
        if (root.count != 1u) {
            return false;
        }

        const uint32_t instanceIndex = root.leftChild;
        if (scene.instances[instanceIndex].geometryType != GeometryType::PointCloud) {
            return false;
        }

        instanceIndexOut = instanceIndex;
        return true;
    }

    SYCL_EXTERNAL inline bool tryGetPackedPointBvhRange(
        const GPUSceneBuffers &scene,
        uint32_t blasRangeIndex,
        BLASRange &packedRangeOut) {
        if (scene.pointPackedBvhNodes == nullptr || scene.pointPackedBvhRanges == nullptr) {
            return false;
        }
        if (blasRangeIndex >= scene.pointPackedBvhRangeCount) {
            return false;
        }

        const BLASRange packedRange = scene.pointPackedBvhRanges[blasRangeIndex];
        if (packedRange.nodeCount == 0u) {
            return false;
        }
        if (packedRange.firstNode + packedRange.nodeCount > scene.pointPackedBvhNodeCount) {
            return false;
        }

        packedRangeOut = packedRange;
        return true;
    }

    SYCL_EXTERNAL inline bool packedPointBvhSideValid(uint32_t childIndex, uint32_t childCount) {
        return childIndex != UINT32_MAX || childCount > 0u;
    }

    SYCL_EXTERNAL inline bool tryGetPointQbvhRange(
        const GPUSceneBuffers &scene,
        uint32_t blasRangeIndex,
        BLASRange &qbvhRangeOut) {
        if (scene.pointQbvhNodes == nullptr || scene.pointQbvhRanges == nullptr) {
            return false;
        }
        if (blasRangeIndex >= scene.pointQbvhRangeCount) {
            return false;
        }

        const BLASRange qbvhRange = scene.pointQbvhRanges[blasRangeIndex];
        if (qbvhRange.nodeCount == 0u) {
            return false;
        }
        if (qbvhRange.firstNode + qbvhRange.nodeCount > scene.pointQbvhNodeCount) {
            return false;
        }

        qbvhRangeOut = qbvhRange;
        return true;
    }

    SYCL_EXTERNAL inline bool pointQbvhChildValid(const PackedPointQBVHNode &node, uint32_t slot) {
        return node.childIndex[slot] != UINT32_MAX;
    }

    struct PointQBVHTraversalEntry {
        uint32_t childIndex;
        uint32_t childCount;
        float tEntry;
    };

    template<int MaxN = 64>
    struct PointQBVHTraversalStack {
        PointQBVHTraversalEntry data[MaxN];
        int sp = 0;

        bool push(uint32_t childIndex, uint32_t childCount, float tEntry) {
            if (sp >= MaxN) return false;
            data[sp++] = PointQBVHTraversalEntry{childIndex, childCount, tEntry};
            return true;
        }

        PointQBVHTraversalEntry pop() {
            if (sp <= 0) return PointQBVHTraversalEntry{0u, 0u, 0.0f};
            return data[--sp];
        }

        bool empty() const { return sp == 0; }
    };

    // Keep all four child results in registers. Adjacent strict comparisons
    // preserve slot order on equal entry distances, as in stable insertion sort.
    template<int MaxN>
    SYCL_EXTERNAL inline PointQBVHTraversalEntry visitPointQbvhNode(
        PointQBVHTraversalStack<MaxN> &stack, const PackedPointQBVHNode &node,
        const Ray &ray, const float3 &inverseDirection, float limit,
        bool profile, uint64_t &tests, uint64_t &hits) {
        const auto child = [&](uint32_t slot) {
            const bool valid = pointQbvhChildValid(node, slot);
            // Test the three slab conditions together. All four slots, including
            // empty ones, have initialized bounds. Only the mask excludes them.
            const auto o = ray.origin;
            const auto inv = inverseDirection;
            const float x0 = (node.minX[slot] - o.x()) * inv.x();
            const float x1 = (node.maxX[slot] - o.x()) * inv.x();
            const float y0 = (node.minY[slot] - o.y()) * inv.y();
            const float y1 = (node.maxY[slot] - o.y()) * inv.y();
            const float z0 = (node.minZ[slot] - o.z()) * inv.z();
            const float z1 = (node.maxZ[slot] - o.z()) * inv.z();
            const float lo = sycl::fmax(sycl::fmax(sycl::fmin(x0, x1), sycl::fmin(y0, y1)), sycl::fmin(z0, z1));
            const float hi = sycl::fmin(sycl::fmin(sycl::fmax(x0, x1), sycl::fmax(y0, y1)), sycl::fmax(z0, z1));
            const float entry = sycl::fmax(lo, sycl::fmax(ray.minimumT, RayEpsilon));
            const bool hit = valid & (lo <= hi) & (hi > ray.minimumT) & (lo <= limit);
            if (profile) {
                tests += valid;
                hits += hit;
            }
            return PointQBVHTraversalEntry{hit ? node.childIndex[slot] : UINT32_MAX,
                                           node.childCount[slot], hit ? entry : std::numeric_limits<float>::infinity()};
        };
        auto a = child(0), b = child(1), c = child(2), d = child(3);
        const auto order = [](PointQBVHTraversalEntry &left, PointQBVHTraversalEntry &right) {
            if (right.tEntry < left.tEntry) {
                const auto temp = left;
                left = right;
                right = temp;
            }
        };
        order(a, b);
        order(c, d);
        order(b, c);
        order(a, b);
        order(c, d);
        order(b, c);
        const auto push = [&](const PointQBVHTraversalEntry &item) {
            if (item.childIndex != UINT32_MAX)
                stack.push(item.childIndex, item.childCount, item.tEntry);
        };
        push(d);
        push(c);
        push(b);
        // Continue with the nearest child in registers instead of spilling
        // and immediately reloading it from the per-ray stack.
        return a;
    }

    // -----------------------------------------------------------------------------
    // Triangle BLAS. Test PBR coverage before tightening the closest distance
    // so a cutout cannot discard another triangle farther along the same ray.
    // -----------------------------------------------------------------------------
    template <bool countQueries = true>
    SYCL_EXTERNAL static bool intersectBLASMesh(const Ray& rayObject, uint32_t geometryIndex, LocalHit& localHitOut,
                                                const GPUSceneBuffers& scene, const Transform& transform,
                                                float tMin = 0.0f, uint32_t pbrIndex = kInvalidIndex) {
        const BLASRange &blasRange = scene.blasRanges[geometryIndex];
        const BVHNode *bvhNodes = scene.blasNodes + blasRange.firstNode;
        const Triangle *triangles = scene.triangles;
        const Vertex *vertices = scene.vertices;

        float bestTHit = std::numeric_limits<float>::infinity();
        bool hitAnyTriangle = false;
        const float3 inverseDirection = safeInvDir(rayObject.direction);
        const bool profileEnabled = countQueries && scene.profileCounters != nullptr;
        uint64_t profileNodeTests = 0u;
        uint64_t profileNodeHits = 0u;
        uint64_t profileTriangleTests = 0u;
        uint64_t profileTriangleHits = 0u;

        TraversalEntryStack<64> traversalStack;
        float rootTEntry = 0.0f;
        if (profileEnabled) ++profileNodeTests;
        if (slabIntersectAABB(rayObject, bvhNodes[0], inverseDirection, bestTHit, rootTEntry)) {
            if (profileEnabled) ++profileNodeHits;
            traversalStack.push(0u, rootTEntry);
        }

        while (!traversalStack.empty()) {
            const ChildEntry stackEntry = traversalStack.pop();
            if (stackEntry.tEntry > bestTHit) {
                continue;
            }
            const uint32_t nodeIndex = stackEntry.nodeIndex;
            const BVHNode &node = bvhNodes[nodeIndex];

            if (node.triCount == 0) {
                // Internal: left child is node.leftFirst, right child is node.leftFirst + 1
                const uint32_t leftIndex = node.leftFirst;
                const uint32_t rightIndex = node.leftFirst + 1;

                float leftTEntry = std::numeric_limits<float>::infinity();
                float rightTEntry = std::numeric_limits<float>::infinity();

                if (profileEnabled) profileNodeTests += 2u;
                const bool hitLeft = slabIntersectAABB(rayObject, bvhNodes[leftIndex], inverseDirection, bestTHit,
                                                       leftTEntry);
                const bool hitRight = slabIntersectAABB(rayObject, bvhNodes[rightIndex], inverseDirection, bestTHit,
                                                        rightTEntry);
                if (profileEnabled) {
                    profileNodeHits += static_cast<uint64_t>(hitLeft) + static_cast<uint64_t>(hitRight);
                }

                if (hitLeft && hitRight) {
                    pushNearFarEntries(traversalStack, leftIndex, leftTEntry, rightIndex, rightTEntry);
                } else if (hitLeft) {
                    traversalStack.push(leftIndex, leftTEntry);
                } else if (hitRight) {
                    traversalStack.push(rightIndex, rightTEntry);
                }
                continue;
            }

            // Leaf: test triangles
            for (uint32_t i = 0; i < node.triCount; ++i) {
                uint32_t triangleIndex = node.leftFirst + i; // global index
                const Triangle &tri = triangles[triangleIndex];

                const float3 A = vertices[tri.v0].pos;
                const float3 B = vertices[tri.v1].pos;
                const float3 C = vertices[tri.v2].pos;

                float t = FLT_MAX, u = 0.0f, v = 0.0f;
                if (profileEnabled) ++profileTriangleTests;
                if (intersectTriangle(rayObject, A, B, C, t, u, v, tMin) && t < bestTHit) {
                    if (profileEnabled) ++profileTriangleHits;
                    float alpha = 1.f;
                    if (pbrIndex != kInvalidIndex) {
                        // glTF defines a reversed world-space winding for a
                        // mirrored node. In object space winding is invariant.
                        const auto& material = scene.pbrMaterials[pbrIndex];
                        const bool volume = material.thickness > 0.f && material.transmission > 0.f;
                        if (!material.doubleSided && !volume &&
                            dot(cross(B - A, C - A), rayObject.direction) >= 0.f)
                            continue;
                        if (material.alphaMode != pbr::Alpha::Opaque) {
                            alpha = meshOpacity(scene, pbrIndex, triangleIndex, float2{u, v});
                            if (!(alpha > 0.f)) continue;
                        }
                    }
                    bestTHit = t;
                    hitAnyTriangle = true;
                    localHitOut.t = t;
                    localHitOut.primitiveIndex = triangleIndex;
                    localHitOut.barycentric = {u, v};
                    localHitOut.alpha = alpha;

                    localHitOut.worldHit = toWorldPoint(rayObject.origin + t * rayObject.direction, transform);
                }
            }
        }

        if constexpr (countQueries)
            flushMeshBvhProfile(scene, profileNodeTests, profileNodeHits, profileTriangleTests, profileTriangleHits);
        return hitAnyTriangle;
    }

    // ----------------------------------------------------------------------------
    // Point-cloud BLAS: single closest-hit query (no event list, no sorting).
    // Returns the first (nearest) surfel intersection in (ray.tMin, ray.tMax).
    // ----------------------------------------------------------------------------
    template <bool countQueries = true>
    SYCL_EXTERNAL static bool intersectBLASPointCloudFirstHit(const Ray& rayObject, uint32_t blasRangeIndex,
                                                              LocalHit& localHitOut, const GPUSceneBuffers& scene) {
        const BLASRange &blasRange = scene.blasRanges[blasRangeIndex];
        const BVHNode *bvhNodes = scene.blasNodes + blasRange.firstNode;
        if (scene.pointTraversalData == nullptr) {
            return false;
        }


        bool hitAny = false;
        float bestTHit = std::numeric_limits<float>::infinity();
        uint32_t bestSurfelIndex = 0u;

        float bestAlphaGeomAtHit = 0.0f;
        float3 bestHitLocal{0.0f};

        const float3 inverseDirection = safeInvDir(rayObject.direction);
        const bool profileEnabled = countQueries && scene.profileCounters != nullptr;
        uint64_t profileNodeTests = 0u;
        uint64_t profileNodeHits = 0u;
        uint64_t profilePrimitiveTests = 0u;
        uint64_t profilePlaneTests = 0u;
        uint64_t profileProfileTests = 0u;
        uint64_t profileAcceptedHits = 0u;

        BLASRange qbvhRange{};
        if (tryGetPointQbvhRange(scene, blasRangeIndex, qbvhRange)) {
            const PackedPointQBVHNode *qbvhNodes = scene.pointQbvhNodes + qbvhRange.firstNode;

            auto processQbvhLeaf = [&](uint32_t firstTraversalIndex, uint32_t traversalCount) {
                for (uint32_t primitiveOffset = 0; primitiveOffset < traversalCount; ++primitiveOffset) {
                    const uint32_t traversalIndex = firstTraversalIndex + primitiveOffset;
                    const SurfelTraversalData &surfel = scene.pointTraversalData[traversalIndex];
                    const uint32_t primitiveIndex = surfel.primitiveIndex;
                    if (profileEnabled) ++profilePrimitiveTests;

                    float tHitLocal = 0.0f;
                    float alphaGeom = 0.0f;

                    if (profileEnabled) {
                        ++profilePlaneTests;
                    }
                    if (!intersectSurfel(rayObject, surfel, RayEpsilon, bestTHit, tHitLocal,
                                                                RayEpsilon)) {
                        continue;
                    }

                    const float3 hitLocal = rayObject.origin + tHitLocal * rayObject.direction;
                    const float2 uv = phiInverse(hitLocal, surfel);
                    if (profileEnabled) ++profileProfileTests;
                    if (!opacityBeta(uv[0], uv[1], surfel, &alphaGeom) || alphaGeom <= 0.0f) {
                        continue;
                    }

                    if (profileEnabled) ++profileAcceptedHits;
                    hitAny = true;
                    bestTHit = tHitLocal;
                    bestSurfelIndex = primitiveIndex;
                    bestHitLocal = hitLocal;
                    bestAlphaGeomAtHit = alphaGeom;
                }
            };

            PointQBVHTraversalStack<64> traversalStack;
            PointQBVHTraversalEntry next{0u, 0u, 0.0f};
            while (true) {
                if (next.tEntry <= bestTHit) {
                    if (next.childCount > 0u) {
                        processQbvhLeaf(next.childIndex, next.childCount);
                    } else {
                        next = visitPointQbvhNode(traversalStack, qbvhNodes[next.childIndex], rayObject,
                                                  inverseDirection, bestTHit, profileEnabled,
                                                  profileNodeTests, profileNodeHits);
                        if (next.childIndex != UINT32_MAX) continue;
                    }
                }
                if (traversalStack.empty()) break;
                next = traversalStack.pop();
            }

            if (!hitAny) {
                if constexpr (countQueries)
                    flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests,
                                         profilePlaneTests, profileProfileTests, profileAcceptedHits);
                return false;
            }

            localHitOut.t = bestTHit;
            localHitOut.primitiveIndex = bestSurfelIndex;
            localHitOut.alpha = bestAlphaGeomAtHit;
            localHitOut.worldHit = bestHitLocal;

            if constexpr (countQueries)
                flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                     profileProfileTests, profileAcceptedHits);
            return true;
        }

        BLASRange packedRange{};
        if (tryGetPackedPointBvhRange(scene, blasRangeIndex, packedRange)) {
            const PackedPointBVHNode *packedNodes = scene.pointPackedBvhNodes + packedRange.firstNode;

            auto processPackedLeaf = [&](uint32_t firstTraversalIndex, uint32_t traversalCount) {
                for (uint32_t primitiveOffset = 0; primitiveOffset < traversalCount; ++primitiveOffset) {
                    const uint32_t traversalIndex = firstTraversalIndex + primitiveOffset;
                    const SurfelTraversalData &surfel = scene.pointTraversalData[traversalIndex];
                    const uint32_t primitiveIndex = surfel.primitiveIndex;
                    if (profileEnabled) ++profilePrimitiveTests;

                    float tHitLocal = 0.0f;
                    float alphaGeom = 0.0f;

                    if (profileEnabled) {
                        ++profilePlaneTests;
                    }
                    if (!intersectSurfel(rayObject, surfel, RayEpsilon, bestTHit, tHitLocal,
                                                                RayEpsilon)) {
                        continue;
                    }

                    const float3 hitLocal = rayObject.origin + tHitLocal * rayObject.direction;
                    const float2 uv = phiInverse(hitLocal, surfel);
                    if (profileEnabled) ++profileProfileTests;
                    if (!opacityBeta(uv[0], uv[1], surfel, &alphaGeom) || alphaGeom <= 0.0f) {
                        continue;
                    }

                    if (profileEnabled) ++profileAcceptedHits;
                    hitAny = true;
                    bestTHit = tHitLocal;
                    bestSurfelIndex = primitiveIndex;
                    bestHitLocal = hitLocal;
                    bestAlphaGeomAtHit = alphaGeom;
                }
            };

            TraversalEntryStack<64> traversalStack;
            traversalStack.push(0u, 0.0f);

            while (!traversalStack.empty()) {
                const ChildEntry stackEntry = traversalStack.pop();
                if (stackEntry.tEntry > bestTHit) {
                    continue;
                }

                const PackedPointBVHNode &node = packedNodes[stackEntry.nodeIndex];
                const bool leftValid = packedPointBvhSideValid(node.leftIndex, node.leftCount);
                const bool rightValid = packedPointBvhSideValid(node.rightIndex, node.rightCount);

                float leftTEntry = std::numeric_limits<float>::infinity();
                float rightTEntry = std::numeric_limits<float>::infinity();
                if (profileEnabled) {
                    profileNodeTests += static_cast<uint64_t>(leftValid) + static_cast<uint64_t>(rightValid);
                }

                const bool hitLeft = leftValid && slabIntersectAABB(
                    rayObject, node.leftAabbMin, node.leftAabbMax, inverseDirection, bestTHit, leftTEntry);
                const bool hitRight = rightValid && slabIntersectAABB(
                    rayObject, node.rightAabbMin, node.rightAabbMax, inverseDirection, bestTHit, rightTEntry);

                if (profileEnabled) {
                    profileNodeHits += static_cast<uint64_t>(hitLeft) + static_cast<uint64_t>(hitRight);
                }

                if (hitLeft && node.leftCount > 0u) {
                    processPackedLeaf(node.leftIndex, node.leftCount);
                }
                if (hitRight && node.rightCount > 0u) {
                    processPackedLeaf(node.rightIndex, node.rightCount);
                }

                const bool pushLeft = hitLeft && node.leftCount == 0u;
                const bool pushRight = hitRight && node.rightCount == 0u;
                if (pushLeft && pushRight) {
                    pushNearFarEntries(traversalStack, node.leftIndex, leftTEntry, node.rightIndex, rightTEntry);
                } else if (pushLeft) {
                    traversalStack.push(node.leftIndex, leftTEntry);
                } else if (pushRight) {
                    traversalStack.push(node.rightIndex, rightTEntry);
                }
            }

            if (!hitAny) {
                if constexpr (countQueries)
                    flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests,
                                         profilePlaneTests, profileProfileTests, profileAcceptedHits);
                return false;
            }

            localHitOut.t = bestTHit;
            localHitOut.primitiveIndex = bestSurfelIndex;
            localHitOut.alpha = bestAlphaGeomAtHit;
            localHitOut.worldHit = bestHitLocal;

            if constexpr (countQueries)
                flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                     profileProfileTests, profileAcceptedHits);
            return true;
        }

        TraversalEntryStack<64> traversalStack;
        float rootTEntry = 0.0f;
        if (profileEnabled) ++profileNodeTests;
        if (slabIntersectAABB(rayObject, bvhNodes[0], inverseDirection, bestTHit, rootTEntry)) {
            if (profileEnabled) ++profileNodeHits;
            traversalStack.push(0u, rootTEntry);
        }

        while (!traversalStack.empty()) {
            const ChildEntry stackEntry = traversalStack.pop();
            if (stackEntry.tEntry > bestTHit) {
                continue;
            }
            const uint32_t nodeIndex = stackEntry.nodeIndex;
            const BVHNode &node = bvhNodes[nodeIndex];

            if (node.triCount == 0) {
                const uint32_t leftIndex = node.leftFirst;
                const uint32_t rightIndex = node.leftFirst + 1;

                float leftTEntry = std::numeric_limits<float>::infinity();
                float rightTEntry = std::numeric_limits<float>::infinity();

                if (profileEnabled) profileNodeTests += 2u;
                const bool hitLeft = slabIntersectAABB(rayObject, bvhNodes[leftIndex], inverseDirection, bestTHit,
                                                       leftTEntry);
                const bool hitRight = slabIntersectAABB(rayObject, bvhNodes[rightIndex], inverseDirection, bestTHit,
                                                        rightTEntry);
                if (profileEnabled) {
                    profileNodeHits += static_cast<uint64_t>(hitLeft) + static_cast<uint64_t>(hitRight);
                }

                if (hitLeft && hitRight) {
                    pushNearFarEntries(traversalStack, leftIndex, leftTEntry, rightIndex, rightTEntry);
                } else if (hitLeft) {
                    traversalStack.push(leftIndex, leftTEntry);
                } else if (hitRight) {
                    traversalStack.push(rightIndex, rightTEntry);
                }
                continue;
            }

            // Leaf: test surfels
            for (uint32_t primitiveOffset = 0; primitiveOffset < node.triCount; ++primitiveOffset) {
                const uint32_t traversalIndex = node.leftFirst + primitiveOffset;
                const SurfelTraversalData &surfel = scene.pointTraversalData[traversalIndex];
                const uint32_t primitiveIndex = surfel.primitiveIndex;
                if (profileEnabled) ++profilePrimitiveTests;

                float tHitLocal = 0.0f;
                float alphaGeom = 0.0f;

                if (profileEnabled) {
                    ++profilePlaneTests;
                }
                if (!intersectSurfel(rayObject, surfel, RayEpsilon, bestTHit, tHitLocal,
                                                            RayEpsilon))
                    continue;

                float3 hitLocal = rayObject.origin + tHitLocal * rayObject.direction;
                const float2 uv = phiInverse(hitLocal, surfel);
                if (profileEnabled) ++profileProfileTests;
                if (!opacityBeta(uv[0], uv[1], surfel, &alphaGeom) || alphaGeom <= 0.0f) {
                    continue;
                }

                // Keep closest
                if (profileEnabled) ++profileAcceptedHits;
                hitAny = true;
                bestTHit = tHitLocal;
                bestSurfelIndex = primitiveIndex;
                bestHitLocal = hitLocal;
                bestAlphaGeomAtHit = alphaGeom;
            }
        }

        if (!hitAny) {
            if constexpr (countQueries)
                flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                     profileProfileTests, profileAcceptedHits);
            return false;
        }

        // Populate output hit.
        // Note: exact field names depend on your LocalHit definition.
        localHitOut.t = bestTHit;
        localHitOut.primitiveIndex = bestSurfelIndex;

        // For this "first hit" query there is no prior absorption handled here.
        // If you want per-ray compositing, use alphaGeom at the caller.
        localHitOut.alpha = bestAlphaGeomAtHit;

        localHitOut.worldHit = bestHitLocal;

        if constexpr (countQueries)
            flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                 profileProfileTests, profileAcceptedHits);
        return true;
    }

    // A forward connection to a mesh lamp consumes just depth and
    // effective opacity. Replay also needs the full geometric hit.
    struct TransmissionHit {
        float tWorld, alpha;
    };
    // Visibility to a surfel also needs the primitive ID for the sampled
    // endpoint. Only replay needs the position and UV for its pullback.
    struct SurfelShadowHit {
        float tWorld;
        uint32_t primitiveIndex;
        float alphaGeom;
    };

    // Keep BVH traversal and the large hit buffers out of each inlined
    // continuation, particularly in the combined shadow and replay kernels.
    // When slots is supplied, hits[slots[i]] is the i-th nearest hit.
    // Otherwise the hit records themselves are returned in depth order.
    template <bool countQueries = true, bool needEmitterFacing = true, class Record = LocalSurfelLayerHit>
    [[gnu::noinline]] SYCL_EXTERNAL static uint32_t collectBLASPointCloudLocalLayer(
        const Ray& rayWorld, const Ray& rayObject, uint32_t blasRangeIndex, const Transform& transform, float tMinWorld,
        float tMaxWorld, Record* localHits, uint32_t maxLocalHitCount, const GPUSceneBuffers& scene,
        uint32_t core = 0, float lookaheadDepth = 0.f, uint32_t* slots = nullptr) {
        tMinWorld = sycl::fmax(tMinWorld, rayWorld.minimumT);
        if (maxLocalHitCount == 0u) {
            return 0u;
        }
        if (scene.pointTraversalData == nullptr) {
            return 0u;
        }

        const BLASRange &blasRange = scene.blasRanges[blasRangeIndex];
        const BVHNode *bvhNodes = scene.blasNodes + blasRange.firstNode;
        const float3 inverseDirectionObject = safeInvDir(rayObject.direction);
        const float4 objectDirection4 = transform.worldToObject * float4{rayWorld.direction, 0.0f};
        const float3 objectDirection{objectDirection4.x(), objectDirection4.y(), objectDirection4.z()};
        const float objectTPerWorldT = sycl::fmax(
            sycl::sqrt(dot(objectDirection, objectDirection)),
            RayEpsilon);
        const float infinity = std::numeric_limits<float>::infinity();
        const bool hasFiniteWorldTMax = tMaxWorld < infinity;
        float objectTMaxLimit = hasFiniteWorldTMax ? tMaxWorld * objectTPerWorldT : infinity;
        uint32_t localHitCount = 0u;
        const bool profileEnabled = countQueries && scene.profileCounters != nullptr;
        uint64_t profileNodeTests = 0u;
        uint64_t profileNodeHits = 0u;
        uint64_t profilePrimitiveTests = 0u;
        uint64_t profilePlaneTests = 0u;
        uint64_t profileProfileTests = 0u;
        uint64_t profileAcceptedHits = 0u;

        const auto makeHit = [&](const SurfelTraversalData& surfel, float t, float alpha, float3 position, float2 uv) {
            const auto id = surfel.primitiveIndex;
            if constexpr (std::is_same_v<Record, TransmissionHit>) {
                return TransmissionHit{t, sycl::clamp(scene.points[id].opacity * alpha, 0.f, 1.f)};
            } else if constexpr (std::is_same_v<Record, SurfelShadowHit>) {
                return SurfelShadowHit{t, id, alpha};
            } else {
                // Shadows use the sampled emitter normal directly.
                const bool facing = needEmitterFacing && surfel.isEmissive() &&
                                    emitterFacesRay(scene.points[id], transform, rayWorld);
                return LocalSurfelLayerHit{t, id, alpha, position, uv, facing};
            }
        };

        BLASRange qbvhRange{};
        if (tryGetPointQbvhRange(scene, blasRangeIndex, qbvhRange)) {
            const PackedPointQBVHNode *qbvhNodes = scene.pointQbvhNodes + qbvhRange.firstNode;

            // Insertion moves only depth and an index. A densely occluded ray
            // can otherwise copy every field of the trailing hits on each insert.
            struct Key { float depth; uint32_t slot; };
            // The unrolled prefix keeps the common small sort in registers.
            // Longer lists spill only their tail, up to the requested capacity.
            constexpr uint32_t headSize = 16u;
            static_assert(kMaxPointHitBatch <= headSize && headSize <= kMaxPointHitBatchWithLookahead);
            Key head[headSize];
#pragma unroll
            for (auto& k : head) k = {infinity, 0u};
            Key order[kMaxPointHitBatchWithLookahead];
            auto processQbvhLeaf = [&](uint32_t firstTraversalIndex, uint32_t traversalCount) {
                for (uint32_t primitiveOffset = 0u; primitiveOffset < traversalCount; ++primitiveOffset) {
                    const uint32_t traversalIndex = firstTraversalIndex + primitiveOffset;
                    const SurfelTraversalData &surfel = scene.pointTraversalData[traversalIndex];
                    if (profileEnabled) {
                        ++profilePrimitiveTests;
                        ++profilePlaneTests;
                    }
                    // A warp can reject some disks on depth and others on
                    // radius. Share one branch before the transform and pow.
                    const float denom = dot(surfel.normal(), rayObject.direction);
                    const bool parallel = sycl::fabs(denom) <= RayEpsilon;
                    const float tHitObject = dot(surfel.normal(), surfel.position() - rayObject.origin) /
                                             (parallel ? 1.f : denom);
                    const float3 hitPositionObject = rayObject.origin + tHitObject * rayObject.direction;
                    const float2 uv = phiInverse(hitPositionObject, surfel);
                    const float radiusSquared = uv[0] * uv[0] + uv[1] * uv[1];
                    if (parallel | (tHitObject <= RayEpsilon) |
                        (tHitObject >= objectTMaxLimit) | (radiusSquared > 1.0f))
                        continue;
                    const float3 hitPositionW = toWorldPoint(hitPositionObject, transform);
                    const float tHitWorld = dot(hitPositionW - rayWorld.origin, rayWorld.direction);
                    if (tHitWorld < tMinWorld || tHitWorld > tMaxWorld) {
                        continue;
                    }
                    float alphaGeom = 0.0f;
                    // Count opacityBeta invocations, excluding the early support/range rejects.
                    if (profileEnabled) ++profileProfileTests;
                    if (!opacityBeta(uv, surfel, &alphaGeom) || alphaGeom <= 0.0f) {
                        continue;
                    }

                    if (profileEnabled) ++profileAcceptedHits;
                    const bool full = localHitCount == maxLocalHitCount;
                    if (full && tHitWorld >= order[localHitCount - 1].depth) continue;
                    const uint32_t slot = full ? order[localHitCount - 1].slot : localHitCount++;
                    Key insert{tHitWorld, slot};
                    if (maxLocalHitCount > headSize) {
                        // Compare against the original key at every step. Once a key
                        // moves, equal-depth neighbors must move together.
#pragma unroll
                        for (auto& current : head) {
                            if (tHitWorld < current.depth) {
                                const Key old = current;
                                current = insert;
                                insert = old;
                            }
                        }
                    }
                    const uint32_t prefix = maxLocalHitCount > headSize ? headSize : 0u;
                    if (localHitCount > prefix) {
                        auto j = localHitCount - 1;
                        // A displaced head entry precedes any equal spill entries.
                        while (j > prefix && (insert.depth < order[j - 1].depth ||
                               (insert.slot != slot && insert.depth == order[j - 1].depth))) {
                            order[j] = order[j - 1];
                            --j;
                        }
                        order[j] = insert;
                    }
                    localHits[slot] = makeHit(surfel, tHitWorld, alphaGeom, hitPositionW, uv);

                    if (localHitCount == maxLocalHitCount)
                        objectTMaxLimit = sycl::fmin(objectTMaxLimit, order[localHitCount - 1].depth * objectTPerWorldT);
                    // Only core hits can seed a layer. The eighth key is
                    // a conservative bound for every supported core size.
                    // A fixed index keeps the prefix in registers.
                    if (core && localHitCount >= core) {
                        const float bound = maxLocalHitCount > headSize
                            ? head[kMaxPointHitBatch - 1].depth : order[core - 1].depth;
                        objectTMaxLimit = sycl::fmin(objectTMaxLimit, (bound + lookaheadDepth) * objectTPerWorldT);
                    }
                }
            };

            PointQBVHTraversalStack<64> traversalStack;
            PointQBVHTraversalEntry next{0u, 0u, 0.0f};
            // Descend to the next surviving leaf before running the plane
            // tests. Neighboring rays can take different numbers of internal
            // nodes but rejoin at the leaf loop. The per-ray order is unchanged.
            for (;;) {
                while (!next.childCount || next.tEntry > objectTMaxLimit) {
                    if (next.tEntry <= objectTMaxLimit) {
                        next = visitPointQbvhNode(traversalStack, qbvhNodes[next.childIndex], rayObject,
                                                  inverseDirectionObject, objectTMaxLimit, profileEnabled,
                                                  profileNodeTests, profileNodeHits);
                        if (next.childIndex != UINT32_MAX) continue;
                    }
                    if (traversalStack.empty()) break;
                    next = traversalStack.pop();
                }
                if (next.childIndex == UINT32_MAX || next.tEntry > objectTMaxLimit) break;
                processQbvhLeaf(next.childIndex, next.childCount);
                if (traversalStack.empty()) break;
                next = traversalStack.pop();
            }

            if (maxLocalHitCount > headSize) {
#pragma unroll
                for (uint32_t j = 0; j < headSize; ++j) order[j] = head[j];
            }
            // A transport walk can read this permutation directly. Other callers
            // need the ordered records, so apply it once in place for them.
            if (slots) {
                for (uint32_t i = 0; i < localHitCount; ++i) slots[i] = order[i].slot;
            } else {
                for (uint32_t i = 0; i < localHitCount; ++i) {
                    if (order[i].slot == i) continue;
                    const auto saved = localHits[i];
                    auto j = i;
                    while (order[j].slot != i) {
                        const auto src = order[j].slot;
                        localHits[j] = localHits[src];
                        order[j].slot = j;
                        j = src;
                    }
                    localHits[j] = saved;
                    order[j].slot = j;
                }
            }
            if constexpr (countQueries)
                flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                     profileProfileTests, profileAcceptedHits);
            return localHitCount;
        }

        BLASRange packedRange{};
        if (tryGetPackedPointBvhRange(scene, blasRangeIndex, packedRange)) {
            const PackedPointBVHNode *packedNodes = scene.pointPackedBvhNodes + packedRange.firstNode;

            auto processPackedLeaf = [&](uint32_t firstTraversalIndex, uint32_t traversalCount) {
                for (uint32_t primitiveOffset = 0u; primitiveOffset < traversalCount; ++primitiveOffset) {
                    const uint32_t traversalIndex = firstTraversalIndex + primitiveOffset;
                    const SurfelTraversalData &surfel = scene.pointTraversalData[traversalIndex];
                    if (profileEnabled) ++profilePrimitiveTests;


                    float tHitObject = 0.0f;
                    if (profileEnabled) ++profilePlaneTests;
                    if (!intersectSurfel(rayObject, surfel, RayEpsilon, objectTMaxLimit, tHitObject,
                                         RayEpsilon)) {
                        continue;
                    }

                    const float3 hitPositionObject = rayObject.origin + tHitObject * rayObject.direction;
                    const float2 uv = phiInverse(hitPositionObject, surfel);
                    // Preserve opacityBeta's exact support predicate before paying for a
                    // world transform. Its accepted-hit opacity calculation stays unchanged.
                    const float radiusSquared = uv[0] * uv[0] + uv[1] * uv[1];
                    if (radiusSquared > 1.0f) {
                        continue;
                    }
                    const float3 hitPositionW = toWorldPoint(hitPositionObject, transform);
                    const float tHitWorld = dot(hitPositionW - rayWorld.origin, rayWorld.direction);
                    if (tHitWorld < tMinWorld || tHitWorld > tMaxWorld) {
                        continue;
                    }
                    float alphaGeom = 0.0f;
                    // Count opacityBeta invocations, excluding the early support/range rejects.
                    if (profileEnabled) ++profileProfileTests;
                    if (!opacityBeta(uv, surfel, &alphaGeom) || alphaGeom <= 0.0f) {
                        continue;
                    }

                    if (profileEnabled) ++profileAcceptedHits;
                    insertLocalSurfelLayerHit(localHits, localHitCount, maxLocalHitCount,
                                              makeHit(surfel, tHitWorld, alphaGeom, hitPositionW, uv));

                    if (localHitCount == maxLocalHitCount) {
                        const float farthestBufferedTWorld =
                            sycl::fmin(tMaxWorld, localHits[maxLocalHitCount - 1u].tWorld);
                        objectTMaxLimit = sycl::fmin(
                            objectTMaxLimit,
                            farthestBufferedTWorld * objectTPerWorldT);
                    }
                }
            };

            TraversalEntryStack<64> traversalStack;
            traversalStack.push(0u, 0.0f);

            while (!traversalStack.empty()) {
                const ChildEntry stackEntry = traversalStack.pop();
                if (stackEntry.tEntry > objectTMaxLimit) {
                    continue;
                }

                const PackedPointBVHNode &node = packedNodes[stackEntry.nodeIndex];
                const bool leftValid = packedPointBvhSideValid(node.leftIndex, node.leftCount);
                const bool rightValid = packedPointBvhSideValid(node.rightIndex, node.rightCount);

                float leftTEntry = std::numeric_limits<float>::infinity();
                float rightTEntry = std::numeric_limits<float>::infinity();
                if (profileEnabled) {
                    profileNodeTests += static_cast<uint64_t>(leftValid) + static_cast<uint64_t>(rightValid);
                }

                bool hitLeft = false;
                bool hitRight = false;
                hitLeft = leftValid && slabIntersectAABB(
                    rayObject, node.leftAabbMin, node.leftAabbMax, inverseDirectionObject, objectTMaxLimit,
                    leftTEntry);
                hitRight = rightValid && slabIntersectAABB(
                    rayObject, node.rightAabbMin, node.rightAabbMax, inverseDirectionObject, objectTMaxLimit,
                    rightTEntry);

                if (profileEnabled) {
                    profileNodeHits += static_cast<uint64_t>(hitLeft) + static_cast<uint64_t>(hitRight);
                }

                if (hitLeft && node.leftCount > 0u) {
                    processPackedLeaf(node.leftIndex, node.leftCount);
                }
                if (hitRight && node.rightCount > 0u) {
                    processPackedLeaf(node.rightIndex, node.rightCount);
                }

                const bool pushLeft = hitLeft && node.leftCount == 0u;
                const bool pushRight = hitRight && node.rightCount == 0u;
                if (pushLeft && pushRight) {
                    pushNearFarEntries(traversalStack, node.leftIndex, leftTEntry, node.rightIndex, rightTEntry);
                } else if (pushLeft) {
                    traversalStack.push(node.leftIndex, leftTEntry);
                } else if (pushRight) {
                    traversalStack.push(node.rightIndex, rightTEntry);
                }
            }

            if constexpr (countQueries)
                flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                     profileProfileTests, profileAcceptedHits);
            if (slots)
                for (uint32_t i = 0; i < localHitCount; ++i) slots[i] = i;
            return localHitCount;
        }

        TraversalEntryStack<64> traversalStack;
        float rootTEntry = 0.0f;
        if (profileEnabled) ++profileNodeTests;
        bool hitRoot = false;
        hitRoot = slabIntersectAABB(
            rayObject,
            bvhNodes[0],
            inverseDirectionObject,
            objectTMaxLimit,
            rootTEntry);
        if (hitRoot) {
            if (profileEnabled) ++profileNodeHits;
            traversalStack.push(0u, rootTEntry);
        }
        while (!traversalStack.empty()) {
            const ChildEntry stackEntry = traversalStack.pop();
            if (stackEntry.tEntry > objectTMaxLimit) {
                continue;
            }
            const uint32_t nodeIndex = stackEntry.nodeIndex;
            const BVHNode &node = bvhNodes[nodeIndex];
            if (node.triCount == 0u) {
                const uint32_t leftIndex = node.leftFirst;
                const uint32_t rightIndex = node.leftFirst + 1;
                float leftTEntry = std::numeric_limits<float>::infinity();
                float rightTEntry = std::numeric_limits<float>::infinity();
                if (profileEnabled) profileNodeTests += 2u;
                bool hitLeft = false;
                bool hitRight = false;
                hitLeft = slabIntersectAABB(
                    rayObject, bvhNodes[leftIndex], inverseDirectionObject, objectTMaxLimit, leftTEntry);
                hitRight = slabIntersectAABB(
                    rayObject, bvhNodes[rightIndex], inverseDirectionObject, objectTMaxLimit, rightTEntry);
                if (profileEnabled) {
                    profileNodeHits += static_cast<uint64_t>(hitLeft) + static_cast<uint64_t>(hitRight);
                }
                if (hitLeft && hitRight) {
                    pushNearFarEntries(traversalStack, leftIndex, leftTEntry, rightIndex, rightTEntry);
                } else if (hitLeft) {
                    traversalStack.push(leftIndex, leftTEntry);
                } else if (hitRight) {
                    traversalStack.push(rightIndex, rightTEntry);
                }
                continue;
            }

            for (uint32_t primitiveOffset = 0u; primitiveOffset < node.triCount; ++primitiveOffset) {
                const uint32_t traversalIndex = node.leftFirst + primitiveOffset;
                const SurfelTraversalData &surfel = scene.pointTraversalData[traversalIndex];
                if (profileEnabled) ++profilePrimitiveTests;
                // Preserve your current FirstHit behavior.
                float tHitObject = 0.0f;
                float3 hitPositionObject(0.0f);
                if (profileEnabled) ++profilePlaneTests;
                if (!intersectSurfel(rayObject, surfel, RayEpsilon, objectTMaxLimit, tHitObject,
                                     RayEpsilon)) {
                    continue;
                }

                hitPositionObject = rayObject.origin + tHitObject * rayObject.direction;
                const float2 uv = phiInverse(hitPositionObject, surfel);
                // Preserve opacityBeta's exact support predicate before paying for a
                // world transform. Its accepted-hit opacity calculation stays unchanged.
                const float radiusSquared = uv[0] * uv[0] + uv[1] * uv[1];
                if (radiusSquared > 1.0f) {
                    continue;
                }
                const float3 hitPositionW = toWorldPoint(hitPositionObject, transform);
                const float tHitWorld = dot(hitPositionW - rayWorld.origin, rayWorld.direction);
                if (tHitWorld < tMinWorld || tHitWorld > tMaxWorld) {
                    continue;
                }
                float alphaGeom = 0.0f;
                // Count opacityBeta invocations, excluding the early support/range rejects.
                if (profileEnabled) ++profileProfileTests;
                if (!opacityBeta(uv, surfel, &alphaGeom) || alphaGeom <= 0.0f) {
                    continue;
                }
                if (profileEnabled) ++profileAcceptedHits;
                insertLocalSurfelLayerHit(localHits, localHitCount, maxLocalHitCount,
                                          makeHit(surfel, tHitWorld, alphaGeom, hitPositionW, uv));

                if (localHitCount == maxLocalHitCount) {
                    const float farthestBufferedTWorld =
                        sycl::fmin(tMaxWorld, localHits[maxLocalHitCount - 1u].tWorld);
                    objectTMaxLimit = sycl::fmin(
                        objectTMaxLimit,
                        farthestBufferedTWorld * objectTPerWorldT);
                }
            }
        }

        if constexpr (countQueries)
            flushPointBvhProfile(scene, profileNodeTests, profileNodeHits, profilePrimitiveTests, profilePlaneTests,
                                 profileProfileTests, profileAcceptedHits);
        if (slots)
            for (uint32_t i = 0; i < localHitCount; ++i) slots[i] = i;
        return localHitCount;
    }

    template <bool countQueries = true>
    SYCL_EXTERNAL static uint32_t
    collectScenePointHitsDirect(const Ray& rayWorld, const GPUSceneBuffers& scene, float tMinWorld, float tMaxWorld,
                                LocalSurfelLayerHit* hits, uint32_t maxHitCount, uint32_t& instanceIndexOut) {
        if constexpr (countQueries)
            flushTlasProfile(scene, 1u, 0u, 0u, 0u);
        if (!tryGetSinglePointCloudInstance(scene, instanceIndexOut)) {
            return 0u;
        }

        const InstanceRecord &instance = scene.instances[instanceIndexOut];
        const Transform &transform = scene.transforms[instance.transformIndex];
        const Ray rayObject = toObjectSpace(rayWorld, transform);
        return collectBLASPointCloudLocalLayer<countQueries>(rayWorld, rayObject, instance.blasRangeIndex, transform,
                                                             tMinWorld, tMaxWorld, hits, maxHitCount, scene);
    }

    // Each weight integrates a degree count-1 polynomial on [0,1]. Keep the
    // original four-point Gauss-Legendre rule for up to eight members.
    // Eight and sixteen points integrate through degrees 15 and 31.
    // Interior nodes keep factors positive even at full opacity.
    struct SlabQuadraturePoint {
        float z, weight;
    };
    static constexpr SlabQuadraturePoint kSlabQuadrature4[] = {
        {0.06943184420297371f, 0.17392742256872693f},
        {0.33000947820757187f, 0.32607257743127307f},
        {0.66999052179242813f, 0.32607257743127307f},
        {0.93056815579702629f, 0.17392742256872693f},
    };
    static constexpr SlabQuadraturePoint kSlabQuadrature8[] = {
        {0.01985507175123191f, 0.05061426814518853f},
        {0.10166676129318664f, 0.11119051722668721f},
        {0.23723379504183550f, 0.15685332293894344f},
        {0.40828267875217511f, 0.18134189168918083f},
        {0.59171732124782483f, 0.18134189168918083f},
        {0.76276620495816450f, 0.15685332293894344f},
        {0.89833323870681336f, 0.11119051722668721f},
        {0.98014492824876809f, 0.05061426814518853f},
    };
    static constexpr SlabQuadraturePoint kSlabQuadrature16[] = {
        {0.00529953250417503f, 0.01357622970587709f},
        {0.02771248846338370f, 0.03112676196932373f},
        {0.06718439880608412f, 0.04757925584124630f},
        {0.12229779582249850f, 0.06231448562776704f},
        {0.19106187779867811f, 0.07479799440828835f},
        {0.27099161117138632f, 0.08457825969750132f},
        {0.35919822461037054f, 0.09130170752246182f},
        {0.45249374508118129f, 0.09472530522753432f},
        {0.54750625491881877f, 0.09472530522753432f},
        {0.64080177538962946f, 0.09130170752246182f},
        {0.72900838882861363f, 0.08457825969750132f},
        {0.80893812220132189f, 0.07479799440828835f},
        {0.87770220417750155f, 0.06231448562776704f},
        {0.93281560119391593f, 0.04757925584124630f},
        {0.97228751153661630f, 0.03112676196932373f},
        {0.99470046749582497f, 0.01357622970587709f},
    };
    static constexpr uint32_t kMaxSlabQuadratureCount = 16u;
    static_assert(kMaxLocalSurfelHits <= 2u * kMaxSlabQuadratureCount,
                  "Increase slab quadrature order when increasing slab capacity");

    inline constexpr uint32_t slabQuadratureCount(uint32_t count) {
        return count <= 8u ? 4u : count <= 16u ? 8u : kMaxSlabQuadratureCount;
    }

    inline constexpr SlabQuadraturePoint slabQuadraturePoint(uint32_t count, uint32_t node) {
        const auto order = slabQuadratureCount(count);
        if (order == 4u) return kSlabQuadrature4[node];
        if (order == 8u) return kSlabQuadrature8[node];
        return kSlabQuadrature16[node];
    }

    // All supported rules use a multiple of four abscissae. Interleave
    // products across four nodes while keeping the original accumulation
    // order within each product and each weight.
    SYCL_EXTERNAL inline void accumulateSlabWeights(const float* alpha, uint32_t count, float* raw,
                                                    float* products = nullptr) {
        for (uint32_t i = 0; i < count; ++i) raw[i] = 0.f;
        for (uint32_t first = 0; first < slabQuadratureCount(count); first += 4) {
            float p[4], z[4];
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const auto q = slabQuadraturePoint(count, first + j);
                p[j] = q.weight;
                z[j] = q.z;
            }
            for (uint32_t i = 0; i < count; ++i) {
                const auto a = alpha[i];
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) p[j] *= 1.f - z[j] * a;
            }
            if (products) {
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) products[first + j] = p[j];
            }
            for (uint32_t i = 0; i < count; ++i) {
                const auto a = alpha[i];
                auto w = raw[i];
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) w += a * p[j] * (1.f / (1.f - z[j] * a));
                raw[i] = w;
            }
        }
    }

    SYCL_EXTERNAL inline float computeSlabOpacity(const float *alpha, uint32_t count) {
        // Equivalent to 1-prod(1-alpha), without subtracting two nearly equal
        // numbers when all constituents are almost transparent.
        float opacity = 0.0f;
        float transmission = 1.0f;
        for (uint32_t i = 0u; i < count; ++i) {
            opacity += transmission * alpha[i];
            transmission *= 1.0f - alpha[i];
        }
        return opacity;
    }

    SYCL_EXTERNAL inline void computeSlabWeights(
        const float *alpha, uint32_t count, float opacity, float *weights) {
        if (count == 1u) {
            weights[0] = alpha[0];
            return;
        }
        accumulateSlabWeights(alpha, count, weights);
        float weightSum = 0.0f;
        for (uint32_t i = 0u; i < count; ++i) weightSum += weights[i];
        if (weightSum > 0.0f) {
            const float normalization = opacity / weightSum;
            for (uint32_t i = 0u; i < count; ++i) weights[i] *= normalization;
        }
    }

    struct PointCloudLocalLayerConsensus {
        float3 pointW{0.0f};
        float t = 0.0f;
        float denominator = 0.0f;
        uint32_t valid = 0u;
    };

    // Least-squares point on the ray shared by all planes in the slab:
    //
    //   A = sum_i (n_i.d)^2
    //   B = sum_i (n_i.d) n_i.(p_i-o)
    //   x_Q = o + d B/A.
    //
    // This form never divides by an individual n_i.d and is invariant to
    // flipping any two-sided surfel normal.
    SYCL_EXTERNAL static PointCloudLocalLayerConsensus computePointCloudLocalLayerConsensus(
        const PointCloudLocalLayer &layer,
        const Ray &rayWorld,
        const GPUSceneBuffers &scene, const Transform* transform = nullptr) {
        PointCloudLocalLayerConsensus consensus{};
        if (layer.hitCount == 0u) {
            return consensus;
        }

        float numerator = 0.0f;
        float denominator = 0.0f;
        for (uint32_t localHitIndex = 0u;
             localHitIndex < layer.hitCount;
             ++localHitIndex) {
            const LocalSurfelLayerHit &localHit = layer.hits[localHitIndex];
            if (localHit.primitiveIndex == kInvalidIndex) {
                return consensus;
            }
            const Point &surfel = scene.points[localHit.primitiveIndex];
            const float3 normalRaw = surfelChartNormal(surfel, transform);
            const float normalLengthSquared = dot(normalRaw, normalRaw);
            if (normalLengthSquared <= 1.0e-16f) {
                return consensus;
            }
            const float3 normalW = normalRaw / sycl::sqrt(normalLengthSquared);
            const float viewCosine = dot(normalW, rayWorld.direction);
            denominator += viewCosine * viewCosine;
            const auto center = transform ? toWorldPoint(surfel.position, *transform) : surfel.position;
            numerator += viewCosine * dot(normalW, center - rayWorld.origin);
        }

        consensus.denominator = denominator;
        if (!sycl::isfinite(numerator) || !sycl::isfinite(denominator) ||
            denominator <= IntraSlabConsensusDenominatorEpsilon) {
            return consensus;
        }

        consensus.t = numerator / denominator;
        consensus.pointW = rayWorld.origin + consensus.t * rayWorld.direction;
        if (!sycl::isfinite(consensus.t) ||
            !sycl::isfinite(consensus.pointW.x()) ||
            !sycl::isfinite(consensus.pointW.y()) ||
            !sycl::isfinite(consensus.pointW.z())) {
            return PointCloudLocalLayerConsensus{};
        }
        consensus.valid = 1u;
        return consensus;
    }

    SYCL_EXTERNAL static PointCloudLocalLayer makeSingleHitPointCloudLocalLayer(
        const Ray &rayWorld,
        const LocalSurfelLayerHit &hit,
        const GPUSceneBuffers &scene,
        float localLayerDepthEpsilon, const Transform* transform = nullptr) {
        PointCloudLocalLayer layer;
        layer.hitCount = 0u;
        layer.furthestT = hit.tWorld;
        layer.transmission = 1.0f;
        layer.opacity = 0.0f;

        if (hit.primitiveIndex == kInvalidIndex) {
            return layer;
        }

        const Point &surfel = scene.points[hit.primitiveIndex];
        layer.referenceNormalW = normalize(surfelChartNormal(surfel, transform));
        if (dot(layer.referenceNormalW, -rayWorld.direction) < 0.0f) {
            layer.referenceNormalW = -layer.referenceNormalW;
        }

        const float alphaEff = sycl::clamp(surfel.opacity * hit.alphaGeom, 0.0f, 1.0f);
        layer.hitCount = 1u;
        layer.hits[0] = hit;
        layer.alphaEff[0] = alphaEff;
        layer.weight[0] = alphaEff;
        layer.directLightEpsilon[0] = localLayerDepthEpsilon;
        layer.transmission = sycl::fmax(0.0f, 1.0f - alphaEff);
        layer.opacity = alphaEff;
        return layer;
    }

    SYCL_EXTERNAL inline float pointCloudLocalLayerRayHalfWidth(
        const float3 &referenceNormalW,
        const float3 &rayDirectionW,
        float depthEpsilon,
        LocalLayerDepth depth) {
        return localLayerRayHalfWidth(dot(referenceNormalW, rayDirectionW), depthEpsilon, depth);
    }

    [[gnu::noinline]] SYCL_EXTERNAL static PointCloudLocalLayer
    buildPointCloudLocalLayerFromHits(const Ray& rayWorld, const LocalSurfelLayerHit& firstHit,
                                      const LocalSurfelLayerHit* candidateHits, uint32_t candidateCount,
                                      const GPUSceneBuffers& scene, float localLayerDepthEpsilon,
                                      uint32_t maxLocalSurfelHits, float localLayerNormalCosineThreshold,
                                      LocalLayerDepth depth, const Transform* transform = nullptr,
                                      bool sortedAtAnchor = false, bool computeWeights = true) {
        PointCloudLocalLayer layer;
        layer.hitCount = 0u;
        layer.furthestT = firstHit.tWorld;
        layer.transmission = 1.0f;
        layer.opacity = 0.0f;

        if (maxLocalSurfelHits == 0u) return layer;
        if (firstHit.primitiveIndex == kInvalidIndex) return layer;
        if (maxLocalSurfelHits == 1u) {
            return makeSingleHitPointCloudLocalLayer(rayWorld, firstHit, scene, localLayerDepthEpsilon, transform);
        }

        if (sortedAtAnchor) {
            if (candidateCount == 1 || (candidateCount > 1 && depth.mode == LocalLayerDepthMode::SymmetricRayDepth &&
                                        candidateHits[1].tWorld > firstHit.tWorld + localLayerDepthEpsilon)) {
                return makeSingleHitPointCloudLocalLayer(rayWorld, firstHit, scene, localLayerDepthEpsilon, transform);
            }
        }
        const Point &referenceSurfel = scene.points[firstHit.primitiveIndex];

        layer.referenceNormalW = normalize(surfelChartNormal(referenceSurfel, transform));
        if (dot(layer.referenceNormalW, -rayWorld.direction) < 0.0f) layer.referenceNormalW = -layer.referenceNormalW;

        const float raySearchDepth = pointCloudLocalLayerRayHalfWidth(
            layer.referenceNormalW, rayWorld.direction, localLayerDepthEpsilon, depth);

        // Symmetric mode uses [t_anchor-h, t_anchor+h] on the active ray.
        // Normal-distance mode also tests the physical anchor-normal separation.
        for (uint32_t candidateIndex = 0u;
             candidateIndex < candidateCount && layer.hitCount < maxLocalSurfelHits;
             ++candidateIndex) {
            const LocalSurfelLayerHit &candidate = candidateHits[candidateIndex];

            if (sortedAtAnchor)
                if (candidate.tWorld > firstHit.tWorld + raySearchDepth)
                    break;
            if (candidate.primitiveIndex == kInvalidIndex) continue;
            if (!localLayerDepthRangeContains(firstHit.tWorld, candidate.tWorld, raySearchDepth,
                                               depth.mode, RayEpsilon)) continue;

            const Point &candidateSurfel = scene.points[candidate.primitiveIndex];

            const float3 candidateNormalW = normalize(surfelChartNormal(candidateSurfel, transform));
            // Keep the normal-consistency criterion. This prevents nearby but
            // differently oriented surfaces from becoming one unresolved slab.
            const float normalAgreement = localLayerFacingNormalAgreement(
                dot(layer.referenceNormalW, candidateNormalW),
                dot(layer.referenceNormalW, rayWorld.direction), dot(candidateNormalW, rayWorld.direction));

            const float3 anchorToCandidate = candidate.position() - firstHit.position();

            const float normalDistance = sycl::fabs(dot(anchorToCandidate, layer.referenceNormalW));
            if (!localLayerSurfaceMatches(normalAgreement, normalDistance,
                                          localLayerNormalCosineThreshold, localLayerDepthEpsilon, depth.mode)) continue;

            layer.hits[layer.hitCount] = candidate;
            ++layer.hitCount;
        }

        // Numerical fallback: the already established FirstHit must always
        // remain a constituent of its own slab.
        if (layer.hitCount == 0u) {
            layer.hits[0] = firstHit;
            layer.hitCount = 1u;
        }

        // -------------------------------------------------------------------------
        // Construct opacity/transmission for accepted slab constituents only.
        // -------------------------------------------------------------------------
        for (uint32_t localHitIndex = 0u; localHitIndex < layer.hitCount; ++localHitIndex) {
            const LocalSurfelLayerHit &localHit = layer.hits[localHitIndex];
            const Point &surfel = scene.points[localHit.primitiveIndex];

            layer.alphaEff[localHitIndex] = 0.0f;
            layer.weight[localHitIndex] = 0.0f;

            const float3 distanceFromLayerAnchorW = localHit.position() - firstHit.position();

            const float directLightingEpsilon = sycl::fmax(
                RayEpsilon,
                sycl::sqrt(dot(distanceFromLayerAnchorW, distanceFromLayerAnchorW)));

            // Keep this per-constituent. At grazing incidence two constituents
            // can now be far apart along the ray even though they are physically
            // close in normal distance.
            layer.directLightEpsilon[localHitIndex] = localLayerDepthEpsilon;

            layer.furthestT = sycl::fmax(layer.furthestT, localHit.tWorld);

            const float alphaEff = sycl::clamp(surfel.opacity * localHit.alphaGeom, 0.0f, 1.0f);
            layer.alphaEff[localHitIndex] = alphaEff;

            layer.transmission *= sycl::fmax(0.0f, 1.0f - alphaEff);
        }

        if (computeWeights) {
            layer.opacity = computeSlabOpacity(layer.alphaEff, layer.hitCount);
            computeSlabWeights(layer.alphaEff, layer.hitCount, layer.opacity, layer.weight);
        }

        return layer;
    }

    template <bool countQueries = true>
    [[gnu::noinline]] SYCL_EXTERNAL static PointCloudLocalLayer
    collectPointCloudLocalLayer(const Ray& rayWorld, const WorldHit& firstHit, const InstanceRecord& instance,
                                const GPUSceneBuffers& scene, float localLayerDepthEpsilon, uint32_t maxLocalSurfelHits,
                                float localLayerNormalCosineThreshold, LocalLayerDepth depth,
                                bool worldFrame = false, const LocalSurfelLayerHit* known = nullptr,
                                bool computeWeights = true) {
        if (maxLocalSurfelHits == 0u) {
            return PointCloudLocalLayer{};
        }

        const Transform &transform = scene.transforms[instance.transformIndex];
        const Point &referenceSurfel = scene.points[firstHit.primitiveIndex];
        const auto* chartTransform = worldFrame ? &transform : nullptr;
        float3 referenceNormalW = normalize(surfelChartNormal(referenceSurfel, chartTransform));
        if (dot(referenceNormalW, -rayWorld.direction) < 0.0f) referenceNormalW = -referenceNormalW;

        const float raySearchDepth = pointCloudLocalLayerRayHalfWidth(
            referenceNormalW, rayWorld.direction, localLayerDepthEpsilon, depth);
        const float localTMin = depth.mode == LocalLayerDepthMode::SymmetricRayDepth
            ? sycl::fmax(RayEpsilon, firstHit.t - raySearchDepth) : firstHit.t;
        const float localTMax = firstHit.t + raySearchDepth;

        const Ray rayObject = toObjectSpace(rayWorld, transform);

        LocalSurfelLayerHit candidateHits[kMaxLocalSurfelHits];

        uint32_t candidateCount = collectBLASPointCloudLocalLayer<countQueries>(
            rayWorld, rayObject, instance.blasRangeIndex, transform, localTMin, localTMax, candidateHits,
            maxLocalSurfelHits, scene);
        if (known && known->tWorld >= localTMin && known->tWorld <= localTMax)
            includeMaterialHit(candidateHits, candidateCount, maxLocalSurfelHits, *known, rayWorld);

        LocalSurfelLayerHit firstLocalHit{};
        firstLocalHit.tWorld = firstHit.t;
        firstLocalHit.primitiveIndex = firstHit.primitiveIndex;
        firstLocalHit.alphaGeom = firstHit.alphaGeom;
        firstLocalHit.setPosition(firstHit.hitPositionW);
        firstLocalHit.setUV(phiInverse(transformPoint(transform.worldToObject, firstHit.hitPositionW), referenceSurfel));
        firstLocalHit.emitterFrontFacing = emitterFacesRay(referenceSurfel, transform, rayWorld);
        if (known && firstHit.primitiveIndex == known->primitiveIndex)
            firstLocalHit = *known;

        return buildPointCloudLocalLayerFromHits(
            rayWorld,
            firstLocalHit,
            candidateHits,
            candidateCount,
            scene,
            localLayerDepthEpsilon,
            maxLocalSurfelHits,
            localLayerNormalCosineThreshold,
            depth, chartTransform, false, computeWeights);
    }

    template <bool MeshesOnly = false, bool countQueries = true>
    SYCL_EXTERNAL static bool intersectScene(const Ray& rayWorld, WorldHit* worldHitOut, const GPUSceneBuffers& scene) {
        const TLASNode *tlasNodes = scene.tlasNodes;
        const InstanceRecord *instanceRecords = scene.instances;
        const Transform *transforms = scene.transforms;

        bool foundAnySurfaceHit = false;
        const float3 inverseDirectionWorld = safeInvDir(rayWorld.direction);

        worldHitOut->t = FLT_MAX;

        float bestWorldTHit = std::numeric_limits<float>::infinity();
        const bool profileEnabled = countQueries && scene.profileCounters != nullptr;
        uint64_t profileNodeTests = 0u;
        uint64_t profileNodeHits = 0u;
        uint64_t profileLeafInstances = 0u;

        TraversalEntryStack<64> traversalStack;
        float rootTEntry = 0.0f;
        if (profileEnabled) ++profileNodeTests;
        if (scene.tlasNodeCount && slabIntersectAABB(rayWorld, tlasNodes[0], inverseDirectionWorld, bestWorldTHit, rootTEntry)) {
            if (profileEnabled) ++profileNodeHits;
            traversalStack.push(0u, rootTEntry);
        }

        while (!traversalStack.empty()) {
            const ChildEntry stackEntry = traversalStack.pop();
            if (stackEntry.tEntry > bestWorldTHit) {
                continue;
            }
            const uint32_t nodeIndex = stackEntry.nodeIndex;
            const TLASNode &node = tlasNodes[nodeIndex];
            if (node.count == 0) {
                // Internal TLAS node: near-to-far push
                const uint32_t leftIndex = node.leftChild;
                const uint32_t rightIndex = node.rightChild;
                float leftTEntry = std::numeric_limits<float>::infinity();
                float rightTEntry = std::numeric_limits<float>::infinity();
                if (profileEnabled) profileNodeTests += 2u;
                const bool hitLeft = slabIntersectAABB(rayWorld, tlasNodes[leftIndex], inverseDirectionWorld,
                                                       bestWorldTHit, leftTEntry);
                const bool hitRight = slabIntersectAABB(rayWorld, tlasNodes[rightIndex], inverseDirectionWorld,
                                                        bestWorldTHit, rightTEntry);
                if (profileEnabled) {
                    profileNodeHits += static_cast<uint64_t>(hitLeft) + static_cast<uint64_t>(hitRight);
                }
                if (hitLeft && hitRight) {
                    pushNearFarEntries(traversalStack, leftIndex, leftTEntry, rightIndex, rightTEntry);
                } else if (hitLeft) {
                    traversalStack.push(leftIndex, leftTEntry);
                } else if (hitRight) {
                    traversalStack.push(rightIndex, rightTEntry);
                }
                continue;
            }

            // Leaf: exactly one instance
            if (profileEnabled) ++profileLeafInstances;
            const uint32_t instanceIndex = node.leftChild;
            const InstanceRecord &instance = instanceRecords[instanceIndex];
            if (rayWorld.cameraRay && !instance.cameraVisible) continue;
            if constexpr (MeshesOnly) {
                if (instance.geometryType != GeometryType::Mesh) continue;
            }
            const Transform &transform = transforms[instance.transformIndex];
            Ray rayObject = toObjectSpace(rayWorld, transform);
            LocalHit localHit{};
            bool acceptedHitInInstance = false;
            if (instance.geometryType == GeometryType::Mesh) {
                acceptedHitInInstance = intersectBLASMesh<countQueries>(rayObject, instance.blasRangeIndex, localHit,
                    scene, transform, rayObject.minimumT, meshPbrIndex(scene, instance.materialIndex));
            } else {
                if (rayWorld.minimumT == 0.0f) {
                    acceptedHitInInstance = intersectBLASPointCloudFirstHit<countQueries>(
                        rayObject, instance.blasRangeIndex, localHit, scene);
                } else {
                    // Filter in world-ray depth, using the same fixed
                    // origin as preceding batches/slabs.
                    LocalSurfelLayerHit hit{};
                    acceptedHitInInstance = collectBLASPointCloudLocalLayer<countQueries>(
                                                rayWorld, rayObject, instance.blasRangeIndex, transform,
                                                rayWorld.minimumT, bestWorldTHit, &hit, 1u, scene) != 0u;
                    if (acceptedHitInInstance) {
                        localHit.t = hit.tWorld;
                        localHit.worldHit = hit.position();
                        localHit.primitiveIndex = hit.primitiveIndex;
                        localHit.alpha = hit.alphaGeom;
                    }
                }
            }

            if (acceptedHitInInstance) {
                // Convert to world, test depth
                const float3 hitWorld = localHit.worldHit; // you already compute this in BLAS
                const float3 toHitWorld = hitWorld - rayWorld.origin;
                const float tWorld = dot(toHitWorld, rayWorld.direction);
                if (tWorld >= rayWorld.minimumT && tWorld > 0.0f && tWorld < bestWorldTHit) {
                    bestWorldTHit = tWorld;
                    foundAnySurfaceHit = true;
                    worldHitOut->hit = true;
                    worldHitOut->t = tWorld;
                    worldHitOut->hitPositionW = hitWorld;
                    worldHitOut->instanceIndex = instanceIndex;
                    worldHitOut->primitiveIndex = localHit.primitiveIndex;
                    worldHitOut->alphaGeom = localHit.alpha;
                    worldHitOut->barycentric = localHit.barycentric;
                }
            }
        }
        worldHitOut->hit = foundAnySurfaceHit;
        if constexpr (countQueries)
            flushTlasProfile(scene, 1u, profileNodeTests, profileNodeHits, profileLeafInstances);
        return foundAnySurfaceHit;
    }

    // Small mixed scenes have one point cloud and at most three meshes. Most
    // shadow/continuation rays overlap at most one mesh instance box.
    template <bool countQueries = true>
    static bool intersectTransportMeshes(const Ray& ray, WorldHit* world, const GPUSceneBuffers& scene) {
        if (scene.tlasNodeCount > 7 || scene.soleCloudInstance == kInvalidIndex)
            return intersectScene<true, countQueries>(ray, world, scene);
        const float3 inverse = safeInvDir(ray.direction);
        uint32_t candidate = kInvalidIndex, boxes = 0;
        for (uint32_t i = 0; i < scene.tlasNodeCount; ++i) {
            const auto& leaf = scene.tlasNodes[i];
            if (!leaf.count || leaf.leftChild == scene.soleCloudInstance) continue;
            ++boxes;
            float entry = 0.f;
            if (!slabIntersectAABB(ray, leaf, inverse, std::numeric_limits<float>::infinity(), entry)) continue;
            if (candidate != kInvalidIndex) {
                // Keep stock near-first arrival order at coincident or overlapping meshes.
                if constexpr (countQueries)
                    flushTlasProfile(scene, 0, boxes, 2, 0);
                return intersectScene<true, countQueries>(ray, world, scene);
            }
            candidate = leaf.leftChild;
        }
        const bool overlap = candidate != kInvalidIndex;
        if constexpr (countQueries)
            flushTlasProfile(scene, 1, boxes, overlap, overlap);
        world->hit = false;
        world->t = FLT_MAX;
        if (!overlap) return false;
        const auto& inst = scene.instances[candidate];
        if (inst.geometryType != GeometryType::Mesh || (ray.cameraRay && !inst.cameraVisible)) return false;
        const auto& transform = scene.transforms[inst.transformIndex];
        auto objectRay = toObjectSpace(ray, transform);
        LocalHit hit{};
        if (!intersectBLASMesh<countQueries>(objectRay, inst.blasRangeIndex, hit, scene, transform,
                                             objectRay.minimumT, meshPbrIndex(scene, inst.materialIndex)))
            return false;
        const float t = dot(hit.worldHit - ray.origin, ray.direction);
        if (!(t >= ray.minimumT && t > 0.f && t < std::numeric_limits<float>::infinity())) return false;
        world->hit = true;
        world->t = t;
        world->hitPositionW = hit.worldHit;
        world->primitiveIndex = hit.primitiveIndex;
        world->instanceIndex = candidate;
        world->alphaGeom = hit.alpha;
        world->barycentric = hit.barycentric;
        return true;
    }

    // Use the rounded length in both forward and replay. A fused reciprocal
    // square root can select a different triangle on a shared area-light edge.
    [[gnu::noinline]] inline float inverseShadowDistance(float distance) {
        return 1.f / distance;
    }

    inline Ray makeEmitterShadowRay(float3 position, float3 delta, float distance, float minimumT) {
        return {position, delta * inverseShadowDistance(distance), minimumT};
    }
}
