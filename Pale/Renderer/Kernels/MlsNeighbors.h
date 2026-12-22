#pragma once

#include "QuadraticMls.h"
#include <cfloat>

namespace Pale::Mls {

// Max heap of the k-1 nearest *other* centers. The canonical row breaks
// distance ties, including coincident points produced by cloning.
struct Neighbor {
    float distance2;
    unsigned row;
    bool farther(const Neighbor& b) const {
        return distance2 > b.distance2 || (distance2 == b.distance2 && row > b.row);
    }
};

struct Nearest {
    Neighbor heap[maxCandidates - 1];
    unsigned size = 0;
    unsigned capacity;

    float limit() const { return size == capacity ? heap[0].distance2 : FLT_MAX; }

    void insert(Neighbor n) {
        unsigned i;
        if (size < capacity) {
            i = size++;
            while (i > 0) {
                unsigned parent = (i - 1) / 2;
                if (!n.farther(heap[parent])) break;
                heap[i] = heap[parent];
                i = parent;
            }
        } else {
            if (!heap[0].farther(n)) return;
            i = 0;
            while (2*i + 1 < size) {
                unsigned child = 2*i + 1;
                if (child + 1 < size && heap[child+1].farther(heap[child])) ++child;
                if (!heap[child].farther(n)) break;
                heap[i] = heap[child];
                i = child;
            }
        }
        heap[i] = n;
    }
};

inline float lowerBound2(const BVHNode& node, const float3& p) {
    const auto delta = Pale::max(Pale::max(node.aabbMin - p, p - node.aabbMax), float3{0.f});
    return dot(delta, delta);
}

// The already refitted point BLAS conservatively encloses the centers in
// cloud space. Leaves index permutation slots, never optimizer rows directly.
inline void gather(const BVHNode* nodes, const unsigned* permutation, const Point* points,
                   unsigned i, unsigned k, unsigned* ids) {
    ids[0] = i;
    for (unsigned j = 1; j < k; ++j) ids[j] = UINT32_MAX;
    if (points[i].isEmissive()) return;
    const float3 p = points[i].position;
    Nearest nearest;
    nearest.capacity = k - 1;
    unsigned stack[48]; // subdivideBoxes caps SAH depth at 40, then uses median splits.
    unsigned top = 0;
    stack[top++] = 0;
    while (top) {
        const auto& node = nodes[stack[--top]];
        if (lowerBound2(node, p) > nearest.limit()) continue;
        if (!node.isLeaf()) {
            const unsigned left = node.leftFirst, right = left + 1;
            const float a = lowerBound2(nodes[left], p);
            const float b = lowerBound2(nodes[right], p);
            // Visit the nearer child first and recheck the far bound on pop.
            if (sycl::fmax(a,b) <= nearest.limit()) stack[top++] = a < b ? right : left;
            if (sycl::fmin(a,b) <= nearest.limit()) stack[top++] = a < b ? left : right;
            continue;
        }
        for (unsigned slot = node.leftFirst; slot < node.leftFirst + node.triCount; ++slot) {
            const unsigned j = permutation[slot];
            if (j == i || points[j].isEmissive()) continue;
            const auto v = points[j].position - p;
            const float d2 = dot(v, v);
            if (d2 <= nearest.limit()) nearest.insert({d2, j});
        }
    }
    for (unsigned j = 0; j < nearest.size; ++j) ids[1+j] = nearest.heap[j].row;
}

} // namespace Pale::Mls
