#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "Renderer/RenderPackage.h"
#include "Renderer/GPUDataStructures.h"
#include "Renderer/GPUDataTypes.h"
#include "Renderer/OptimizationConstraints.h"
#include "MeshSurface.h"

namespace Pale::rng {
    // ---------- SplitMix64 for robust seeding ----------
    struct SplitMix64 {
        uint64_t currentState;

        explicit SplitMix64(uint64_t initialState) : currentState(initialState) {
        }

        inline uint64_t nextUint64() {
            uint64_t z = (currentState += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31);
        }
    };

    static constexpr uint32_t kStreamTraversal = 1u;
    static constexpr uint32_t kStreamDirectLight = 7u;
    static constexpr uint32_t kStreamShadowRim = 8u;
    static constexpr uint32_t kStreamContinuationRim = 9u;

    // ---------- Xorshift128 (32-bit state, very fast) ----------
    struct Xorshift128 {
        uint32_t stateX, stateY, stateZ, stateW;

        Xorshift128(uint32_t sx, uint32_t sy, uint32_t sz, uint32_t sw)
            : stateX(sx ? sx : 0x1u),
              stateY(sy ? sy : 0x9E3779B9u),
              stateZ(sz ? sz : 0x7F4A7C15u),
              stateW(sw ? sw : 0x94D049BBu) {
        }

        explicit Xorshift128(uint64_t seed) {
            // Fill with SplitMix64 to avoid correlated seeds
            SplitMix64 sm(seed);
            stateX = static_cast<uint32_t>(sm.nextUint64());
            stateY = static_cast<uint32_t>(sm.nextUint64());
            stateZ = static_cast<uint32_t>(sm.nextUint64());
            stateW = static_cast<uint32_t>(sm.nextUint64());
            if (!(stateX | stateY | stateZ | stateW)) stateW = 0xA511E9B3u; // avoid all-zero
        }

        uint32_t nextUint() {
            uint32_t t = stateX ^ (stateX << 11);
            stateX = stateY;
            stateY = stateZ;
            stateZ = stateW;
            stateW = (stateW ^ (stateW >> 19)) ^ (t ^ (t >> 8));

            // output scrambling (one multiply)
            return stateW * 0x9E3779B1u;
        }

        float nextFloat() {
            // [0,1)
            return static_cast<float>(nextUint() >> 8) * 0x1.0p-24f;
        }
    };

    SYCL_EXTERNAL inline uint64_t mix64(uint64_t x) {
        // SplitMix64 finalizer (good 64-bit avalanche)
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    SYCL_EXTERNAL inline uint64_t hashCombine64(uint64_t state, uint64_t v) {
        // Similar spirit to boost hash combine, but with strong mixer
        return mix64(state ^ mix64(v));
    }

    SYCL_EXTERNAL inline uint64_t makeSeed(
        uint64_t renderSeed,
        uint64_t pathId,
        uint32_t bounceIndex,
        uint32_t streamTag,
        uint32_t dimension) {
        uint64_t s = mix64(renderSeed ^ 0xA0761D6478BD642Full);
        s = hashCombine64(s, pathId ^ 0xE7037ED1A0B428DBull);
        s = hashCombine64(s, uint64_t(bounceIndex) ^ 0x8EBC6AF09C88C6E3ull);
        s = hashCombine64(s, uint64_t(streamTag) ^ 0x589965CC75374CC3ull);
        s = hashCombine64(s, uint64_t(dimension) ^ 0x1D8E4E27C47D124Full);
        return s;
    }
} // namespace pale::rng

namespace Pale {


    struct SurfelBrdfMaterialDerivatives {
        float3 baseColor{0.0f};
        float3 roughness{0.0f};
        float3 metalness{0.0f};
    };

    struct SurfelGgxTerms {
        float3 fresnel{0.0f};
        float3 fresnelZero{0.0f};
        float3 diffuse{0.0f};
        float3 halfVector{0.0f};
        float inverseHalfLength = 0.0f;
        float oneMinusViewHalf = 0.0f;
        float schlickWeight = 0.0f;
        float nDotH = 0.0f;
        float smithRootI = 0.0f;
        float smithRootO = 0.0f;
        float smithDenomI = 0.0f;
        float smithDenomO = 0.0f;
        float distributionDenom = 0.0f;
        float oneMinusAlphaSquared = 0.0f;
        float specularWithoutFresnel = 0.0f;
    };

    inline bool computeSurfelGgxTerms(
        bool stableGgx, const Point& surfel, const float3& normal,
        const float3& incoming, const float3& outgoing, SurfelGgxTerms& terms) {
        const float nDotI = dot(normal, incoming);
        const float nDotO = dot(normal, outgoing);
        const float3 halfSum = incoming + outgoing;
        const float halfLengthSquared = dot(halfSum, halfSum);
        if (nDotI <= 0.0f || nDotO <= 0.0f || halfLengthSquared <= 1.0e-16f) {
            return false;
        }
        terms.inverseHalfLength = 1.0f / sycl::sqrt(halfLengthSquared);
        terms.halfVector = halfSum * terms.inverseHalfLength;
        terms.nDotH = sycl::clamp(dot(normal, terms.halfVector), 0.0f, 1.0f);
        terms.oneMinusViewHalf = 1.0f - sycl::clamp(dot(outgoing, terms.halfVector), 0.0f, 1.0f);
        const float schlickSquared = terms.oneMinusViewHalf * terms.oneMinusViewHalf;
        terms.schlickWeight = schlickSquared * schlickSquared * terms.oneMinusViewHalf;
        terms.fresnelZero = (1.0f - surfel.metalness) * float3{0.04f} + surfel.metalness * surfel.albedo;
        terms.fresnel = terms.fresnelZero + (float3{1.0f} - terms.fresnelZero) * terms.schlickWeight;
        terms.diffuse = surfel.albedo * ((1.0f - surfel.metalness) * M_1_PIf);

        // A finite lobe also covers the zero-roughness slider endpoint.
        const float roughness = sycl::fmax(surfel.roughness, kMinimumGgxRoughness);
        const float alpha = roughness * roughness;
        const float alphaSquared = alpha * alpha;
        terms.oneMinusAlphaSquared = 1.0f - alphaSquared;
        const float nDotHSquared = terms.nDotH * terms.nDotH;
        if (stableGgx) {
            // For unit vectors, |n x h|^2 equals 1 - (n.h)^2, including at half-width.
            const float3 sinHalf = cross(normal, terms.halfVector);
            terms.distributionDenom = dot(sinHalf, sinHalf) + alphaSquared * nDotHSquared;
        } else {
            terms.distributionDenom = (1.0f - nDotHSquared) + alphaSquared * nDotHSquared;
        }
        const float distribution = (alphaSquared * M_1_PIf) /
            (terms.distributionDenom * terms.distributionDenom);
        terms.smithRootI = sycl::sqrt(alphaSquared + terms.oneMinusAlphaSquared * nDotI * nDotI);
        terms.smithRootO = sycl::sqrt(alphaSquared + terms.oneMinusAlphaSquared * nDotO * nDotO);
        terms.smithDenomI = nDotI + terms.smithRootI;
        terms.smithDenomO = nDotO + terms.smithRootO;
        // G1(i)*G1(o)/(4*(n.i)*(n.o)), with the cosine factors cancelled.
        terms.specularWithoutFresnel = distribution / (terms.smithDenomI * terms.smithDenomO);
        return true;
    }

    inline float3 evaluateSurfelBrdf(
        bool stableGgx, SurfelBrdfKind kind, const Point& surfel, const float3& normal,
        const float3& incoming, const float3& outgoing,
        SurfelBrdfMaterialDerivatives* material = nullptr) {
        if (material) *material = {};
        if (kind == SurfelBrdfKind::Lambertian) {
            if (material) material->baseColor = float3{surfel.alpha_r * M_1_PIf};
            return surfel.alpha_r * surfel.albedo * M_1_PIf;
        }

        SurfelGgxTerms terms{};
        if (!computeSurfelGgxTerms(stableGgx, surfel, normal, incoming, outgoing, terms)) {
            return float3{0.0f};
        }
        const float3 oneMinusFresnel = float3{1.0f} - terms.fresnel;
        const float3 dBrdfDFresnel = float3{terms.specularWithoutFresnel} - terms.diffuse;
        if (material) {
            const float3 fresnelZeroDerivative = dBrdfDFresnel * (1.0f - terms.schlickWeight);
            material->baseColor = surfel.alpha_r * (
                oneMinusFresnel * ((1.0f - surfel.metalness) * M_1_PIf) +
                fresnelZeroDerivative * surfel.metalness);
            material->metalness = surfel.alpha_r * (
                fresnelZeroDerivative * (surfel.albedo - float3{0.04f}) -
                oneMinusFresnel * surfel.albedo * M_1_PIf);
            const float roughness = surfel.roughness;
            // Use the right derivative at the lower bound so projected updates can leave it.
            if (roughness >= kMinimumGgxRoughness) {
                const float nDotI = dot(normal, incoming);
                const float nDotO = dot(normal, outgoing);
                const float alpha = roughness * roughness;
                // Differentiate log(D*V) with respect to alpha squared.
                const float logDerivative = 1.0f / (alpha * alpha) -
                    2.0f * terms.nDotH * terms.nDotH / terms.distributionDenom -
                    (1.0f - nDotI * nDotI) / (2.0f * terms.smithRootI * terms.smithDenomI) -
                    (1.0f - nDotO * nDotO) / (2.0f * terms.smithRootO * terms.smithDenomO);
                material->roughness = terms.fresnel * (surfel.alpha_r * terms.specularWithoutFresnel *
                    logDerivative * 4.0f * alpha * roughness);
            }
        }
        return surfel.alpha_r * (oneMinusFresnel * terms.diffuse + terms.fresnel * terms.specularWithoutFresnel);
    }

    struct SurfelBrdfDirectionGradient {
        float3 normal{0.0f};
        float3 incoming{0.0f};
    };

    inline SurfelBrdfDirectionGradient differentiateSurfelGgxDirections(
        bool stableGgx, const Point& surfel, const float3& normal, const float3& incoming,
        const float3& outgoing, const float3& adjoint) {
        SurfelGgxTerms terms{};
        if (!computeSurfelGgxTerms(stableGgx, surfel, normal, incoming, outgoing, terms)) return {};

        const float specularWeight =
            dot(adjoint, terms.fresnel) * surfel.alpha_r * terms.specularWithoutFresnel;
        const float dIncomingCosine = -specularWeight *
            (1.0f + terms.oneMinusAlphaSquared * dot(normal, incoming) / terms.smithRootI) / terms.smithDenomI;
        const float dOutgoingCosine = -specularWeight *
            (1.0f + terms.oneMinusAlphaSquared * dot(normal, outgoing) / terms.smithRootO) / terms.smithDenomO;
        const float dHalfCosine = specularWeight *
            (4.0f * terms.oneMinusAlphaSquared * terms.nDotH / terms.distributionDenom);
        const float dViewHalf = -5.0f * surfel.alpha_r *
            terms.oneMinusViewHalf * terms.oneMinusViewHalf *
            terms.oneMinusViewHalf * terms.oneMinusViewHalf *
            dot(adjoint, (float3{1.0f} - terms.fresnelZero) *
                (float3{terms.specularWithoutFresnel} - terms.diffuse));
        if (stableGgx) {
            // Only tangents to the unit normal and normalized half-vector are observable.
            // Form the small vectors before multiplying by the large dD/d(n.h).
            const float3 sinHalf = cross(normal, terms.halfVector);
            const float3 normalTangent = cross(sinHalf, normal);
            const float3 halfTangent = cross(terms.halfVector, sinHalf);
            const float3 viewTangent = cross(cross(terms.halfVector, outgoing), terms.halfVector);
            return {
                dIncomingCosine * incoming + dOutgoingCosine * outgoing + dHalfCosine * normalTangent,
                dIncomingCosine * normal +
                    (dHalfCosine * halfTangent + dViewHalf * viewTangent) * terms.inverseHalfLength,
            };
        }
        const float3 halfGradient = dHalfCosine * normal + dViewHalf * outgoing;
        return {
            dIncomingCosine * incoming + dOutgoingCosine * outgoing + dHalfCosine * terms.halfVector,
            dIncomingCosine * normal +
                (halfGradient - terms.halfVector * dot(terms.halfVector, halfGradient)) * terms.inverseHalfLength,
        };
    }

    static constexpr uint32_t kMaxCameraOccluderRecords =
        kMaxSplatEventsPerRay * kMaxLocalSurfelHits;

    SYCL_EXTERNAL inline float3 safeInvDir(const float3 &dir) {
        constexpr float HUGE = 1e20f; // 2^100 ≃ 1.27e30 still fits in float
        float3 inv;
        inv.x() = (sycl::fabs(dir.x()) < RayEpsilon) ? HUGE : 1.f / dir.x();
        inv.y() = (sycl::fabs(dir.y()) < RayEpsilon) ? HUGE : 1.f / dir.y();
        inv.z() = (sycl::fabs(dir.z()) < RayEpsilon) ? HUGE : 1.f / dir.z();
        return inv;
    }

    SYCL_EXTERNAL inline bool slabIntersectAABB(const Ray &ray,
                                                const TLASNode &node,
                                                const float3 &invDir,
                                                float tMaxLimit,
                                                float &tEntry) {
        float3 t0 = (node.aabbMin - ray.origin) * invDir;
        float3 t1 = (node.aabbMax - ray.origin) * invDir;
        // Component-wise interval test to avoid relying on vector min/max
        float txMin = sycl::min(t0.x(), t1.x());
        float txMax = sycl::max(t0.x(), t1.x());
        float tyMin = sycl::min(t0.y(), t1.y());
        float tyMax = sycl::max(t0.y(), t1.y());
        float tzMin = sycl::min(t0.z(), t1.z());
        float tzMax = sycl::max(t0.z(), t1.z());
        float tmin = sycl::max(sycl::max(txMin, tyMin), tzMin);
        float tmax = sycl::min(sycl::min(txMax, tyMax), tzMax);
        /* 1.  Origin outside slabs AND entry after exit  ➜  miss          */
        if (tmin > tmax) return false;
        /* 2.  Whole box lies behind the ray                                  */
        if (tmax < ray.minimumT) return false;
        /* 3.  Already found a closer hit in the SAME SPACE                   */
        if (tmin > tMaxLimit) return false;
        tEntry = max(tmin, ray.minimumT);
        return true;
    }


    SYCL_EXTERNAL inline bool slabIntersectAABB(const Ray &ray,
                                                const BVHNode &node,
                                                const float3 &invDir,
                                                float tMaxLimit,
                                                float &tEntry) {
        float3 t0 = (node.aabbMin - ray.origin) * invDir;
        float3 t1 = (node.aabbMax - ray.origin) * invDir;

        float txmin = sycl::fmin(t0.x(), t1.x());
        float txmax = sycl::fmax(t0.x(), t1.x());
        float tymin = sycl::fmin(t0.y(), t1.y());
        float tymax = sycl::fmax(t0.y(), t1.y());
        float tzmin = sycl::fmin(t0.z(), t1.z());
        float tzmax = sycl::fmax(t0.z(), t1.z());
        float tmin = sycl::fmax(sycl::fmax(txmin, tymin), tzmin);
        float tmax = sycl::fmin(sycl::fmin(txmax, tymax), tzmax);
        /* 1.  Origin outside slabs AND entry after exit  ➜  miss          */
        if (tmin > tmax) {
            return false;
        }
        /* 2.  Whole box lies behind the ray                                  */
        if (tmax <= ray.minimumT) return false;
        /* 3.  Already found a closer hit in the SAME SPACE                   */
        if (tmin > tMaxLimit) return false;
        tEntry = max(tmin, max(RayEpsilon, ray.minimumT));
        return true;
    }

    SYCL_EXTERNAL inline bool slabIntersectAABB(const Ray &ray,
                                                const float3 &aabbMin,
                                                const float3 &aabbMax,
                                                const float3 &invDir,
                                                float tMaxLimit,
                                                float &tEntry) {
        float3 t0 = (aabbMin - ray.origin) * invDir;
        float3 t1 = (aabbMax - ray.origin) * invDir;

        float txmin = sycl::fmin(t0.x(), t1.x());
        float txmax = sycl::fmax(t0.x(), t1.x());
        float tymin = sycl::fmin(t0.y(), t1.y());
        float tymax = sycl::fmax(t0.y(), t1.y());
        float tzmin = sycl::fmin(t0.z(), t1.z());
        float tzmax = sycl::fmax(t0.z(), t1.z());
        float tmin = sycl::fmax(sycl::fmax(txmin, tymin), tzmin);
        float tmax = sycl::fmin(sycl::fmin(txmax, tymax), tzmax);
        if (tmin > tmax) {
            return false;
        }
        if (tmax <= ray.minimumT) return false;
        if (tmin > tMaxLimit) return false;
        tEntry = max(tmin, max(RayEpsilon, ray.minimumT));
        return true;
    }

    //──────────────── world → object and back ────────────────────────────────
    SYCL_EXTERNAL inline Ray toObjectSpace(const Ray &rayW, const Transform &xf) {
        Ray r;
        /* 1.  Transform origin – w = 1                                      */
        float4 hO = xf.worldToObject * float4{rayW.origin, 1.f};
        r.origin = float3{hO.x(), hO.y(), hO.z()} / hO.w(); // <- perspective divide

        /* 2.  Transform direction – w = 0  (no translation component)       */
        float4 hD = xf.worldToObject * float4{rayW.direction, 0.f};
        r.direction = normalize(float3{hD.x(), hD.y(), hD.z()}); // w is already 0
        r.minimumT = rayW.minimumT * length(float3{hD.x(), hD.y(), hD.z()});
        return r;
    }


    SYCL_EXTERNAL inline float3 transformPoint(const float4x4 &tf, const float3 &p, float w = 1.0f) {
        const float4 v = {p, w};
        float4 result = tf * v;
        float invW = 1.f / result.w();
        return float3{result.x() * invW, result.y() * invW, result.z() * invW};
    }

    SYCL_EXTERNAL inline float3 transformDisplacement(const float4x4& tf, const float3& delta) {
        const auto v = tf * float4{delta, 0.f};
        return {v.x(), v.y(), v.z()};
    }

    SYCL_EXTERNAL inline float3 transformDirection(const float4x4 &tf, const float3 &dir) {
        return normalize(transformDisplacement(tf, dir));
    }

    SYCL_EXTERNAL inline float3 toWorldPoint(const float3 &pO, const Transform &xf) {
        float4 hp = xf.objectToWorld * float4{pO, 1.f};
        return float3{hp.x(), hp.y(), hp.z()} / hp.w();
    }

    SYCL_EXTERNAL inline bool intersectTriangle(const Ray &ray, const float3 v0, const float3 v1, const float3 v2,
                                                float &outT, float &outU,
                                                float &outV, float tMin) {
        // Project along the dominant ray axis (Woop, Benthin & Wald 2013).
        // Adjacent triangles evaluate the same edge from the same projected
        // endpoints. A fixed determinant tolerance would erase small lights.
        const auto d = ray.direction;
        int z = sycl::fabs(d.x()) > sycl::fabs(d.y()) ? 0 : 1;
        if (sycl::fabs(d.z()) > sycl::fabs(d[z])) z = 2;
        const int x = (z + 1) % 3, y = (x + 1) % 3;
        const float sx = -d[x] / d[z], sy = -d[y] / d[z];
        const auto project = [&](float3 v) {
            v -= ray.origin;
            return float3{sycl::fma(sx, v[z], v[x]), sycl::fma(sy, v[z], v[y]), v[z]};
        };
        const auto edge = [](float3 p, float3 q) {
            // Compensate the rounded product even if the other one is fused.
            const float pq = p.y() * q.x();
            return sycl::fma(p.x(), q.y(), -pq) + sycl::fma(-p.y(), q.x(), pq);
        };
        const auto a = project(v0), b = project(v1), c = project(v2);
        const float w = edge(b,c), u = edge(c,a), v = edge(a,b);
        if ((w < 0 || u < 0 || v < 0) && (w > 0 || u > 0 || v > 0)) return false;
        const float det = w + u + v;
        if (det == 0.f) return false;
        outT = (w * a.z() + u * b.z() + v * c.z()) / (det * d[z]);
        outU = u / det;
        outV = v / det;
        return outT > tMin;
    }

    inline float3 phiMapping(const Point &surfel, float u, float v) {
        return surfel.position + surfel.scale.x() * surfel.tanU * u + surfel.scale.y() * surfel.tanV * v;
    }

    inline float3 phiMapping(const Point &surfel, float2 uv) {
        return surfel.position + surfel.scale.x() * surfel.tanU * uv[0] + surfel.scale.y() * surfel.tanV * uv[1];
    }

    SYCL_EXTERNAL inline void sampleCosineHemisphere(
        rng::Xorshift128 &rng, const float3 &n,
        float3 &outDir, float &outPdf) {
        float u1 = rng.nextFloat();
        float u2 = rng.nextFloat();

        float z = sycl::sqrt(1.f - u1);
        float r = sycl::sqrt(1 - (z * z));

        float phi = 2.f * M_PIf * u2;
        float x = r * sycl::cos(phi);
        float y = r * sycl::sin(phi);

        // build an ONB around n
        float3 up = sycl::fabs(n.z()) < .999f ? float3{0, 0, 1} : float3{1, 0, 0};
        float3 tang = normalize(cross(up, n));
        float3 bit = cross(n, tang);

        outDir = normalize(x * tang + y * bit + z * n);
        outPdf = max(0.f, dot(outDir, n)) / M_PIf; // cosθ/π
    }


    inline uint32_t meshPbrIndex(const GPUSceneBuffers& scene, uint32_t materialIndex) {
        return scene.pbrMaterials ? scene.materials[materialIndex].pbrIndex : kInvalidIndex;
    }

    inline void buildIntersectionNormal(const GPUSceneBuffers &scene, WorldHit &worldHit) {
        if (!worldHit.hit)
            return;
        InstanceRecord &instance = scene.instances[worldHit.instanceIndex];
        if (instance.geometryType == GeometryType::Mesh) {
            const Triangle &triangle = scene.triangles[worldHit.primitiveIndex];
            const Transform &objectWorldTransform = scene.transforms[instance.transformIndex];
            const Vertex &vertex0 = scene.vertices[triangle.v0];
            const Vertex &vertex1 = scene.vertices[triangle.v1];
            const Vertex &vertex2 = scene.vertices[triangle.v2];
            // Canonical geometric normal (no face-forwarding)
            const float3 worldP0 = toWorldPoint(vertex0.pos, objectWorldTransform);
            const float3 worldP1 = toWorldPoint(vertex1.pos, objectWorldTransform);
            const float3 worldP2 = toWorldPoint(vertex2.pos, objectWorldTransform);
            const float3 canonicalNormalW = normalize(cross(worldP1 - worldP0, worldP2 - worldP0));
            // A reflected glTF node changes the winding, not the outward side.
            const bool flip = meshPbrIndex(scene, instance.materialIndex) != kInvalidIndex &&
                              det(linearPart(objectWorldTransform.objectToWorld)) < 0.f;
            worldHit.geometricNormalW = flip ? -canonicalNormalW : canonicalNormalW;
        } else if (instance.geometryType == GeometryType::PointCloud) {
            const auto &surfel = scene.points[worldHit.primitiveIndex];
            // Canonical surfel normal from tangents (no face-forwarding)
            const float3 canonicalNormalW = normalize(cross(surfel.tanU, surfel.tanV));
            worldHit.geometricNormalW = canonicalNormalW;
        }
    }


    inline float2 phiInverse(const float3 &hitWorld, const Point &surfel) {
        float3 r = hitWorld - surfel.position;
        float2 uv;
        uv[0] = dot(surfel.tanU, r) / surfel.scale.x();
        uv[1] = dot(surfel.tanV, r) / surfel.scale.y();
        return uv;
    }

    SYCL_EXTERNAL inline float3 normalizeOrFallback(const float3 &value, const float3 &fallback) {
        const float lengthSquared = dot(value, value);
        if (!sycl::isfinite(lengthSquared) || lengthSquared <= 1.0e-20f) {
            return fallback;
        }
        return value * sycl::rsqrt(lengthSquared);
    }

    // Project the launch slab onto each outgoing unit direction. Keep the
    // physical vertex unchanged for shading, MIS and adjoint reconnection.
    struct RayExclusion {
        float3 geometric;
        float width;
        LocalLayerDepth depth;
        float minimum = 0.f;

        static RayExclusion fixed(float distance) {
            return {{}, distance, {LocalLayerDepthMode::SymmetricRayDepth}};
        }

        Ray launch(float3 position, float3 direction) const {
            const float distance = localLayerRayHalfWidth(dot(geometric, direction), width, depth);
            return {position, direction, sycl::fmax(minimum, distance)};
        }
    };

    SYCL_EXTERNAL inline void advanceRayPast(Ray &ray, float furthestT, float epsilon = RayEpsilon) {
        // Keep intersection arithmetic identical across batches. nextafter
        // guarantees progress even when epsilon is smaller than one depth ULP.
        ray.minimumT = sycl::fmax(furthestT + epsilon,
            sycl::nextafter(furthestT, std::numeric_limits<float>::infinity()));
    }

    SYCL_EXTERNAL inline SurfelTraversalData makeSurfelTraversalData(
        const Point &surfel,
        uint32_t primitiveIndex) {
        SurfelTraversalData traversal{};
        traversal.positionX = surfel.position.x();
        traversal.positionY = surfel.position.y();
        traversal.positionZ = surfel.position.z();
        traversal.primitiveIndex = primitiveIndex;
        traversal.flags = surfel.isEmissive() ? 1u : 0u;
        traversal.opacity = surfel.opacity;
        traversal.betaExponent = 4.0f * sycl::exp(surfel.beta);

        const float3 unitTangentU = normalizeOrFallback(surfel.tanU, float3{1.0f, 0.0f, 0.0f});
        const float3 orthogonalizedTangentV =
                surfel.tanV - unitTangentU * dot(unitTangentU, surfel.tanV);
        const float3 unitTangentV =
                normalizeOrFallback(orthogonalizedTangentV, float3{0.0f, 1.0f, 0.0f});
        const float3 normal = normalizeOrFallback(cross(unitTangentU, unitTangentV), float3{0.0f, 0.0f, 1.0f});
        traversal.normalX = normal.x();
        traversal.normalY = normal.y();
        traversal.normalZ = normal.z();

        const float scaleU = sycl::fabs(surfel.scale.x()) > 1.0e-12f ? surfel.scale.x() : 1.0e-12f;
        const float scaleV = sycl::fabs(surfel.scale.y()) > 1.0e-12f ? surfel.scale.y() : 1.0e-12f;
        const float3 invScaleTanU = surfel.tanU / scaleU;
        const float3 invScaleTanV = surfel.tanV / scaleV;
        traversal.invScaleTanUX = invScaleTanU.x();
        traversal.invScaleTanUY = invScaleTanU.y();
        traversal.invScaleTanUZ = invScaleTanU.z();
        traversal.invScaleTanVX = invScaleTanV.x();
        traversal.invScaleTanVY = invScaleTanV.y();
        traversal.invScaleTanVZ = invScaleTanV.z();
        return traversal;
    }

    SYCL_EXTERNAL inline float2 phiInverse(const float3 &hitWorld, const SurfelTraversalData &surfel) {
        const float3 r = hitWorld - surfel.position();
        float2 uv;
        uv[0] = dot(surfel.invScaleTanU(), r);
        uv[1] = dot(surfel.invScaleTanV(), r);
        return uv;
    }

    SYCL_EXTERNAL static bool opacityGaussian(float u, float v, float *outOpacity, float kSigmas = 2.2f) {
        const float r2 = u * u + v * v;
        // Optional accel window. Prefer k=3..4. If you keep this, you lose tail mass.
        if (r2 > kSigmas * kSigmas)
            return false;

        *outOpacity = sycl::exp(-0.5f * r2);
        return true;
    }

    SYCL_EXTERNAL static bool opacityBeta(float u, float v, const Point &surfel, float *outOpacity) {
        const float r2 = u * u + v * v;
        if (r2 > 1.0f) {
            *outOpacity = 0.0f;
            return false;
        }
        const float exponent = 4.f * sycl::exp(surfel.beta);
        *outOpacity = sycl::pow(1.f - r2, exponent);
        return true;
    }
    SYCL_EXTERNAL static bool opacityBeta(float2 uv, const Point &surfel, float *outOpacity) {
        return opacityBeta(uv.x(), uv.y(), surfel, outOpacity);
    }

    SYCL_EXTERNAL static bool opacityBeta(float u, float v, const SurfelTraversalData &surfel, float *outOpacity) {
        const float r2 = u * u + v * v;
        if (r2 > 1.0f) {
            *outOpacity = 0.0f;
            return false;
        }
        const float base = 1.0f - r2;
        *outOpacity = sycl::pow(base, surfel.betaExponent);
        return true;
    }

    SYCL_EXTERNAL static bool opacityBeta(float2 uv, const SurfelTraversalData &surfel, float *outOpacity) {
        return opacityBeta(uv[0], uv[1], surfel, outOpacity);
    }

    template <class Hit>
    SYCL_EXTERNAL inline void insertLocalSurfelLayerHit(Hit* hits, uint32_t& hitCount,
                                                        uint32_t hitCapacity, const Hit& candidateHit) {
        if (hitCapacity == 0u) {
            return;
        }
        uint32_t insertIndex = hitCount;
        if (hitCount < hitCapacity) {
            ++hitCount;
        } else {
            // The list is already full. Keep only the nearest hits.
            if (candidateHit.tWorld >= hits[hitCapacity - 1u].tWorld) {
                return;
            }
            insertIndex = hitCapacity - 1u;
        }
        while (insertIndex > 0u && candidateHit.tWorld < hits[insertIndex - 1u].tWorld) {
            hits[insertIndex] = hits[insertIndex - 1u];
            --insertIndex;
        }
        hits[insertIndex] = candidateHit;
    }

    // A material-chart draw can be inside while its rounded world position
    // falls on the rim. Preserve its known opacity and UV in the physical slab.
    inline void includeMaterialHit(LocalSurfelLayerHit* hits, uint32_t& count, uint32_t capacity,
                                   const LocalSurfelLayerHit& known, const Ray& ray) {
        if (!(known.tWorld > sycl::fmax(RayEpsilon, ray.minimumT)))
            return;
        for (uint32_t j = 0; j < count; ++j) {
            if (hits[j].primitiveIndex == known.primitiveIndex) {
                hits[j] = known;
                return;
            }
        }
        insertLocalSurfelLayerHit(hits, count, capacity, known);
    }


    SYCL_EXTERNAL static bool intersectSurfel(
        const Ray &rayObject,
        const Point &surfel,
        float tMin,
        float tMax,
        float &outTHit,
        const float &eps) {
        const float3 unitTangentU = normalize(surfel.tanU);
        const float3 unitTangentV = normalize(surfel.tanV - unitTangentU * dot(unitTangentU, surfel.tanV));
        const float3 unitNormal = normalize(cross(unitTangentU, unitTangentV));
        const float normalDirectionDot = dot(unitNormal, rayObject.direction);
        if (sycl::fabs(normalDirectionDot) <= eps) {
            return false;
        }
        const float tHit = dot(unitNormal, surfel.position - rayObject.origin) / normalDirectionDot;
        if (tHit <= tMin || tHit >= tMax) {
            return false;
        }

        //if (!opacityGaussian(scaledU, scaledV, &outOpacity)) {
        //    return false;
        //}
        outTHit = tHit;
        return true;
    }

    SYCL_EXTERNAL static bool intersectSurfel(
        const Ray &rayObject,
        const SurfelTraversalData &surfel,
        float tMin,
        float tMax,
        float &outTHit,
        const float &eps) {
        const float normalDirectionDot = dot(surfel.normal(), rayObject.direction);
        if (sycl::fabs(normalDirectionDot) <= eps) {
            return false;
        }
        const float tHit = dot(surfel.normal(), surfel.position() - rayObject.origin) / normalDirectionDot;
        if (tHit <= tMin || tHit >= tMax) {
            return false;
        }
        outTHit = tHit;
        return true;
    }

    SYCL_EXTERNAL inline Ray makePrimaryRayFromPixelJitteredFov(
        const CameraGPU &cam,
        float px, float py,
        float jx, float jy) {
        const float width = static_cast<float>(cam.width);
        const float height = static_cast<float>(cam.height);

        if (cam.orthographic) {
            const float3 ndc{2.0f * (px + jx) / width - 1.0f,
                             1.0f - 2.0f * (py + jy) / height, 0.0f};
            const auto offset = transformPoint(cam.invProj, ndc);
            // Start on the camera plane so forward depth still measures from cam.pos.
            return Ray{transformPoint(cam.invView, float3{offset.x(), offset.y(), 0.0f}),
                       transformDirection(cam.invView, float3{0.0f, 0.0f, -1.0f}), cam.primaryNearClip, true};
        }

        const bool useIntrinsics = cam.hasPinholeIntrinsics != 0u && cam.fx > 0.0f && cam.fy > 0.0f;
        const float fallbackFocal = 0.5f * height / sycl::tan(0.5f * glm::radians(cam.fovy));
        const float fx = useIntrinsics ? cam.fx : fallbackFocal;
        const float fy = useIntrinsics ? cam.fy : fallbackFocal;
        const float cx = useIntrinsics ? cam.cx : 0.5f * width;
        const float cy = useIntrinsics ? cam.cy : 0.5f * height;

        // Camera looks down -Z (OpenGL-style view space)
        float3 dirCamera = normalize(float3{
            (px + jx - cx) / fx,
            (cy - py - jy) / fy,
            -1.0f
        });

        // Transform direction to world (use a direction transform, w=0)
        const float3 dirWorld = transformDirection(cam.invView, dirCamera);
        const float3 originWorld = transformPoint(cam.invView, float3{0, 0, 0});

        return Ray{originWorld, dirWorld, cam.primaryNearClip / -dirCamera.z(), true};
    }

    inline float3 projectEmission(const spectrum::Response& response, const float3& amplitudes) {
        float3 rgb;
        for (int c = 0; c < 3; ++c)
            rgb[c] = response[c][0]*amplitudes[0] + response[c][1]*amplitudes[1] + response[c][2]*amplitudes[2];
        return rgb;
    }

    inline float3 surfelChartNormal(const Point& point, const Transform* transform) {
        if (!transform) return cross(point.tanU, point.tanV);
        const auto u = transformDisplacement(transform->objectToWorld, point.tanU);
        const auto v = transformDisplacement(transform->objectToWorld, point.tanV);
        return cross(u, v);
    }

    inline bool emitterFacesRay(const Point& p, const Transform& transform, const Ray& ray) {
        if (!p.isEmissive()) return false;
        const auto normal = surfelChartNormal(p, &transform);
        const float facing = dot(normal, -ray.direction);
        if (p.minEmissionCosine == 0.f) return facing > 0.f;
        return facing > 0.f && emissionConeContains(facing / length(normal), p.minEmissionCosine);
    }

    inline float3 meshEmitterRadiance(const GPUSceneBuffers& scene, const InstanceRecord& instance) {
        if (!instance.lightCount) return float3{0.f};
        return scene.lights[instance.firstLight].radiance;
    }

    // Conditional sample on a specified light. All PDFs are per unit world area.
    inline AreaLightSample sampleAreaLightByIndex(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                                 uint32_t lightIndex, rng::Xorshift128& rng128,
                                                 uint32_t stratum = 0, uint32_t strata = 1) {
        AreaLightSample sample{};
        const auto& light = scene.lights[lightIndex];
        if (light.lightType == LightType::Mesh) {
            if (light.triangleCount == 0u || light.totalAreaWorld <= 0.0f)
                return sample;

            // 2) Pick a triangle proportional to WORLD area using the precomputed CDF
            const double u_tri = double(rng128.nextUint()) * 0x1.0p-32;

            uint32_t tri_rel = 0u; {
                // Upper bound skips any zero-area entries, also when u_tri == 0.
                uint32_t lo = 0u;
                uint32_t hi = light.triangleCount - 1u;

                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1u;
                    const double cdf_mid = scene.emissiveTriangles[light.triangleOffset + mid].cdf;
                    if (u_tri < cdf_mid) {
                        hi = mid;
                    } else {
                        lo = mid + 1u;
                    }
                }
                tri_rel = lo;
            }

            const GPUEmissiveTriangle emissive_triangle =
                    scene.emissiveTriangles[light.triangleOffset + tri_rel];

            const Triangle tri = scene.triangles[emissive_triangle.globalTriangleIndex];
            const Vertex v0 = scene.vertices[tri.v0];
            const Vertex v1 = scene.vertices[tri.v1];
            const Vertex v2 = scene.vertices[tri.v2];

            // 3) Uniform barycentric sample on the triangle in OBJECT space
            const float u1 = rng128.nextFloat();
            const float u2 = rng128.nextFloat();
            const float sqrt_u1 = sycl::sqrt(u1);

            const float b0 = 1.0f - sqrt_u1;
            const float b1 = sqrt_u1 * (1.0f - u2);
            const float b2 = sqrt_u1 * u2;

            const float3 p0_obj = v0.pos;
            const float3 p1_obj = v1.pos;
            const float3 p2_obj = v2.pos;
            const float3 x_obj = p0_obj * b0 + p1_obj * b1 + p2_obj * b2;

            // 4) Transform to WORLD and compute WORLD normal using WORLD vertices
            const Transform transform = scene.transforms[light.transformIndex];

            const float3 p0_world = toWorldPoint(p0_obj, transform);
            const float3 p1_world = toWorldPoint(p1_obj, transform);
            const float3 p2_world = toWorldPoint(p2_obj, transform);

            const float3 e0_world = p1_world - p0_world;
            const float3 e1_world = p2_world - p0_world;

            float3 normalWorld = float3{
                e0_world.y() * e1_world.z() - e0_world.z() * e1_world.y(),
                e0_world.z() * e1_world.x() - e0_world.x() * e1_world.z(),
                e0_world.x() * e1_world.y() - e0_world.y() * e1_world.x()
            };

            const float normal_length = sycl::sqrt(dot(normalWorld, normalWorld));
            if (normal_length <= 0.0f)
                return sample;
            normalWorld = normalWorld / normal_length;
            sample.positionW = toWorldPoint(x_obj, transform);
            sample.normalW = normalWorld;
            sample.meshTriangleIndex = emissive_triangle.globalTriangleIndex;
            sample.pdfArea = 1.0f / light.totalAreaWorld;
            const uint32_t material = meshPbrIndex(scene, light.materialIndex);
            auto radiance = light.radiance;
            if (material != kInvalidIndex) {
                if (det(linearPart(transform.objectToWorld)) < 0.f) sample.normalW = -sample.normalW;
                // Light sampling is uniform in area. Fold the emitting
                // surface's coverage into radiance exactly once, including
                // the vertex-alpha profile of exported PALE emitters.
                const float2 barycentric{b1, b2};
                const float alpha = meshOpacity(scene, material, sample.meshTriangleIndex, barycentric);
                if (!(alpha > 0.f)) return sample;
                radiance = meshEmission(scene, material, sample.meshTriangleIndex, barycentric) * alpha;
            }
            sample.radianceOverPdf = radiance * light.totalAreaWorld;
            sample.twoSided = light.twoSided;
        } else {
            const Point& p = scene.points[light.primitiveIndex];
            const Transform& transform = scene.transforms[light.transformIndex];
            const auto u = transformDisplacement(transform.objectToWorld, p.scale.x() * p.tanU);
            const auto v = transformDisplacement(transform.objectToWorld, p.scale.y() * p.tanV);
            const auto areaVector = cross(u, v);
            const float jacobian = length(areaVector);
            const float k = 4.0f * sycl::exp(p.beta);
            if (!(p.scale.x() > 0 && p.scale.y() > 0 && jacobian > 0 && p.opacity >= 0) ||
                !sycl::isfinite(jacobian) || !sycl::isfinite(k)) return sample;

            // F(r) = 1 - (1-r²)^(k+1). log1p/expm1 retain precision for narrow lobes.
            const float radialSample = sycl::fmin((stratum + rng128.nextFloat()) / strata, 0x1.fffffep-1f);
            float angularSample = rng128.nextFloat();
            // Randomly shifted Hammersley points in the radial CDF and azimuth.
            // Each direct-light batch shares the shifts.
            float digitWeight = 0.5f;
            for (uint32_t bits = stratum; bits; bits >>= 1u) {
                angularSample += (bits & 1u) * digitWeight;
                digitWeight *= 0.5f;
            }
            const float logTail = sycl::log1p(-radialSample) / (k + 1);
            const float radius = sycl::sqrt(-sycl::expm1(logTail));
            const float angle = 2.0f * M_PIf * (angularSample - sycl::floor(angularSample));
            const float x = radius * sycl::cos(angle), y = radius * sycl::sin(angle);
            const float profile = sycl::exp(k * logTail);
            const float effectiveArea = M_PIf * jacobian / (k + 1);
            sample.positionW = toWorldPoint(p.position, transform) + x*u + y*v;
            sample.normalW = areaVector / jacobian;
            sample.minEmissionCosine = p.minEmissionCosine;
            sample.pdfArea = profile / effectiveArea;
            const float opacityOverPdf = sycl::clamp(p.opacity, 0.0f, 1.0f) * effectiveArea;
            sample.radianceOverPdf = projectEmission(settings.emitterResponse, p.emission) * opacityOverPdf;
            sample.uv = {x, y};
        }
        sample.valid = true;
        return sample;
    }

    inline AreaLightSample sampleDirectEmitterPass(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                                  uint32_t pixel, uint32_t lightIndex, uint32_t sampleIndex,
                                                  uint32_t samplePass) {
        const bool betaSurfel = scene.lights[lightIndex].lightType != LightType::Mesh;
        const uint32_t pass = betaSurfel ? samplePass : sampleIndex + samplePass * settings.emitterSamples;
        rng::Xorshift128 rng(rng::makeSeed(settings.seed, pixel, lightIndex, rng::kStreamDirectLight, pass));
        return sampleAreaLightByIndex(scene, settings, lightIndex, rng,
                                      betaSurfel ? sampleIndex : 0u, betaSurfel ? settings.emitterSamples : 1u);
    }

    // Choose the lighting estimator, never camera visibility. Keep opaque GGX
    // at the default optimization roughness floor in the direct gather. Sharper
    // highlights and transmission need the complementary BSDF-sampled lamp hits.
    inline bool traceHybridPrimaryLighting(const PathTracerSettings& settings, const Point& point, SurfelBrdfKind kind) {
        constexpr float glossyRoughness = 0.12f;
        // Keep the same path family at metalness=1. The transmission
        // fraction vanishes there but d/dmetalness is still -alpha_t.
        return !settings.emitterSamples || point.alpha_t > 0.f ||
               (kind == SurfelBrdfKind::Ggx && point.roughness < glossyRoughness);
    }

    // At a path endpoint the propagation operator supplies the normalized slab
    // member weight. Use the intrinsic radiance here so opacity occurs once.
    inline float3 emitterRadianceOverAreaPdf(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                             uint32_t light, const AreaLightSample& sample) {
        const auto& record = scene.lights[light];
        return record.lightType == LightType::Mesh ? sample.radianceOverPdf :
            projectEmission(settings.emitterResponse, scene.points[record.primitiveIndex].emission) / sample.pdfArea;
    }

    struct CameraLightSamples {
        // Share one stratified direct-light estimate across four continuation samples.
        // Address groups by absolute sample index so splitting a progressive batch
        // gives the same radiance, including at the first and last partial groups.
        static constexpr uint32_t pathsPerGroup = 4;
        uint32_t count, firstGroup, groups;
        static uint32_t groupCount(const PathTracerSettings& settings) {
            if (settings.integratorKind != IntegratorKind::hybrid) return settings.pathSamples;
            const uint64_t leading = settings.pathSampleOffset % pathsPerGroup;
            return uint32_t(1 + (leading + settings.pathSamples - 1) / pathsPerGroup);
        }
        explicit CameraLightSamples(const PathTracerSettings& settings) {
            firstGroup = settings.integratorKind == IntegratorKind::hybrid
                ? settings.pathSampleOffset / pathsPerGroup : settings.pathSampleOffset;
            groups = groupCount(settings);
            count = groups * settings.emitterSamples;
        }

        AreaLightSample sample(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                               uint32_t pixel, uint32_t light, uint32_t index) const {
            const uint32_t group = firstGroup + index / settings.emitterSamples;
            auto value = sampleDirectEmitterPass(scene, settings, pixel, light, index % settings.emitterSamples, group);
            if (!value.valid || !(value.pdfArea > 0.f)) { value.valid = false; return value; }
            value.radianceOverPdf = emitterRadianceOverAreaPdf(scene, settings, light, value);
            if (settings.integratorKind == IntegratorKind::hybrid && groups > 1) {
                const uint64_t start = uint64_t(group) * pathsPerGroup;
                const uint64_t first = settings.pathSampleOffset;
                const auto overlap = sycl::min(start + pathsPerGroup, first + settings.pathSamples) - sycl::max(start, first);
                value.radianceOverPdf *= float(overlap * groups) / float(settings.pathSamples);
            }
            return value;
        }
    };

    static inline float3 reconstructWorldPositionFromDepthCenter(
        const CameraGPU &camera,
        const uint32_t pixelX,
        const uint32_t pixelY,
        const float depth) {
        Ray ray = makePrimaryRayFromPixelJitteredFov(
            camera,
            static_cast<float>(pixelX),
            static_cast<float>(pixelY),
            0.0f, // center pixel in your convention
            0.0f);

        const float denom = dot(camera.forward, ray.direction);
        if (sycl::fabs(denom) <= 1e-8f) {
            return camera.pos;
        }

        const float t = depth / denom;
        return ray.origin + ray.direction * t;
    }

    // Match the 2DGS intersection near cutoff for NDC distortion only.
    SYCL_EXTERNAL inline bool depthDistortionDepthAccepted(float forwardDepth, bool metricDepth) {
        return metricDepth || forwardDepth >= 0.2f;
    }

    // World-space mode keeps linear camera-forward depth in scene units.
    // Its pairwise differences have no camera-distance attenuation.
    SYCL_EXTERNAL inline float depthDistortionCoordinate(float forwardDepth, bool worldSpace) {
        if (worldSpace) return forwardDepth;
        constexpr float nearPlane = 0.2f;
        constexpr float farPlane = 1000.0f;

        const float safeDepth = sycl::fmax(forwardDepth, 1.0e-6f);
        return farPlane / (farPlane - nearPlane)
               - (farPlane * nearPlane) / ((farPlane - nearPlane) * safeDepth);
    }

    SYCL_EXTERNAL inline float depthDistortionCoordinateDerivative(float forwardDepth, bool worldSpace) {
        if (worldSpace) return 1.0f;
        constexpr float nearPlane = 0.2f;
        constexpr float farPlane = 1000.0f;

        if (forwardDepth <= 1.0e-6f) {
            return 0.0f;
        }

        return (farPlane * nearPlane) /
               ((farPlane - nearPlane) * forwardDepth * forwardDepth);
    }
}
