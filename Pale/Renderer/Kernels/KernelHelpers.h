#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "Renderer/RenderPackage.h"
#include "Renderer/GPUDataStructures.h"
#include "Renderer/GPUDataTypes.h"
#include "Renderer/OptimizationConstraints.h"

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

    // ---------- Xorshift32 (Marsaglia) ----------
    struct Xorshift32 {
        uint32_t currentState;

        explicit Xorshift32(uint32_t seed) : currentState(seed ? seed : 0xA341316Cu) {
        }

        inline uint32_t nextUint32() {
            uint32_t x = currentState;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            currentState = x;
            return x;
        }

        inline float nextFloat01() {
            // [0,1)
            // Use top 24 bits to avoid denorms and keep uniform mantissa fill
            return static_cast<float>(nextUint32() >> 8) * 0x1.0p-24f;
        }
    };

    static constexpr uint32_t kStreamRayGen = 10u;
    static constexpr uint32_t kStreamTraversal = 1u;
    static constexpr uint32_t kStreamEvent = 2u;
    static constexpr uint32_t kStreamDirection = 3u;
    static constexpr uint32_t kStreamRoulette = 4u;
    static constexpr uint32_t kStreamDeposit = 5u;
    static constexpr uint32_t kStreamGather = 6u;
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

    inline constexpr float kCameraTransmittanceCutoff = 1.0e-8f;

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

    static constexpr uint32_t kMeasurementGradientRecordsPerEvent =
        kMaxLocalSurfelHits + kMaxCameraOccluderRecords;

    static constexpr uint32_t kMaxShadowOccluderRecords =
        kMaxSplatEventsPerRay * kMaxLocalSurfelHits;

    static constexpr uint32_t kMeasurementXYGradientRecordsPerEvent =
        (1u + kMaxShadowOccluderRecords);

    struct DebugPixel {
        uint32_t pixelX;
        uint32_t pixelY;
    };

    static DebugPixel kDebugPixels[] = {
        {300, 225},
    };

    static bool isWatchedPixel(uint32_t pixelX, uint32_t pixelY) {
        bool isMatch = false;

        for (uint32_t i = 0; i < 1; ++i) {
            const DebugPixel &debugPixel = kDebugPixels[i];
            if (pixelY == debugPixel.pixelY && pixelX == debugPixel.pixelX) {
                isMatch = true;
            }
        }
        return isMatch;
    }

    SYCL_EXTERNAL inline float3 safeInvDir(const float3 &dir) {
        constexpr float HUGE = 1e20f; // 2^100 ≃ 1.27e30 still fits in float
        float3 inv;
        inv.x() = (abs(dir.x()) < RayEpsilon) ? HUGE : 1.f / dir.x();
        inv.y() = (abs(dir.y()) < RayEpsilon) ? HUGE : 1.f / dir.y();
        inv.z() = (abs(dir.z()) < RayEpsilon) ? HUGE : 1.f / dir.z();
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
        const float3 e1 = v1 - v0;
        const float3 e2 = v2 - v0;
        const float3 h = cross(ray.direction, e2);
        const float a = dot(e1, h);
        // 1. Parallel?
        if (abs(a) < 1.0e-4f) return false;
        const float f = 1.0f / a;
        const float3 s = ray.origin - v0;
        const float u = f * dot(s, h);
        if (u < 0.0f || u > 1.0f) return false;
        const float3 q = cross(s, e1);
        const float v = f * dot(ray.direction, q);
        if (v < 0.0f || u + v > 1.0f) return false;
        const float t = f * dot(e2, q);
        if (t <= tMin) return false; // behind the ray or farther than a previous hit
        outT = t;
        outU = u;
        outV = v;

        return true;
    }

    inline float3 buildTangentFrisvad(const float3 &unitNormal) {
        // Frisvad 2012: "Building an Orthonormal Basis, Revisited"
        // Handles all normals without branching issues.
        const float sign = std::copysign(1.0f, unitNormal.z());
        const float a = -1.0f / (sign + unitNormal.z());
        const float b = unitNormal.x() * unitNormal.y() * a;

        float3 tangent{
            1.0f + sign * unitNormal.x() * unitNormal.x() * a,
            sign * b,
            -sign * unitNormal.x()
        };
        return normalize(tangent);
    }


    inline void buildOrthonormalBasis(const float3 &unitNormal, float3 &tangent, float3 &bitangent) {
        tangent = buildTangentFrisvad(unitNormal);
        bitangent = cross(unitNormal, tangent);
    }

    SYCL_EXTERNAL inline uint32_t sampleTriangleByCdf(
        const GPUEmissiveTriangle *emissive_triangles,
        uint32_t offset,
        uint32_t count,
        float u) {
        // binary search first cdf >= u
        uint32_t lo = 0, hi = count - 1;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            float c = emissive_triangles[offset + mid].cdf;
            if (u <= c) hi = mid;
            else lo = mid + 1;
        }
        return lo;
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
        float3 up = abs(n.z()) < .999f ? float3{0, 0, 1} : float3{1, 0, 0};
        float3 tang = normalize(cross(up, n));
        float3 bit = cross(n, tang);

        outDir = normalize(x * tang + y * bit + z * n);
        outPdf = max(0.f, dot(outDir, n)) / M_PIf; // cosθ/π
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
            worldHit.geometricNormalW = canonicalNormalW;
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

    SYCL_EXTERNAL inline void buildOrthonormalBasisFromNormal(
        const float3 &unitNormal,
        float3 &outTangent,
        float3 &outBitangent
    ) {
        // Robust ONB construction (Frisvad-style branchless variant)
        // Assumes unitNormal is normalized.
        const float sign = sycl::copysign(1.0f, unitNormal.z());
        const float a = -1.0f / (sign + unitNormal.z());
        const float b = unitNormal.x() * unitNormal.y() * a;

        outTangent = float3{
            1.0f + sign * unitNormal.x() * unitNormal.x() * a,
            sign * b,
            -sign * unitNormal.x()
        };

        outBitangent = float3{
            b,
            sign + unitNormal.y() * unitNormal.y() * a,
            -unitNormal.y()
        };
    }

    SYCL_EXTERNAL inline void sampleUniformHemisphereAroundNormal(
        rng::Xorshift128 &randomNumberGenerator,
        const float3 &normal,
        float3 &outDirectionWorld,
        float &outPdf
    ) {
        // Ensure a valid unit normal
        const float3 unitNormal = normalize(normal);

        // Sample in local frame: +Z hemisphere
        float3 localDirection; {
            const float uniformRandomOne = randomNumberGenerator.nextFloat();
            const float uniformRandomTwo = randomNumberGenerator.nextFloat();

            const float zCoordinate = uniformRandomOne; // [0,1]
            const float azimuthAngle = 2.0f * M_PIf * uniformRandomTwo;

            const float radialComponent =
                    sycl::sqrt(sycl::fmax(0.0f, 1.0f - zCoordinate * zCoordinate));

            const float xCoordinate = radialComponent * sycl::cos(azimuthAngle);
            const float yCoordinate = radialComponent * sycl::sin(azimuthAngle);

            localDirection = float3{xCoordinate, yCoordinate, zCoordinate};
        }

        // Build basis (tangent, bitangent, normal)
        float3 tangent;
        float3 bitangent;
        buildOrthonormalBasisFromNormal(unitNormal, tangent, bitangent);

        // Transform to world
        outDirectionWorld =
                tangent * localDirection.x() +
                bitangent * localDirection.y() +
                unitNormal * localDirection.z();

        // Numerical safety
        outDirectionWorld = normalize(outDirectionWorld);

        // Uniform hemisphere PDF (in solid angle)
        outPdf = 1.0f / (2.0f * M_PIf);

        // Optional: enforce hemisphere (should already be true)
        if (dot(outDirectionWorld, unitNormal) < 0.0f) outDirectionWorld = -outDirectionWorld;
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

    SYCL_EXTERNAL inline void insertLocalSurfelLayerHit(LocalSurfelLayerHit *hits, uint32_t &hitCount,
                                                        uint32_t hitCapacity, const LocalSurfelLayerHit &candidateHit) {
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
                       transformDirection(cam.invView, float3{0.0f, 0.0f, -1.0f}), cam.primaryNearClip};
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

        return Ray{originWorld, dirWorld, cam.primaryNearClip / -dirCamera.z()};
    }

    SYCL_EXTERNAL inline float3 cameraRayOriginAtPoint(const CameraGPU &camera, const float3 &point) {
        if (!camera.orthographic) return camera.pos;
        return point - camera.forward * dot(point - camera.pos, camera.forward);
    }

    inline sycl::int3 worldToCell(const float3 &positionWorld, const DeviceSurfacePhotonMapGrid &grid) {
        const float3 local = (positionWorld - grid.gridOriginWorld);
        const float3 cellFloat = float3{
            local.x() / grid.cellSizeWorld.x(),
            local.y() / grid.cellSizeWorld.y(),
            local.z() / grid.cellSizeWorld.z()
        };

        sycl::int3 cell = sycl::int3{
            static_cast<int>(sycl::floor(cellFloat.x())),
            static_cast<int>(sycl::floor(cellFloat.y())),
            static_cast<int>(sycl::floor(cellFloat.z()))
        };

        // Clamp
        cell.x() = sycl::clamp(cell.x(), 0, grid.gridResolution.x() - 1);
        cell.y() = sycl::clamp(cell.y(), 0, grid.gridResolution.y() - 1);
        cell.z() = sycl::clamp(cell.z(), 0, grid.gridResolution.z() - 1);
        return cell;
    }

    inline std::uint32_t linearCellIndex(const sycl::int3 &cell, const sycl::int3 &gridResolution) {
        // x fastest
        return static_cast<std::uint32_t>(
            (cell.z() * gridResolution.y() + cell.y()) * gridResolution.x() + cell.x()
        );
    }


    inline int signNonZero(float x) { return (x >= 0.0f) ? 1 : -1; }

    inline sycl::int3 worldToCellClamped(const float3 &positionWorld, const DeviceSurfacePhotonMapGrid &grid) {
        const float3 local = positionWorld - grid.gridOriginWorld;
        const float3 cellFloat = local / grid.cellSizeWorld;

        sycl::int3 cell{
            static_cast<int>(sycl::floor(cellFloat.x())),
            static_cast<int>(sycl::floor(cellFloat.y())),
            static_cast<int>(sycl::floor(cellFloat.z()))
        };

        cell.x() = sycl::clamp(cell.x(), 0, grid.gridResolution.x() - 1);
        cell.y() = sycl::clamp(cell.y(), 0, grid.gridResolution.y() - 1);
        cell.z() = sycl::clamp(cell.z(), 0, grid.gridResolution.z() - 1);
        return cell;
    }


    inline void atomicAddFloat3ToImage(float4 *dst, const float3 &v) {
        for (int c = 0; c < 3; ++c) {
            sycl::atomic_ref<float, sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space>
                    a(reinterpret_cast<float *>(dst)[c]);
            a.fetch_add(v[c]);
        }
        sycl::atomic_ref<float, sycl::memory_order::relaxed,
                    sycl::memory_scope::device,
                    sycl::access::address_space::global_space>
                a(reinterpret_cast<float *>(dst)[3]);
        a.store(1.0f);
    }


    SYCL_EXTERNAL inline bool applyRussianRoulette(
        rng::Xorshift128 &rng128,
        uint32_t bounceIndex,
        float3 &pathThroughput,
        uint32_t rrStartBounce,
        float rrMinProbability = 0.00f,
        float rrMaxProbability = 0.99f,
        float maxCompensationFactor = 10.0f) // set <= 0 to disable capping
    {
        if (bounceIndex < rrStartBounce) {
            return true;
        }

        // Reject invalid throughput early (prevents NaN fireflies).
        const float tx = pathThroughput.x();
        const float ty = pathThroughput.y();
        const float tz = pathThroughput.z();

        const bool throughputIsFinite =
                sycl::isfinite(tx) && sycl::isfinite(ty) && sycl::isfinite(tz);

        if (!throughputIsFinite) {
            return false;
        }

        // Luminance-based continuation probability (more stable than max).
        // Clamp also prevents huge 1/p factors.
        const float luminance =
                0.2126f * tx + 0.7152f * ty + 0.0722f * tz;

        float continuationProbability = sycl::clamp(luminance, rrMinProbability, rrMaxProbability);

        if (rng128.nextFloat() > continuationProbability) {
            return false;
        }

        float compensationFactor = 1.0f / continuationProbability;

        // Optional biased clamp to prevent rare massive weights.
        if (maxCompensationFactor > 0.0f) {
            compensationFactor = sycl::fmin(compensationFactor, maxCompensationFactor);
        }

        pathThroughput *= compensationFactor;
        return true;
    }

    SYCL_EXTERNAL inline void appendContributionAtomic(
        uint32_t *globalContributionCounter,
        HitInfoContribution *globalContributionBuffer,
        uint32_t maxContributionCapacity,
        const HitInfoContribution &contributionValue) {
        sycl::atomic_ref<
            uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space
        > contributionsCounter(*globalContributionCounter);

        const uint32_t insertionIndex = contributionsCounter.fetch_add(1);

        if (insertionIndex >= maxContributionCapacity) {
            // Counter may now exceed capacity; caller can reset each frame/pass if desired.
            return;
        }

        globalContributionBuffer[insertionIndex] = contributionValue;
    }

    SYCL_EXTERNAL inline PointCloudSurfaceRecord makePointCloudSurfaceRecord(
        const LocalSurfelLayerHit &localHit,
        const RayState &rayState,
        const GPUSceneBuffers &scene) {
        PointCloudSurfaceRecord surfaceRecord{};
        surfaceRecord.primitiveIndex = localHit.primitiveIndex;
        surfaceRecord.emitterFrontFacing = localHit.emitterFrontFacing;
        surfaceRecord.alphaGeom = localHit.alphaGeom;
        surfaceRecord.hitPositionW = localHit.hitPositionW;
        surfaceRecord.pathId = rayState.pathId;
        surfaceRecord.incomingDirection = rayState.ray.direction;

        const Point &surfel = scene.points[localHit.primitiveIndex];
        surfaceRecord.uv = localHit.uv;

        const float3 tangentUWorld = surfel.scale.x() * surfel.tanU;
        const float3 tangentVWorld = surfel.scale.y() * surfel.tanV;
        const float3 canonicalNormal = normalize(cross(tangentUWorld, tangentVWorld));

        const float signedCosineIncident = dot(canonicalNormal, -rayState.ray.direction);
        surfaceRecord.sideSign = signNonZero(signedCosineIncident);

        return surfaceRecord;
    }

    SYCL_EXTERNAL inline ReconstructedSurfelState reconstructSurfelState(
        const Point &surfel,
        const PointCloudSurfaceRecord &surfaceRecord) {
        ReconstructedSurfelState reconstructedState{};
        const bool hasStoredHitPosition =
                sycl::isfinite(surfaceRecord.hitPositionW.x()) &&
                sycl::isfinite(surfaceRecord.hitPositionW.y()) &&
                sycl::isfinite(surfaceRecord.hitPositionW.z());
        reconstructedState.position =
                hasStoredHitPosition
                    ? surfaceRecord.hitPositionW
                    : phiMapping(surfel, surfaceRecord.uv.x(), surfaceRecord.uv.y());
        reconstructedState.tangentUWorld = surfel.scale.x() * surfel.tanU;
        reconstructedState.tangentVWorld = surfel.scale.y() * surfel.tanV;

        const float3 scaledCross = cross(reconstructedState.tangentUWorld, reconstructedState.tangentVWorld);
        reconstructedState.canonicalNormal = normalize(scaledCross);
        reconstructedState.orientedNormal = static_cast<float>(surfaceRecord.sideSign) * reconstructedState.
                                            canonicalNormal;
        reconstructedState.areaWorld = M_PIf * length(scaledCross);
        return reconstructedState;
    }

    template<typename EventType>
    SYCL_EXTERNAL inline void appendEventAtomic(
        uint32_t *countBuffer,
        EventType *eventBuffer,
        uint32_t maxEventCount,
        const EventType &eventRecord) {
        auto eventCounter = sycl::atomic_ref<uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>(*countBuffer);

        const uint32_t eventIndex = eventCounter.fetch_add(1);
        if (eventIndex < maxEventCount) {
            eventBuffer[eventIndex] = eventRecord;
        }
    }

    inline float3 gatherDiffuseIrradianceAtPoint(
        const float3 &queryPositionWorld,
        const float3 &queryNormal,
        const DeviceSurfacePhotonMapGrid &grid) {
        if (grid.photons == nullptr || grid.cellStart == nullptr || grid.cellEnd == nullptr ||
            grid.sortedPhotonIndex == nullptr || grid.totalCellCount == 0u) {
            return float3{0.0f};
        }

        const float3 normalizedQueryNormal = normalize(queryNormal);

        const float radius = grid.minimumGatherRadiusWorld;
        const float radiusSquared = radius * radius;

        const float slabHalfThickness = sycl::fmax(1e-5f, 0.001f * radius);

        // 2D Epanechnikov-style normalization over the tangent disk.
        //const float kernelNormalization = 2.0f / (M_PIf * radiusSquared);

        // Uniform 2D disk normalization over the tangent plane.
        const float kernelNormalization = 1.0f / (M_PIf * radiusSquared);
        const float supportExtent = radius + slabHalfThickness;
        const float3 supportOffset = float3{supportExtent, supportExtent, supportExtent};

        const sycl::int3 minCell = worldToCellClamped(queryPositionWorld - supportOffset, grid);
        const sycl::int3 maxCell = worldToCellClamped(queryPositionWorld + supportOffset, grid);

        float3 irradiance = float3{0.0f};

        for (int cellZ = minCell.z(); cellZ <= maxCell.z(); ++cellZ) {
            for (int cellY = minCell.y(); cellY <= maxCell.y(); ++cellY) {
                for (int cellX = minCell.x(); cellX <= maxCell.x(); ++cellX) {
                    const uint32_t cellId = linearCellIndex(sycl::int3{cellX, cellY, cellZ}, grid.gridResolution);

                    const uint32_t start = grid.cellStart[cellId];
                    if (start == kInvalidIndex) {
                        continue;
                    }

                    const uint32_t end = grid.cellEnd[cellId];
                    for (uint32_t sortedIndex = start; sortedIndex < end; ++sortedIndex) {
                        const uint32_t photonIndex = grid.sortedPhotonIndex[sortedIndex];
                        const DevicePhotonSurface photon = grid.photons[photonIndex];

                        if (dot(normalizedQueryNormal, -photon.incomingDirection) <= 0.0f) {
                            continue;
                        }

                        const float3 offsetWorld = photon.position - queryPositionWorld;

                        const float planeDistance = dot(offsetWorld, normalizedQueryNormal);
                        const float absolutePlaneDistance = sycl::fabs(planeDistance);

                        if (absolutePlaneDistance > slabHalfThickness) {
                            continue;
                        }

                        const float3 tangentialOffset = offsetWorld - planeDistance * normalizedQueryNormal;
                        const float tangentialDistanceSquared = dot(tangentialOffset, tangentialOffset);

                        if (tangentialDistanceSquared > radiusSquared) {
                            continue;
                        }

                        irradiance += photon.flux * kernelNormalization;
                    }
                }
            }
        }

        return irradiance;
    }

    SYCL_EXTERNAL inline void depositPhotonSurface(
        const WorldHit &worldHit,
        const float3 &incomingDirection,
        const float3 &normal,
        const float3 &flux,
        const DeviceSurfacePhotonMapGrid &photonMap) {
        // Atomic counter for photon slots
        auto photonCounter = sycl::atomic_ref<uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>(
            *photonMap.photonCountDevicePtr);

        const uint32_t slot = photonCounter.fetch_add(1u);
        if (slot >= photonMap.photonCapacity) {
            return;
        }
        if (length(flux) <= 0.0)
            return;


        DevicePhotonSurface photonEntry{};
        photonEntry.position = worldHit.hitPositionW;

        // Geometric normal (unoriented by design)
        photonEntry.incomingDirection = incomingDirection;

        // Incoming direction (towards surface)
        //photonEntry.normal = normal;

        // Power carried by the photon
        photonEntry.flux = flux;

        photonEntry.isValid = 1u;

        photonMap.photons[slot] = photonEntry;
    }


    SYCL_EXTERNAL inline void clearPendingAdjointVertex(PendingAdjointVertex &v) {
        v.surface = {};
        v.bounceIndex = UINT32_MAX;
        v.pathThroughput = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        v.transmission = FLT_MAX;
        v.geometryFromPrevious = FLT_MAX;
        v.areaPdfFromPrevious = FLT_MAX;
        v.bsdf = float3{FLT_MAX, FLT_MAX, FLT_MAX};
        v.alpha = FLT_MAX;
        v.cosineFromPrevious = FLT_MAX;
    }

    SYCL_EXTERNAL inline void clearPendingAdjointStageX(PendingAdjointStageX &s) {
        s.valid = false;
        s.pathId = 0u;
        s.pixelIndex = UINT32_MAX;
        s.useImplicitRayHitJacobian = false;
        s.hasPrevious = false;
        clearPendingAdjointVertex(s.previous);
        clearPendingAdjointVertex(s.current);
    }

    SYCL_EXTERNAL inline PendingAdjointVertex makePendingAdjointVertex(
        const PointCloudSurfaceRecord &surface,
        uint32_t bounceIndex,
        const float3 &pathThroughput,
        float transmissionFromPrevious,
        float geometryFromPrevious,
        float areaPdfFromPrevious,
        const float3 &bsdf,
        const float alpha,
        float cosineFromPrevious) {
        PendingAdjointVertex v{};
        v.surface = surface;
        v.bounceIndex = bounceIndex;
        v.pathThroughput = pathThroughput;
        v.transmission = transmissionFromPrevious;
        v.geometryFromPrevious = geometryFromPrevious;
        v.areaPdfFromPrevious = areaPdfFromPrevious;
        v.bsdf = bsdf;
        v.alpha = alpha;
        v.cosineFromPrevious = cosineFromPrevious;
        return v;
    }

    SYCL_EXTERNAL inline void pushPendingAdjointVertex(
        PendingAdjointStageX &stage,
        uint32_t pathId,
        uint32_t pixelIndex,
        bool useImplicitRayHitJacobian,
        const PendingAdjointVertex &newCurrent) {
        if (stage.valid) {
            stage.hasPrevious = true;
            stage.previous = stage.current;
        } else {
            stage.hasPrevious = false;
            clearPendingAdjointVertex(stage.previous);
        }

        stage.valid = true;
        stage.pathId = pathId;
        stage.pixelIndex = pixelIndex;
        stage.useImplicitRayHitJacobian = useImplicitRayHitJacobian;
        stage.current = newCurrent;
    }

    inline float3 computePointCloudOrientedNormal(
        const Point &surfel,
        const float3 &rayDirectionWorld) {
        const float3 canonicalNormal = normalize(cross(
            surfel.scale.x() * surfel.tanU,
            surfel.scale.y() * surfel.tanV));

        const float signedCosineIncident =
                dot(canonicalNormal, -rayDirectionWorld);
        const int sideSign = signNonZero(signedCosineIncident);

        return static_cast<float>(sideSign) * canonicalNormal;
    }

    inline float computeSegmentAreaPdfFromUniformHemisphere(
        const ReconstructedSurfelState &fromState,
        const ReconstructedSurfelState &toState,
        float hemispherePdf) {
        const float3 vectorFromTo = toState.position - fromState.position;
        const float distanceSquared = dot(vectorFromTo, vectorFromTo);
        const float distance = sycl::sqrt(distanceSquared);
        const float3 directionFromTo = vectorFromTo / distance;
        const float cosineAtTo = dot(toState.orientedNormal, -directionFromTo);
        return hemispherePdf * cosineAtTo / distanceSquared;
    }

    inline void storeGatherSample(float4& pixel, const float4& value, uint32_t pass) {
        if (pass == 0) pixel = value;
        else pixel.v += (value.v - pixel.v) / float(pass + 1);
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
        return p.isEmissive() && dot(surfelChartNormal(p, &transform), -ray.direction) > 0;
    }

    inline float3 meshEmitterRadiance(const GPUSceneBuffers& scene, const InstanceRecord& instance) {
        if (!instance.lightCount) return float3{0.f};
        const auto& light = scene.lights[instance.firstLight];
        return light.color * (light.flux / (M_PIf * light.totalAreaWorld));
    }

    // Conditional sample on a specified light. All PDFs are per unit world area.
    inline AreaLightSample sampleAreaLightByIndex(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                                 uint32_t lightIndex, rng::Xorshift128& rng128,
                                                 uint32_t stratum = 0, uint32_t strata = 1) {
        AreaLightSample sample{};
        const auto& light = scene.lights[lightIndex];
        sample.lightIndex = lightIndex;
        sample.pdfSelectLight = 1.0f;
        if (light.lightType == LightType::Mesh) {
            if (light.triangleCount == 0u || light.totalAreaWorld <= 0.0f)
                return sample;

            // 2) Pick a triangle proportional to WORLD area using the precomputed CDF
            const float u_tri = rng128.nextFloat();

            uint32_t tri_rel = 0u; {
                // Binary search first cdf >= u_tri (CDF is inclusive and last entry is exactly 1)
                uint32_t lo = 0u;
                uint32_t hi = light.triangleCount - 1u;

                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1u;
                    const float cdf_mid = scene.emissiveTriangles[light.triangleOffset + mid].cdf;
                    if (u_tri <= cdf_mid) {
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
            sample.radianceOverPdf = light.flux * light.color * M_1_PIf;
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
            // Each direct-light batch shares the shifts. A photon uses one independent sample.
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
            sample.pdfArea = profile / effectiveArea;
            sample.opacityOverPdf = sycl::clamp(p.opacity, 0.0f, 1.0f) * effectiveArea;
            sample.radianceOverPdf = projectEmission(settings.emitterResponse, p.emission) * sample.opacityOverPdf;
            sample.surface.primitiveIndex = light.primitiveIndex;
            sample.surface.alphaGeom = profile;
            sample.surface.uv = {x, y};
            sample.surface.hitPositionW = sample.positionW;
        }
        sample.valid = true;
        return sample;
    }

    inline AreaLightSample sampleDirectEmitterPass(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                                  uint32_t pixel, uint32_t lightIndex, uint32_t sampleIndex,
                                                  uint32_t samplePass) {
        const bool betaSurfel = scene.lights[lightIndex].lightType != LightType::Mesh;
        const uint32_t pass = betaSurfel ? samplePass : sampleIndex + samplePass * settings.numShadowRays;
        rng::Xorshift128 rng(rng::makeSeed(settings.random.seed, pixel, lightIndex, rng::kStreamDirectLight, pass));
        return sampleAreaLightByIndex(scene, settings, lightIndex, rng,
                                      betaSurfel ? sampleIndex : 0u, betaSurfel ? settings.numShadowRays : 1u);
    }

    inline AreaLightSample sampleDirectEmitter(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                               uint32_t pixel, uint32_t lightIndex, uint32_t sampleIndex) {
        return sampleDirectEmitterPass(scene, settings, pixel, lightIndex, sampleIndex,
                                      settings.directSampleOffset + settings.emitterSamplePass);
    }

    // Narrow GGX highlights benefit from sampling the reflection direction. The camera
    // gather also lacks a transmission BSDF. Give the entire primary light estimate
    // on these materials to the path sampler, including its complementary emitter hits.
    inline bool traceHybridPrimaryLighting(const PathTracerSettings& settings, const Point& point, SurfelBrdfKind kind) {
        constexpr float glossyRoughness = 0.2f;
        return !settings.numShadowRays || point.alpha_t * (1.f - point.metalness) > 0.f ||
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
        uint32_t count, firstGroup = 0, groups = 1;
        static uint32_t groupCount(const PathTracerSettings& settings) {
            const uint64_t leading = settings.pathSampleOffset % pathsPerGroup;
            return uint32_t(1 + (leading + settings.pathSamples - 1) / pathsPerGroup);
        }
        explicit CameraLightSamples(const PathTracerSettings& settings) : count(settings.numShadowRays) {
            if (settings.integratorKind == IntegratorKind::hybrid) {
                firstGroup = settings.pathSampleOffset / pathsPerGroup;
                groups = groupCount(settings);
                count *= groups;
            }
        }

        AreaLightSample sample(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                               uint32_t pixel, uint32_t light, uint32_t index) const {
            if (settings.integratorKind != IntegratorKind::hybrid)
                return sampleDirectEmitter(scene, settings, pixel, light, index);
            const uint32_t group = firstGroup + index / settings.numShadowRays;
            auto value = sampleDirectEmitterPass(scene, settings, pixel, light, index % settings.numShadowRays,
                                                 settings.directSampleOffset + group);
            if (!value.valid || !(value.pdfArea > 0.f)) { value.valid = false; return value; }
            value.radianceOverPdf = emitterRadianceOverAreaPdf(scene, settings, light, value);
            if (groups > 1) {
                const uint64_t start = uint64_t(group) * pathsPerGroup;
                const uint64_t first = settings.pathSampleOffset;
                const auto overlap = sycl::min(start + pathsPerGroup, first + settings.pathSamples) - sycl::max(start, first);
                value.radianceOverPdf *= float(overlap * groups) / float(settings.pathSamples);
            }
            return value;
        }
    };

    inline AreaLightSample sampleEmitterPhoton(const GPUSceneBuffers& scene, const PathTracerSettings& settings,
                                              rng::Xorshift128& rng) {
        const uint32_t index = sycl::min(uint32_t(rng.nextFloat()*scene.lightCount), scene.lightCount-1);
        auto sample = sampleAreaLightByIndex(scene, settings, index, rng);
        if (sample.valid) {
            float pdfDir;
            sampleCosineHemisphere(rng, sample.normalW, sample.direction, pdfDir);
            sample.pdfSelectLight = 1.0f / scene.lightCount;
        }
        return sample;
    }

    SYCL_EXTERNAL inline GradientRecordRanges makeGradientRecordRanges(
    uint32_t measurementEventCount,
    uint32_t measurementTwoPointEventCount,
    uint32_t materialVertexEventCount,
    uint32_t materialEndEdgeEventCount,
    uint32_t materialStartEdgeEventCount) {

    GradientRecordRanges ranges{};



    static constexpr uint32_t materialVertexRecordsPerEvent = 1u;
    static constexpr uint32_t materialEndEdgeRecordsPerEvent = 1u + kMaxSplatEventsPerRay;
    static constexpr uint32_t materialStartEdgeRecordsPerEvent = 1u + kMaxSplatEventsPerRay;

    ranges.measurementOffset = 0u;
    ranges.measurementCount = kMeasurementGradientRecordsPerEvent * measurementEventCount;

    ranges.measurementTwoPointOffset = ranges.measurementOffset + ranges.measurementCount;
    ranges.measurementTwoPointCount = kMeasurementXYGradientRecordsPerEvent * measurementTwoPointEventCount;

    ranges.materialVertexOffset = ranges.measurementTwoPointOffset + ranges.measurementTwoPointCount;
    ranges.materialVertexCount = materialVertexRecordsPerEvent * materialVertexEventCount;

    ranges.materialEndEdgeOffset = ranges.materialVertexOffset + ranges.materialVertexCount;
    ranges.materialEndEdgeCount = materialEndEdgeRecordsPerEvent * materialEndEdgeEventCount;

    ranges.materialStartEdgeOffset = ranges.materialEndEdgeOffset + ranges.materialEndEdgeCount;
    ranges.materialStartEdgeCount = materialStartEdgeRecordsPerEvent * materialStartEdgeEventCount;

    ranges.totalCount = ranges.materialStartEdgeOffset + ranges.materialStartEdgeCount;

    return ranges;
}
    SYCL_EXTERNAL inline bool appendGradientRecordBounded(
        uint32_t *gradientRecordCounter,
        SurfelGradientRecord *gradientRecords,
        uint32_t gradientRecordCapacity,
        const SurfelGradientRecord &gradientRecord) {

        auto atomicCounter = sycl::atomic_ref<
            uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>(*gradientRecordCounter);

        const uint32_t recordIndex = atomicCounter.fetch_add(1u);

        if (recordIndex >= gradientRecordCapacity) {
            return false;
        }

        gradientRecords[recordIndex] = gradientRecord;
        return true;
    }
    inline void clearPendingCameraSegment(PendingCameraSegment &pendingCameraSegment) {
        pendingCameraSegment.valid = false;
        pendingCameraSegment.pathId = 0u;
        pendingCameraSegment.pixelIndex = 0u;
        pendingCameraSegment.cameraPathThroughput = float3{0.0f, 0.0f, 0.0f};
        pendingCameraSegment.cameraOriginWorld = float3{0.0f, 0.0f, 0.0f};
        pendingCameraSegment.cameraDirectionWorld = float3{0.0f, 0.0f, 0.0f};
    }


    inline float computeGeometricTermValue(
        const float3 &x_position,
        const float3 &y_position,
        const float3 &x_normal,
        const float3 &y_normal) {
        const float3 vector_from_x_to_y = y_position - x_position;
        const float squared_distance = dot(vector_from_x_to_y, vector_from_x_to_y);

        if (squared_distance <= 1e-12f) {
            return 0.0f;
        }

        const float inverse_distance = sycl::rsqrt(squared_distance);
        const float3 direction_from_x_to_y = vector_from_x_to_y * inverse_distance;

        const float cosine_at_x = fmax(0.0f, dot(x_normal, direction_from_x_to_y));
        const float cosine_at_y = fmax(0.0f, dot(y_normal, -direction_from_x_to_y));

        return cosine_at_x * cosine_at_y * inverse_distance * inverse_distance;
    }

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
