#pragma once
#include "AdjointGradientKernels.h"
#include "PathTransport.h"

namespace Pale::replay {
    using forward_path::Hit;

    struct Vertex : Hit {
        float2 uv{0.f};
        uint32_t transform = kInvalidIndex;
    };

    struct GeometryAdjoint {
        float3 position{}, normal{};
        float logArea = 0.f;
    };

    struct CameraAdjointDraw;

    struct ShadowOperand {
        uint32_t instance, primitive, endpoint;
        float px, py, pz, u, v, profile, weight, derivative;
        LocalSurfelLayerHit hit() const { return {0.f, primitive, profile, float3{px, py, pz}, float2{u, v}, false}; }
    };
    struct GradientSink {
        const GPUSceneBuffers& scene;
        const PointGradients& gradients;
        const SensorGPU& sensor;
        DebugImages debug;
        uint32_t pixel, cameraSlot, firstDebug, lastDebug;
        bool sampleRims;
        PrimaryHitCache primaryHits{};
        CameraAdjointDraw* deferredCamera = nullptr;
        ShadowOperand* shadowOverflow = nullptr;
        uint32_t shadowStride = 0;

        bool selected(uint32_t id) const {
            return debugGradientSelects(firstDebug, lastDebug, id);
        }

        void cloneSignal(uint32_t id, float3 worldGradient, float2 imageGradient = {}, uint32_t count = 1u) const {
            if (!gradients.cloneSignal || cameraSlot >= gradients.cameraSlotCount ||
                (!sensor.densifyEmitters && scene.points[id].isEmissive()))
                return;
            const float weight = sensor.relativeDensification && sensor.relativeDensificationWeightBuffer
                                     ? sensor.relativeDensificationWeightBuffer[pixel]
                                     : 1.f;
            const size_t slot = size_t(id) * gradients.cameraSlotCount + cameraSlot;
            atomicAddFloat3(gradients.cloneSignal[id], weight * worldGradient);
            atomicAddFloat3(gradients.cloneSignalPerPrimitivePerCamera[slot], weight * worldGradient);
            if (sensor.densificationImageSpace) {
                atomicAddFloat(gradients.cloneImageSignalPerPrimitivePerCamera[slot].x(),
                               weight * imageGradient.x());
                atomicAddFloat(gradients.cloneImageSignalPerPrimitivePerCamera[slot].y(),
                               weight * imageGradient.y());
            }
            atomicAddUint32(gradients.cloneSignalRecordCountPerPrimitivePerCamera[slot], count);
        }
        void cameraFootprintSignal(const Vertex& v, float3 translation, uint32_t count = 1u) const {
            if (sensor.relativeDensification && sensor.densificationFullPosition) return;
            const auto image = sensor.densificationImageSpace
                ? footprintTranslationGradientNdc(translation, v.position, sensor.camera) : float2{};
            cloneSignal(v.primitive, translation, image, count);
        }
        void geometry(uint32_t id, float3 position, float3 rotation, float2 scale,
                      uint32_t transform = kInvalidIndex) const {
            geometrySum(id, position, rotation, scale, transform, 1u, position != float3{});
        }
        void geometrySum(uint32_t id, float3 position, float3 rotation, float2 scale,
                         uint32_t transform, uint32_t count, uint32_t nonzeroPositions) const {
            atomicAddFloat3(gradients.gradPosition[id], position);
            atomicAddFloat3(gradients.gradRotation[id], rotation);
            atomicAddFloat2(gradients.gradScale[id], scale);
            if (gradients.gradPositionPerPrimitivePerCamera && cameraSlot < gradients.cameraSlotCount) {
                const size_t slot = id * gradients.cameraSlotCount + cameraSlot;
                atomicAddFloat3(gradients.gradPositionPerPrimitivePerCamera[slot], position);
                atomicAddUint32(gradients.gradPositionRecordCountPerPrimitivePerCamera[slot], count);
            }
            if (sensor.relativeDensification && sensor.densificationFullPosition && nonzeroPositions) {
                const auto world =
                    transform == kInvalidIndex
                        ? position
                        : transpose(linearPart(scene.transforms[transform].worldToObject)) * position;
                cloneSignal(id, world, {}, nonzeroPositions);
            }
            if (debug.framebufferPosX && selected(id)) {
                atomicAddFloat(debug.framebufferPosX[pixel], position.x());
                atomicAddFloat(debug.framebufferPosY[pixel], position.y());
                atomicAddFloat(debug.framebufferPosZ[pixel], position.z());
                atomicAddFloat(debug.framebufferRotX[pixel], rotation.x());
                atomicAddFloat(debug.framebufferRotY[pixel], rotation.y());
                atomicAddFloat(debug.framebufferRotZ[pixel], rotation.z());
                atomicAddFloat(debug.framebufferScaleU[pixel], scale.x());
                atomicAddFloat(debug.framebufferScaleV[pixel], scale.y());
            }
        }
        void opacity(uint32_t id, float eta, float beta) const {
            atomicAddFloat(gradients.gradOpacity[id], eta);
            atomicAddFloat(gradients.gradBeta[id], beta);
            if (debug.framebufferOpacity && selected(id)) {
                atomicAddFloat(debug.framebufferOpacity[pixel], eta);
                atomicAddFloat(debug.framebufferBeta[pixel], beta);
            }
        }
        void albedo(uint32_t id, float3 gradient) const {
            atomicAddFloat3(gradients.gradAlbedo[id], gradient);
            if (debug.framebufferAlbedo && selected(id))
                atomicAddFloat(debug.framebufferAlbedo[pixel], gradient.x());
        }
    };

    inline Vertex surfelVertex(const GPUSceneBuffers& scene, const LocalSurfelLayerHit& hit,
                               uint32_t instance) {
        Vertex v;
        v.position = hit.position();
        v.primitive = hit.primitiveIndex;
        v.instance = instance;
        v.transform = scene.instances[instance].transformIndex;
        v.uv = hit.uv();
        v.profile = hit.alphaGeom;
        const auto& pt = scene.points[v.primitive];
        v.normal = normalize(surfelChartNormal(pt, &scene.transforms[v.transform]));
        return v;
    }

    inline float3 projectTangent(float3 v, float3 unit) { return v - dot(v, unit) * unit; }

    // Pull back X = C + u U + v V, n = normalize(U x V), dA = |U x V| du dv.
    // With an implicit ray hit the position pullback is performed by intersectPlaneAdjoint.
    inline void writeVertex(const GradientSink& sink, const Vertex& v, GeometryAdjoint bar, bool fixedUV) {
        if (v.mesh || v.primitive == kInvalidIndex)
            return;
        const auto& p = sink.scene.points[v.primitive];
        const auto A = linearPart(sink.scene.transforms[v.transform].objectToWorld);
        const auto U = A * (p.scale.x() * p.tanU), V = A * (p.scale.y() * p.tanV);
        const float area = length(cross(U, V));
        if (area <= 0.f)
            return;
        const auto barCross = (projectTangent(bar.normal, v.normal) + bar.logArea * v.normal) / area;
        const auto barU =
            transpose(A) * (cross(V, barCross) + (fixedUV ? v.uv.x() * bar.position : float3{}));
        const auto barV =
            transpose(A) * (cross(barCross, U) + (fixedUV ? v.uv.y() * bar.position : float3{}));
        const auto rotation = computeLocalRotationGradientFromTangentGradients(
            p.tanU, p.tanV, p.scale.x() * barU, p.scale.y() * barV);
        sink.geometry(v.primitive, transpose(A) * bar.position, rotation,
                      {dot(p.tanU, barU), dot(p.tanV, barV)}, v.transform);
    }

    // A hit on a given ray satisfies n.(x-C) = 0. Return the part due to motion of
    // the ray itself. The rest differentiates the center and normal of the hit plane.
    inline float3 intersectPlaneAdjoint(const GPUSceneBuffers& scene, const Vertex& v, float3 direction,
                                        GeometryAdjoint& bar) {
        const float cosine = dot(v.normal, direction);
        if (cosine == 0.f)
            return {};
        const float barHeight = dot(bar.position, direction) / cosine;
        const auto free = bar.position - barHeight * v.normal;
        if (!v.mesh) {
            const auto center = transformPoint(scene.transforms[v.transform].objectToWorld,
                                               scene.points[v.primitive].position);
            bar.normal += (center - v.position) * barHeight;
        }
        bar.position = barHeight * v.normal;
        return free;
    }

    inline void slidingFootprintAdjoint(const GradientSink& sink, const Vertex& v, float factor,
                                        float3 origin, float3 direction, float distance, float3& barOrigin,
                                        float3& barEndpoint, bool cameraFootprint = false) {
        const auto& p = sink.scene.points[v.primitive];
        const float u = v.uv.x(), w = v.uv.y();
        const auto& tf = sink.scene.transforms[v.transform];
        const float ru = factor * u / p.scale.x(), rv = factor * w / p.scale.y();
        const auto localHitForce = ru * p.tanU + rv * p.tanV;
        // From o + t*d = X(u,w), remove the unknown dt along d. Combining
        // the plane and footprint terms before the atomic sum avoids adding
        // large, nearly opposite translations (and rotations) separately.
        // cross(d,cross(F,n))/(d.n) = F - n*(F.d)/(n.d).
        const float cosine = dot(v.normal, direction);
        if (cosine == 0.f)
            return;
        const auto force = transpose(linearPart(tf.worldToObject)) * localHitForce;
        const auto free = cross(direction, cross(force, v.normal)) / cosine;
        const auto centerForce = -(transpose(linearPart(tf.objectToWorld)) * free);
        const auto rotation = computeLocalRotationGradientFromTangentGradients(
            p.tanU, p.tanV, (u * p.scale.x()) * centerForce, (w * p.scale.y()) * centerForce);
        sink.geometry(v.primitive, centerForce, rotation, {-ru * u, -rv * w}, v.transform);
        // The plane and footprint translation terms together give -free in world space.
        if (cameraFootprint) sink.cameraFootprintSignal(v, -free);
        if (distance > 0.f) {
            const float fraction = dot(v.position - origin, direction) / distance;
            barOrigin += (1.f - fraction) * free;
            barEndpoint += fraction * free;
        }
    }

    // Split only the sliding-coordinate part of sharp profiles on continuous edges.
    // In the outer annulus its singular factor is cancelled in the blocker chart.
    constexpr float shadowRimWidth = 0x1p-10f; // measured in 1 - u² - v²
    inline bool sampleShadowRim(float exponent) { return exponent > 0.f && exponent <= .5f; }

    inline void footprintAdjoint(const GradientSink& sink, const Vertex& v, float barAlpha, bool fixedUV,
                                 float3 origin, float3 direction, float distance, float3& barOrigin,
                                 float3& barEndpoint, bool cameraFootprint = false, bool separateShadowRim = false) {
        if (barAlpha == 0.f || v.mesh)
            return;
        const auto& p = sink.scene.points[v.primitive];
        const float u = v.uv.x(), w = v.uv.y(), base = 1.f - (u * u + w * w);
        if (base <= 0.f)
            return;
        const float exponent = 4.f * sycl::exp(p.beta), alpha = p.opacity * v.profile;
        sink.opacity(v.primitive, barAlpha * v.profile, barAlpha * alpha * exponent * sycl::log(base));
        if (!fixedUV && (u != 0.f || w != 0.f) &&
            !(separateShadowRim && sampleShadowRim(exponent) && base < shadowRimWidth))
            slidingFootprintAdjoint(sink, v, -2.f * barAlpha * alpha * exponent / base, origin, direction,
                                    distance, barOrigin, barEndpoint, cameraFootprint);
    }

    template <class Layer>
    inline float layerWeightDerivative(const Layer& layer, uint32_t member, uint32_t i,
                                       const SlabWeightNormalization& norm) {
        if (member == kInvalidIndex) {
            float derivative = -1.f;
            for (uint32_t j = 0; j < layer.hitCount; ++j)
                if (j != i)
                    derivative *= 1.f - layer.alphaEff[j];
            return derivative;
        }
        if (layer.hitCount == 1u)
            return 1.f;
        float column[kMaxLocalSurfelHits];
        computeNormalizedSlabWeightDerivativeColumn(layer.alphaEff, layer.hitCount, i, norm, column);
        return column[member];
    }

    [[gnu::noinline]] inline void layerAdjoint(const GradientSink& sink, const PointCloudLocalLayer& layer, uint32_t instance,
                             uint32_t member, float barWeight, bool fixedEndpoint, Ray ray, float distance,
                             float3& start, float3& end, bool cameraFootprint = false, bool separateShadowRim = false) {
        SlabWeightNormalization norm;
        if (member != kInvalidIndex && layer.hitCount > 1u)
            norm = computeSlabWeightNormalization(layer.alphaEff, layer.hitCount);
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            const float derivative = layerWeightDerivative(layer, member, i, norm);
            footprintAdjoint(sink, surfelVertex(sink.scene, layer.hits[i], instance), barWeight * derivative,
                             fixedEndpoint && i == member, ray.origin, ray.direction, distance, start, end,
                             cameraFootprint, separateShadowRim);
        }
    }

    inline float3 slabSumSeed(float3 sum, float3 barNormal) {
        if (sum == float3{} || barNormal == float3{}) return {};
        return projectTangent(barNormal, normalize(sum)) / length(sum);
    }

    // dS/d alpha_i for S = sum_j w_j m_j. Keep zero-weight members in the
    // Jacobian. An emitter has m_j = 0 but can still change its neighbors' weights.
    inline float3 slabSumColumn(const PointCloudLocalLayer& layer, const float3* oriented,
                                const float* column) {
        float3 change{};
        for (uint32_t j = 0; j < layer.hitCount; ++j)
            change += column[j] * oriented[j];
        return change;
    }

    inline void slabMemberAdjoints(const GradientSink& sink, const PointCloudLocalLayer& layer,
                                    uint32_t instance, float3 wo, float3 barSum, float3* oriented) {
        for (uint32_t j = 0; j < layer.hitCount; ++j) {
            const auto v = surfelVertex(sink.scene, layer.hits[j], instance);
            const float sign = dot(v.normal, wo) >= 0.f ? 1.f : -1.f;
            oriented[j] = sink.scene.points[v.primitive].isEmissive() ? float3{} : sign * v.normal;
            if (oriented[j] != float3{} && layer.weight[j] > 0.f)
                writeVertex(sink, v, {.normal = (sign * layer.weight[j]) * barSum}, false);
        }
    }

    // Shading adds a second sensitivity to the slab weights, independent of
    // the sampled member's probability. Only the selected endpoint may be fixed.
    [[gnu::noinline]] inline void slabSumAdjoint(const GradientSink& sink, const PointCloudLocalLayer& layer,
            uint32_t instance, uint32_t fixedMember, float3 barSum, Ray ray, float distance,
            float3& start, float3& end) {
        float3 oriented[kMaxLocalSurfelHits];
        slabMemberAdjoints(sink, layer, instance, -ray.direction, barSum, oriented);
        const auto norm = computeSlabWeightNormalization(layer.alphaEff, layer.hitCount);
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            float column[kMaxLocalSurfelHits];
            computeNormalizedSlabWeightDerivativeColumn(layer.alphaEff, layer.hitCount, i, norm, column);
            const float barAlpha = dot(barSum, slabSumColumn(layer, oriented, column));
            // This replay separates shading from the ordinary layer weights.
            // Always differentiate shading for training, even when scoring only compositing.
            footprintAdjoint(sink, surfelVertex(sink.scene, layer.hits[i], instance), barAlpha,
                             i == fixedMember, ray.origin, ray.direction, distance, start, end,
                             ray.cameraRay && !sink.sensor.densificationFixedRadiance);
        }
    }

    // Pull back the camera-ray least-squares intersection of the member planes.
    inline void sharedGatherAdjoint(const GradientSink& sink, const Ray& ray,
                                    const PointCloudLocalLayer& layer, uint32_t instance, float3 barPosition,
                                    float3 barShadowNormal) {
        const auto anchor = surfelVertex(sink.scene, layer.hits[0], instance);
        const auto& transform = sink.scene.transforms[anchor.transform];
        GeometryAdjoint anchorBar;
        const float side = dot(anchor.normal, -ray.direction) >= 0.f ? 1.f : -1.f;
        anchorBar.normal = side * barShadowNormal;
        writeVertex(sink, anchor, anchorBar, false);
        const auto consensus = computePointCloudLocalLayerConsensus(layer, ray, sink.scene, &transform);
        if (!consensus.valid) {
            GeometryAdjoint bar;
            bar.position = barPosition;
            intersectPlaneAdjoint(sink.scene, anchor, ray.direction, bar);
            writeVertex(sink, anchor, bar, false);
            return;
        }
        const float barNumerator = dot(barPosition, ray.direction) / consensus.denominator;
        for (uint32_t i = 0; i < layer.hitCount; ++i) {
            const auto member = surfelVertex(sink.scene, layer.hits[i], instance);
            const auto center = toWorldPoint(sink.scene.points[member.primitive].position, transform);
            const float cosine = dot(member.normal, ray.direction);
            const auto offset = center - ray.origin;
            GeometryAdjoint bar;
            bar.position = (barNumerator * cosine) * member.normal;
            bar.normal =
                barNumerator *
                (cosine * offset + (dot(member.normal, offset) - 2.f * consensus.t * cosine) * ray.direction);
            writeVertex(sink, member, bar, false);
        }
    }
} // namespace Pale::replay
