    // Private staged replay implementation included inside Pale::replay.

    // A pure-path tape needs only the forward vertex and scattering fields.
    // Direct-light pullbacks are evaluated in their own emitter bucket.
    struct RecordedBounce {
        StoredVector position, normal, origin, direction, source, continuation, scatterDirection, scatterWeight, slabSum;
        float u, v, profile, minimumT, eta, normalSign, offset, roulette, emissionWeight, pdf;
        fp::WeightProduct segment;
        // The secondary segment reuses the camera words for the selected
        // weight/probability ratio and sampling probability (negative means replay).
        uint32_t primitive, instance, transform, cameraSlabsOrRatio, cameraMemberOrProbability, flags;
        // One end bit per null hit followed by four small counts. The
        // selected member is in the vertex itself and never consumes a slot.
        static_assert(maxSegmentHits <= 8);
        static constexpr uint32_t nullEndsShift = 8, nullCountShift = 16, selectedCountShift = 20,
                                  selectedMemberShift = 24, spillOffsetShift = 28;
        uint32_t selectedCount() const { return (flags >> selectedCountShift) & 15u; }

        enum Flag : uint32_t { mesh = 1, camera = 2, scattered = 4, terminal = 8, delta = 16, refracted = 32 };
        explicit RecordedBounce(const Step& s)
            : position(s.hit.position), normal(s.hit.normal), origin(s.ray.origin), direction(s.ray.direction),
              source(s.source), continuation(s.continuation), scatterDirection(s.scatter.wi),
              scatterWeight(s.scatter.weight), slabSum(s.slabSum), u(s.hit.uv.x()), v(s.hit.uv.y()), profile(s.hit.profile),
              minimumT(s.ray.minimumT), eta(s.eta), normalSign(s.normalSign), offset(s.offset), roulette(s.roulette),
              emissionWeight(s.emissionWeight), pdf(s.scatter.pdf), segment(s.segment), primitive(s.hit.primitive),
              instance(s.hit.instance), transform(s.hit.transform),
              cameraSlabsOrRatio(s.ray.cameraRay ? s.cameraSlabs : std::bit_cast<uint32_t>(s.selectedRatio)),
              cameraMemberOrProbability(s.ray.cameraRay ? s.cameraMember
                                                        : std::bit_cast<uint32_t>(s.selectedProbability)),
              flags((s.hit.mesh ? mesh : 0u) | (s.ray.cameraRay ? camera : 0u) | (s.hasScatter ? scattered : 0u) |
                    (s.terminal ? terminal : 0u) | (s.scatter.delta ? delta : 0u) |
                    (s.scatter.refracted ? refracted : 0u) | (s.nullEnds << nullEndsShift) |
                    (s.nullCount << nullCountShift) | (s.selectedCount << selectedCountShift) |
                    (s.selectedMember << selectedMemberShift) | (s.spillOffset << spillOffsetShift)) {}
        void restoreVertex(Step& s) const {
            s.hit.position = position.value();
            s.hit.normal = normal.value();
            s.slabSum = slabSum.value();
            s.hit.profile = profile;
            s.hit.uv = {u, v};
            s.hit.primitive = primitive;
            s.hit.instance = instance;
            s.hit.transform = transform;
            s.hit.mesh = (flags & mesh) != 0;
            s.ray = {origin.value(), direction.value(), minimumT, (flags & camera) != 0};
            s.eta = eta;
            s.normalSign = normalSign;
            s.offset = offset;
        }
        void restore(Step& s) const {
            restoreVertex(s);
            s.segment = segment;
            if (s.ray.cameraRay) {
                s.cameraSlabs = cameraSlabsOrRatio;
                s.cameraMember = cameraMemberOrProbability;
            } else {
                s.selectedRatio = std::bit_cast<float>(cameraSlabsOrRatio);
                s.selectedProbability = std::bit_cast<float>(cameraMemberOrProbability);
                s.nullEnds = (flags >> nullEndsShift) & 255u;
                s.nullCount = (flags >> nullCountShift) & 15u;
                s.selectedCount = selectedCount();
                s.selectedMember = (flags >> selectedMemberShift) & 15u;
                s.spillOffset = flags >> spillOffsetShift;
            }
            s.source = source.value();
            s.continuation = continuation.value();
            s.roulette = roulette;
            s.emissionWeight = emissionWeight;
            s.hasScatter = (flags & scattered) != 0;
            s.terminal = (flags & terminal) != 0;
            s.scatter.wi = scatterDirection.value();
            s.scatter.weight = scatterWeight.value();
            s.scatter.pdf = pdf;
            s.scatter.delta = (flags & delta) != 0;
            s.scatter.refracted = (flags & refracted) != 0;
        }
    };
    // All words contain initialized scalar fields; there are no vector or flag padding bytes.
    static_assert(sizeof(RecordedBounce) == 45 * sizeof(uint32_t));
    struct PathTape {
        uint32_t *sorted, *sortedCounts;
        VertexSlot* vertices;
        SegmentSpill* segmentSpill;
        uint32_t* words;
        uint32_t* counts;
        ShadowDraw* tasks;
        ShadowResult* results;
        uint32_t *order, *keys, *ranks;
        uint32_t* bucketCounts;
        ShadowOperand* spill;
        size_t stride;
        bool hasShadow(const RecordedBounce& v, size_t index) const {
            return !(v.flags & RecordedBounce::terminal) && tasks[index].index != kInvalidIndex;
        }
        static constexpr size_t wordCount = sizeof(RecordedBounce) / sizeof(uint32_t);
        static_assert(sizeof(RecordedBounce) == wordCount * sizeof(uint32_t));
        uint32_t* address(size_t lane, unsigned depth, unsigned w) const {
            return words + (size_t(depth) * wordCount + w) * stride + lane;
        }
        void save(size_t lane, unsigned depth, const Step& s) const {
            RecordedBounce v(s);
            auto body = std::bit_cast<std::array<uint32_t, wordCount>>(v);
#pragma unroll
            for (unsigned w = 0; w < wordCount; ++w)
                *address(lane, depth, w) = body[w];
        }
        RecordedBounce load(size_t lane, unsigned depth) const {
            std::array<uint32_t, wordCount> body;
#pragma unroll
            for (unsigned w = 0; w < wordCount; ++w)
                body[w] = *address(lane, depth, w);
            return std::bit_cast<RecordedBounce>(body);
        }
    };
    template <bool cachedCamera>
    inline bool recordShort(const GradientSink& sink, const PathTracerSettings& settings,
                            const PlanarLightGuide& lights, Ray cameraRay, float3 adjoint, uint32_t sample,
                            PathTape tape, size_t lane) {
        ForwardPathRay path;
        path.ray = cameraRay;
        path.includeHitEmission = true;
        float3 prefix = adjoint;
        bool delta = false;
        uint32_t count = 0, spillOffset = 0;
        for (uint32_t d = 0; d <= settings.pathBounces; ++d) {
            Step s;
            ShadowDraw task;
            const size_t index = size_t(d) * tape.stride + lane;
            if (d && d <= settings.maxAdjointBounces && tape.vertices && sink.scene.soleCloudInstance != kInvalidIndex) {
                s.slot = tape.vertices + index;
                s.spill = tape.segmentSpill + lane;
                s.spillOffset = spillOffset;
            }
            if (!advanceReplay<true, true, true, false, false, cachedCamera>(
                    sink, settings, lights, sample, d, delta, path, s, true, prefix, nullptr, &task)) {
                if constexpr (cachedCamera)
                    if (s.retryCamera) return false;
                break;
            }
            // A failed segment cache is never read, so its scratch can be
            // reused by the next bounce without invalidating earlier hits.
            if (s.slot) spillOffset = s.nextSpillOffset();
            if (!s.terminal) tape.tasks[index].index = task.index;
            if (!s.terminal && task.index != kInvalidIndex) {
                tape.tasks[index] = task;
                const auto key = shadowKey(sink.scene, task.index, s.hit.position);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    counter(tape.bucketCounts[key]);
                tape.keys[index] = key;
                tape.ranks[index] = counter.fetch_add(1u);
            }
            tape.save(lane, d, s);
            ++count;
            if (!s.hasScatter)
                break;
            delta = s.scatter.delta;
            prefix *= s.segment.value() * s.continuation;
        }
        tape.counts[lane] = count;
        return true;
    }
    template <bool shadowBatch>
    inline void shadeSaved(const GradientSink& sink, const PathTracerSettings& settings, const PlanarLightGuide& lights,
                           PathTape tape, size_t lane, uint32_t d) {
        const size_t index = size_t(d) * tape.stride + lane;
        const auto& task = tape.tasks[index];
        if (task.index == kInvalidIndex)
            return;
        const auto v = tape.load(lane, d);
        Step s;
        v.restoreVertex(s);
        const auto m = materialAt(sink.scene, settings, s);
        const auto guide = guideAt(settings, lights, s, m, d);
        ShadingAdjoint bar;
        auto light = directConnection<shadowBatch>(sink, settings, s.hit, m, s.hit.position, s.geometric(), s.offset, task.index, task.light,
                                      task.inversePdf, guide, true, d < settings.maxAdjointBounces, task.barValue, bar);
        tape.results[index] = {v.source.value() + v.roulette * light, bar.position, bar.normal,
                               bar.outgoing, bar.shadowNormal};
    }
    inline void reverseShort(const GradientSink& sink, const PathTracerSettings& settings, float3 adjoint,
                             uint32_t sample, PathTape tape, size_t lane) {
        const auto count = tape.counts[lane];
        if (!count)
            return;
        float3 incident[cachedScatters + 1];
        double tail[3]{};
        for (uint32_t i = count; i > 0; --i) {
            const auto v = tape.load(lane, i - 1);
            const auto idx = (i - 1) * tape.stride + lane;
            const auto source = tape.hasShadow(v, idx) ? tape.results[idx].source : v.source.value();
            for (int c = 0; c < 3; ++c) {
                incident[i - 1][c] = float(tail[c]);
                tail[c] = v.segment.value() * (source[c] + v.continuation.value()[c] * tail[c]);
            }
        }
        const uint32_t limit = sycl::min(count, settings.maxAdjointBounces + 1u);
        Reconnection vertices[cachedScatters + 1];
        float3 prefix = adjoint, nextDirectionBar{};
        for (uint32_t d = 0; d < limit; ++d) {
            const auto v = tape.load(lane, d);
            Step s;
            v.restore(s);
            const auto idx = d * tape.stride + lane;
            if (tape.hasShadow(v, idx)) {
                const auto& direct = tape.results[idx];
                s.source = direct.source;
                if (d < settings.maxAdjointBounces) {
                    s.bar.position += direct.position;
                    s.addShading(direct.normal);
                    s.bar.normal += s.normalSign * direct.shadowNormal;
                    s.barRayDirection -= direct.outgoing;
                }
            }
            s.barRayDirection += nextDirectionBar;
            differentiateStep(sink, settings, sample, d, s, d ? &vertices[d - 1] : nullptr, prefix, incident[d],
                              nextDirectionBar);
            prefix *= s.segment.value() * s.continuation;
            vertices[d] = static_cast<const Reconnection&>(s);
        }
        reconnect(sink, settings, vertices, limit);
    }

    // All material and propagation pullbacks depend only on this vertex, its
    // path prefix/suffix and the neighboring chart. Keep chart reconnection in
    // a separate path-local pass, after these independent derivative jobs.
    template <bool camera>
    inline void pullRecordedVertex(const GradientSink& sink, const PathTracerSettings& settings, PathTape tape,
                                   uint32_t lane, uint32_t depth, uint32_t sample, float3 prefix) {
        const uint32_t count = tape.counts[lane];
        if (depth >= count || depth > settings.maxAdjointBounces)
            return;
        double tail[3]{};
        for (uint32_t i = count; i > depth + 1; --i) {
            const size_t index = size_t(i - 1) * tape.stride + lane;
            const auto v = tape.load(lane, i - 1);
            const auto source = tape.hasShadow(v, index) ? tape.results[index].source : v.source.value();
            const auto continuation = v.continuation.value();
            for (int c = 0; c < 3; ++c)
                tail[c] = v.segment.value() * (source[c] + continuation[c] * tail[c]);
        }
        Reconnection parent;
        if constexpr (!camera) {
            for (uint32_t i = 0; i < depth; ++i) {
                const auto v = tape.load(lane, i);
                prefix *= v.segment.value() * v.continuation.value();
                if (i + 1 == depth) {
                    parent.hit.normal = v.normal.value();
                    parent.offset = v.offset;
                    parent.delta = (v.flags & RecordedBounce::delta) != 0;
                }
            }
        }
        const auto v = tape.load(lane, depth);
        const size_t index = size_t(depth) * tape.stride + lane;
        Step s;
        v.restore(s);
        if constexpr (!camera) {
            s.slot = tape.vertices + index;
            s.spill = tape.segmentSpill + lane;
        }
        if (tape.hasShadow(v, index)) {
            const auto& direct = tape.results[index];
            s.source = direct.source;
            if (depth < settings.maxAdjointBounces) {
                s.bar.position += direct.position;
                s.addShading(direct.normal);
                s.bar.normal += s.normalSign * direct.shadowNormal;
            }
        }
        const float3 incident{float(tail[0]), float(tail[1]), float(tail[2])};
        float3 nextDirection{};
        differentiateStep<camera>(sink, settings, sample, depth, s, camera ? nullptr : &parent, prefix, incident,
                                  nextDirection);
        tape.vertices[index] = VertexSlot{.pull = {s.bar.position, s.bar.normal, s.barRayDirection,
                                                   nextDirection, parent.bar.position, s.barShading, s.barLogArea}};
    }

    inline void reconnectRecordedVertices(const GradientSink& sink, const PathTracerSettings& settings, PathTape tape,
                                          uint32_t lane) {
        const uint32_t limit = sycl::min(tape.counts[lane], settings.maxAdjointBounces + 1u);
        Reconnection vertices[cachedScatters + 1];
        float3 nextDirection{};
        for (uint32_t d = 0; d < limit; ++d) {
            const auto v = tape.load(lane, d);
            const size_t index = d * tape.stride + lane;
            const auto pull = tape.vertices[index].pull;
            Step s;
            v.restoreVertex(s);
            s.fixedDirection = fixedIncidentDirection(sink, settings, s.hit, d ? &vertices[d - 1] : nullptr);
            s.bar.position = pull.position.value();
            s.bar.normal = pull.normal.value();
            s.barShading = pull.barShading.value();
            s.delta = (v.flags & RecordedBounce::delta) != 0;
            s.refracted = (v.flags & RecordedBounce::refracted) != 0;
            s.barLogArea = pull.logArea;
            if (d < settings.maxAdjointBounces && tape.hasShadow(v, index))
                s.barRayDirection -= tape.results[index].outgoing;
            s.barRayDirection += nextDirection;
            s.barRayDirection += pull.rayScatter.value();
            if (d)
                addRayOriginAdjoint(vertices[d - 1], s.ray.direction, pull.parentStart.value());
            vertices[d] = static_cast<const Reconnection&>(s);
            nextDirection = pull.nextDirection.value();
        }
        reconnect(sink, settings, vertices, limit);
    }
