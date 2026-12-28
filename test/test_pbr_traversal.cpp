// Host tests for the same inline intersection and transport code used on device.
#include "Renderer/Kernels/PbrLighting.h"
#include "Renderer/Kernels/PathReplayLighting.h"
#include <cassert>
#include <cmath>

static void checkSurfelShadow() {
    using namespace Pale;
    // A dense blocker slab crosses the eight-hit batch and the inline
    // shadow cache. The endpoint slab also includes a disc behind the lamp.
    constexpr unsigned lamp = 10, count = lamp + 2;
    Point points[count]{};
    SurfelTraversalData hits[count]{};
    for (unsigned i = 0; i < count; ++i) {
        auto& p = points[i];
        p.position = {0, 0, (i < lamp ? 1.f : 0.f) - .0005f * i};
        p.tanU = {1, 0, 0};
        p.tanV = {0, 1, 0};
        p.scale = {1, 1};
        p.emitter = i == lamp;
        p.opacity = i < lamp ? .02f * i : i == lamp ? .7f : .4f;
        hits[i] = makeSurfelTraversalData(p, i);
    }
    Transform transform{};
    for (unsigned i = 0; i < 4; ++i)
        transform.objectToWorld.row[i][i] = transform.worldToObject.row[i][i] = 1.f;
    InstanceRecord instance{};
    instance.geometryType = GeometryType::PointCloud;
    instance.lightCount = 1;
    BLASRange range{0, 1};
    BVHNode leaf{{-1, -1, -1}, {1, 1, 1}, 0, count};
    GPULightRecord light{};
    light.lightType = LightType::Surfel;
    light.primitiveIndex = lamp;
    GPUSceneBuffers scene{};
    scene.points = points;
    scene.pointTraversalData = hits;
    scene.pointCount = scene.pointTraversalDataCount = count;
    scene.blasRanges = &range;
    scene.blasNodes = &leaf;
    scene.instances = &instance;
    scene.soleCloudInstance = 0;
    scene.transforms = &transform;
    scene.lights = &light;
    scene.lightCount = 1;
    PathTracerSettings settings{};
    settings.rendererDebugLocalLayerDepthEpsilon = .01f;
    settings.rendererDebugMaxLocalSurfelHits = lamp;
    const Ray ray{{0, 0, 2}, {0, 0, -1}};
    AreaLightSample target{};
    target.positionW = points[lamp].position;
    for (unsigned opaque = 0; opaque <= 2; ++opaque) {
        if (opaque) points[opaque].opacity = hits[opaque].opacity = 1.f;
        replay::ShadowOperand spill[replay::ShadowPullbackCache::overflowCapacity];
        replay::ShadowPullbackCache cache{};
        cache.overflow = spill;
        cache.stride = 1;
        const auto connection = forward_path::connectLight<false, true>(
            scene, settings, ray, 0, target, [&](PointCloudLocalLayer& layer, unsigned id, unsigned member, float w) {
                cache.append(layer, id, member, w);
            });
        assert(connection.connected && cache.count == count);
        const auto eager = forward_path::connectLight<false, true, true>(
            scene, settings, ray, 0, target, [](const PointCloudLocalLayer&, unsigned, unsigned, float) {});
        assert(eager.connected && connection.weight() == eager.weight());
        const auto transmission = [&](unsigned skip) {
            float t = 1.f;
            for (unsigned i = 0; i < lamp; ++i)
                if (i != skip) t *= 1.f - points[i].opacity;
            return t;
        };
        // A two-member endpoint has normalized weight a * (1 - b/2).
        assert(std::abs(connection.weight() - .56f * transmission(lamp)) < 1.e-6f);
        for (unsigned i = 0; i < count; ++i) {
            const auto& op = cache.at(i);
            assert(op.primitive == i && op.endpoint == (i == lamp));
            const float expected = transmission(i) * (i < lamp ? -.56f : i == lamp ? .8f : -.35f);
            assert(std::abs(connection.excluding(op.weight) * op.derivative - expected) < 1.e-6f);
        }
    }
}

int main() {
    using namespace Pale;
    checkSurfelShadow();
    // Two triangles in the same BLAS. Only the nearer triangle has a
    // varying alpha profile, matching glTF export of PALE beta emitters.
    Vertex vertices[6]{};
    pbr::Vertex attributes[6]{};
    for (unsigned i = 0; i < 6; ++i)
        vertices[i].pos = {float(i % 3 == 1), float(i % 3 == 2), float(i < 3)};
    attributes[0].color[3] = attributes[2].color[3] = 0.f;
    Triangle triangles[] = {{0, 1, 2}, {3, 4, 5}};
    BLASRange range{0, 1};
    BVHNode bottom{{0, 0, 0}, {1, 1, 1}, 0, 2};
    TLASNode top{{-1, 0, 0}, {1, 1, 1}, 0, 1};
    InstanceRecord instance{};
    instance.geometryType = GeometryType::Mesh;
    instance.lightCount = 1;
    Transform transform{};
    for (unsigned i = 0; i < 4; ++i)
        transform.objectToWorld.row[i][i] = transform.worldToObject.row[i][i] = 1.f;
    GPUMaterial material{};
    material.pbrIndex = 0;
    material.power = 1.f;
    pbr::Material pbrMaterial;
    pbrMaterial.emissive[0] = 1.f;
    pbrMaterial.emissiveStrength = 8.f;
    GPUSceneBuffers scene{};
    scene.vertices = vertices;
    scene.triangles = triangles;
    scene.triangleCount = 2;
    scene.blasRanges = &range;
    scene.blasNodes = &bottom;
    scene.tlasNodes = &top;
    scene.tlasNodeCount = 1;
    scene.instances = &instance;
    scene.transforms = &transform;
    scene.materials = &material;
    scene.pbrMaterials = &pbrMaterial;
    scene.pbrVertices = attributes;
    scene.pbrMaterialCount = 1;
    scene.pbrVertexCount = scene.vertexCount = 6;

    Ray ray{{.25f, .125f, 2.f}, {0, 0, -1}, 0.f, true};
    WorldHit hit{};
    const Ray oblique{{1.25f, .125f, 2.f}, normalize(float3{-1, 0, -1})};
    assert(intersectScene(oblique, &hit, scene));
    assert(intersectScene(ray, &hit, scene));
    assert(hit.primitiveIndex == 0 && hit.alphaGeom == 1.f);
    assert(hit.barycentric.x() == .25f && hit.barycentric.y() == .125f);
    pbrMaterial.alphaMode = pbr::Alpha::Mask;
    assert(intersectScene(ray, &hit, scene));
    assert(hit.primitiveIndex == 1 && hit.alphaGeom == 1.f);
    pbrMaterial.alphaMode = pbr::Alpha::Blend;
    scene.hasBlend = true;
    assert(intersectScene(ray, &hit, scene));
    assert(hit.primitiveIndex == 0 && hit.alphaGeom == .25f);

    const PathTracerSettings settings{};
    assert(pbrVisibility<false>(scene, settings, ray, .5f) == 1.f);
    assert(pbrVisibility<false>(scene, settings, ray, 1.5f) == .75f);
    assert(pbrVisibility<false>(scene, settings, ray, 2.5f) == 0.f);
    rng::Xorshift128 rng(42);
    PrimaryHitRecord cacheRecord{.payload = {.mesh =
        {0, PrimaryHitRecord::meshTag, 1, 2.f, .25f, .125f, .25f, .125f, 0.f, 0.f, 0.f, 1.f}}};
    uint32_t offset = 0;
    const PrimaryHitCache cache{&offset, &cacheRecord};
    forward_path::Hit pathHit;
    assert(forward_path::intersect(scene, settings, ray, rng, pathHit, cache));
    assert(pathHit.primitive == 1 && pathHit.barycentric.x() == .25f && pathHit.barycentric.y() == .125f);
    cacheRecord.payload.slab = {PrimaryHitRecord::resumeTraversal};
    unsigned front = 0;
    for (unsigned i = 0; i < 4096; ++i) {
        assert(forward_path::intersect(scene, settings, ray, rng, pathHit, cache));
        front += pathHit.primitive == 0;
    }
    assert(std::abs(float(front) / 4096 - .25f) < .03f);

    GPULightRecord light{};
    light.lightType = LightType::Mesh;
    light.triangleCount = 1;
    light.totalAreaWorld = .5f;
    GPUEmissiveTriangle emitting{0, .5f, 1.};
    scene.lights = &light;
    scene.lightCount = scene.emissiveTriangleCount = 1;
    scene.emissiveTriangles = &emitting;
    auto sample = sampleAreaLightByIndex(scene, settings, 0, rng);
    assert(sample.valid);
    // Emitter coverage equals the second vertex's weight, here the x coordinate.
    assert(std::abs(sample.radianceOverPdf.x() - 4.f * sample.positionW.x()) < 1.e-6f);
    sample.positionW = {.25f, .125f, 0.f};
    sample.meshTriangleIndex = 1;
    const auto connection = forward_path::connectLight(scene, settings, ray, 0, sample,
        [](const PointCloudLocalLayer&, uint32_t, uint32_t, float) {});
    assert(connection.connected && connection.weight() == .75f);

    // Mirroring a glTF node flips world winding but preserves the outward side.
    transform.objectToWorld.row[0][0] = transform.worldToObject.row[0][0] = -1.f;
    ray.origin.x() = -.25f;
    assert(intersectScene(ray, &hit, scene));
    buildIntersectionNormal(scene, hit);
    assert(hit.geometricNormalW.z() == 1.f);
    ray.origin.z() = -1.f;
    ray.direction.z() = 1.f;
    assert(!intersectScene(ray, &hit, scene));
    pbrMaterial.doubleSided = true;
    assert(intersectScene(ray, &hit, scene));
    // A legacy XML mesh shares the BLAS code, with constant opaque coverage.
    material.pbrIndex = kInvalidIndex;
    pbrMaterial.doubleSided = false;
    assert(intersectScene(ray, &hit, scene) && hit.alphaGeom == 1.f);
}
