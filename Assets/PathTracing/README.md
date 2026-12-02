# Forward path tracing

Open **File → Path tracing examples** in PBdR. The three transport diagnostics open in free orbit. **Engine → Render quality** controls the integrator, maximum path bounces, samples per pixel, light samples per hit and roulette start. **Surfel layers per ray** sets the independent traversal budget for overlapping beta footprints. **Engine → Surfel traversal** controls layer thickness, normal alignment, local hit count and BVH hit batching.

**Modern home theater** opens through its calibrated lounge camera. The room has textured furnishings, brushed metal cabinetry, and editable indoor fixtures. Install the optional scene files alongside `HomeTheater/viewer.yaml` to enable the menu item.

**Living room table** opens on the dining table and pendant. A warm pendant key and two ceiling fills light the room. Install the optional `LivingRoom/` scene files and run the scene's `build_scene.py` to generate its local assets.

![One and four bounces in the same three camera views](acceptance.png)

The rows use the same camera, exposure, seed and 256 samples per pixel. The fox view shares its point cloud and lamps with The Clearing. A polished planar facet in the existing metallic hematite reflects the fox across the moss bank. The wall diagnostic uses a Lambertian BSDF and a lamp balanced to neutral under PBdR’s relative RGB response. The Cornell room, including both closed cubes, consists of beta surfels and a single downward-facing area emitter.

## What the controls verify

- **Fox in hematite.** Changing only the fox’s albedo to black gives identical one-bounce radiance on the interior of the rock. With four bounces, the red channel changes by more than 0.012 on 15.3% of those 55,031 pixels. The two-bounce regression independently checks the first glossy reflection of illuminated geometry.
- **Diffuse color bleeding.** A second render replaces the vermilion wall with a neutral wall of equal linear luminance. Direct illumination on the matte floor is identical. With four bounces the red wall adds 0.0253 to mean red and reduces mean green and blue by 0.0065 and 0.0074 across the same floor pixels.
- **Cornell box.** Primary surfel IDs identify the small cube, large cube, floor and back wall separately. Each receives indirect illumination. The front faces of the cubes pick up the colors of the walls beside them. [Measured receiver values](controls.json)

## Equal-time comparison

Each entry gives **linear RGB RMSE** and the median completed samples per pixel in parentheses. All four depths had a 1.5-second deadline on an NVIDIA GeForce RTX 4090. Each scene used the same camera, GGX material model, single light sample per hit, roulette from bounce four and independent 8,192-sample, 12-bounce reference. Images were 192 pixels wide by 126, 128 and 192 pixels respectively. The measurements include rendering, host readback and progressive accumulation with resident geometry and warmed kernels. Three trials used disjoint sample ranges and shuffled depth order. Only batches completed by the deadline contributed to the displayed estimate. [Individual trials](benchmark.json)

| Scene | 2 bounces | 4 bounces | 8 bounces | 12 bounces |
|---|---:|---:|---:|---:|
| Fox in hematite | 0.01759 (1,248) | **0.01531** (867) | 0.01630 (795) | 0.01733 (720) |
| Colored wall and floor | 0.004986 (2,624) | **0.001079** (2,176) | 0.001104 (1,856) | 0.001082 (2,010) |
| Cornell box | 0.03192 (750) | **0.01784** (517) | 0.01924 (384) | 0.02187 (294) |

These three example scenes use the **Preview** settings with **4 bounces**. In the equal-time comparison, four bounces give the lowest median error in the fox close-up, reduce Cornell error by 44% compared with two bounces, and resolve nearly all of the wall’s color spill. The room still gains light at higher bounce limits, which are available up to 12.

## Transport and materials

The forward integrator launches one stochastic camera path per sample. Each scattering vertex samples the area emitters and sends one BSDF continuation into the scene. The emitter estimator selects a lamp by estimated power and samples the beta footprint in world area. The BSDF and emitter estimators use the power heuristic with matching solid-angle PDFs. The GPU compacts surviving rays between bounces and retains a bounded tile of path state. The viewport combines independent batches in linear light and resets accumulation when the camera, scene or settings change.

**Hybrid lighting** composites the camera ray deterministically. Each visible surfel contributes its slab weight multiplied by the transmission of earlier slabs. This weight applies to visible emission, direct lighting and the path starting at that surfel. The camera gather handles direct reflection for opaque GGX surfels of roughness **0.12** or greater. Sharper GGX highlights and transmission use path sampling. A continuation omits the direct lamp contribution already counted by the gather. Setting `emitter_samples` to zero delegates all direct reflection to path sampling.

On secondary rays and in **Path tracing**, surfel opacity gives the probability of interacting within a footprint. Crossing an unoccupied layer consumes traversal budget. A material interaction consumes a path bounce. GGX reflection uses the existing roughness and metallic parameters. **Transmission** sets the transmitted-material fraction, and **Diffuse fraction** blends thin diffuse transmission with dielectric scattering. Smooth dielectric surfaces use Fresnel reflection and Snell refraction, including total internal reflection. Rough dielectrics sample visible GGX normals. Closed dielectric surfaces need consistently oriented normals for entering and exiting the medium. PLY properties are `transmission`, `diffuse_transmission` and `ior`, with defaults of 0, 0 and 1.5. The integrator computes forward radiance. [GGX sampling](https://jcgt.org/published/0007/04/01/), [Dielectric scattering](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF)

## Fireflies from a planar mirror

The saved edit of The Clearing adds a horizontal metallic surfel with radius 1, roughness 0.206, metalness 0.977 and albedo 0.8. The comparison uses that geometry and its settings at four samples per pixel, three bounces, three light samples per hit and roulette from bounce one. The camera is the bundled scene camera.

![Four-sample crops with the original and revised samplers, each shown raw and with GPU denoising](mirror-sampling.png)

A diffuse ray leaving an animal rarely reflected from the mirror into a bright lamp. Those rare paths produced most of the outliers. The camera could also see that illumination in the animal’s reflection one bounce later. In eight four-sample renders, 452 of 466 animal outliers and 301 of 302 mirror outliers received most of their radiance from paths that encountered the added mirror after the first camera hit. Here an outlier exceeded both three times an independent 512-sample reference luminance and that reference plus one linear luminance unit. In a separate test, the same material viewed at 70 degrees inside a uniform unit-radiance enclosure produced a maximum single-sample weight of 0.839 across 16,384 samples.

At diffuse interactions, the path tracer now samples directions toward images of beta area lamps reflected across a planar metallic surfel. It mixes this proposal with cosine sampling and uses the mixture density in the BSDF and emitter estimators. Actual ray intersections determine visibility and emitted radiance. The guide uses the strongest planar metallic surfel by effective area and specular peak, and up to four lamps by power. Roulette accounts for the guided component and evaluates emission reached by a sampled ray before thinning further scattering. [Multiple importance sampling](https://pbr-book.org/4ed/Monte_Carlo_Integration/Improving_Efficiency)

The following linear-luminance RMSEs use a common independent 4,096-sample reference at 384 × 240. The fixed-sample measurements pool eight disjoint four-sample renders. The equal-time entries are medians of three 650 ms trials on an RTX 4090.

| Sampling budget | Animals, original | Animals, revised | Mirror, original | Mirror, revised |
|---|---:|---:|---:|---:|
| 4 samples per pixel | 0.677 | 0.209 | 0.592 | 0.194 |
| 650 ms | 0.138 | 0.042 | 0.108 | 0.040 |

At 32 samples per pixel, median render time over five warmed runs increased from 186 ms to 205 ms.

The planar-caustic regression integrates the reflected image of a tilted disk lamp independently. It checks the nearly smooth mirror against the resulting radiance of 0.02345, compares the two estimators at roughness 0.206, and verifies that an opaque cover blocks the reflected light.

**Engine → Render quality → Viewport denoise (GPU)** applies Open Image Denoise to the display. Against a 2,048-sample reference at 640 × 400, the mirror interior's sRGB RMSE was 0.141 with the original four-sample render, 0.042 after denoising that render and 0.028 with the revised sampler plus denoising.

## Reproduce

With the built `pale` module and the repository’s `python` directory on `PYTHONPATH`, run from the repository root.

```bash
python -m unittest -v test.test_forward_path_tracing
python -m unittest -v test.test_hybrid_camera test.test_hybrid_lighting
python -m test.benchmark_forward_paths --out /tmp/pbdr-bounces --reference-spp 8192
python -m test.benchmark_hybrid_lighting --out output/hybrid_lighting --reference-spp 8192
python -m test.render_path_evidence --out /tmp/pbdr-bounces
```

The Python renderer accepts `integrator="path_tracing"` or `integrator="hybrid"`, with `path_bounces`, `path_samples`, `path_light_samples` and `path_roulette_start`. Hybrid also uses `emitter_samples` for direct samples per emitter. For progressive rendering, `set_forward_path_sampling(bounces, samples, sample_offset)` reuses the loaded scene and BVH. Advance the offset by the completed sample count and weight each batch by its number of samples.

The hybrid benchmark compares direct lighting, four-bounce path tracing and two- and four-bounce hybrid lighting at equal frame time. It also measures four-bounce hybrid with four direct samples per emitter. Images use the median-error trial of three and the same display exposure. Error is measured in raw linear RGB against an independent 12-bounce reference. The linked measurements and results below predate deterministic camera weighting of the continuations. [Rendered comparison](../../output/hybrid_lighting/comparison.png) · [Trial measurements](../../output/hybrid_lighting/benchmark.json)

At 192 pixels wide and 1.5 seconds on a shared RTX 4090, four-bounce hybrid with one direct sample per emitter reduced Cornell-box RMSE from 0.01431 to 0.00897. Four-bounce path tracing had the lowest median error on the fox and colored-wall views. The fox trial ranges overlapped. Raising the hybrid direct budget to four samples per emitter brought the colored-wall error down from 0.00120 to 0.000993 and raised the fox error from 0.02261 to 0.03199.
