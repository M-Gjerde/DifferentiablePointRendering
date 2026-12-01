# The Clearing

![The Clearing seen from the opening view](preview.png)

The Clearing contains 240,833 beta surfels. A stag and a fox stand on a moss bank above a flat floor. The hematite beside the mushrooms has a polished planar face with roughness 0.045 and metalness 0.90. It reflects the fox, nearby mushrooms and lights. The copper-bearing rocks by the fox use the same GGX material fields. Both lamps use the relative camera response with artist-chosen amplitudes.

PBdR opens this scene in free orbit, framed on the animals. Right-click and choose **View through active camera** to activate the calibrated camera. **File → Restore default scene** reloads its geometry, camera and render preset. Select a figure or outcrop in the scene tree and use **Apply transform** to reposition it. Select **Warm key** or **Cool fill** to edit its emission. **Brightness** scales all three amplitudes together. **Normalize by area** preserves total emitted power when resizing. Position, rotation, ellipse radii, opacity and beta live in **Surfel properties**.

**Engine → Render quality** controls path bounces, samples per pixel, light samples per hit, roulette start, surfel traversal and anti-aliasing. Raise **Continuation samples per pixel** for progressive refinement when the camera is still. The ground grid is enabled on startup and can be toggled under **Gizmos & overlays**.

## Render settings

The opening preset uses **Hybrid lighting** with four direct samples per light and eight continuation samples per pixel. Paths take two light samples per hit and allow up to four scattering bounces. Roulette starts at bounce two and rays traverse up to 12 surfel layers. Viewport denoising starts at the first sample. **File → Path tracing examples → Fox in hematite** places the free camera opposite the polished face and uses the same geometry, lights and materials as this scene. [Equal-time bounce comparisons and acceptance renders](../PathTracing/README.md)

The 864 × 540 camera produced the following results on an RTX 4090 with the earlier preset of one light sample per hit and four surfel layers per ray. Times are medians of three warmed full renders including readback. PSNR uses clamped sRGB against an independent 256-sample image at the same four-bounce limit.

| Samples per pixel | Render time | PSNR |
|---:|---:|---:|
| 1 | 29 ms | 16.25 dB |
| 4 | 89 ms | 23.08 dB |
| 8 | 163 ms | 26.43 dB |
| 16 | 319 ms | 29.40 dB |
| **32** | **626 ms** | **32.10 dB** |

## Silhouettes

The generator fits each ellipse to its source triangle and fills the remaining edge with narrow surfels. Boundary radii overlap by 0.0001 scene units to close seams. At the polished hematite rim, footprints that cross the cut are split and their polished portions are projected onto the face.

The following checks compare native renders of the mesh-derived groups with the projected silhouettes of all 6,065 source triangles. A pixel with alpha above 0.5 counts as covered.

| Camera | Outside pixels before | Outside pixels after | Missing mesh pixels after |
|---|---:|---:|---:|
| Opening, 864 × 540 | 1,380 | 30 | 0 |
| Reverse, 864 × 540 | 1,164 | 22 | 0 |
| Stag close-up, 640 × 440 | 2,071 | 47 | 0 |

In a separate timing run that alternated the old and new geometry, median render time at 32 samples per pixel increased from 437 ms to 623 ms on the same RTX 4090.

With the repository's `python` directory on `PYTHONPATH`, run `python -m unittest -v test.test_starter_surfel_edges` to check footprint containment and coverage on thin facets, the bundled moss bank, and the polished rim.

## Models and regeneration

Quaternius created the **Stag** and **Fox** in the [Ultimate Animated Animal Pack](https://quaternius.com/packs/ultimateanimatedanimals.html) and released them under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The generator samples frame 9 of each idle animation, preserves the faceted geometry and markings, and gives the fox a russet coat and the stag lighter antlers. The terrain, ores, plants, mushrooms, floor and lighting were made for this scene. The checked-in PLY is sufficient to open it.

To regenerate from the repository root, extract the two FBX files from the original pack and run

```bash
blender -b --factory-startup -P python/dataset_utils/build_starter_scene.py -- \
  --stag /path/to/Stag.fbx --fox /path/to/Fox.fbx --output Assets/Starter/points.ply
```

The generator stores editable ranges as PLY header comments of the form `comment group first_vertex vertex_count name`. The PBdR viewer retains these ranges when saving an edited copy.
