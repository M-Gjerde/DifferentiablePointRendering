# Object and scene mesh extraction

The top-level `render.py` in 2D-GS-Viser-Viewer and PALE's `python/extract_mesh.py`
use the same automatic bounded-TSDF policy. There are no `--object`/`--scene`
switches: the policy uses rendered geometry, not dataset names or camera radius.
The upstream `2d_gaussian_splatting/render.py` is unchanged. The viewer project's
`render_all.py` now calls the new top-level script.

## Automatic settings

- Maximum depth: 1.1 times the largest per-view 99th percentile of positive,
  finite rendered depth. Empty views are ignored; no valid depths is an error.
- Voxel edge: the larger of the longest robust world-space surface extent / 512
  and the median projected pixel footprint, `depth / sqrt(fx * fy)`.
  World extents use the 0.5th/99.5th percentiles of deterministically sampled,
  back-projected depths inside the chosen depth range. These bounds determine
  resolution; they do not crop the volume.
- TSDF truncation band: 4 voxel edges.
- All connected components are retained by default. Raw meshes are always saved;
  post meshes remove duplicated/degenerate elements but do not automatically
  keep only the largest 50 parts or remove non-manifold edges.

These are scale-aware defaults, not a guarantee of correct geometry. Depth
outliers occupying a substantial image region can still corrupt the estimates.
Sparse coverage, transparency, and inconsistent surfaces still affect fusion.
Inspect printed depth retention and the saved metadata before adjusting quality.
Distances are in the input scene's coordinate units, not necessarily metres.

## Usage

From 2D-GS-Viser-Viewer, in its normal 2DGS environment:

```bash
python render.py -m output/2dgs_restaurant --iteration 30000 --skip_train --skip_test
```

The default mesh outputs are `train/ours_30000/fuse_auto.ply` and
`fuse_post_auto.ply`; `extraction_auto.json` records all resolved settings,
per-view depth retention, and triangle counts. The `_auto` suffix keeps the
original extractor's files intact. Existing underscore flags remain accepted,
and equivalent hyphenated flags are available. `--output-dir` can isolate a run.
Use `--depth_ratio 0` for mean depth, or `1` (default) for median depth.

From PALE's `python` directory, in its normal renderer environment:

```bash
python extract_mesh.py --run-dir OptimizationOutput/MY_RUN --no-export-gltf
# Without --run-dir, uses the run with the newest metrics.csv under OptimizationOutput:
python extract_mesh.py --no-export-gltf
# A checkpoint can be used even when training has not written points_final.ply:
python extract_mesh.py --run-dir OptimizationOutput/MY_RUN \
  --ply OptimizationOutput/MY_RUN/points/iter_02000_points.ply \
  --mesh-output-subdir mesh_auto --no-export-gltf
```

PALE retains `fuse.ply` / `fuse_post.ply` naming and adds `extraction.json` in the
mesh directory. Standalone `extract_mesh.py` defaults to `median_depth`.
Use `--depth-key` to select `mean_depth` or `front_depth`. When training launches
the extractor, it passes the depth key from the active preset. GLB export is
still enabled unless disabled explicitly.
Emissive beta-surfel meshes are included by default. Cameras are included when `--export-cameras`
is passed. Use `--no-export-lights` to omit lights.

For PBdR surfels, `surface_depth_use_slab_consensus` in `config.py` controls the
depth map used for median-depth normals and TSDF extraction. Its default is
`False`. When enabled, the opacity crossing selects a local layer, and a
weighted fit to the intersected surfel planes estimates a depth within that
layer. A single contributing surfel keeps its own intersection depth. The
optional primitive-ID map always identifies the surfel that selected the layer.
Mesh exports inherit the training estimator by default. On the training command,
pass `--mesh-extraction-use-slab-consensus` to fit depth only for mesh exports,
or `--no-mesh-extraction-use-slab-consensus` to export hard depth when training
uses the fit. Periodic, final and standalone exports honor this saved choice.
On `extract_mesh.py`, use `--surface-depth-use-slab-consensus` or
`--no-surface-depth-use-slab-consensus` to override it for one extraction.
Use a distinct `--mesh-output-subdir` for each result. The `mean_depth` map
always uses the opacity-weighted average.

### GGX surface options

The [GGX preset](../config/ggx_default.yaml) uses **front depth (35% / 65%)**
for periodic and final mesh extraction. It transfers learned normals to the
cleaned PLY and GLB by default. PGSR normal consistency still uses median depth
at weight `0.001` from iteration 2,000. The Lambertian preset keeps median
extraction and geometric normals.

From `python/`, start a GGX run with the new defaults or override only the
mesh depth for a median baseline.

```bash
python main.py --config ../config/ggx_default.yaml -s /path/to/capture
python main.py --config ../config/ggx_default.yaml -s /path/to/capture \
  --mesh-extraction-depth-key median_depth
```

To compare both depths without retraining, use the points listed in the
original `mesh/extraction.json`. The final point file can include a later
topology change. These commands use the same grid and shading settings and
write to separate directories. Replace the example snapshot with the one
recorded for your run.

```bash
python extract_mesh.py --run-dir /path/to/run \
  --ply /path/to/run/mesh_inputs/iter_30000_before_topology_update.ply \
  --tsdf-settings /path/to/run/mesh/extraction.json \
  --depth-key front_depth --learned-normals --mesh-output-subdir mesh_front
python extract_mesh.py --run-dir /path/to/run \
  --ply /path/to/run/mesh_inputs/iter_30000_before_topology_update.ply \
  --tsdf-settings /path/to/run/mesh/extraction.json \
  --depth-key median_depth --no-median-depth-retain-last-hit \
  --no-surface-depth-use-slab-consensus --learned-normals --mesh-output-subdir mesh_median
```

`render_forward(front_depth=True)` adds a depth image in the same pass as
the median and mean. It selects the first hit at 35% accumulated opacity
only when the ray reaches 65%. Otherwise the value is zero, even at the
traversal limit. The automatic fusion grid for this option uses the ordinary
unrefined median without last-hit retention so the depth choice alone does
not rescale reconstruction. `extraction.json` lists the grid depth and valid
front-depth counts separately. Median primitive provenance applies only to
median extraction. Front depth can remove thin structures such as leaves.

Use `--[no-]mesh-export-learned-normals` with `main.py` or
`--[no-]learned-normals` with `extract_mesh.py`. The latter inherits the saved
setting, with face normals as the fallback for older runs. The transfer uses
the fitted surfel opacity profile, a plane-distance Gaussian with standard
deviation 1.5 voxel widths and a four-voxel cutoff, squared normal alignment
and a geometric normal weight of 0.125. It changes no positions or triangle
indices in `fuse_post.ply`. The raw `fuse.ply` retains geometric normals.
When opposite faces cancel exactly, the vertex takes a valid normal within
0.0001 voxel widths or, if isolated, the nearest active surfel orientation.
`vertex_normals.degenerate_normal_fallbacks` counts these cases.
Material baking uses geometric normals and preserves learned normals across
UV seams for shading. Keep imported normals enabled in the viewing program.
For `--reuse-mesh`, provide the matching TSDF voxel size via the adjacent
extraction metadata, `--tsdf-settings` or `--voxel-size`.

PALE allocates backward buffers on first use. Mesh extraction only calls
`render_forward()`, so it does not allocate adjoint ray/event scratch, gradient
sets, gradient debug images, or per-camera adjoint images. No extraction flag is
required. Forward images and scene geometry still occupy GPU memory.

For allocation diagnostics, call `renderer.get_backward_allocation_stats()`.
It reports gradient bytes by purpose, sensor-adjoint and debug-image bytes, ray
queue capacity, and whether adjoint scratch exists; it is not a total VRAM meter.
Training retains buffers after their first use. A BVH rebuild invalidates gradient
sets, which are recreated when next needed. Destroying a renderer releases its
owned scene, sensor, and scratch allocations.

## GPU memory during training

The training mesh worker checks free VRAM before starting each periodic,
explicit or final export. Optimization continues while the worker waits or
retries. The training process saves `points_final.ply` before waiting for
outstanding exports at shutdown. Running `extract_mesh.py` directly bypasses
this worker.

| Training option | YAML key | Default |
|---|---|---|
| `--mesh-min-free-vram-gib` | `mesh_min_free_vram_gib` | 5 GiB |
| `--mesh-vram-wait-seconds` | `mesh_vram_wait_seconds` | 600 seconds per export |
| `--mesh-oom-retries` | `mesh_oom_retries` | 2 additional attempts |

The worker checks every two seconds. On Linux with AMD GPUs, it reads the
memory counters of the GPU holding the largest allocation for the training
process. It falls back to PyTorch's GPU memory query. When neither source is
available, it logs that fact and still monitors the extractor. A threshold of
zero skips the memory check. A zero wait limit skips a job immediately if
the reported free memory is too low.

If the extractor reports a GPU allocation failure, the worker stops and
reaps that child, waits 5 seconds before the first retry and 10 before the
second, and checks memory again. Each attempt uses the same saved surfels
and settings. Other errors end the job immediately. Each export's
`extraction.log` records all its attempts and waits.

A newer checkpoint can replace a periodic export waiting for memory or a
retry. Explicit textured exports and the final export stay queued. A timeout
or failed export leaves the last successful `fuse_post.ply` in place. The
saved input under `mesh_inputs/` or `points/` remains available for a later
standalone extraction.

## Identical numeric settings for comparisons

The same automatic policy can choose different values when two models predict
different geometry. To use *exactly* the same depth cutoff, voxel size, and TSDF
band, pass either extractor the JSON produced by the other:

```bash
python extract_mesh.py --ply /path/to/points_final.ply \
  --tsdf-settings /path/to/2dgs/train/ours_30000/extraction_auto.json \
  --mesh-output-subdir mesh_matched --no-export-gltf
```

The coordinate systems must use the same units. `--tsdf-settings` reuses the
three numeric TSDF values; it does not change the depth estimator, camera poses,
or component filtering. Explicit numeric flags override values from the JSON.

The previously tested restaurant settings remain available as explicit overrides:

```text
--depth-trunc 15 --voxel-size 0.02 --sdf-trunc 0.08
```

Other controls: `--mesh-res`, `--voxel-pixels`, `--depth-percentile`, and
`--depth-margin`. The pixel-footprint floor limits automatic voxel refinement;
use an explicit `--voxel-size` to override it. `--num-cluster 0` imposes no
largest-component limit; positive N keeps the largest N components.
`--min-cluster-triangles` defaults to **50**, removing components with fewer than
50 triangles, as in the current 2DGS/PGSR cleanup. Set it to `0` to disable this
size filter. Raw `fuse*.ply` meshes remain available alongside the cleaned
`fuse_post*.ply` meshes. The old radius-based auto cutoff is not used.

PALE training defaults and the object/scene config templates now use 512 for
mesh resolution and 0 for the largest-component limit. Small-component filtering
also applies to extraction launched by training. Explicit older command-line or
experiment settings still take precedence; already-running training retains its
in-memory settings.

## Implementation and checks

Each project carries the same standalone NumPy-based `tsdf_settings.py`, so
neither imports the other project by an absolute path. Keep the two copies
identical when changing policy. The matching `test_tsdf_settings.py` suites test
scale equivariance, outlier resistance, far-view retention, single/parallel
cameras, invalid depth handling, exact settings reuse, and component retention.
PALE also tests a real Open3D planar integration without initializing the renderer.
