## Overview

This project is a **SYCL 2020 compliant** physically based differentiable renderer. It must be compiled with a **SYCL 2020 compliant compiler toolchain**. The setup below uses **LLVM/Clang 20** together with **AdaptiveCpp (ACPP)** on **Ubuntu 24.04**.

The [PBdR development context](README_PBDR_CONTEXT.md) describes the renderer and training code, benchmark conventions, and measured behavior of sparse surfel reconstruction.

Before starting a reconstruction trial, read the [GGX trial context](README_PBDR_CONTEXT.md#ggx-trial-context) for the Gnome results and mesh scoring protocol.

The [PBdR viewer](tools/realtime_viewer/README.md) opens [The Clearing](Assets/Starter/README.md), a fully editable beta-surfel scene with two spectral area emitters.
Open **File → Example scenes** to explore the [path tracing examples](Assets/PathTracing/README.md).

To render the included test scene, the required steps are:

1.  Install the base system dependencies
2. Install **LLVM/Clang 20**
3. Install **AdaptiveCpp (ACPP)**, providing **SYCL 2020** compilation support
4. Clone this repository **with submodules**
5. Configure and build the project with **CMake** using the **ACPP toolchain**
6. Run the test scene


## Building on Ubuntu 24.04

The project is tested to build on a clean Ubuntu 24.04 setup with LLVM/Clang 20 and AdaptiveCpp.

### Requirements
- A fresh Ubuntu 24.04 install

### 1. Install base system dependencies

```bash
sudo apt update
sudo apt install -y \
  ca-certificates \
  curl \
  wget \
  gnupg \
  git \
  pkg-config \
  build-essential \
  ninja-build \
  cmake \
  python3 \
  python3-pip \
  python3-dev \
  libpython3-dev \
  zlib1g-dev \
  xz-utils \
  libopenexr-dev
```

### 2. Install LLVM/Clang 20 from apt.llvm.org


```bash
apt install lsb-release wget software-properties-common gnupg

wget https://apt.llvm.org/llvm.sh
chmod +x llvm.sh
sudo ./llvm.sh 20
rm llvm.sh
```

Install the LLVM 20 development packages required by this project and AdaptiveCpp:

```bash
sudo apt update
sudo apt install -y \
  llvm-20-dev \
  llvm-20-tools \
  libclang-20-dev \
  libclang-common-20-dev \
  lld-20 \
  libomp-20-dev
```

Set convenient defaults for the current shell:

```bash
export CC=clang-20
export CXX=clang++-20
```

Optional: To make this persistent, add both lines to `~/.bashrc`.

### 3. Install AdaptiveCpp

```bash
git clone https://github.com/AdaptiveCpp/AdaptiveCpp.git
cmake -S AdaptiveCpp -B AdaptiveCpp/build \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/AdaptiveCpp \
  -DCMAKE_C_COMPILER=clang-20 \
  -DCMAKE_CXX_COMPILER=clang++-20 \
  -DLLVM_DIR=/usr/lib/llvm-20/cmake \
  -DACPP_COMPILER_FEATURE_PROFILE=full
cmake --build AdaptiveCpp/build -j"$(nproc)"
sudo cmake --install AdaptiveCpp/build
```

Expose AdaptiveCpp to your shell:

```bash
export PATH=/opt/AdaptiveCpp/bin:$PATH
export CMAKE_PREFIX_PATH=/opt/AdaptiveCpp:$CMAKE_PREFIX_PATH
```

Optional: To make this persistent, add both lines to `~/.bashrc`.

### 4. Clone the repository

Clone with submodules:

```bash
git clone --recurse-submodules https://github.com/M-Gjerde/DifferentiablePointRendering.git
cd DifferentiablePointRendering
```

If you already cloned the repository without submodules:

```bash
git submodule update --init --recursive
```

### 5. Configure and Build the project

Note: Build in debug mode, Release mode doesn't work due to clang compiler crash caused by SYCL combined with c++ modules.

```bash
cmake -S . -B build \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_COMPILER=clang-20 \
  -DCMAKE_CXX_COMPILER=clang++-20 \
  -DCMAKE_PREFIX_PATH=/opt/AdaptiveCpp
```

#### Build:

```bash
cmake --build build -j"$(nproc)"
```

## 6. Render a test scene:
```bash
cd build
./DifferentiablePointRendering points.ply cbox.xml
```
The executable writes a direct-light render and surface diagnostics.

### Checking primal and adjoint kernel changes

Run the surfel finite-difference suite after rebuilding the native module. It checks per-surfel and joint geometry and material derivatives on directly visible surfaces, shadows, diffuse and specular chains, and refractive paths. [Commands, fixtures and interpretation](python/finite_difference/README.md#surfel-transport-regression-suite)

### Renderer configuration

Each training camera's XML `sensor` ID must match its target image filename
without the extension. Camera IDs can use up to 127 UTF-8 bytes. The renderer
rejects longer IDs when loading the scene.

Training and the viewer support `direct`, `hybrid` and `path_tracing`. All use
path replay for RGB gradients. Direct lighting evaluates only the primary
gather. Hybrid adds traced continuations. Path tracing samples scattering at
every vertex. Path tracing is the default for new training runs and forward rendering in the viewer.

Set Python renderer options on `renderer_settings`.

```python
from config import OptimizationConfig, RendererSettingsConfig

config = OptimizationConfig(renderer_settings=RendererSettingsConfig(
    integrator="hybrid", path_bounces=3, path_samples=2, adjoint_spp=4,
    emitter_samples=1, renderer_seed=137,
))
```

Pass `--config FILE` to `python/main.py` to load a YAML preset. Use
`OptimizationConfig` field names at the top level and `RendererSettingsConfig`
field names under `renderer_settings`. Omitted fields inherit the training
defaults or the restored checkpoint. Explicit CLI flags override the file.
Repository presets contain hyperparameters. Choose the dataset with `-s` and
the output directory with `-o` for each run.
To reuse a run, copy its `run_config.yaml` into `config/` and pass that file to
`--config`. Edit training values under `optimization_config` and renderer
options under `renderer_config`. The saved `renderer_settings` block records
the effective values sent to the renderer. Reuse starts in a fresh output
directory by default. Pass `-o` to choose another destination.

The [standard GGX preset](config/ggx_bounded_relative_default.yaml) uses
`rgb_objective: relative_l2`. For each pixel, compute the RMS of the three
linear RGB channels separately for prediction and reference. With `B` the
larger of those values, the shared scale is
`w = rgb_relative_anchor / hypot(B, rgb_relative_floor)`. The preset uses
an anchor of 0.3 and a floor of 0.06.

Relative L2 averages `0.5 * (w * (prediction - reference))²` over pixels and
channels. The adjoint holds `w` fixed, so the source before averaging is
`w² * (prediction - reference)`. This objective always uses the detached
maximum and ignores Huber settings. Set `multiscale_hdr_weight: 0` to omit the
independent [patch loss](#optional-multiscale-hdr-loss).

For `rgb_objective: relative_huber`, Huber applies to the scaled residual.
`rgb_relative_normalization` chooses the brightness used in the same scale.

* `reference` (default) uses the target RGB RMS.
* `detached_max` uses the larger of the predicted and target RGB RMS for both
  the reported loss and its adjoint source. The [lamp preset](config/ggx_bounded_relative_default_lamp.yaml)
  enables this mode.
* `densification_only` keeps the reference-based loss and optimizer gradients.
  An additional backward replay uses `detached_max` for split and clone scores.

Independently, `densification_split_max_camera_share` limits the fraction of a
split's score that one camera can supply over the decision window. The default
`1.0` disables the limit. Set it to `0.65` to reject splits when a single camera
supplies more than 65%. Clones retain their separate second-view requirement.

The current [GGX preset](config/ggx_bounded_relative_default.yaml) and Python defaults enable
[quadratic MLS](docs/quadratic_mls.md) after step 7,000 and reach full weight
at step 20,000. Pass `--mls-weight 0` to run a comparison without MLS,
including when using a historical flat YAML preset.

The GGX preset at `eef029186` is the accepted
[four-object baseline](config/reference/ggx_robust_20261217.yaml)
(17 December 2026). It starts from the dataset's surfels.
It uses a scene-scaled position rate of `0.00018`, a rotation rate of `0.0075`
and PGSR normal consistency at `0.001` from step 2,000. The first
densification check falls at step 401 with the 200-step interval. The gradient
cutoff for cloning and splitting rises from `0.00030` to `0.000315` between
steps 10,000 and 20,000. [Delayed refinement](#delayed-densification-refinement)
schedules the size limits separately. The second-view clone ratio is `0.40`.

The preset uses eight forward and eight adjoint samples and per-surfel
shading normals. To test blended shading, enable `--ggx-slab-shading-normal`.

Slab membership and the distance skipped by outgoing shadow and continuation
rays share these renderer settings in training and replay.

```yaml
renderer_settings:
  local_layer_depth_mode: normal_distance
  local_layer_depth_epsilon: 0.005
  local_layer_min_view_cosine: 0.05
```

In the default `normal_distance` mode, the ray interval for tolerance `h` is
`h / max(abs(dot(n, ray_direction)), local_layer_min_view_cosine)`.
The first hit's geometric normal defines the slab. Each outgoing ray uses its
own direction and the geometric normal of the launching surfel. A shared
direct-light sample uses the slab anchor's normal. At 60° from the normal
the interval is `2h`. The default cosine floor caps it at `20h`.
Use `symmetric_ray_depth` to measure `h` along the ray for both operations.
See the [iteration benchmarks](docs/normal_distance_performance.md) for
normal-distance training on finished horse and desk lamp reconstructions.

The GGX preset exports meshes with learned normals
and front depth by default. It takes the depth at 35% accumulated opacity on
rays that reach 65% and discards the other rays. Use
`--mesh-extraction-depth-key median_depth` to reproduce the original extraction.
The PGSR training loss still uses median depth. The [Lambertian preset](config/lambertian_default.yaml)
keeps median mesh extraction. See [mesh extraction](python/MESH_EXTRACTION.md#ggx-surface-options)
for a comparison on the same saved fit.

Path replay uses the [three-point form](https://arxiv.org/pdf/2504.05750#page=4)
for continuous scattering, including bounces onto non-emitting surfels.
It holds the selected endpoint's local coordinates fixed and differentiates
the world-space connection, BSDF directions and area-to-solid-angle Jacobian.
Forward sampling, MIS and replay measure each connection between the actual
surface hits. Path tracing applies a floor of twice the intersection epsilon
to the launch cutoff. Mesh and ideal conductor paths use only that floor.
The traversal cutoff is detached during differentiation.
Camera rays keep their direction fixed. Ideal reflection and refraction
follow the direction determined by the interface.

`adjoint_shadow_footprint_samples` sets the extra samples for sharp blocker
footprints on both shadow and continuation rays. At zero, ordinary replay
handles the footprint derivatives. The sample count leaves the three-point
parameterization unchanged.

The horse run that reached 0.24477 CD × 100 used an older native PRB build that
holds the sampled world direction fixed on continuous paths hitting a
non-emitting surfel.
From the repository's `python/` directory on the study workstation, run

```bash
conda activate DifferentiablePointRendering
ACPP_VISIBILITY_MASK=cuda PYTHONPATH=../output/lambertian_eg/oidn_angular_r53eba4e5 \
  python main.py --config ../config/lambertian_gi_prb_8x8_seed29.yaml \
  -s ~/ValeDrive/phd/pbdr/datasets/blender/output/horse_lambertian/gi_init_29 \
  -o lambertian_local/horse/gi_prb8_seed29
```

This command writes to `python/OptimizationOutput/lambertian_local/horse/gi_prb8_seed29/`.
Reusing that output directory replaces its previous contents.

`path_samples` sets the forward samples per pixel. `adjoint_spp` sets an
independent replay budget. `emitter_samples` controls direct samples per
emitter in the primary gather. The equivalent CLI options are
`--forward-spp`, `--adjoint-spp`, `--emitter-samples` and `--renderer-seed`.

In `OptimizationConfig`, `depth_distort_world_space` selects absolute
camera-forward depth differences in scene units. Setting it to `false`
selects squared NDC depth differences. Normal consistency uses median
depth unless `normal_from_depth_use_mean_depth` is enabled.

Training refits the BVH after geometry updates. At densification checks,
`rebuild_bvh_interval` specifies the minimum number of updates since the last
full rebuild. Zero disables scheduled rebuilds. Adding
or removing surfels always rebuilds the tree immediately.

Rebuild the engine, Python module and viewer together. New settings reject
retired options. When opening older reconstructions, PBdR reads the saved
sample counts and seed and skips retired options. Old PLYs may have an extra
`shape` property. New exports omit it. Direct-light gradients and sample
sequences can differ from earlier runs.

### Delayed densification refinement

The [GGX preset](config/ggx_bounded_relative_default.yaml) enables delayed refinement. Other
presets can enable it with `--densification-delayed-refinement`. Splitting,
cloning and pruning start on their usual schedules. By default, the minimum
radius for split children decreases smoothly over the middle third of training.
Set `densification_delayed_refinement_start_iteration` and
`densification_delayed_refinement_end_iteration` to choose global steps.
An omitted start uses `N / 3` and an omitted end uses `2 * N / 3`. The end
must be later than the start. The relative GGX preset uses steps 4,000–12,000
for refinement and independently ramps the gradient cutoff from 10,000–18,000.

The training cameras determine the scene extent `E` (1.1 times the maximum
distance from their mean center) and focal length `F` (the median of
`sqrt(fx * fy)` in pixels). At global step `i` of `N`, including resumed steps,
the radius follows a smoothstep interpolation in log space.

```text
r0 = E * 0.00125
r1 = E * clamp(1 / F, 0.0005, 0.00125)
t  = clamp((i - start) / (end - start), 0, 1)
r  = r0 * (r1 / r0) ** (t * t * (3 - 2 * t))
```

With default timing for 30,000 steps, the radius stays at `r0` through step 10,000 and reaches
`r1` at step 20,000. Each topology check uses the current radius.

* **Pruning** removes surfels with ellipse area `π su sv <= π r²`.
* **Cloning** applies to eligible parents with `max(su, sv) <= 4r` when enabled.
* **Splitting** requires each proposed child axis to be at least `r`. A thin
  surfel can survive area pruning and still fail this check.
* **Transport pruning** starts at `inactive_transport_min_score_start` (default 0.625 per view).
  With `inactive_transport_min_score_end: null`, the cutoff follows
  `start_score * (r / r0)²`. A numeric end sets an independent target for
  the same refinement window. Positive endpoints interpolate in log space.
  If either endpoint is zero, the same smoothstep applies in linear space.
  Equal endpoints hold the cutoff constant. Use `--inactive-transport-min-score-end auto`
  to restore automatic scaling from the CLI. Setting `inactive_transport_min_score`
  to zero disables transport pruning regardless of the endpoints.

The opacity cutoff, gradient schedule and switches for cloning and pruning
remain independent. See `densification_size_policy.json` for the starting
and final limits. Use `--no-densification-delayed-refinement` to use the
fixed `min_surfel_area`, `densification_scale_min`, `densification_clone_scale_fraction`
and transport score instead.

### Troubleshooting

If CMake cannot find AdaptiveCpp, verify that these environment variables are set:

```bash
export PATH=/opt/AdaptiveCpp/bin:$PATH
export CMAKE_PREFIX_PATH=/opt/AdaptiveCpp:$CMAKE_PREFIX_PATH
```

If the repository was cloned without submodules, run:

```bash
git submodule update --init --recursive
```



### Optional: build Python bindings
Python bindings builds a python library of the renderer.
Note: Build in debug mode, Release mode doesn't work due to clang compiler crash caused by SYCL combined with c++ modules.
```bash
cmake -S . -B build \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_COMPILER=clang-20 \
  -DCMAKE_CXX_COMPILER=clang++-20 \
  -DCMAKE_PREFIX_PATH=/opt/AdaptiveCpp \
  -DBUILD_PYBIND=ON

cmake --build build -j"$(nproc)"
```

The training module uses Open Image Denoise (OIDN) 2.3 or later. On x86-64
Linux, CMake can fetch the same pinned SDK as the viewer. For an offline build,
set `OpenImageDenoise_DIR` to the directory containing
`OpenImageDenoiseConfig.cmake`. For a build without OIDN, configure with
`-DPALE_TRAINING_OIDN=OFF` and run with `--no-denoise-forward
--no-denoise-adjoint-source --no-save-snapshot-rgb-denoised`.

### Denoise the forward prediction and adjoint source independently

Both switches in `RendererSettingsConfig` in [python/config.py](python/config.py)
default to `True`. Let $I$ be the low-sample linear RGB render, $D$ the OIDN HDR
prediction and $T$ the original target. For the linear half-MSE on $N$ pixels,
the choices are

| `denoise_forward` | `denoise_adjoint_source` | Prediction for reported RGB loss | RGB source for PRB |
|---|---|---|---|
| On | On | $D$ | $(D-T)/(3N)$ |
| On | Off | $D$ | $(I-T)/(3N)$ |
| Off | On | $I$ | $(D-T)/(3N)$ |
| Off | Off | $I$ | $(I-T)/(3N)$ |

Use `--denoise-forward --no-denoise-adjoint-source` for a denoised forward
loss and raw gradients. The source uses independent replay samples. OIDN
estimates the radiance and has no backward pass. It can smooth away real
errors or alter a bright emitter. Keep the raw linear metric for evaluation.
The [training controls](tools/realtime_viewer/README.md#how-the-denoised-training-image-affects-the-camera-adjoint)
describe HDR objectives and snapshot export.

### Run a geometry trial

The matched geometry trial uses 10,000 iterations, four adjoint samples per pixel
and fully Lambertian surfels. It uses PGSR's single-view L1 normal loss with
uniform pixel weights (weight `0.001` from iteration 3,000) and absolute
world-space depth distortion (weight `0.0005` from iteration 2,000).

Set `normal_consistency_mode: 2dgs` in the training YAML or pass
`--normal-consistency-mode 2dgs` to use the pre-PGSR normal alignment loss
from `71eca52`. It averages `1 - opacity * dot(visible_normal, depth_normal)`
over pixels with valid visible and depth normals, with detached opacity.
Choose `pgsr` to average camera-space componentwise L1 over all pixels.
`normal_consistency_weight` and `normal_consistency_start_iteration` control
both modes.

Run from the repository root with the rebuilt `pale` module on `PYTHONPATH`.
Set `dataset` to a folder containing `scene.xml`, the target images and the
initial `points.ply`. To start from a different cloud, pass `--ply /path/to/points.ply`.

```bash
mkdir -p output
ACPP_VISIBILITY_MASK=cuda python python/main.py --assets-root "$PWD/Assets" \
  -s "$dataset" -o "$(mktemp -d "$PWD/output/geometry-trial.XXXXXX")" \
  --surfel-bsdf lambertian --lr-roughness 0 --lr-metalness 0 \
  --normal-consistency-mode pgsr \
  --mesh-extraction-interval 10000 --no-save-final-mesh --geometry-samples 160000 --no-metrics
```

Each invocation creates its own output directory. With a `gt.ply` in the
dataset, the trainer writes the mesh CD to `geometry_metrics.csv`.
Append `--depth-distort-weight 0` for the distortion-off arm. Add
`--mesh-extraction-use-slab-consensus` to that command to train with hard
depth and fit a consensus depth for its mesh exports.
`--surface-depth-use-slab-consensus` enables the optional depth estimate for
training normals and median-depth mesh extraction. It defaults off.

For a comparison with the study, set `study="$PWD/output/pgsr_normal_trials_20261201"`
and `scene=teapot` (or `horse` or `dragon`). Use the same eight views and append
`--ply "$study/inputs/$scene/points.ply"` and
`--mesh-tsdf-settings "$study/runs/${scene}_old_on/mesh_checkpoints/iter_10000/extraction.json"`
to the command above. Every mesh export then uses the control's voxel size,
truncation band and depth cutoff. Compare the 10,000-step Chamfer distance in
`geometry_metrics.csv` with the study's fixed-grid results. Both use 160,000
samples per surface. Independent sample draws can give slightly different
distances on the same mesh.

### Fit a beta-surfel area light

Area emitters have three spectral amplitudes and an oriented elliptical footprint. Use
`--lr-emission` to fit lamp strengths from linear RGB images. The [area-light guide](docs/beta_surfel_emitters.md)
covers the PLY fields, camera calibration matrix, and sampling settings.

### Differentiate reflected and indirect light

Use `--integrator hybrid --path-bounces 4 --path-samples 2 --adjoint-spp 2`
to train with the camera's direct-light gather and path-traced indirect illumination.
The backward pass replays incident radiance with detached sampling densities and
differentiates the interior of the four-bounce transport model. To compare shorter
adjoints on the same forward image, set `--adjoint-bounces 1`, `2`, or `3`.
Source amplitudes use `--lr-emission`. The optional `--optimize-emitter-geometry`
also fits the centers, frames and radii of the existing emitters.
For Blender scene-linear RGB, use `--target-color-space linear --rgb-objective linear`
and `--emitter-response-matrix '[[1,0,0],[0,1,0],[0,0,1]]'` to fit lamp amplitudes
in the capture's RGB coordinates.
The derivation, Blender comparisons and signed hidden-object gradient images are
in the [interior-gradient guide](docs/path_replay_interior.md).

### Export a relightable reconstruction to Blender

Final mesh extraction also creates `mesh/reconstruction.glb` with a UV texture
baked directly from reconstructed surfel albedo, emissive area meshes, and
cameras when requested. Pressing **S** during training also exports a GLB for that snapshot.
See the [mesh extraction guide](python/MESH_EXTRACTION.md) for export options.

### GPU memory for high-resolution training

With `one_camera_per_iteration: true`, the trainer reuses one set of image and
adjoint buffers sized for the largest view. It uploads the targets and optional
RGB masks once and keeps them on the GPU. For 60 views at 1600 × 1600, the
float32 RGBA targets occupy about 2.29 GiB, or 2.86 GiB with masks. Switching views
preserves each camera's pose, resolution and densification statistics.

Initial and final evaluation, snapshots and mesh extraction process one view
at a time. Training with `--no-one-camera-per-iteration` still allocates a
separate set of buffers per camera. Rebuild the `pale` module used by the
trainer to enable reuse. Direct Python callers can pass
`{"single_camera_buffers": True}` in the renderer settings, render by camera
name and evaluate the current view before rendering another.

### Inspect raw linear predictions

Set `save_snapshot_linear_raw: bool = True` in `python/config.py`, or pass
`--save-snapshot-linear-raw`, to save lossless 32-bit float RGB EXRs alongside
scheduled image snapshots. This is independent of `save_snapshot_rgb` and uses
its existing image-snapshot schedule (`save_interval > 0`). Files are written to
`renders/<camera>/linear_raw/<iteration>_linear_raw.exr`, plus
`renders/linear_raw_initial_<camera>.exr` and `renders/linear_raw_final_<camera>.exr`.
Training's **s** + Enter manual snapshot always writes the final-named EXRs,
even when the scheduled flag is off.

These files contain the returned `raw[..., :3]` values with no clipping,
normalization, exposure, sRGB/gamma encoding, alpha multiplication or division.
They use RGB channels only so image inspectors do not apply coverage alpha a
second time. Disable automatic exposure/tone mapping in your EXR inspector when
examining numeric values. Snapshots follow the existing render timing: manual
and scheduled snapshots may re-render the current parameters; they are not a
capture of an earlier optimizer step's stochastic sample.

For a linear display in the viewer, choose **Primal Render** and turn off
**sRGB output** under **Appearance**. Disable **Blender AgX** first if enabled,
and set **Exposure** to 0 EV and **Gamma** to 1. Training EXRs preserve the original
float values, including those outside the display range.

### Monitor optimization metrics

Inactive-transport pruning uses each surfel's **mean support per sampled view**.
A camera hit contributes incoming transmittance times its symmetric slab member
weight. A shadow hit contributes the receiver's camera weight times incoming
shadow transmittance times the blocker's effective opacity. Divide the sum of
these contributions by the number of camera samples since the surfel was added
or last evaluated. Views with no hits count as zero. Sampling the same views
twice leaves the mean unchanged.

`--prune-interval` (default `100`) schedules checks for transport, area, opacity
and enabled near-frustum pruning. Zero disables all pruning. A surfel needs at
least as many camera samples as there are training views before a transport
decision. Only completed windows reset. With 104 cameras and one view per step,
an established surfel starting a fresh window accumulates 200 samples across
two checks. New surfels keep their own partial windows. Area, opacity and
near-frustum checks still run every 100 steps.

`--inactive-transport-min-score` defaults to `0.625` per view. Equality survives
and zero disables transport pruning. The GGX presets schedule the cutoff from
`0.625` to `0.3125`, preserving the previous 16-view Horse thresholds of 10 and 5.
New run snapshots record `transport_score_unit: per_view`. Loading an older
snapshot as a preset or checkpoint divides its stored thresholds by 16 once.
For legacy flat YAML presets or CLI values, divide the old cutoffs by 16 when
adopting this calibration. The pruning start and topology freeze still apply.
When pruning and densification coincide, all scheduled removals are excluded from
densification selection. Children are created only from surviving parents and
begin accumulating transport support for the next pruning interval.

Near-frustum pruning removes a trainable surfel when any part of its elliptical
disk enters a training camera's field of view at `0 < z < threshold`. Depth
`z` is measured along the optical axis in scene units. A disk that only touches
the boundary survives. Test cameras and fixed emitters are excluded.

| YAML | CLI | Depth threshold |
|---|---|---|
| `prune_near_frustum: null` or omitted | `--prune-near-frustum` or omitted | Each training camera's XML `near_clip` (default). Skip cameras with missing or zero near distance. |
| `prune_near_frustum: 0.1` | `--prune-near-frustum 0.1` | Override all training cameras with 0.1 scene units, including cameras without a near plane. |
| `prune_near_frustum: 0` | `--prune-near-frustum 0` | Disable this rule only. |

Use a finite, nonnegative depth that describes known free space. Pruning deletes
geometry globally and leaves the renderer's clipping planes unchanged. Check
`prune_near_frustum_points` in `metrics.csv` for the count at each step.
Older presets and runs with `true` use the camera planes and `false` disables
the rule. Saved runs that predate this setting keep it disabled.

`renderer.get_primal_activity_stats()` returns per-render
`camera_surface_score` and `shadow_occluder_score` arrays alongside the raw hit
counts. Rebuild `pale` when updating Python training code to use these scores.
These statistics track camera and direct shadow support; they do not separately
measure indirect-light importance or the loss change from deleting a surfel.

Pass `--metrics` to launch the live metrics viewer alongside training. When
`--gt` is present, `main.py` computes geometry scores at mesh extraction
checkpoints and writes them to `geometry_metrics.csv`; the viewer reads that
trail instead of repeating the Chamfer calculation:

```bash
python python/main.py -s dataset -o output --metrics --gt ground_truth.ply
```

### Optional multiscale HDR loss

The trainer can add a linear RGB patch loss to the existing RGB objective.
The default weight is zero. To enable it, rebuild the `pale` Python module
and add these top-level settings to a training preset.

```yaml
multiscale_hdr_weight: 0.001
multiscale_hdr_scales: [4, 8, 16]
multiscale_hdr_exclude_emitters: true
```

The CLI accepts `--multiscale-hdr-weight 0.001 --multiscale-hdr-scales 4 8 16`.
Each side length defines a grid of nonoverlapping square patches starting
at the top left. Partial patches at image boundaries count too. For each
patch and color channel, sum the **signed** linear prediction errors, then
take their absolute value. A bright reflection that moves inside a patch
can keep its total intensity, while a missing reflection incurs an error.

For each view, let `w` be the existing RGB pixel weights (one by default)
with any excluded pixels set to zero. The added loss is

```text
weight * mean_over_scales(
    sum_over_patches_and_channels(abs(sum_over_patch(w * (prediction - target)))))
    / (sum_over_pixels_and_channels(w * abs(target)) + 1e-8)
```

By default, nonzero pixels in `masks/<camera>.png` are excluded from the patch
sums and their denominator. Each camera needs a matching grayscale PNG.
Use `--no-multiscale-hdr-exclude-emitters` to include the visible light,
including on datasets without masks or when fitting only emitter pixels.
This option leaves the base RGB and alpha masks unchanged. The patch term
follows `denoise_forward` and `denoise_adjoint_source` independently. Masking
happens after any denoising. The backward pass treats the denoiser as fixed.

For enabled runs, `rgb_objective.json` records the settings and
`metrics.csv` includes `loss_multiscale_hdr_weighted_mean`. This contribution
is already included in `loss_rgb_mean` and `loss_total_mean`. The linear
half-MSE diagnostic stays unchanged. Native calls expose the weighted
contribution in `multiscale_hdr_loss_values`.

### Camera coverage loss

`alpha_loss_weight` (CLI `--alpha-loss-weight`, default `0`) controls the
primary camera coverage term. With the trainer's default `alpha_loss_absolute=True`,
it adds `weight / N * sum(mask * abs(A - target_alpha))` to the RGB objective.
`--no-alpha-loss-absolute` selects `weight / (2*N) * sum(mask * (A - target_alpha)^2)`.
`N` counts all image pixels. RGB half-MSE averages over `3*N` channel values.

`A` is the RAW framebuffer's physical camera coverage. RGB targets imply
`target_alpha=1`; the native `upload_training_targets` API also accepts float32
RGBA targets. Rays with no geometric surfel interaction are excluded, including
ordinary background. Zero-opacity surfel intersections remain eligible.
Incomplete traversals are excluded rather than treated as escape. Opaque meshes
terminate coverage at one. The framebuffer's physical alpha is unchanged.

The deterministic alpha adjoint differentiates the same camera slab transmission
product through stored opacity, position, local rotation, both scales, and the
`beta` footprint profile. Hit membership, slab membership and traversal
decisions are discrete. All three integrators evaluate this primary-camera
term once, independently of adjoint sample and bounce counts.

Set `alpha_loss_opacity_only=True` (CLI `--alpha-loss-opacity-only`) to detach
position, rotation, both scales, and beta **for the alpha term only**. The forward
loss and its opacity derivative stay identical. RGB and other regularizers can
still update geometry. With opacity-only supervision, opacity saturation may
leave a nonzero loss where footprint weights prevent full coverage.

Use `use_opacity_masks: true` to read training coverage from
`opacity_masks/<camera>.alpha.npz` in the dataset. This requires a positive
`alpha_loss_weight` and `alpha_loss_black_background: false`. To let the mask
move, rotate and resize surfels while keeping beta driven by other losses, set
`alpha_loss_opacity_only: false` and `alpha_loss_beta_gradients: false`
(CLI `--no-alpha-loss-opacity-only --no-alpha-loss-beta-gradients`). The beta
switch defaults to true and has no effect in opacity-only mode.

The loss can also improve coverage by moving/expanding footprints or strengthening
incorrect geometry. It does not identify the correct surface or require each
surfel on a ray to be opaque. Densification statistics retain their separate RGB
signal. The implementation adds a camera traversal for eligibility and another
for the alpha backward pass when enabled; neither performs lighting queries.

Native loss results expose total image `loss_values`, RGB `l2_loss_values`, and
weighted `alpha_loss_values`. Training CSVs record `loss_alpha_weighted_mean`.
`evaluate_loss_from_current_forward` evaluates the current RAW framebuffer without
replacing it with adjoints. Call it immediately after forward rendering.
`render_backward` accepts RGB or RGBA cotangents; RGB inputs seed zero alpha,
and explicit RGBA inputs differentiate physical coverage without the loss mask.
