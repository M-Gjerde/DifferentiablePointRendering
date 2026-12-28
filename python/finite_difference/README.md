# Pale finite-difference tests

## Surfel transport regression suite

Run this from the repository root in the training Python environment after rebuilding the kernels. The runner needs NumPy, SciPy and the `pale.so` being tested. It generates its camera and PLY fixtures in temporary directories.

```bash
export PYTHONPATH="$PWD/tools/realtime_viewer/cmake-build-release/pale-training"
export ACPP_VISIBILITY_MASK=cuda OPENBLAS_NUM_THREADS=1
python test/surfel_fd.py --out output/surfel-fd
```

Set `PYTHONPATH` to another build directory to test its binary. Use `ACPP_VISIBILITY_MASK=omp` for the CPU backend. The standard run covers 899 derivative directions in 17 transport fixtures, a slab-boundary control, both surfels’ normal-consistency beta gradients, and the volume-to-plane experiment with 25 more directions and four reconstructions. A nonzero exit means a comparison failed, had inadequate precision, violated a fixture assumption, or an optimization missed its recovery criteria. [Runner](../../test/surfel_fd.py) · [Scene definitions and independent integrals](../../test/surfel_fd_scenes.py)

| Fixtures | What they exercise |
| --- | --- |
| `visible_layers`, `shared_slab`, `depth_distortion` | Separated camera hits, two surfels sharing a slab, attenuation of a rear emitter, and the world-space depth loss including its derivative with respect to beta |
| `direct_diffuse`, `direct_ggx`, `metal_highlight` | Direct illumination of an anisotropically scaled surfel, including a rotated, high-metalness receiver at a GGX highlight |
| `gather_shadow`, `shadow_ggx` | A partially transmitting blocker covers the whole area light from the receiver. The same geometry exercises direct gather and path tracing |
| `diffuse_chain`, `diffuse_return` | An indirectly visible diffuse surfel and a third-order contribution that can revisit the first surfel |
| `glossy_chain`, `occluded_glossy_chain` | Two finite-roughness GGX scatters, with an additional blocker on the connection to the emitter |
| `refraction`, `rough_transmission`, `long_transmission` | Bent smooth refraction, a rough GGX transmission lobe, and an isolated order-five path through five tilted index-matched interfaces |
| `specular_chain`, `occluded_specular_chain` | Two total-internal-reflection events followed by a lamp, with a partially opaque surfel on the final segment in the occluded case |
| `slab_crossing` | A deliberate change in slab membership. The runner checks the predicted radiance jump and verifies that halving the step doubles the apparent slope |
| `normal_consistency_beta` | Perturbs front and rear beta separately on the two-layer fixture. Checks the native training loss and a signed visible-normal projection against two centered native stencils and independent float64 two-layer compositing. Per-surfel results are saved in `normal_consistency_beta.json`. |

Every surfel, including emitters and occluders, gets 15 component checks. These cover three translations, three local rotation axes in radians, two physical radii, opacity, beta, three albedo channels, GGX roughness and metalness. Each surfel also gets simultaneous perturbations of scale/rotation/metalness, position/opacity/beta and roughness/albedo. A final direction moves parameters on multiple surfels at once. The joint FD changes the whole scene in one stencil and compares to the dot product of the native gradient with that direction. Fields whose physical influence vanishes in a fixture are checked for zero.

**What is compared.** The RGB measurement is a fixed signed projection of linear RGB. For each fixture the runner checks the native forward measurement and compares the native adjoint with finite differences of an independent float64 reference. Camera compositing and smooth specular chains have closed-form evaluations. Continuous scattering uses scrambled Sobol integration over disk areas. Scattering-order selection isolates the indirect contribution even when a shorter path also reaches the lamp. The depth fixture uses the depth loss and its own native backward pass.

The standard run also perturbs the **actual native forward** for every direction in the visible-layer, shared-slab, depth-distortion and direct-gather shadow fixtures. In each other fixture it rerenders a scale/rotation/metalness direction on the indirect scatterer or first interface. Add `--native-fd` to rerender **every** direction in the selected fixtures. This is the more expensive cross-check for a large kernel change.

```bash
python test/surfel_fd.py --list
python test/surfel_fd.py --case glossy_chain --probe 'indirect.scale_rotation_metalness' --native-fd
python test/surfel_fd.py --checkpoint --native-fd --out output/surfel-fd-exhaustive
```

For a long CUDA run, `--checkpoint` uses a fresh process for each fixture and groups third-order diffuse probes eight at a time. Repeat the command with the same output directory to resume completed groups, including their failure verdicts. The runner verifies the binary hash, suite hashes and arguments before reusing work. Choose a new directory when comparing another build or sampling budget. Per-group measurements stay under `checks/`.

**Reading a discrepancy.** Both FD step sizes use the same draws within a stencil. At a bounded material endpoint the runner uses a second-order one-sided stencil. The report includes both FD estimates, the native derivative, the standard error and the acceptance tolerance. A separate cap on uncertainty gives an underresolved result a failing exit. Increase `--batches` or `--spp` for noisy native estimates, and `--scrambles` or `--power` for noisy area integrals. A sampled continuation can switch when opacity or a material parameter moves, even with fixed geometric membership. Check the two FD steps and the independent reference before interpreting a sampled discrepancy.

The camera fixtures check footprint hits and slab separation for perturbed poses. The full-shadow fixture projects the four corners of a rectangle enclosing the lamp disk into the blocker, certifying coverage of the entire disk. The mirror fixture checks the intersected surfels on every reflected segment and requires an angular margin to the critical angle. The more general glossy and diffuse fixtures integrate over visible paths and can contain footprint crossings. Use the fixed-membership fixtures to isolate an interior derivative and `slab_crossing` to inspect a known discontinuity.

`results.csv` identifies the scene, surfel, field or joint direction, and reference used for each row. `settings.json` records the absolute module path and hash, the suite source hashes, directions, arguments and renderer settings. `slab_crossing.json` records the boundary control. Use distinct result directories to retain comparisons across builds.

For a step-size investigation, repeat the same probe with `--native-step-factor 0.25` and compare the two stencil estimates. For a sampling check, keep the step fixed and change the seed and sample budget. The realtime viewer can launch the full native suite and display its fixtures from a movable viewport camera. [Viewer menu](../../tools/realtime_viewer/README.md#inspect-finite-difference-checks)

For joint derivatives on a bright specular path, increase the number of independent batches first. A single very large float32 adjoint accumulation can itself bias the answer. When tiny forward differences suffer cancellation in a per-pixel sum, lower the samples per pixel and average over more independent pixels or batches. Check both the native and float64 rows on the follow-up.

```bash
python test/surfel_fd.py --native-fd --case occluded_specular_chain --probe joint.cross_surfel \
  --pixels 64 --spp 256 --batches 768 --seed 8017 --out output/fd-mirror-joint
```

### Volume-to-plane reconstruction

```bash
python test/surfel_fd.py --case volume_to_plane --out output/plane-fit
```

Seven overlapping Lambertian patches start parallel to the target plane at distinct heights spanning 0.368 world units. The slab width is 0.015. Four calibrated cameras observe the patches under two fixed area lights. The native Adam optimizer updates all three position components and the rotations of the patches for 500 iterations using rendered RGB targets. Materials, radii, emitters and connectivity are held fixed. The target-plane coordinates are used for evaluation. Each of the one- and two-bounce lighting models gets its own synthetic targets. Within each model the RGB-only and RGB plus intra-slab arms use identical targets, starting geometry, seeds and schedules. The intra-slab loss weight is 0.002. [Experiment source](../../test/surfel_plane_fit.py)

The convergence test requires target-plane RMS below 0.0075, center height span below 0.015, best-fit-plane RMS below 0.005, maximum normal tilt below 4°, and at least 95% of overlapping footprints within one slab width along vertical test rays. The RGB RMSE on the target patch pixels must fall below 40% of its initial value. Both regularized fits must converge for the regression to pass. The RGB-only fits use the same criteria and report their own verdicts as ablation controls. A nonfinite reconstruction in any arm fails the regression. Inspect `volume_to_plane/summary.json` for the paired outcomes and `history.csv` for native active-slab counts, regularizer gradient norm, brightness and geometry every ten iterations.

`compression.csv` measures linear RGB and isolated second-bounce radiance as the initial cloud is compressed to the target plane. Its mask excludes directly visible lamp pixels. The three directions in `collapse_gradients.csv` compare the multiview RGB loss pullback against native FD when all seven heights are scaled together. A positive slope favors collapse. Both use a frozen residual sampled independently at the center. The runner compares disk hits, depth order, pairwise ray-depth slab predicates, the native median primitive and the native active-slab count at both step sizes. It excludes and counts pixels with any primary change. At 20% height a step of 0.01 crosses a slab boundary and a step of 0.002 preserves primary membership throughout the test images. Secondary visibility remains sampled.

The fixed-membership examples reduce the cloud to two overlapping patches. For parallel planes in one slab of width $h$ with gap $d$, the native intra-slab objective is $d^2/(4h^2)$. The examples perturb the gap, the upper patch’s height and tilt, and the rigid translation of both patches. Separate single-member slabs should give zero loss and zero gradient. A closer-camera repeat quantifies world-space float32 cancellation in the rigid null direction.

The near-field control makes one facing patch a disk emitter of radius $R$ with radial profile $1-r^2/R^2$. The on-axis geometric term is $1/d^2$. Integrating it over the disk gives normalized received radiance $1-(d/R)^2\log(1+(R/d)^2)$. The native primal, adjoint, and two native FD steps are compared with this finite integral and its gap derivative at three separations. Results for both controls are in `gradients.csv`.

## Existing direct-light asset suite

The suite in `tests_direct.json` tests the direct area-light
adjoint in progressively more complicated scenes:

1. one diffuse surfel and one beta-surfel area light;
2. two surfels in one selected depth slab;
3. two separated visible slabs;
4. a surfel occluding an area light;
5. a slab and shadow occluder together.

Every case uses deterministic center rays and a central difference at two
epsilon values. Most cases use a fixed, spatially varying signed image
cotangent, so they test the full vector-Jacobian product rather than only an
L2 residual.

The checker fails on:

- NaN or infinite values;
- a missing analytic gradient when finite differences are nonzero;
- a missing finite-difference gradient when the analytic result is nonzero;
- a test with no gradient signal, unless it explicitly declares that zero is
  the expected result;
- any epsilon outside the combined absolute/relative tolerance;
- disagreement between the finite-difference epsilon levels;
- non-repeatable forward renders.

There is no allowed failing-row fraction and no silent tiny-gradient skip.

## Running

From `python/`, with `pale` importable:

```bash
python finite_difference/batch_fd_check.py
```

With a freshly built module in a separate build directory:

```bash
python finite_difference/batch_fd_check.py \
  --pale-module-dir /tmp/dpr-codex-build
```

List or select cases:

```bash
python finite_difference/batch_fd_check.py --list
python finite_difference/batch_fd_check.py --stage single_surfel
python finite_difference/batch_fd_check.py --case '3*_occluder_*'
python finite_difference/batch_fd_check.py --case-index 0
```

Each case runs in a separate process and writes `samples.csv`, `result.json`,
and an `images/` directory. The image directory contains:

- a baseline and repeat render for every tested parameter value;
- the `+epsilon` and `-epsilon` render for every finite-difference stencil;
- an amplified absolute-difference image for every stencil.

The PNG files are sRGB-encoded previews. Matching NPY files retain the exact
linear floating-point RGB values used by the objective. `result.json` records
all artifact paths and the display multiplier used for each amplified
difference preview. The batch runner writes a revision-stamped `summary.json`.

## Important settings covered

- `share_local_layer_direct_lighting=false`: individual surfel-to-light
  connections and shadow traversals;
- `share_local_layer_direct_lighting=true`: one shared consensus light
  connection per slab;
- batched point-hit traversal and the scalar traversal (`point_hit_batch_size=1`);
- lookahead enabled/disabled while gathering a visible slab;
- replay through separated layers with deterministic camera coverage.

The suite requires the `fd_direct` scene assets. For a self-contained test
with a calibrated emitter, run `test/test_pbdr_settings.py` from the repository
root with the current build and `python/` on `PYTHONPATH`.

## Renderer correctness regressions

After rebuilding `pale`, run from the repository root with the training Python
environment (including PyTorch and the image I/O dependencies):

```bash
PYTHONPATH="$PWD/cmake-build-pybind:$PWD/python" \
  python -m unittest discover -s python/test -p 'test_*.py' -v
```

`test_renderer_correctness.py` creates temporary scenes and checks calibrated
rectangular cameras against closed-form direct illumination, full beta-profile
support across BVH rebuilds/refits, many-light opacity gradients, offset shadow
ray position/rotation derivatives, stale forward buffers, and masked Adam state
migration after pruning/cloning. Set `ACPP_VISIBILITY_MASK=omp` and a writable
`ACPP_APPDB_DIR` to use AdaptiveCpp's CPU backend without a GPU.

## Profiling

For performance measurements, collect GPU traversal counters separately from
timings: the counters use global atomic additions. Python's debug logging
(`logging=1`) also reports `Device optimizer: parameter update` and
`Device optimizer: point BVH refit`; these costs are absent from viewer-only
render timings. Their completion waits are enabled only while timing/logging.

## Parallel refit and camera gather

The native device optimizer refits after every parameter update. It now updates
point-BVH leaves and their traversal cache in parallel, followed by parent
levels, packed binary/four-way bounds, and the TLAS. The level schedule is
cached until a full rebuild or topology change. All stages use the renderer's
in-order queue, so each parent sees completed child bounds. Instanced BLAS
ranges are scheduled only once. Full surfel support and the existing tree and
primitive permutation are preserved; no opacity cutoff or additional culling
is introduced.

Pass `parallel_bvh_refit=False` in `pale.Renderer`'s settings dictionary to use
the serial reference. `test_bvh_refit.py` compares both paths after identical
position, rotation, scale, material, opacity, and beta changes, including
pruning and addition. It also compares refit against a fresh rebuild after
nonzero native Adam updates. The comparisons hold geometry fixed to avoid
confounding refit with differences between independent floating-point Adam
trajectories.

RGB gather dispatches compiled variants for shared/individual lighting and
enabled/disabled GPU counters. This removes unused branches and private
counter state from each work item. Rendering equations, ray samples, slab
membership, and traversal capacities are unchanged. Performance comparisons
should use the same frozen checkpoint and camera, warm JIT caches, and avoid
concurrent builds or test runs on the host.

## Direct-light gradients

Direct lighting uses depth-one path replay. Forward renders use the same seed
and offset for both sides of each finite difference. Replay uses an independent
sample stream and estimates interior derivatives. Increase the forward and
adjoint sample counts when sampling noise affects the comparison.
Visibility boundaries and changes in layer membership can invalidate a
finite-difference stencil.

## Densification scores

The `known_lighting` presets use the RGB objective's footprint gradient.
For a uniform lighting change by a factor `s`, both the relative Huber
image adjoint and the derivative of radiance with respect to geometry
scale by `s`. The reducer multiplies each step's score by `1/d²` once. Here
`d` is the weighted geometric mean of the flux ratio `f` and the target 75th
percentile ratio `p`, both relative to horse. The default is `d = f^0.55 * p^0.45`.
For uniform changes to light and targets, `f = p = s` gives `1/s²` for any
normalized weights. This score normalization leaves optimizer gradients
untouched. Regularization uses the squared weighted arithmetic mean of `f`
and the median ratio `m`, defaulting to `((f + m)/2)²`. Both percentiles
pool finite, positive linear RGB RMS values over training pixels.

The window score is the sum of step scores divided by
`max(positive_steps, densification_min_observation_fraction * accumulated_steps)`.
Zero positive steps always gives zero. The fraction defaults to zero.
Skipped steps do not count toward the floor. The saved per-camera counts
remain the measured counts, and each diagnostics NPZ records the denominator
floor as `min_observations`.

In `unscaled` mode, `--densification-relative-error` optionally multiplies
each pixel's contribution by
`1 / ((sum(rendered**2) + sum(target**2))/6 + radiance_floor**2)`
before accumulating gradients. This factor stays fixed during differentiation.
Set the floor with `--densification-radiance-floor`. The `known_lighting`
mode disables this per-pixel weighting even for older saved presets.

### Depth distortion

`depth_distort_world_space=True` uses camera-forward depth differences
(absolute by default; squared with `depth_distort_squared=True`)
in scene units: `sum_{i<j} w_i*w_j*abs(z_i-z_j)` or
`sum_{i<j} w_i*w_j*(z_i-z_j)**2`. Setting world-space to `False` uses
squared NDC inverse-depth differences. Match the mode and retune
`depth_distort_weight` when switching between these losses.

The absolute world-space depth derivative uses the sign of each pair's difference,
with a zero subgradient at coincident depths. The squared derivative uses twice
the signed difference. Backward differentiates compositing
weights for position, rotation, scale, opacity, and beta, including the effect
of each alpha on the transmittance of later hits.

`test/test_world_space_distortion.py` checks camera-distance behavior, the NDC
near plane, and finite-difference position, opacity, and off-center beta
gradients in both modes. It also checks loss weighting, pixel normalization,
near-opaque foregrounds, and eight low-opacity layers. Run from `python/` with
the rebuilt module first on `PYTHONPATH`:

```bash
PYTHONPATH=/path/to/build python -m unittest test.test_world_space_distortion -v
```
