# Image-space footprint translation for densification

`densification_image_space = True` selects a loss derivative per normalized image
coordinate of projected footprint translation for the cloning/splitting threshold.
Each image axis spans `[-1, 1]`. Set it to `False` (or
pass `--no-densification-image-space`) for the previous world-space tangent score.

For each camera-visible footprint contribution, let `g` be its world-space
translation derivative, `z_hit` its positive camera depth, and `r`/`d` the camera
right/down unit axes. The image derivative is

```
g_image = (width / 2 * z_hit / fx * dot(g, r),
           height / 2 * z_hit / fy * dot(g, d))
```

This differentiates a translation of the projected footprint with its projective
shape fixed. It follows from sampling the fixed footprint at `pixel - shift`.
Hit depth is essential for tilted planes; using the surfel center depth would
only be an approximation. Focal lengths use pixels and follow the renderer's
pinhole/fov camera conventions. The width/2 and height/2 factors convert pixel
derivatives to normalized-coordinate derivatives before the per-camera reduction.

Each camera sums signed or absolute image components per surfel. The window
accumulates the 2D magnitudes of these sums and divides once by the number of
visible camera observations. A view counts once when at least one primary ray
reaches a slab containing the surfel before opacity termination. This includes
zero-gradient observations, even when RGB replay produces no record. Invisible
views contribute nothing. Sampling the same camera again adds a new observation.
Batching views together gives the same weighting as separate steps.

The optional `densification_min_observation_fraction` floors the denominator
at that fraction of all sampled views in the window. It leaves the measured
visibility counts unchanged. Split placement independently samples the parent's
beta footprint in its current tangent plane.

Raw diagnostics expose `clone_image_signal_per_camera` as `(N, C, 3)` with zero
third component; `clone_signal_per_camera` remains world-space. Window
`position_sum` uses the selected scoring mode and `position_count` counts
visible views. The boolean `camera_surface_visible` array has shape `(N, C)`.
`clone_signal_record_count_per_camera` still reports replay records.

### Optional absolute pixel gradients

The [default GGX preset](../config/ggx_bounded_relative_default.yaml) enables
the componentwise reduction from [AbsGS](https://arxiv.org/abs/2404.10484).
Its threshold ramps from 0.00004 to 0.00006 between steps 12,000 and 20,000.
Set `densification_absgrad: false` in YAML or pass `--no-densification-absgrad`
to restore signed scoring with the same thresholds. Pass `--densification-absgrad`
to enable it for a single run. Saved runs use the equivalent setting
`densification_abs_gradient`, also accepted in presets.

For each surfel in each view, let `g[p]` be the projected translation gradient
after combining the Monte Carlo draws of pixel `p`. The two scores before
normal downweighting are

```
signed     norm([sum_p g[p].x,      sum_p g[p].y])
absolute   norm([sum_p abs(g[p].x), sum_p abs(g[p].y)])
```

In absolute mode the image diagnostic contains the two nonnegative sums.
AbsGrad always uses the full image score, including for a purely normal
or cancelled world gradient. Only signed scoring honors
`densification_downweight_normal_gradients`, which multiplies the score by
the tangent fraction of the signed world gradient. Adam always receives
signed parameter gradients.

This option requires image-space scoring and grouped camera replay with
cached path tracing, at most three bounces, at most eight adjoint samples
per pixel and no shadow footprint samples. Presets that omit the option
inherit the signed Python default.
The same threshold can select more parents under the absolute rule.

The normalized threshold uses different units from the world-space and earlier
pixel thresholds. Scores use hit depth and the training loss. At fixed field
of view, scaling image dimensions and focal lengths together leaves the
coordinate mapping unchanged. With a mean-normalized image loss, scores
should therefore be approximately resolution independent. Resampling, new
detail, visibility and Monte Carlo noise can still change measured scores.

Raw `clone_image_signal_per_camera` values now use normalized coordinates. The
native module exports `IMAGE_SPACE_DENSIFICATION_COORDINATES = "ndc"`, checked at
training startup so an older pixel-space binary cannot silently use these units.
Already running processes retain their previously loaded module.

For square images of side N, multiply an earlier pixel-space threshold by N/2
to preserve selection. For rectangular images, scale each signed component by
its own axis factor before taking the norm; there is no single conversion factor
for arbitrary vector directions.

Initial threshold calibration (2026-10-28): frozen work_3 plant, workbench and
restaurant_19 checkpoints at 5K/10K, three training cameras,
4 samples plus a 16-sample repeat at 5K. These 500x500 images give an exact
250x conversion of the earlier pixel-space scores. Thresholds matching candidate
counts at the previous world-space threshold 0.0002 were:

| Scene | Earlier pixel threshold range | Normalized threshold range | Suggested initial trial |
| --- | --- | --- | --- |
| Plant | 1.006e-6–1.041e-6 | 0.000252–0.000260 | 0.00025 |
| Workbench | 1.800e-6–1.854e-6 | 0.000450–0.000463 | 0.00045 |
| Restaurant | 1.744e-6–1.777e-6 | 0.000436–0.000444 | 0.00044 |

At 5K/4 samples, matched candidate counts were 674, 2198 and 1701 respectively.
The matched selections overlapped the world-space selections by approximately
87%, 83% and 93%. These are count-matching probes, not training runs or evidence
of improved Chamfer distance. At the time of these probes both configured
thresholds were 0.0002; use both
`densification_grad_abs_min` and `densification_grad_abs_min_final` to select a
constant trial threshold. Historical pixel results remain under
`output/image_clone_threshold_20261028/`.

The normalized native implementation was also rerun at 5K/4 samples. It reproduced
the converted scores within floating-point tolerance and exactly matched those
candidate counts. With the configured normalized threshold 0.0002, the candidate
counts instead become 827 (plant), 4554 (workbench) and 2120 (restaurant), so that
setting is more aggressive than the count-matched values. Converted calibration
and native verification are saved under `output/image_clone_threshold_ndc_20261028/`.

Validation: `python/test/image_footprint_gradient_test.cpp` checks the production
projection against finite differences of translated projective footprints and
invariance to image resizing at fixed field of view.
`python/test/test_image_space_densification.py` checks mode wiring, independent
per-camera norms, native statistics, and isolation from optimizer gradients.

## Independent beta-footprint splitting

With `densification_split_method: beta_footprint`, both child centers independently sample the normalized
rendering kernel `K(u,v) = (1-u*u-v*v)^b` inside the unit disk, where
`b = 4*exp(beta)` matches the renderer. Including the polar area Jacobian gives
`r*r ~ Beta(1, b+1)` and a uniform angle. Each child draws independent uniforms
`U,V` in `[0,1)` and uses:

```text
r = sqrt(1 - (1-U)^(1/(b+1)))
theta = 2*pi*V
child_position = parent_position + su*r*cos(theta)*tu + sv*r*sin(theta)*tv
```

The implementation uses `log1p` and `expm1` for stable inverse-CDF evaluation.
Sampling uses the parent's scales before shrinkage. Large or elongated parents
therefore produce proportionally larger or elongated displacement distributions;
sharper beta kernels concentrate the children closer to the center. Opacity is
constant over each parent's density normalization and does not affect placement.
Both centers stay within the parent footprint and plane, but need not lie on
opposite sides or preserve its center of mass. The gradient selects parents and
does not choose placement direction. Nonfinite beta parameters are ineligible.

Both children still inherit the parent's material, rotation, opacity and beta,
and divide both scales by `densification_split_scale_factor`. One sampled child
updates the retained source row and the other is appended. The size floor,
selection thresholds, new-point budget and optimizer-state migration are unchanged.

Sampling uses the full beta kernel in the tangent plane. Logs and result metadata identify it as
`split_sampling=beta_footprint`. Draws use PyTorch's RNG on the parameter device;
setting its seed reproduces draws for the same ordered candidate set and device.

`python/test/test_beta_split_sampling.py` checks radial CDFs and moments, angular
isotropy, child independence, rotated anisotropic support, scale proportionality,
and inherited properties for splitting and cloning. Training smoke tests verify
sampled positions survive topology updates in both the host and native paths.

## Moment-matched beta splitting

The default split method is `ev_split`. Select it with `densification_split_method: ev_split` in YAML or pass
`--densification-split-method ev_split` on an existing training command.
Use `beta_footprint` for the baseline. Both modes produce two children per split
and use the same gradient score, clone boundary and new-point budget. EV placement
is deterministic. With cloning enabled, EV advances the sampling generator by the
same number of draws per split as the baseline, so matching event histories
and seeds give matching clone draws. The run's `run_config.yaml` records the method.

The EV variant bisects the parent through its center, perpendicular to its
longest tangent axis (local `u` wins a tie). By default, each child fits the opacity mass,
centroid and covariance of the corresponding half. This adapts the half-space
moment constraints to PBdR's compact beta kernel. [Feng et al., §3.4](https://orca.cardiff.ac.uk/id/eprint/174775/1/3680528.3687592.pdf#page=4)

For peak opacity $a$, radii $s_u,s_v$ and exponent $b=4e^\beta$, the in-plane
opacity integral is $M=\pi a s_u s_v/(b+1)$. In unit-disk coordinates, either
axis has variance $c=1/[2(b+2)]$. The centroid coordinate of the positive
half along the split axis is $m=\Gamma(b+2)/[\sqrt{\pi}\,\Gamma(b+5/2)]$.
Its variance along that axis is $c-m^2$. The perpendicular variance is $c$.

For a split along $u$, define $k=\sqrt{1-m^2/c}$. Place the children at
$\mathbf{p}\pm m s_u\mathbf{t}_u$, with radii $(k s_u,s_v)$, peak opacity
$a/(2k)$ and the parent's beta, rotation and material. A split along $v$
exchanges the axes. Each child has mass $M/2$. The two offsets cancel in the
centroid, and their between-child covariance restores the variance removed
from each child's footprint.

The beta exponent determines the shrinkage. `densification_split_scale_factor`
applies only to `beta_footprint`. EV checks the proposed radii against the
configured and renderer minima, and both centers against the optimizer's
position bounds, before allocating the budget. The conservation applies to the
sum of the two in-plane opacity profiles immediately after splitting. Their
overlap and nonlinear compositing can still change individual rays and shadows.

To keep the parent's peak opacity on both children, set
`densification_ev_split_reduce_opacity: false` in YAML or pass
`--no-densification-ev-split-reduce-opacity`. The centers and radii stay the same.
Each child then has peak opacity $a$, so their combined opacity mass increases
to $2kM$. This option has no effect on cloning or `beta_footprint` splitting.

## Optional cloning of small surfels

Cloning is controlled by:

```python
densification_use_cloning: bool = True
densification_clone_scale_fraction: float = 0.01
```

Disabling `densification_use_cloning` preserves the split-only behavior.
CLI equivalents are `--densification-use-cloning`,
`--no-densification-use-cloning`, and `--densification-clone-scale-fraction`.

When enabled, candidates first pass the existing gradient and eligibility rules.
The size boundary is `fraction * scene_extent`, where scene extent is
`1.1 * max distance of training cameras from their mean`. It is calculated even
when scene-scaled position learning rates are disabled. The resolved boundary is
logged and saved in `densification_size_policy.json` for each run.

- `max(su,sv) <= boundary`: keep the source unchanged and sample one clone position
  from its beta footprint in either split mode. The clone retains
  the parent's rotation, scales, opacity, albedo, beta and power. Displacement
  scales with the parent's two radii and stays in its tangent plane; there is no
  shrinkage or opacity redistribution.
- `max(su,sv) > boundary`: use the configured split operation,
  including its minimum child scale safety check. Thin surfels that cannot split
  safely are skipped rather than reclassified as clones.

This follows the size test of
[2DGS cloning](https://github.com/hbb1/2d-gaussian-splatting/blob/main/scene/gaussian_model.py#L330-L342).
Unlike its colocated copies, these clones sample a position to break the initial
overlap. Sampling does not guarantee transport support: clones still need enough
contribution over a camera cycle to pass the existing inactivity rule.
Starting at global iteration 4,000, a clone candidate also needs support from
two distinct cameras in the same densification window. Let `A1` and `A2` be the
largest and second-largest accumulated camera contributions to its footprint
score. The candidate qualifies when `A1 > 0` and `A2 >= 0.30 * A1`. The
decision uses the whole window, including any samples before the start
iteration. A deferred parent continues optimizing and can qualify in the next
window. Large surfels follow the split policy above.

Set `--densification-clone-second-view-ratio` to adjust the fraction or to
zero to disable it. Use `--densification-clone-second-view-start-iteration`
to choose the first eligible decision. In a one-camera dataset, a positive
ratio defers every small-surfel clone once the requirement starts.

The gradient score, pruning rules and total new-point budget apply to both
branches. Clones and splits share that budget; offspring are ordered
clones first for origin labels and parent lineage. New children start with zero
Adam moments, while retained source moments remain intact. A source scheduled
for opacity or area pruning in the same iteration is not cloned.

With fraction 0.01, the work_3 camera extents give boundaries 0.074126 (plant),
0.077580 (workbench), and 0.080558 (restaurant). These are this renderer's physical
scale parameters; 2DGS's Gaussian standard deviations have a different footprint
interpretation.

`python/test/test_optional_cloning.py` covers sampled clones, mixed clone/split
routing, equality at the boundary, the disabled policy, budgets, pruning,
lineage, optimizer-state migration, and short training loops. A controlled native
render also checks that sampled placement can expand coverage enough to cross
the inactivity threshold; this is not a scene-wide quality or survival guarantee.
