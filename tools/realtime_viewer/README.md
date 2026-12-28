# PBdR

The v1 reconstruction workspace launches the existing Python PBdR optimizer,
inspects its current scene, tunes supported hyperparameters, and edits independent
snapshots. The viewport remains the main work area, with a searchable scene tree,
an icon inspector on the right, and a collapsible bottom panel. The viewer opens
with **Run monitor** selected and **Console** available beside it. The console
shows timestamped viewer and renderer messages, with
warnings and errors highlighted. It retains the latest 2,000 lines, including
startup output. Reopen it from **Window → Console**. Styling
follows the approved Figma/SVG palette, proportions and compact controls.

## Build

From the repository root:

```bash
cmake -S tools/realtime_viewer -B build-realtime \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_COMPILER=/usr/bin/clang-22 \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-22 \
  -DAdaptiveCpp_DIR=/usr/local/lib/cmake/AdaptiveCpp

cmake --build build-realtime -j"$(nproc)"
```

Building `PaleRealtimeViewer` configures a Release PBdR build under `pale-training`
in the viewer's build directory and incrementally builds its `pale` target.
The viewer uses that module directory and the build's Python interpreter by default.
Configure from the Python environment used for training or pass
`-DPython3_EXECUTABLE=/path/to/environment/bin/python` to select it explicitly.
The interpreter needs Python development headers for the native module build.

AdaptiveCpp uses `device-temporaries` inside each project's build directory.
Set `TMPDIR` at build time to override the location. Use `--acpp-save-temps`
only if you want to inspect the generated GPU code. Incremental builds work
with or without saved files.

Set `-DPALE_TRAINING_BUILD_DIR=/path/to/training-build` to reuse a build of this
repository already configured with `BUILD_PYBIND=ON`. Clear the option to use the
viewer-owned build. Explicit runtime choices take precedence.

GPU viewport denoising is enabled by default. CMake uses an installed Open Image
Denoise (OIDN) 2.3+ SDK, or downloads the pinned 2.5.1 SDK on x86-64 Linux. For
an offline build, point `OpenImageDenoise_DIR` at the SDK directory containing
`OpenImageDenoiseConfig.cmake`. The bundled training module reuses this SDK.
On a fresh build, `-DREALTIME_VIEWER_OIDN=OFF` disables OIDN for both. Set
`-DPALE_TRAINING_OIDN=ON` explicitly to keep it for training. Without training
OIDN, turn off both denoising switches and select raw snapshots or neither.

The AdaptiveCpp driver must use the same LLVM major version as the plugin it
was built with. Verify this before configuring:

```bash
acpp --help | head
```

For a Clang 22 installation, the output must report `Plugin LLVM version: 22`
and an `--acpp-clang` current value pointing to Clang 22. Compiler selection is
done on the first CMake configure; use a fresh build directory when switching
compiler versions.

By default CMake fetches Dear ImGui if `IMGUI_SOURCE_DIR` is not set. GLFW is found from the system first and fetched only if no system package or `GLFW_SOURCE_DIR` is available.

To use local copies instead:

```bash
cmake -S tools/realtime_viewer -B build-realtime \
  -DIMGUI_SOURCE_DIR=/path/to/imgui \
  -DGLFW_SOURCE_DIR=/path/to/glfw
```

## Inspect an image and save an emitter mask

Drop an `.exr` or `.png` onto PBdR, choose **File → Open image...**, or pass
one image path to `PaleRealtimeViewer`. Use **Image Inspector** and **3D Viewport**
in the top bar to switch editors. **Esc** returns to the scene. The inspector
keeps its image and view while you work in 3D. A running reconstruction continues.

For a sequence, drop an EXR folder, pass it as the single command-line path,
or choose **Open EXR folder...** in the inspector or the **File** menu.
Use **Left** and **Right** or the arrows beside the frame counter to cycle
in filename order (`frame2.exr` precedes `frame10.exr`). Both ends wrap.
The list includes only EXRs directly in the folder, so saved PNG masks stay
out of the sequence. Use the menu for folders that also contain 3D scene
or reconstruction files, since those take priority on drop.

Exposure, mask cutoff and preview mode carry across frames. Zoom and pan
also carry across frames with matching dimensions. Each mask uses the
current frame's source values and filename.

- Scroll over the image or histogram to adjust display exposure by ¼ EV per
  wheel step. **Reset** restores 0 EV (unity gain). The blue line marks display white
  on the source luminance histogram. Both axes use logarithmic scaling.
- **Ctrl+wheel** zooms around the pointer. Drag to pan, double-click to fit,
  or use **1:1** for native size. Hover for the original RGB values and
  coordinates from the top left. At 96 screen pixels per image pixel, the
  source view also shows RGB values inside each cell.
- Drag on the histogram to move the amber threshold or enter a value in
  **Linear Y >=**. **M** toggles the binary preview. **Save mask as PNG...**
  writes a single-channel, full-resolution 8-bit PNG. The suggested name is
  `<image>_mask.png`.

The cutoff starts at half the first image's peak positive luminance. Pixels with finite
`Y = 0.2126 R + 0.7152 G + 0.0722 B` at or above the cutoff are white (255).
All others are black (0). Exposure, zoom and alpha have no effect on the mask.
Non-finite pixels appear magenta in the source view and are excluded from the histogram.

EXRs use the data window and top-level RGB or Y channels, read directly into
linear floats. PNGs show the original 8- or 16-bit RGB codes and use sRGB
decoding for linear measurements. The luminance weights assume Rec. 709 primaries.

## Open a scene

Meshes and surfels share one viewport, camera and light rig. Drop a triangle
PLY onto a surfel scene to add the mesh. Click either kind of geometry in the
viewport, or select an obscured object in the Scene Tree.

Dropping a reconstruction folder loads the cloud first. Choose
**Load paired mesh** to add the matching export when available. Opening a paired glTF
directly shows both. For a standalone glTF, you can add surfels in the
viewport or drop a point cloud onto the mesh.

The viewport shading dropdown applies to the whole scene, including scenes
with only surfels. You can also right-click anywhere in the viewport to
choose one of the three shading modes.

- **Rendered** uses the scene lights and materials. Only the **Primal Render** in this shading mode applies **Appearance → Exposure**.
- **Solid** uses neutral studio lighting that follows the camera.
- **Clay** uses warm matte lighting and screen-space ambient occlusion to
  bring out creases and surface detail.

Solid and Clay skip progressive lighting samples. For PLY meshes, they use
the supplied vertex normals or the normal of each triangle if none were
supplied. **Surface diagnostics** shows base color, roughness, metallic,
shading and geometric normals, and emission for both meshes and surfels.
When a mesh is present, **Mesh diagnostics** also offers UV coordinates,
occlusion, and wireframe.

Click a mesh in the viewport or Scene Tree to outline its visible silhouette
in yellow. In **Selection**, drag the X, Y and Z fields for location, rotation
in degrees and scale, or Ctrl-click a field to type a value. With a mesh
selected outside walk mode, **G**, **R** and **S** choose the move, rotate
and scale handles. Drag a handle to transform the mesh. Rotation and scale
initially pivot around the imported node origin.

Right-click a mesh in the viewport or Scene Tree and choose **Geometry to Origin**
to place its center of volume and pivot at world (0, 0, 0). Rotation and scale
stay unchanged. For open or inconsistently wound meshes the viewer uses the
area-weighted surface center and reports this in **Selection**. The action
affects only the selected instance. The source file and surfels stay in place.

Meshes with an editable material have a **Material** tab. **Show rendered
material** switches from Solid or a diagnostic view to shaded materials.
Instances that share a material share its edits. Mesh transforms and material
overrides stay in memory and leave the source file unchanged.
Right-click a mesh to frame it, inspect its material, clear the selection or
switch shading. Click empty space to deselect. Right-drag pans the view.

Click the eye on the right of a **Scene Tree** row to hide or show a mesh,
the **Surfels** cloud, a named surfel group or a light. The **Geometry** and
**Emitters** eyes control whole categories. Hidden objects stay in the tree
and are excluded from rendering and picking. Hiding a light also removes its
illumination. Visibility changes leave the source files and training run untouched.

Click a beta-surfel light's visible surface or its gold marker to
edit emission and surfel properties. The **Emitters** list also selects lights
that are outside the camera view.

To open the mesh directly, drop a `.glb`, `.gltf` or `mesh/` folder into the
viewport, or use **File → Open mesh file…**.
Choose **File → Open mesh folder…** to select a run, its `mesh/` folder or
a checkpoint folder. Both menu actions and the **Browse** buttons in Scene files
use the native picker through `zenity` on Linux. Press **Ctrl+L** to paste a path.
See [texture discovery and matched captures](../../docs/viewer_gltf.md).

Choose **File → New empty scene** to start with just the viewport grid. Right-click in the viewport to add a surfel, a light or a camera.

Choose **File → Example scenes → Default** for a small editable setup. The free viewport opens on three surfels near the origin. A single area light illuminates the matte clay and glazed teal surfels and casts their shadows onto the ground surfel. The scene camera frames the same view.

Launching the viewer opens **The Clearing** in free orbit with **Path tracing** selected. The scene contains two GGX woodland figures, a floor and two one-sided beta-surfel area lights. Its polished hematite reflects the fox. **File → Example scenes** opens that reflection in close-up, a diffuse color-bleeding scene or a two-cube Cornell box. **File → Example scenes → The Clearing** restores the woodland view and its render settings. Unsaved scene edits are preserved in an editable snapshot. **Space** returns to the free camera centered on the world origin. [Starter scene](../../Assets/Starter/README.md) · [Acceptance renders and timings](../../Assets/PathTracing/README.md)

### Undo and redo scene edits

In the 3D Viewport, press **Ctrl+Z** to undo and **Ctrl+Shift+Z** or **Ctrl+Y**
to redo. The **Edit** menu offers both actions. Choose **Edit → Undo History**
to jump to a specific step. A new edit after undo clears the redo steps.

History covers adding and deleting scene objects, moving and resizing them,
centering a mesh, changing materials, and editing emission or HDR lighting.
A slider or gizmo drag counts as one step, even for a linked emitter cluster.
Navigation, display settings and training updates stay out of scene history.
While typing, the shortcuts apply to the active text field.

PBdR keeps up to 32 steps in memory. Large edits can evict older steps sooner.
Loading another scene, point cloud, mesh file or checkpoint starts a fresh
history. Undoing edits to a reconstruction keeps you in your private snapshot.

## Inspect finite-difference checks

Open **Tests → Surfel finite differences**. Choose **Run all native checks** for all 899 transport directions, the slab-crossing control, the normal-consistency beta check and the volume-to-plane experiment, or **Run selected scene** for a single fixture. Choose **normal_consistency_beta** to check the front and rear surfels independently. **Selected scene rerun options** accepts a direction name or glob, a sample budget, a seed and a step-size multiplier for investigating a discrepancy. The background process uses the viewer build’s Python and `pale.so`. The panel shows the current fixture, batch, log and result directory.

After cancelling an exhaustive run, **Resume full run** reuses its completed groups, including any failed comparisons. From the command line, the same result directory can also be resumed with `test/surfel_fd.py --checkpoint --native-fd --out DIRECTORY` and the same viewer module.

Choose **volume_to_plane** for an additional 22 fixed-membership directions, three joint cloud-compression directions and four 500-step RGB reconstructions. **Plane result** opens the target or any completed reconstruction from the current run.

**View selected scene** opens the test surfels in the free viewport camera. Orbit, pan or zoom to inspect occluders and indirect surfaces. The scene tree also contains the original near-parallel test camera and the named surfels. Surface normals make dark interfaces visible. Clear **Show surface normals** before opening a scene to inspect lighting at its tested scattering order. **Follow running scene** opens each new fixture, including while the panel is closed. Camera movement and viewport edits do not affect the test process. [Suite and failure interpretation](../../python/finite_difference/README.md#surfel-transport-regression-suite)

## Start a reconstruction

Open **Reconstruction → Training setup** or the sliders icon in Properties.
**Optimization config** lists the ordinary scene presets in the repository's
[`config/` folder](../../config). The list refreshes when opened and every five
seconds. Click the refresh icon beside the dropdown to rescan immediately.
Select a config and a dataset. Click **Load dataset** under **Dataset** to
inspect the initial `points.ply`, calibrated cameras and other objects from
`scene.xml` in the viewport. This optional preview does not start a run.
Choose **Reconstruction → Start reconstruction** or click **Start reconstruction**
in Training setup to begin a run. The viewer
passes the preset with `--config`, the selected dataset with `-s`, and a fresh
run directory under **Output root** with `-o`.
Choose **Manual (config.py defaults)** to edit individual launch settings.

### Fit an emitter from masks

Open **Reconstruction → Emitter reconstruction** and choose the dataset folder.
**Initial emitter PLY** defaults to `emitter_surfels.ply` and accepts a relative
filename or an absolute path, including a clustered PLY. Click **Load dataset**
to preview these surfels with just the calibrated cameras from `scene.xml`.
The viewer leaves the original XML untouched.

Click **Start emitter reconstruction** to begin fitting. The fit also needs
linear HDR images in `images/` or `images/exposure_0ev/` and
grayscale PNG masks in `masks/` with matching camera names.

The [emitter preset](../../config/emitter_default.yaml) runs 5,000 Adam updates.
It fits HDR color inside each mask and uses the full silhouette for alpha.
Views with empty masks are skipped because the run uses a camera-only copy of
the scene, which omits occluders and any reference light meshes. Depth
distortion, normal consistency, quadratic MLS and alpha start at iteration 0.
The optimizer updates spectral emission, position, orientation, radii, opacity
and beta. Pruning starts at step 400 and runs every 100 steps. The first
densification check is at step 401, then every 200 steps. Children inherit
their parent's emission, cone angle and group name. The last 1,000 steps
keep the surfel count fixed. These updates only affect lights during an
emitter fit with `optimize_emitter_geometry` enabled.

**Run monitor** shows progress and checkpoints. **Open output folder** takes
you to the run containing `points_final.ply`. To launch the same preset from
the repository's `python/` directory, use the Python environment and native
module built for the viewer.

```bash
PYTHONPATH=../tools/realtime_viewer/cmake-build-release/pale-training \
    python main.py --config ../config/emitter_default.yaml -s /path/to/dataset
```

### Use an emitter reconstruction as fixed lighting

Open **Reconstruction → Training setup**, select the regular scene preset and its
dataset, then enable **Use reconstructed emitters** under **Dataset**. Click
**Choose emitter reconstruction…** and select a run in the same world coordinates
as the scene. You can also paste a run folder or an emitter-only PLY path.
**Load dataset** shows the original scene before the lighting replacement.
Click **Start reconstruction** to see the combined scene in the live preview.

The regular run uses the full scene images. It replaces mesh lights and prior
emitter points with the fitted surfels from `points_final.ply`, falling back to
the latest readable numbered checkpoint. The optimizer keeps their geometry,
opacity and spectral emission fixed. The original dataset and emitter run stay
unchanged. Continuing a scene run uses the lights in its own checkpoint.

The `known_lighting` preset uses the horse rig and its 16 linear training
images as a reference. It pools each training pixel's linear RGB RMS
(`sqrt((R² + G² + B²)/3)`), excluding zero and nonfinite values. Changing
the training views or exposure can change the median and 75th percentile.

- The flux ratio `f` divides total luminance-weighted emitted flux by the
  reference flux of approximately 750. Relative Huber anchor, floor and
  delta scale by `f`. Adam epsilon scales by `f²`. Learning rates stay in
  their original units.
- The median ratio `m` divides the target median by 0.48388723. The
  regularization ratio is the weighted arithmetic mean of `f` and `m`.
  Its square, `((f + m)/2)²` by default, scales alpha, depth distortion,
  normal consistency, intra-slab depth and MLS weights, including viewer edits.
- The P75 ratio `p` divides the target 75th percentile by 0.64691631. The
  densification ratio `d` is the weighted geometric mean of `f` and `p`,
  defaulting to `f^0.55 * p^0.45`. The renderer multiplies the score by
  `1/d²` once and disables per-pixel densification weighting.

| Preset setting | CLI override | Default |
|---|---|---:|
| `densification_flux_weight` | `--densification-flux-weight` | 0.55 |
| `densification_p75_weight` | `--densification-p75-weight` | 0.45 |
| `regularization_flux_weight` | `--regularization-flux-weight` | 0.50 |
| `regularization_median_weight` | `--regularization-median-weight` | 0.50 |

Each pair is normalized independently. Use finite, nonnegative weights
with a positive sum. For example, `55` and `45` give the same blend as
`0.55` and `0.45`. To restore median-only regularization, use
`--regularization-flux-weight 0 --regularization-median-weight 1`.

Mesh lights emit on both sides. For fixed surfels, the flux integral accounts
for opacity, beta, the emission cone and the camera response. It excludes
occlusion. Doubling all lengths quadruples flux at constant radiance, so
use consistent scene units.

The run records these ratios, target statistics and effective weights in
`radiance_scaling.json`. Resuming recomputes them from the fixed lights and
training targets, including for runs created with earlier scaling methods.
Camera extent still controls the separate position learning rate and
surfel size schedules when enabled.

The relative GGX presets start the threshold at `0.00004` and raise it to
`0.00006` between steps 12,000 and 20,000.

The optional `densification_min_observation_fraction` limits the influence
of sporadic gradients on cloning and splitting. At `0.6`, a 200-step window
divides each surfel's accumulated score by at least 120. A surfel with 176
positive steps still uses 176. A strong gradient can qualify even with few
observations. The default of zero restores positive-step averaging.

Choose [the observation floor preset](../../config/ggx_bounded_relative_observation_floor.yaml)
to try the 60% setting. It starts with the desk lamp dataset and the
unmasked GGX settings. Select the same fixed emitter reconstruction when
comparing runs. A low observation count can also mean that a real surface
is outside many camera frames, so check coverage of thin or peripheral
geometry when using this preset.

To try the 60% setting from the repository's `python/` directory, run

```bash
PYTHONPATH=../tools/realtime_viewer/cmake-build-release/pale-training \
    python main.py --config ../config/ggx_bounded_relative_observation_floor.yaml \
    -s /path/to/dataset --emitter-reconstruction-output /path/to/emitter/run
```

### Configure a scene reconstruction

Set GGX training normals and fixed radiance densification in the selected YAML
preset. Manual runs use Python defaults for both settings. Continuing with saved
settings preserves the run's values.

- Under `renderer_settings`, set `ggx_slab_shading_normal: true` to blend normals
  by opacity within each slab during GGX path tracing. Set it to `false` for
  per-surfel normals.
- Set `densification_fixed_radiance: true` at the top level to hold outgoing
  radiance fixed when scoring splits and clones. Camera coverage, slab weights
  and transmission still count. The optimizer keeps the full GGX shading
  gradient. This mode requires `densification_full_position: false`.

The dataset dropdown discovers complete datasets directly beneath
`~/ValeDrive/phd/pbdr/datasets/pbdr_synthetic`. A complete entry has `images/`,
`scene.xml` and `points.ply`; optional ground truth lives alongside them as
`gt.ply`. Use the folder icon beside the dropdown (or **Choose dataset folder...**
in the dropdown) to open the native directory picker. On Linux this uses
`zenity`; press **Ctrl+L** in the picker to paste a dataset path. Custom folders
do not need to be in the dataset library. They use the
same validation and local ground-truth discovery, survive library refreshes, and
are remembered after launching a reconstruction. Selecting a dataset leaves the
current scene and camera unchanged. **Load dataset** saves the previous editing
workspace on disk and frames the starting scene in the viewport. **Open output
folder** is disabled during the dataset preview. **Start reconstruction** creates a new run
for the selected dataset and follows its live scene. The setup panel remembers
the last selected dataset. Explicit scene, point-cloud and render-preset arguments
continue to open the requested content.

For example, from the repository's `python/` directory:

```bash
python main.py --config ../config/lambertian_gi_prb_8x8_seed29.yaml \
  -s ~/ValeDrive/phd/pbdr/datasets/blender/output/teapot_lambertian/gi_init_29 \
  -o lambertian_local/teapot/gi_prb8_seed29
```

Use **Open previous reconstruction...** in the Reconstruction panel or menu to
reopen a saved run. **Open output folder** in the Reconstruction setup sidebar
or menu opens the current run's directory in the system file manager.
**App outputs** lists reconstructions beneath the configured output root,
including nested run folders, newest creation time first. The table shows
dataset, creation time, run folder and available loss/GT histories. Filter
by dataset or folder, or choose a dataset from the dropdown; click headers to
sort. A single click selects a row. Use **Open selected reconstruction**, Enter,
or a double-click to open it; Up/Down moves the selection. **Choose folder** opens
outputs saved elsewhere and lists folders by creation time, newest first. Dates
use local time; `*` marks modification time on filesystems without creation time.
Folder navigation keeps the dialog open. Select the run
folder containing `run_config.yaml`, `scene.xml`, `metrics.csv` and its saved
PLYs (a `points/` folder is also accepted).

Opening restores the latest saved PLY, all available loss and regularizer
history, population/runtime metrics, and recorded Chamfer, accuracy and completion
evaluations from `geometry_metrics.csv`. Logs are restored when retained. Run
monitor selects **Metrics** automatically; **Checkpoints** and `M`/`N` browse the
saved scene history, while `R` reloads the selected run's newest saved PLY and
metrics, preserving the camera. With no run selected, `R` selects the newest
loadable reconstruction under the configured output root (or anchored folder).
Folders without loadable outputs are skipped. The saved scene opens read-only,
and editing creates a private working snapshot. Missing GT metrics
are reported explicitly; opening a run does not recompute them.

### Continue optimizing with an edited YAML

1. Finish or stop any running reconstruction. Choose **Reconstruction → Use
   current run as basis** for a stopped, opened or dropped run. To pick a
   different run, choose **Reconstruction → Select basis run...**, search for
   a dataset such as `dragon`, and click **Use selected run as basis**.
2. **Training setup** shows the run folder and saved iteration. The latest
   saved PLY is selected by default. To use an earlier one, select it in
   **Run monitor → Checkpoints**. Progress logs can extend past the last PLY.
3. Select an **Optimization config** such as [ggx_default.yaml](../../config/ggx_default.yaml).
   **Copy path** copies the exact preset location. Edit and save that file.
   Leave the basis folder's `run_config.yaml` unchanged.
   Set `iterations` to the desired **total**. For
   example, a target of 7,600 from iteration 7,100 adds 500 updates.
4. Click **Continue optimizing** in Training setup or the Reconstruction menu.
   The trainer reads the YAML at launch. Its settings override the saved
   settings, and omitted parameters inherit their checkpoint values. The run
   keeps the original dataset, saved scene, PLY and global iteration even if
   the preset names a different dataset. Training follows the new run's plots.

Completed runs can serve as a basis too. A checkpoint needs a known iteration,
a saved run config and accessible dataset images. Each continuation gets a
fresh folder under **Output root**. The source stays intact. The PLY restores
surfel parameters and the schedules continue from the checkpoint iteration.
Adam moments and RNG state restart.

**Clear basis** returns to the ordinary inspection controls. For an unfinished
run, **Continue with saved settings** ignores the YAML picker. Emitter runs
resume toward the saved target, normally 5,000. Ordinary scene runs use
30,000 as their completion threshold. **Mark as completed** records manual
completion in the run folder. **Reconstruction → Start new reconstruction** starts from the selected
dataset while inspecting a run.

Both CLI training and the viewer discover dataset-local `gt.ply`. Disable
**Evaluate with dataset ground truth** to skip evaluation (CLI:
`--no-dataset-ground-truth`). An explicit `--gt` still overrides discovery.
**Run options** contains output root, library location,
and checkpoint/live-publication cadence. Select the interpreter
and working directory under **Python environment**; the working directory must
contain this repository's updated `main.py`. If needed, set **Native module
directory** to the directory containing the compatible `pale.so`. An empty value
inherits `PYTHONPATH`. The interpreter needs the same dependencies as CLI training.
The viewer-owned build defaults to the interpreter selected at configure time.
With an external training build, the viewer detects an active virtual environment,
a local Conda environment named after the repository (such as
`DifferentiablePointRendering`), a repository `.venv`, or a local Conda environment
named `pale`. The viewer saves explicit environment choices and follows the current
build for defaults. Older preferences pointing to the standard `cmake-build-pybind`
directory migrate to the viewer-owned build when available. **Use detected environment**
restores the defaults for the current viewer build.

**Start reconstruction** creates a fresh `run_<timestamp>_<sequence>` beneath the output
root. Existing runs and source datasets are not overwritten. Each launch saves
its exact argument list and stdout/stderr in a private `.viewer_sessions` sibling
directory. Execution passes arguments directly, including paths with spaces.
Only the process launched by this viewer is controlled; there is no external-run
attachment or process-discovery interface. Closing the viewer terminates its reconstruction and its worker processes.
A failed optimizer opens **Run monitor → Log** with the exit code, error message, and log file path, including failures during argument parsing.
A viewer crash also triggers cleanup. Existing logs and completed checkpoints
remain on disk; closing is not a request to finish another training update.

In manual mode, each new reconstruction inherits **Path tracing** from `python/config.py` by default.
To reproduce the measured order-3 training budget, select **Order 3**
and **Draft** in **Lighting & gradients**. **Override run settings
from config.py** overrides iterations and checkpoint cadence.
Enter a learning rate or loss weight directly under **Hyperparameters** to use it
when starting a new reconstruction. Blank fields use `config.py`.

Expand **Reconstruction → Lighting & gradients** to configure a new run. These choices work
without checking **Override run settings**. **Engine** controls the viewport.
**Progress** shows total iteration time in seconds through the latest recorded iteration.
**Metrics → Iteration rate** shows updates per second for live and saved runs.
Beside the iteration count and the **Iteration rate (it/s)** graph title,
**Avg** shows throughput over the last 1,000 updates or the available shorter
history. Hover over the average to see the update count. **Latest** shows the
single-update rate. The average divides completed updates by elapsed wall
time, including checkpoint and preview overhead. The graph window does not
change this average. With sparse timestamps the window boundary is interpolated.
The CSV keeps its original durations in seconds. Missing or invalid timings
are omitted from the rate chart.

- For direct diffuse illumination, choose **Direct lighting** and **Lambertian**.
  The launcher sets the roughness and metalness learning rates to zero.
- Set **Forward SPP** and **Adjoint SPP** independently for any integrator.
  Each field shows **Python default** at zero. Changing one leaves the other
  alone. The default values and the layer traversal, light sampling and
  roulette settings live in `RendererSettingsConfig` at the top of `python/config.py`.
- For **Path tracing**, choose **Training preset → Order 2** or **Order 3**
  to start at 1 forward and 1 adjoint SPP. Both use one explicit light draw per
  vertex, one sharp-footprint draw, matched scattering depths, no early roulette,
  and target-weighted RGB with both denoising switches on. All three choices stay
  editable. Select **Manual** to edit the depths. On a saved run, check
  **Apply these overrides on Continue** to use the panel settings. Otherwise
  Continue uses the saved settings. The CLI equivalents are `--training-order 2`
  and `--training-order 3`. Explicit sample counts and loss flags take precedence.
- **Adjoint quality** works independently in the training and Engine panels.
  **Draft**, **Preview**, **Balanced** and **Final** select 1, 2, 4 and 8 adjoint
  samples per pixel and match the forward depth. They leave forward SPP, light
  sampling, BSDF and loss unchanged. Use `--adjoint-quality preview` in training
  or `adjoint_quality_preset: preview` in a viewport startup preset. Saved runs
  record the resolved numbers. Use `--adjoint-spp` to set a custom budget.
- All three modes use path replay backpropagation. In **Hybrid lighting** and **Path tracing**,
  **Forward bounces** limits the number of scattering vertices. **Full** differentiates
  all of them. Replay visits the next hit automatically for the final connection.
  To compare adjoint depths, keep the forward depth and sample counts
  fixed and select 1, 2, etc. under **Adjoint bounces**. A shorter adjoint still
  traces the full incident light but omits derivatives at later vertices.
- **RGB objective → Linear** uses the mean half-squared linear RGB error.
  **Asinh** compresses high radiances before taking the difference.
  **Target-weighted** uses fixed weights from the original reference.
  **Huber** uses half-squared error up to **Huber delta** and grows linearly beyond it.
  Set the positive threshold in linear radiance units with --rgb-huber-delta (default 0.1).
  **Relative Huber** is the GGX default. For each pixel multiply the residual by
  $w=a/\sqrt{(T_R^2+T_G^2+T_B^2)/3+f^2}$ before applying Huber.
  **Radiance anchor** $a$ defaults to 0.1 and **Relative floor** $f$ to 0.02.
  Known lighting scales both and the Huber threshold once. Enter values in base units.
  Use --rgb-relative-anchor and --rgb-relative-floor for CLI overrides.
  The `ggx_bounded_relative_default.yaml` preset selects `rgb_relative_huber_tail: sqrt`.
  This keeps the quadratic region and reduces the slope above delta.
  Use `--rgb-relative-huber-tail linear` for standard Huber, also the default when the key is absent.
  Existing highlight weights multiply the resulting loss.
- **Denoise forward** selects the OIDN prediction for the reported RGB loss.
  **Denoise adjoint source** independently selects that prediction for PRB.
  Both default to on. With the first on and the second off, the reported
  loss is denoised and PRB uses the raw residual. Alpha and the raw linear
  metric always use the original render. Viewport OIDN is separate.
- **Save RGB → Both** saves two display PNGs from the same samples, even with
  both denoising switches off. For iteration snapshots, look under
  `renders/<camera>/render/` and `renders/<camera>/render_denoised/`.
  **Save linear EXR → On** also writes float32 `linear_raw/` and, when denoised
  output is selected, `linear_denoised/`. Initial and final images live directly
  under `renders/`. Cameras without a reference have no denoised output.
- **Image interval** sets the number of updates between image snapshots. A blank
  field uses `save_interval`. Zero keeps the initial, first-update and final
  snapshots. The PLY checkpoint interval is independent.

The separate **Densification** section offers **Python defaults**, **Object level**,
and **Scene level** for new reconstructions. The factory profiles share the same defaults except
for the densification interval, which is 200 iterations for Object level and
1,000 for Scene level. In either manual profile, **Delayed refinement**
uses the [camera-based schedule](../../README.md#delayed-densification-refinement)
for split size, pruning and the clone boundary. The GGX YAML preset enables it
by default. The viewer saves edits to each profile as you make them
and restores both profiles and the selected option when reopened. **Reset
profile** restores the selected profile's factory values. **Current run values**
shows the optimizer's recorded densification settings while you edit the profile
for your next run. **Continue with saved settings** uses the checkpoint's
densification settings. **Continue optimizing** applies your selected YAML.

Select **Python defaults**, clear the hyperparameter fields, and turn off the run
settings override to pick up subsequent edits to `config.py`. Dataset, output, GT
evaluation and viewer live publication settings are supplied by the viewer.

The viewport's scene-source dropdown offers these modes:

- **Live training** follows current optimizer parameters, read-only. Publications
  use atomic binary PLY packets at the configured live interval (default 10
  seconds), independently of persistent checkpoints. A single serialization worker
  owns its data and skips publication when busy; it retains only a small window
  of packets. GPU-to-CPU copies still have a cost, so increase the interval for
  larger scenes. Viewport rendering competes with training for GPU resources.
- **Follow saved** follows persistent checkpoints, read-only. The default save
  interval is 100 updates; completed runs also expose `points_final.ply`.
- **Browse checkpoints** opens **Run monitor → Checkpoints**. Drag the checkpoint
  scrubber, select an iteration, or use Previous/Next. **N/M** jump to the saved
  checkpoint nearest the previous/next 1,000-iteration boundary, always moving in
  that direction when possible. The inspected checkpoint stays fixed while
  optimization continues and the list grows. The previous image stays visible until
  the chosen checkpoint has rendered, and browsing preserves the camera. **R**
  returns to current live data.
- The viewport toolbar always shows the displayed surfel iteration, including
  while the Run monitor is on Metrics. During a checkpoint change it shows, for
  example, **Iteration 6000 → 7000 (loading)** until the new image is displayed.
  Hover the label for the displayed, requested and current run iterations.
  During reconstruction, uncheck **Follow live** beside the iteration to hold
  the displayed surfels while navigating. Check it again to load the latest
  live preview. Click **Update to latest** to load and hold the latest saved
  checkpoint. Training and checkpointing continue while the view is held.
- Once a mesh extraction finishes during training, **Load latest mesh** appears
  in the viewport toolbar, **Run monitor → Progress** and **Training setup**.
  It shows the latest completed mesh in **Clay** and hides the surfels.
  Use the eye beside **Surfels** in the **Scene Tree** to overlay them.
  Training continues in the background. **Remove preview mesh** restores the
  previous view and cloud visibility. Load the mesh again for a newer extraction.
- **Save checkpoint** in **Progress** saves the current training point cloud.
  Turn on **Include mesh + GLB** to also extract the mesh and bake a textured
  GLB. The option starts off. GGX exports include base color, roughness, and
  metalness for Blender's Principled BSDF.
- Edit a checkpoint or live preview directly with the selection controls or
  transform gizmos. The first change automatically creates a private snapshot
  under `output/viewer_snapshots`, preserving your camera and selection. The
  original checkpoint stays intact and training continues. You can also choose
  **Edit latest saved snapshot** from the viewport's scene source menu.
- Switching back to a training view saves your changes, including the working
  PLY, added cameras, surfel BSDF, camera spectral response and mesh emitter
  edits. Press **R** to return to live data and choose **Return to edits** to
  restore the private copy. Closing the viewer also saves pending checkpoint
  edits to that copy.

To use edits for another reconstruction, select **Initialize from edited snapshot**
under **Training setup** and launch after the previous process finishes. Outside
a reconstruction the checkbox reads **Initialize from current scene**.
The viewer freezes the input PLY
and scene metadata in `.viewer_seeds`, so subsequent editing cannot change the
new run's initialization. This starts a new optimizer; it does not resume Adam moments.

**Hyperparameters** exposes position, rotation, scale, albedo, opacity and beta
learning rates, plus alpha, depth distortion, normal consistency and intra-slab
depth weights. During a run, edited fields show the value in use alongside the
pending value. **Apply at next iteration** sends the changed fields to the
optimizer, which records the update in `parameter_changes.jsonl`. Live edits
and new-run values are independent. Checkpoint resume restores applicable journal entries.
Learning rates precede existing scene/schedule scaling. The current backend keeps
emitter power learning rates at zero; this UI preserves that behavior. Editable
emitter changes can seed a new run.

**Run monitor → Progress** shows training/viewed/saved iterations, objective history,
update time with iterations per second, a larger objective plot,
the output directory and log, and **Pause**, **Continue**, **Stop**, and **Save
checkpoint** actions. **Stop** requests exit at the next iteration boundary so
AdaptiveCpp can persist its kernel cache index. It keeps the displayed scene and
existing checkpoints and skips final saving and export. The stopping dialog stays
open until the optimizer exits. **Force shutdown** terminates the optimizer and
its mesh/glTF workers and can require kernel recompilation on the next run.
Closing the viewer during reconstruction opens the same dialog and closes the
window when the optimizer exits. Normal completion performs the configured
mesh/glTF export. The objective graph plots the selected RGB loss on the left
axis and total loss on the right.
**Metrics** retains the full history, with an optional rolling iteration window.
Loss, distance, and gradient plots use a linear vertical scale by default. Enable
**Log vertical scale** to switch them to a logarithmic scale.
The first weighted loss plot shows depth on the left axis and normal consistency
on the right. Under **Geometry / density / runtime**, the plot beside
**Primitive population** shows MLS on the left axis and alpha on the right.
Runs without MLS show alpha alone. Each axis scales independently.
**Cumulative pruning** sits below **Primitive population**.
GT Chamfer distance, accuracy and completion
appear after mesh evaluations, at the cadence set by `mesh_extraction_interval`
in `config.py`; these describe the evaluated mesh, not every live update.
Beside **Select control run**, **Open last mesh folder** opens the most recently
modified checkpoint or final mesh folder for the displayed run. You can inspect
`extraction.log` there even if extraction failed.
Hover any metrics plot to inspect the nearest recorded iteration and each
curve's original value, including values on separate Y axes or a logarithmic
scale. A vertical guide and point markers identify the inspected samples.
**Cumulative pruning** sums area, opacity and transport removals from the start
of the run; a rolling window crops the visible iterations without resetting
those totals.
During startup, the Run monitor shows the current operation and elapsed time,
including the initial forward render and the first optimizer step. For longer
waits, the viewer appends updates to the session's `training.log` after two
seconds and every five seconds thereafter. Later optimizer updates identify the
last reported iteration. **Log** interprets tqdm carriage returns/terminal line updates. Drag to select
text and use Ctrl+C, or use **Copy log**. A selection stays stable while new output
arrives; clearing it resumes display updates.

Dataset selection remains available while stopping. After launch, **Start
reconstruction** becomes **Reconstructing...** with a spinner and remains disabled.
It shows **Paused**, **Stopping...** or **Finalizing...** during those stages, then
returns to **Start reconstruction** after the process exits. Use the **Stop**
button in Training setup or **Reconstruction → Stop reconstruction** while the
run is active, including during finalization. Starting another reconstruction
requires a new click after the current process exits. Editing never sends a pause command. No command forcibly kills an
unrelated process.

## Open the viewer

Rendering and diagnostic kernel compilation run on a worker while the main
thread continues drawing the full workspace and processing input. Logs, metrics,
training commands and dataset selection stay usable during kernel compilation.
The viewport keeps its last image and overlays. Inspector controls stay interactive during
Path tracing and Hybrid lighting previews, including denoising. Surfel and light drags
update the editor immediately and rebuild the render scene once the gesture ends.
The viewer discards any batch superseded by an edit and starts a fresh preview.
During scene loads and diagnostic work, inspector panels can retain their last layout and
apply clicks and scrolling when the worker hands the scene back.
Reconstruction controls and logs remain interactive throughout. Scene replacement also runs in
the background. OpenGL presentation remains on the main thread. Closing stops the owned training
process before waiting for in-flight preview work to release its resources.

Preview exceptions retain the last good image and retry up to three times with
backoff. Repeated failures leave a stable notice with **Retry preview** and
**Copy error**. After a short delay, the viewport shows a spinner, the active
operation and elapsed time, including before the first image arrives. The first
preview and longer renders also explain that compiling kernels for the selected
GPU or CPU can take a few minutes on first use. After two
seconds the viewer also logs the stage, then reports every five seconds and
records when the work finishes or fails. Records are written beneath
`output/viewer_diagnostics/preview_*.jsonl`. A persistent renderer worker avoids
creating a new OS thread and device thread-local state for every preview.
A GPU call that never returns still requires process/context recovery; the UI
can report that condition but cannot safely cancel an in-process device call.

**Reconstruction → Export mesh** opens the **Export mesh** tab beside
**Training setup** in the Reconstruction inspector. Click **Extract mesh** to
run the TSDF script on the currently inspected PLY. Textured glTF (`.glb`)
is optional and off by default. Enabling it
reveals texture size, UV partitions/threads, lights/cameras and scene-unit
settings. Export freezes its inputs and leaves the viewport on its point cloud.
**Open output folder** opens the export's `mesh/` directory in the system file
manager once that directory exists.
Choose **View extracted mesh** after a textured export to inspect the result.

When a reconstruction finishes, click **Load final mesh** in **Run monitor →
Progress** or **Training setup**. The viewer keeps your camera and shows the
mesh in **Clay**, with its companion cloud hidden in the **Scene Tree**. The button loads
`mesh/reconstruction.glb` or `mesh/reconstruction.gltf` and falls back to
`mesh/fuse_post.ply` if the textured export is missing. It stays disabled
when there is no final export.
See [mesh extraction settings](../../python/MESH_EXTRACTION.md).

Startup logs identify the window backend. Shutdown logs distinguish Escape from
a window-system close request; the latter can also indicate a lost display
connection. An informational AdaptiveCpp JIT warning alone is not an error.

```bash
./build-realtime/PaleRealtimeViewer --assets Assets --pointcloud points.ply --scene cbox.xml
```

For a saved figure, launch `PaleRealtimeViewer --render-preset /path/to/viewer.yaml`.
Add `--render-png /path/to/frame.png` to capture the first scene camera without a window.
The preset resolves `scene`, `pointcloud` and optional `blender_agx_lut` paths relative
to the YAML file. Set `scene_camera: true` to open the calibrated view. The AgX option
uses Blender 5.3's `AgX_Base_sRGB.cube`, the base look and the sRGB display.
The preset's `exposure` is a linear multiplier before the view transform. Both
viewers show exposure in stops (EV). A preset value of 1 gives 0 EV, 2 gives
+1 EV and 0.5 gives −1 EV. Under **Display → Appearance**,
**Surfel anti-aliasing** sets the same sampling grid for depth ordering and slab
compositing. In a preset, `aa_grid: 4` averages 16 perspective rays per pixel in
linear light. Use `aa_grid: 2` for four rays or `aa_grid: 1` for one. Unknown preset keys are rejected.

For known synthetic lighting, use `--mesh-emitters` in the Blender dataset
generator, then open the dataset as usual. The scene references triangle PLY
files in `emitters/`. An area emitter with `rgb name="radiance"` supplies
linear RGB per emitting side. The Blender exporter sets `two_sided` and
preserves `visible_camera`. Older scenes with an explicit `power` keep their
total-flux convention. In path tracing and hybrid replay, fixed meshes
contribute visible emission, direct illumination, secondary hits and shadows.
Surfel geometry, material and visibility receive derivatives. Mesh vertices
and radiance have no optimizer parameters, even with emitter optimization
enabled. Training runs copy the generated meshes beside the saved scene XML.
Checkpoint resume uses that copy unless you override it with `--scene`.
Training images and unrelated assets still need to be accessible.

**Scene Tree** groups geometry, emitters and cameras. Search by name and click
a row to select it. Expand **Surfels** or search by index (for example, **Surfel 2**)
to select an individual point. With **Show gizmos** enabled, selecting a surfel
or a single-surfel group outlines its footprint in yellow in the viewport.
Right-click a named surfel group, mesh, emitter or camera
and choose **Delete** to remove it from the editable scene. The **Surfels** row
deletes every surfel in the cloud, including surfel emitters. Right-click a
category heading to delete its entire contents, including items outside the current search. Deleting the active
camera returns the viewport to free orbit at the same pose. By default, selecting a
camera shows its matching ground truth EXR beside the render when available.
Turn off **Camera → Ground truth comparison** to keep the render full width as you switch cameras.
The tree lists each linked emitter cluster once, followed by up to 256 individual
surfel lights and the selected light if it falls outside that list.

### Edit an emitter cluster

Select the cluster under **Emitters**, click its gold marker, or pick any
member in the viewport. **Selection** shows the name and number of linked
surfels. Moving **Brightness** from 100 to 120 adds 20 to every member's peak
amplitude while keeping its color. Amplitude channels, emission cone, area
normalization and material edits also apply to the cluster.

The picked member anchors moves and rotations. Changing ellipse radii scales
each member's footprint proportionally. Use **Cluster transform** for a
uniform scale that changes both the footprints and the distances between them.
Right-click the named cluster to delete the whole cluster. **Delete selected
surfel** removes only the picked member.

The viewer reads and saves PLY ranges written as
`comment group <first> <count> <name>`. Indices start at zero. A range of two
or more emitters links them automatically. Mixed geometry groups and ungrouped
lights keep their individual controls. The emitter sampler groups by connected
mesh component by default. To divide a bulb into four spatial clusters, run
the following from the project root.

```bash
python python/dataset_utils/sample_emitter_surfels.py --dataset-path /path/to/dataset \
    --clusters 4 --output /path/to/dataset/emitter_clusters.ply
```

The viewport reads the lighting integrator, path settings and surfel shading
model from the saved run config for live reconstructions, saved runs and dropped
checkpoints. Older configurations that omit these fields use direct lighting
and Lambertian reflection.

The Properties rail opens six tabs.

- **Selection** contains the selected object’s geometry, material or emission. Enable **Emits light** on a surfel to select it in the **Emitters** tree. **Brightness** multiplies its three spectral amplitudes by a common factor. **Normalize by area** keeps integrated output constant during ellipse resizing. With the toggle off, the radiance amplitudes stay fixed.
- **Engine → Render quality → Integrator** offers **Direct lighting**, **Path tracing**, and **Hybrid lighting**. Hybrid composites every visible camera layer up to the traversal limit. It weights each surfel’s direct light, emission and bounced light by its coverage and the transmission through earlier layers. Reflected objects and diffuse color bleeding can still look noisy at one sample per pixel.
- To compare highlights in **Primal Render**, select **Path tracing** and set **Surfel BSDF** to **GGX**. Toggle **Opacity-blended GGX normals** under **Engine → Render quality**. Off uses each surfel’s normal. On uses the normalized, opacity-weighted average of the shading normals in each slab. Each change restarts sampling at the current camera pose. Orbit exports follow the toggle.
- The viewport toggle is independent of the [training preset](#start-a-reconstruction). Reopening a reconstruction restores its training mode in the viewer.
- Both path modes support [quality presets](#path-tracing-and-hybrid-quality) and [surfel traversal limits](#surfel-traversal-limits). In **Hybrid lighting**, **Continuation samples per pixel** sets the path budget. **Direct samples per light** defaults to four per emitter for each group of up to four continuation samples. A bounce limit of **2** captures the first reflected object and the first diffuse color bleed.
- **Reconstruction** contains **Training setup** for scene fitting, **Emitters** for mask-based emitter fitting and **Export mesh** for TSDF and optional textured glTF export.
- **View** groups the display mode, diagnostic view options, screenshot capture, appearance and navigation help.
- **Camera → Render 360° orbit** exports an MP4. With Path tracing or Hybrid lighting, choose **Use viewport settings**, **Draft**, **Preview**, **Balanced**, or **Final** under **Quality preset**. Enable **Denoise video (GPU)** to filter each frame before compositing. Exports default to viewport quality with video denoising off.
- **Files** provides scene and snapshot loading.

Open renderer profiling from **Window → Profiling** or **Engine → Scene statistics & profiling**.

Controls:

- Default camera source: viewport camera only
- Viewport camera convention: world `Z` is up; camera local forward remains `-Z`
- `Camera source`: switch between the orbit viewport camera and one selected `scene.xml` camera
- Left-drag over the rendered image to orbit around the pivot. Horizontal motion rotates around world `Z`, and vertical motion tilts around the camera's right axis and can pass through vertical.
- Click a gold light marker: select a mesh area light or emissive surfel and open/scroll to its editing controls. Markers remain visible through geometry, show names on hover, and highlight the selection. Dragging a marker does not orbit or select a surfel.
- For a selected emitter surfel, **Emission cone** sets the full angle around its normal. The default 180° covers the front hemisphere, and 0° turns emission off. Narrowing the cone preserves on-axis radiance. The setting is saved in PLY as `emission_cone_deg`.
- Selected mesh lights support move/rotate/scale; selected surfels support move, rotate and tangent-axis scale in editable snapshots, in both viewport and scene camera views. The viewport's left tool rail chooses select/move/rotate/scale.
- Left-click the rendered image to select the surfel under the pointer. When **Show gizmos** is on, a yellow outline follows its footprint, including in the scene camera view and when the individual transform handles are hidden. Very small surfels appear as a small yellow ring.
- Right-click in the viewport for **Add surfel**, **Add light**, **Deselect surfel**, **Delete selected surfel**, **Add camera at origin**, **Add camera from viewport** or **View through active camera**. **Add surfel** places a Z-up surfel on the clicked surface or the orbit focus plane in empty space. **Delete** removes the selected surfel while the viewport is focused.
- **Add light** creates and selects a white emissive surfel at world position `(0, 0, 2)` with a world −Z normal, beta `-100`, radii `(0.2, 0.2)`, and emission brightness `100`. Both **Add light** and **Add surfel** set opacity to `1`.
- **Space** switches to the free camera and centers its orbit on world origin.
- The **Gizmos** checkbox shows or hides all gizmos. Open the arrow beside it and select **Camera gizmos** to display selectable camera frustums. New cameras inherit the displayed orientation and projection. The origin command places the lens at world origin, and the viewport command copies the displayed position as well. Edited snapshots retain both camera types. Click an outline to select that camera, then choose **View through active camera** to look through it.
- The ground grid starts enabled. Toggle **Ground grid** in the same menu.
- The viewport docking tab bar starts hidden; its docking menu can reveal it
- Right-drag or middle-drag: pan target
- Mouse wheel in the orbit view: zoom the camera
- Calibrated scene-camera images are centered with their aspect ratio preserved. Wheel zooms the displayed image around the pointer; right/middle-drag pans it without changing camera calibration. **Fit camera image** restores the fitted view. Left-drag switches to orbit navigation.
- **Camera → Ground truth comparison** shows the render or diagnostic on the left and the matching EXR on the right. Scroll over the EXR or its histogram to change exposure by ¼ EV per step. The rendered image follows the EXR. **Solid**, **Clay** and all diagnostic views stay at 0 EV. **Ctrl+wheel** zooms both panes around the pointer. Drag the EXR to pan both panes and double-click it to fit. Scrolling over the render still zooms both panes.
- **Camera → Ground truth EXR** and **Appearance → Exposure** share one setting across cameras. **Reset** returns it to 0 EV. Switching back to **Rendered** uses the current EXR exposure. Source pixel values and binary masks are independent of exposure. Mask settings carry across cameras in the same image folder. The standalone Image Inspector keeps its own settings.
- The viewer looks for `<camera>.exr` in `images/exposure_0ev/` and then `images/` using the saved run's dataset path when available. It reads linear samples at the camera's native dimensions and ignores PNG previews. If no matching EXR can be loaded, the render stays full width. Hover over **Ground truth comparison** for the reason.
- `Space`: center the free viewport camera on world origin
- `\`: enter walk navigation from the current viewport or selected scene camera
- In walk mode: mouse look, `W/A/S/D` move, `Q/E` down/up, `Shift` faster, `Alt` slower, wheel adjusts speed
- `Enter`, left-click, or `\`: finish walking and keep the view; `Escape` or right-click: cancel and restore the previous view
- Walk navigation has no gravity or collision detection; losing window focus cancels it
- Debug-view shortcuts (`1`–`0`, `+`/`-`) and point-cloud shortcuts (`R`, `F`, `L`, `N`, `M`, arrows) remain available while walking
- Walk movement uses the latest input state after each render; released keys are not replayed across later frames. Short exit and viewer-shortcut taps still register.
- At the bottom left of the viewport, **Auto preview** refreshes after camera or control changes. Click the adjacent **Refresh preview** icon to request a new frame at any time.
- `Save screenshot (PNG)`: save the currently displayed render with transparent background
- `Median depth settings`: adjust the accumulated-opacity threshold from 0.001 to 0.999 (default 0.5). `Retain last accepted depth` keeps the last surface hit when the threshold is never reached (default on). Empty rays still produce zero depth; the existing traversal-limit fallback is unchanged. Both controls request a fresh render, including depth-derived diagnostics.
- **Add surfel** in the inspector creates a Z-up surfel with opacity `1` at the current viewport focus and selects it for editing.
- Drop a surfel PLY onto the viewport to replace the displayed point cloud, including after pressing `R`. Dropping geometry switches the viewport to editable **Scene files**. An active optimizer continues running.
- Drop a training run to load `points_final.ply` or its latest numbered checkpoint and open **Run monitor → Metrics**. Drop the `points` folder to go straight to the latest numbered checkpoint. The graphs read loss and regularizer history from that run’s `metrics.csv` and geometry evaluations from `geometry_metrics.csv` when available. New rows appear as they are written. A parent folder such as `output/pbdr_blade` selects the run with the most recently updated `metrics.csv`, and checkpoint navigation stays in that run.
- `R` chooses rotation when a mesh is selected outside walk mode. Otherwise it loads the selected run's latest scene (live while its owned optimizer is active, newest saved PLY otherwise). With no selected run, it opens the newest loadable reconstruction beneath the configured output root or anchored folder, including its plots.
- `N` / `M`: jump to the saved checkpoint nearest the previous/next 1,000-iteration boundary
- `F`: jump to the earliest saved checkpoint in the selected reconstruction or active optimization folder. If a preview is rendering, the jump runs as soon as the viewer can switch scenes. During training, the view stays on that checkpoint until you resume following with `R`.
- `L`: load the last `iter_*_points.ply` in the active optimization `points` folder
- Left/right arrows: step through snapshots in the active optimization run
- Up/down arrows with a scene camera selected: next/previous scene camera, wrapping at either end; hold to keep cycling once per frame
- Up/down arrows with the viewport camera selected: next/previous optimization snapshot

Snapshot navigation refreshes only the active run's `points` folder, including
new snapshots written during training. After dropping a folder, `R`, `F`, `L`,
`N`/`M`, and snapshot arrows stay in the selected run even if another run starts.
Up/down retain their scene-camera behavior when a scene camera is selected.
An empty dropped folder stays anchored: press `R` or `F` after checkpoints appear.
In **Scene files**, **Reset to OptimizationOutput** clears the anchor and performs
the original global latest-run search. Loading another point-cloud PLY also clears
the folder anchor. Without an anchor, `R` opens the newest usable full
reconstruction from the configured output root. **Load latest run PLY** retains
the standalone PLY search.

With a run open and a folder dropped, **R** refreshes that folder's latest
checkpoint and **N/M** browse its snapshots. The scene-source dropdown and the
Checkpoints panel can still return you to the open run. After dropping a single
surfel PLY, **R** returns to the open run's latest scene.

### Training workflow checks

```bash
python3 -m unittest discover -s test -p test_viewer_training_session.py -v
clang++-22 -std=c++20 -O2 -pthread -I. test/test_viewer_training_process.cpp \
  -o /tmp/pale_training_process_test
/tmp/pale_training_process_test
cmake --build build-realtime --target PaleViewerTrainingIntegration -j4
./build-realtime/PaleViewerTrainingIntegration "$PWD"
cmake --build build-realtime --target PaleViewerReconstructionLibrary -j4
./build-realtime/PaleViewerReconstructionLibrary
# Optional: render production UI components with Mesa EGL, no display required.
cmake --build build-realtime --target PaleViewerWorkspacePreview -j4
./build-realtime/PaleViewerWorkspacePreview "$PWD" /tmp/workspace.png selection 1440 900
```

The integration check launches a lightweight Python worker using the production
session bridge, loads its PLY through the native scene loader, exercises tuning
and pause/stop acknowledgments, and draws both ImGui panels without a display or
GPU. It does not validate optimization convergence or GPU throughput.

The opt-in `test/test_viewer_training_optimizer.py` runs both native and host
optimizer paths on a 4×4, two-surfel scene. It verifies a paused-start handshake,
tuning a participating loss term, resuming, and publishing the final checkpoint
and live scene. Run it with `PALE_RUN_TRAINING_SMOKE=1` in a configured training
environment with the built `pale` module on `PYTHONPATH`.

### Background compositing

**Primal Render** composites the selected raw or denoised linear RGB as `C + (1-A)*B`,
then applies display encoding. `C` already contains surfel attenuation; it is
never multiplied by coverage again. Both viewport and scene cameras display an
opaque composited texture, preventing a second blend in ImGui. Background/grid
colors are display-referred UI colors, decoded for composition and kept stable
when changing scene exposure.

**Force opacity = 1** hides the background behind contributing rays without
changing primal RGB or geometry. Over black with the grid off, toggling it has
no effect on rendered RGB. The primal is captured before any backward pass
reuses its framebuffer. Display settings do not affect training loss.

### Ground grid

The editor projects an antialiased ground grid at world Z = 0 for both orbit and calibrated cameras. The center-ray surface depth lets the guides appear on a floor at Z = 0 and lets geometry above it occlude them. Camera projection, image dimensions and scene extent determine the grid cache. Toggling the grid recomposites the displayed image. PNG and video exports use clean renderer output.

### Transparent screenshots

Click **Save screenshot (PNG)** in **Display**. Images are saved to
`output/screenshots/viewport_<timestamp>_<sequence>.png` under the repository
root; the full saved path appears below the button. Each capture gets a new name.

The PNG uses the last displayed render's native resolution, RGB/exposure, and
rendered surface alpha, including partial opacity at footprint edges. **Primal Render**
screenshots convert premultiplied linear RGB to straight alpha before encoding,
so coverage is not baked into RGB twice. As with any 8-bit transparent PNG,
straight HDR colors may clip; use raw EXRs for exact radiance. A viewer that
blends PNGs in encoded rather than linear space can still display them differently. It excludes
the gray viewport background, grid, gizmos, and UI. **Force opacity = 1** affects
the viewport display only and is ignored for screenshots. Diagnostic views save
their selected colors with the rendered surface alpha. If **Auto preview** is off,
click **Refresh preview** first to capture recent camera or scene edits.

### Responsive navigation

Under **View → Interaction preview**, clear **Fast preview for viewport camera
edits** to keep full render quality while moving the camera. Camera and emitter
fast previews are on by default. Surfel fast preview is off by default.

Fast preview temporarily limits viewport rendering to two splat events.
It preserves **Share layer direct light**, which defaults to off and applies
only to the direct and hybrid camera gather. After 180 ms without input, the viewer
renders at the configured quality. Hover the viewport footer for preview timing.

Depth and normal views skip primal lighting samples during navigation and
while stationary. When movement stops, the viewer restores the full surfel
layer limit. RGB loss profiling pauses in these views. Switch back to
**Primal Render** to resume sampling with your existing settings.

### Path tracing and hybrid quality

Choose a preset under **Engine → Render quality → Quality preset**.
Both integrators default to **Draft** unless the scene specifies other settings.
The starter scene selects **Draft** on launch and after **File → Example scenes → The Clearing**.
**Preview** keeps the former eight-sample Draft settings.
Each integrator remembers its settings when you switch. The selector shows **Custom**
when the sampling settings differ from every preset.

In **Hybrid lighting**, opaque GGX surfels at or above the default optimization
roughness floor of **0.12** use the camera’s direct-light gather. Sharper GGX
highlights and transmitting materials use path sampling for lamp connections.
Both use deterministic camera weights. Each continuation sample traces from
every contributing camera hit, so overlapping layers increase render time.

| Preset | Samples per pixel (path / hybrid) | Max path bounces | Roulette from bounce | Light samples per hit | Direct samples per light (hybrid) |
|---|---:|---:|---:|---:|---:|
| Draft | 1 / 1 | 2 | 1 | 2 | 4 |
| Preview | 8 / 8 | 4 | 2 | 2 | 4 |
| Balanced | 32 / 24 | 6 | 3 | 2 | 8 |
| Final | 128 / 96 | 8 | 4 | 4 | 16 |

A scene YAML can set `quality_preset` to `draft`, `preview`, `balanced`, or `final`.
Explicit numeric settings in the same file override the preset.

### GPU viewport denoising

Select **Path tracing** or **Hybrid lighting** under **Engine → Render quality → Integrator**. In **Primal Render**,
**Viewport denoise (GPU)** filters the accumulated linear HDR image using surfel
and mesh albedo and normal guides. By default, the first stationary sample is
denoised. Adjust **Denoise start sample** to change that threshold.
The final sample count always gets a filter pass, even below the threshold.
Navigation uses the raw fast preview. Once the view settles, the inspector
shows the active backend, filtered sample count and filter time.

Toggle the checkbox to compare the denoised image with its raw input at the
same exposure. Screenshots use the displayed image and preserve the original
coverage alpha. Pixels fully covered by a front-facing emitter retain its raw
radiance, with coverage-weighted blending at the silhouette. Viewport denoising
does not affect training snapshots or reconstruction losses.
Presets accept `viewport_denoise` and `denoise_start_sample`.

OIDN uses the renderer's NVIDIA GPU through CUDA or a supported AMD GPU through
HIP. On AMD, use a HIP-enabled AdaptiveCpp installation. On a system with multiple
backends, launch with `ACPP_VISIBILITY_MASK=hip` to select HIP. OIDN 2.5.1 supports
RDNA 2, 3, 3.5 and 4 and requires Radeon Software for Linux 25.30.1 or newer.
The viewer reports an unavailable backend in the inspector and continues progressive raw rendering.
[OIDN hardware and driver requirements](https://github.com/RenderKit/oidn/blob/v2.5.1/README.md#system-requirements)

For a denoised headless PNG, pass `--denoise` explicitly. Omit it for a raw
capture using the same preset and seed.

```bash
build-realtime/PaleRealtimeViewer --render-preset Assets/PathTracing/CornellBox/viewer.yaml \
  --render-png /tmp/cornell-denoised.png --denoise
```

Run the same GPU image checks on CUDA or HIP from the repository root.

```bash
PALE_DENOISE_VIEWER="$PWD/build-realtime/PaleRealtimeViewer" \
  python -m unittest -v python.test.test_viewport_gpu_denoise
```

### Surfel traversal limits

Use **Engine → Surfel traversal** to change the current render. Increasing these
limits can slow down scenes with many overlapping, partially transparent discs.

| Control | Viewer and training defaults | Inspection | Range | Training flag |
|---|---:|---:|---:|---|
| Surfel layers per ray | 16 | 40 | 1–64 | `--max-splat-events-per-ray` |
| Max local surfel hits | 20 | 32 | 1–32 | `--max-local-surfel-hits` |

To size the native buffers for the defaults, configure the viewer with
`-DPALE_DEFAULT_SURFEL_BUFFERS_ONLY=ON` and rebuild. This caps both the
viewer and its bundled training module at 16 layers and 20 local hits.
When using a separate `PALE_TRAINING_BUILD_DIR`, configure that build with
the same option. Set the option to `OFF` and rebuild to restore the full
ranges in the table.

The viewer limits loaded settings and **Inspection limits** to the compiled
capacities. Inspection enables look-ahead for the current view. Saved runs
stay unchanged. Training rejects settings above its compiled limits.

The first limit counts layers visited along a ray segment. The second counts
surfels blended together in a layer, including the first hit. Leave **Point hit
batch look-ahead** on so a layer can span multiple batches. The batch size
controls the work per query and can stay at 8. For fast previews the smaller of
**Moving surfel layers** and **Surfel layers per ray** applies. To inspect a
close-up while moving the camera, raise both or disable the camera preview under
**Interaction preview**.

Enable profiling counters and inspect **Profiling → Forward gather work** for
the current camera. **Max-splat terminations** counts camera rays stopped by the
layer budget. **Layers at hit limit** counts layers that filled the local hit
budget. A full layer may fit exactly. Compare against a larger limit at the
same viewpoint to see if the image changes.

For training, use **Setup → Surfel traversal**. Zero inherits the selected
configuration. With **Continue with saved settings**, enable **Apply traversal
overrides on Continue** to override the saved run. **Continue optimizing**
reads traversal settings from your YAML. Training and live preview controls
are independent.

### Slab distance modes

Under **Surfel traversal → Slab distance**, select:

- **Along surface normal**: use the anchor-normal distance
  `abs(dot(x_i - x_anchor, n_anchor)) <= h`. The candidate ray interval expands
  to `h / max(abs(dot(n_anchor, ray_direction)), local_layer_min_view_cosine)`
  at grazing angles. **Minimum view cosine** defaults to `0.05` (up to `20h`).
  Set it to `0.5` for at most `2h` or `1` for a fixed distance.
- **Symmetric along ray** (default for the viewer and training): use the fixed interval
  `[t_anchor - h, t_anchor + h]`, where `h` is the **Ray depth half-width**.
  The interval is clipped to the active ray; because the anchor is its first
  hit, the portion before the anchor normally contains no additional hits.

Only the distance test changes. Both modes retain the normal-alignment filter,
hit/member limits, order-averaged blending, transmission, and lighting rules.
The selected mode is shared by camera rendering, adjoint traversal, and slab
diagnostics. Changing it requests a new render, including when auto-render is
disabled.

Python renderer settings expose the same choice as
`local_layer_depth_mode="normal_distance"` or `"symmetric_ray_depth"`.
For GGX path tracing, toggle **Opacity-blended GGX normals** to compare
shading with the same membership. The first hit's geometric normal determines
the interval before blending. **Local layer normal cosine** separately filters
members by their agreement with that normal.
The existing point-to-plane intra-slab regularizer remains the training loss;
the mean ray-depth alternative is a diagnostic preview only.

### Diagnostic shortcuts

The viewport and **View → Display** list the same 21 numbered views. Selecting
one returns shading to **Rendered**. Press **1–9** to select the corresponding
view or **0** for view **10**.
Use **+** and **-** to cycle through all 21 in order.

| Section | Views in order |
|---|---|
| At the top | **1** Primal Render · **2** Median depth · **3** Median depth normal · **4** Adjoint transport (signed) |
| Geometry | **5** Surface normals · **6** Mean depth · **7** Mean depth normal · **8** Surface overlap |
| Surfel scores | **9** Transport contribution score · **10** Position primitive score |
| Losses | **11** Target RGB loss · **12** Depth distortion · **13** Intra-slab depth (plane distance) · **14** Intra-slab depth (mean ray depth) · **15** Terminal transmittance loss · **16** Normal consistency loss |
| Surfel properties | **17** Surfel density · **18** Primitive age · **19** Densification split origin |
| Depth comparison | **20** Front depth (35% / 65%) |
| Local surface fit | **21** Quadratic MLS loss |

Press **-** twice from Primal Render to inspect **Front depth (35% / 65%)**.
It shows the camera depth where accumulated opacity first reaches 35%.
Rays below 65% total opacity are black, including rays cut short by the hit
budget. The median slider, last-hit retention and slab fitting have no effect
on this image. Press **2** to compare against the ordinary median depth.
Both views use the same colormap selection and rescale to their own valid depths.

Viewing this map leaves mesh export and training unchanged. New runs using
the [GGX preset](../../config/ggx_default.yaml) automatically fuse front depth
and export learned normals. The training normal loss still uses median depth.
The manual mesh export panel starts with **Median depth**. To match the GGX
preset, choose **TSDF settings → Depth source → Front depth (35% / 65%)**
and **Vertex normals → Learned surfels**. **From run** uses the saved normal
setting. See [mesh extraction](../../python/MESH_EXTRACTION.md#ggx-surface-options)
for a comparison of both depths on one fit.

Shortcuts remain active while rendering or orbiting. Rapid selections are
processed in order and the latest choice takes effect at the renderer handoff;
the viewport mode dropdown immediately reflects that choice. Numeric text fields
retain keyboard input while being edited.

### Normal consistency loss

Choose **Losses → 16 Normal consistency loss** in the viewport.
Hover to read the raw loss at a pixel. **Display → View options** shows the
current camera's mean, peak and number of pixels in the mean. The color
maximum stays fixed as you move the camera. Lower it to reveal small errors.
Black pixels have zero loss or were excluded from the mean.

The preview uses the saved run's normal consistency mode and depth source
when available. You can switch between median and mean depth and compare
the two formulas without changing training. The preview omits the training
weight and schedule.

- **PGSR** averages the camera-space L1 difference between the visible normal
  and the opacity-scaled depth normal across all pixels. Missing depth normals
  give a zero target, so silhouettes can show loss.
- **2DGS** averages `1 − opacity × dot(visible normal, depth normal)` over
  pixels with both normals. Hovering over an excluded pixel identifies it.

### Quadratic MLS loss

Open a surfel PLY and choose **View → Display → 21 Quadratic MLS loss**,
or press **-** once from Primal Render. Hover over the frontmost surfel to
inspect its local loss, effective support and fit radius, or the reason the
patch was skipped. Gray marks an unavailable fit, white marks an emitter
and black means there was no surfel hit. A valid zero uses the low end
of the colormap. The color limit stays fixed as you move the camera.

The map uses the optimizer's quadratic fit and the normalized sum of squared
height and tangent residuals at each anchor, before multiplying by the
training coefficient. High values indicate local disagreement with a quadratic.
Real edges can produce high loss. A smooth dent can have low loss.

The viewer builds fresh neighborhoods within each point cloud in local
coordinates. Instances of the same cloud share scores. It caches the fits
until the cloud or fit settings change. **Preview fit settings** starts at
32 candidates, tangent weight 0.25 and sign alignment off. Changes affect
only the viewer. The two displayed means use valid anchors, with either
equal weights or weights proportional to the fit radius.

For a saved run, **Run monitor → Metrics → Quadratic MLS** plots the raw
and weighted losses and the number of valid fits from `metrics.csv`.
Recorded values may differ from a fresh fit because training reuses candidate
lists and logs before updating the surfels. Standalone PLYs have no loss history.

### Comparing intra-slab losses

The **Display** menu offers **13 Intra-slab depth (plane distance)**
and **14 Intra-slab depth (mean ray depth)**. The latter previews
`mean_i(((t_i - mean_j(t_j)) / h)^2)` for each slab, with equal weight for all
members. Here `t_i` is world-space distance along the camera ray and `h` is the
slab distance tolerance. Slab losses are summed per pixel, just as in the
existing plane-distance view.

Both views use the selected slab membership rule and normal filter. They share
a logarithmic color scale from zero to the maximum of both maps for the current
frame, so equal colors represent equal loss values. The viewer also displays
both means over all pixels, including zero-loss pixels.

This is a forward-only comparison: training losses, their gradients, and the
shared point used for shading are unchanged. These slab diagnostics are
unavailable while **Shared surface experiment** is enabled.

For integration checks, the Python setting `preview_intra_slab_ray_depth=True`
enables the optional `intra_slab_ray_depth_preview` forward output. It is off
by default and has no backward output.

### Training debug defaults

Debug computations follow the selected **Display** view. Select a diagnostic
from **Display** or cycle with `+`/`-` to compute it. **Primal Render** stops
that work. Only split origin and primitive age need dominant primitive IDs.
**Adjoint profiling → Every render** remains an opt-in
background profiling operation.

The position threshold and transport cutoff defaults are generated from
`python/config.py` at build time. CMake regenerates them when the config changes.
Position previews start at the configured threshold when loading a snapshot;
**Use saved** selects its recorded threshold and **Use config default** restores
the config value.

### Target image loss in 3D

Select **Display → Target RGB loss (projected into 3D)**. The viewer discovers the
dataset and explicit target color space from the loaded snapshot's saved run
config, or looks for `images/` beside the scene XML. You can enter a
dataset or images directory and choose **Linear** or **sRGB**, then **Apply targets**.
Image stems must match scene camera names exactly, and dimensions must match.
EXR, HDR, PNG (including 16-bit), JPEG, BMP and TGA are supported. Unsupported
images, duplicate names and mismatched dimensions produce a visible error.
Runs saved with automatic color interpretation require an explicit choice here;
the viewer does not perform ICC profile conversion.

Each matching camera is rendered at its native resolution using the current
viewer renderer settings. The error is the training RGB objective
`0.5 * mean_rgb((render - target)^2)` in linear light, before exposure or output
gamma; alpha is ignored. Camera rays distribute that error with the renderer's
slab weights and accumulated transmission, including its batched traversal,
normal/depth filters, member and event limits. Each surfel stores weighted mean
error over its visible pixels. Hidden surfels receive no contribution through
opaque geometry. Placed instances have separate scores.

Choose **All target images** for the visibility-weighted mean or the worst
camera's mean, or select one camera under **Loss source camera**. The all-camera
mean normalizes each image by its pixel count, matching training's image mean.
Gray means there is no target observation; zero measured loss uses the lowest
colormap color. Colors remain fixed while orbiting. **Loss color maximum**,
**Logarithmic loss colors**, and **Fit loss colors to peak** control the scale.

The first projection renders all matching targets and may take a while. It is
cached until geometry or renderer settings change; **Reproject target loss**
refreshes targets edited on disk. Switching back to **Primal Render** stops diagnostic
work. Disable the shared surface experiment for this view. It uses current geometry and lighting, so
matching the saved training renderer settings matters when comparing losses.

This is image-error attribution, not a geometric loss or a position gradient.
Completely missing surfaces cannot be colored in 3D: the panel reports the loss
and number of pixels that have no surfel contribution (including empty rays,
mesh-only hits and fully transparent footprints). The image mean still includes
those pixels. Missing target cameras are counted explicitly. Viewport colors
use the frontmost geometric surfel, as in the position-score and overlap views.

Regression checks: `python3 -m unittest discover -s python/test -p test_target_loss_projection.py`.

### Depth-derived normal previews

Press **3** for **Median depth normal** or **7** for **Mean depth normal**.
Both use the renderer's depth-to-normal calculation and the same normal colors.
Switching views recomputes the selected map.

### Depth-distortion previews

Under **Display → View options → Depth distortion**, choose
**World distance (absolute)**, **World distance (squared)**, or **Normalized depth (squared)**.
World modes use camera-forward depth in scene units. Match the training run's
`depth_distort_world_space` and `depth_distort_squared` settings.
Enable squared world-space training with `--depth-distort-world-space --depth-distort-squared`;
absolute remains the default. Retune `--depth-distort-weight` when switching.
The loss image shows raw per-pixel distortion in the selected mode.
Colors rescale each frame, so equal colors across frames can represent different loss values.

### Surface overlap and slab capacity

Press **8** for **Surface overlap (world space)**. **Normal-distance overlap** is
enabled by default. It counts intersections within **Overlap distance tolerance**
along the anchor surfel's normal, both in front and behind. The default tolerance
is `0.005` scene units. Disable the checkbox to compare symmetric camera-ray
distance instead. All three metrics recompute immediately using the selected mode.
At grazing angles the normal-distance interval widens along the ray without the
renderer's grazing-angle clamp; intersections must still fall inside the neighbor's ellipse.

Overlap mode and tolerance are independent of rendering slabs. Membership still
inherits the normal cosine and maximum local surfel hits from **Engine →
Surfel traversal**. Both normals are faced toward the camera before their dot
product is compared. Cosine `-1` disables normal rejection. There is no alpha
cutoff: the diagnostic measures full geometric footprints, excluding lights.

The **Slab overflow footprint (%)** metric samples 64 locations on each surfel
from saved scene cameras, using only sample/camera pairs inside the image.
It reports the percentage whose potential membership exceeds the current slab
capacity. Counts include the anchor surfel: at capacity **8**, **9** members
overflow. **Mean slab members** and **Center slab members** show uncapped counts
averaged over sampled views. Their color maximum only controls saturation;
overflow colors always range from 0% to 100%.

Scores are cached per geometry, camera set, and membership settings. Orbiting
the viewer keeps the saved-camera scores fixed. Without saved cameras, the
displayed camera is used and moving it updates the scores. These are potential
slabs anchored at the sampled surfel, not an actual render traversal: occlusion,
transmission, candidate-batch limits, and ray-event limits are not applied.
An unobserved surfel has no score. Changing the view or its color maximum does
not alter training or split selection.

Surface overlap is a viewer diagnostic. Its distance tolerance and normal-distance
controls do not affect training or densification selection.

## Shared-height surface experiment

In **Renderer debug**, enable **Shared surface experiment**. Leave the
two indices at `-1` to join the first two non-emissive surfels, or select their
GPU indices explicitly. Use **Display → Primal Render** and the **Height shading**
selector for unshadowed area lights, albedo, or reconstructed surface normals.
The pair shares one height field with no depth-slab membership threshold.

This forward-only experiment requires one point-cloud instance and no meshes.
It uses a cubic footprint taper for the joined pair; shadows, indirect lighting,
and backward optimization are not implemented. See
[the implementation notes](../../docs/shared_height_forward.md) for the geometry,
limitations, and native tests.

For the multi-surfel experiment, also enable **Two overlapping slabs**. The
ready-to-load [test scene](../../Assets/Experiments/shared_slabs/README.md) includes
`points.ply`, a camera XML, and exact launch instructions. `--shared-slabs` enables
this mode at startup with its default two groups of four surfels. Its width,
depth, and offset controls move smooth support boundaries; **Slab weights**
visualizes the transition between charts. The geometry is blended before ray
intersection, and coverage is applied once to the common surface hit.

## Profiling the training workload

In **Window → Profiling**, check **Log training iterations on next launch**.
The window shows disjoint stage times and shares from the latest training
update. The native training step also writes `iteration_profile.jsonl` in the
new run. Each line records the camera names, scene counts, raw nested timers,
fused-step time and iteration time. The CLI flag is `--profile-iterations`.
The setting is opt-in on every launch. Use a separate run with profiling off
to measure sustained throughput from elapsed time in `metrics.csv`.

From the repository root, with the viewer's Release `pale-training` directory
and `python` on `PYTHONPATH`, these commands summarize a session and profile
all four factory forward presets on a frozen checkpoint.

```bash
python python/iteration_profile.py "$RUN/iteration_profile.jsonl" --skip 8
python python/iteration_profile.py "$UNPROFILED_RUN/metrics.csv" --skip 8 --window 32
python python/test/benchmark_path_iterations.py "$RUN" "$PLY" /tmp/path-presets \
  --profile --steps 8 --adjoint-quality balanced --objective target_weighted
python python/iteration_profile.py /tmp/path-presets/*.jsonl
```

The benchmark reads linear EXR datasets and requires a fresh output directory.
Add `--mode hybrid` for the four hybrid presets. For a fixed-topology fit with
the same initial Adam state in every trial, use the following two custom budgets.
The seven fields specify forward SPP, adjoint SPP, scattering depth, light
draws, roulette start, gather draws and rim draws. `--fit` scales the base
learning rates. `--score` evaluates median-depth TSDF mesh Chamfer against
`gt.ply` using the specified number of surface queries per direction. Ground
truth enters only the evaluation.

```bash
python python/test/benchmark_path_iterations.py "$RUN" "$PLY" /tmp/path-fit \
  --quality 1:1:2:1:2:1:1 1:1:3:1:3:1:1 --steps 320 --fit 0.4 \
  --objective target_weighted --score 500000
```

For an estimator comparison, omit `--fit` and add `--verify` to save raw RGB
and every gradient field for a fixed signed RGB cotangent. Repeat in another
directory with `--reference-replay`. In production, `--no-adjoint-short-path-cache`
selects reference replay. The default caches at most four vertices for orders
1–3. Longer paths use measurement and replay. An on-device test skips
sharp-footprint sampling only if no exponent is eligible. It runs again at
each backward pass. See the [performance study](../../docs/path_iteration_performance.md)
for measurements and limits.

For headless timing of the viewer's normal RGB path, explicitly build
`PaleSplatEventsBenchmark` in the viewer build directory. Its source and the
alternating-build controller are in `python/test/benchmark_splat_events.cpp` and
`python/test/benchmark_splat_events.py`. The controller keeps old and new binaries
resident, warms all cameras, and alternates old-capacity/limit 8, new-capacity/limit
8, and new-capacity/limit 12 in symmetric order. It tests shared and per-surfel
lighting, excludes JIT, readback and diagnostics from timing, and collects traversal
counts and RGB differences separately. Pass `--help` to the Python controller for
its required scene, frozen PLY, executable and fresh output paths. Other GPU work
can still affect these measurements; record that load when interpreting results.

Python exposes the viewer's instrumentation through
`Renderer.set_profiling_enabled(timers=True, counters=False)`,
`reset_profiling_stats()`, and `get_profiling_stats()`. The result contains raw
timer records, named traversal/gather counters, and scene counts. Timers use the
same process-wide collector as the viewer; disable them after the measurement.
Counter attachment survives parameter uploads and BVH/topology rebuilds.

`python/test/profile_main_checkpoint.py` wraps the real `main.main()` path with
API wall timings and NVTX ranges. It restores saved renderer settings as well as
optimizer configuration. For a Restaurant checkpoint at iteration 30,000:

```bash
PYTHONPATH=cmake-build-corrections:python python python/test/profile_main_checkpoint.py \
  --checkpoint python/OptimizationOutput/paper/restaurant --iterations 30102 \
  --timing-json /tmp/restaurant-profile.json --output /tmp/restaurant-profile-run \
  --adjoint-spp 4 --local-layer-depth-epsilon 0.005 \
  --save-interval 0 --save-ply-files-interval 0 --mesh-extraction-interval 0 \
  --no-save-final-mesh --no-metrics --no-image-preview
```

Use fresh output paths. The default capture excludes the first training step;
initial/final all-camera rendering and exports are separate from training time.
Checkpoint loading restarts Adam moments and RNG state. `--use-final-ply`
explicitly selects `points_final.ply` instead of the newest numbered snapshot.

For repeated fixed-geometry measurements, add `--probe-camera Camera.096` and
request a shorter run. This uses zero learning rates and skips all-camera
exports. `--probe-train` instead applies the saved learning-rate schedules.
`--verification-npz /tmp/restaurant-verification.npz` captures parameters, Adam
moments, and the selected camera's RGB after the timed work. Zero-rate probes
have zero Adam moments, so use a nonzero-rate probe to compare gradient effects.

Use separate runs for wall timing, `--native-timers`, and `--native-counters`:
timers introduce synchronization, and counters add GPU atomics. These are
software work counters, not hardware utilization counters. Timer spans are
nested and must not be summed as independent costs. An Nsight Systems trace
can select the `training_capture` NVTX range; analyze exported SQLite files with
`python/test/analyze_training_trace.py` (`--skip-updates 0` if the trace already
excludes warm-up). Match lighting mode, samples, losses, and geometry when
comparing the viewer with training.

For comparisons while another training process is running, use the alternating
checkpoint benchmark. It keeps both native modules resident and runs only one
probe step at a time; initialization, JIT and controller waits are excluded.
Each block must cover the same cameras. Use a separate directory for each
native module so rebuilding cannot replace a module mapped by a probe:

```bash
python python/test/benchmark_checkpoint_abba.py \
  --baseline-module-dir /absolute/baseline-module \
  --optimized-module-dir /absolute/optimized-module \
  --checkpoint python/OptimizationOutput/paper/restaurant --checkpoint-iteration 30000 \
  --camera Camera.096 --camera Camera.050 --camera Camera.010 \
  --rounds 6 --block-steps 3 --warmup-steps 3 \
  --output-dir /tmp/restaurant-abba \
  -- --adjoint-spp 4 --local-layer-depth-epsilon 0.005
```

`python/test/compare_training_trace_windows.py` compares SQLite exports using
the complete fused-step NVTX spans. It reports kernel activity, GPU gaps,
transfer bytes and synchronization counts separately. A long host copy or wait
API call can be waiting for prior kernels; it is not evidence of slow PCIe
transfers. Hardware counters are needed to distinguish arithmetic limits from
GPU-memory stalls inside a kernel.

### Adjoint radiance derivative

Open **Properties → Engine → Adjoint profiling**, choose a target and a
**Derivative property**, then enable **Show derivative image**. Press **4** or
select **Adjoint transport (signed)** in either view selector to open these
controls. Turn off **Show derivative image** to return to **Primal Render**.

- Under **Scene hierarchy**, choose a named group such as **#1 Fox** in The
  Clearing. You can also select Fox in the Scene Tree and press **Use selected
  group**. The panel shows the corresponding global surfel IDs and count.
- Use **Surfel ID** for one global ID or **Use picked surfel** after clicking
  the viewport. **Surfel ID range** includes both endpoints. **All surfels**
  selects every point in the scene.

Each pixel shows the signed derivative of linear `R+G+B` when the selected
property changes by the same amount on every selected surfel. For example,
**Fox → Position Y** translates the whole fox along the point cloud's Y axis.
Local rotations are in radians about each surfel's own frame. **Albedo R**
varies only the red albedo component. A unit RGB source excludes loss weighting,
pixel-count normalization, display transforms and regularizers.

All three integrators use path replay. Leave **Match path
bounces** on to include contributions from later vertices, such as the fox
seen in the polished hematite. Replay estimates interior derivatives and omits
visibility boundary terms. **Direct lighting** replays the primary gather at depth one. **Adjoint SPP** averages 1–256
samples per pixel. **Resample adjoint** changes the seed.

Red is positive, blue negative, white zero and magenta non-finite. Hover over
the image to read the signed value. For a new target or property, the first
nonzero image sets full color at the 98th percentile of nonzero magnitudes.
Larger values saturate only in the display. The scale stays fixed across seed
and SPP changes. Use **Fit colors (98%)**, **Fit to peak** or **Full color at
|derivative|** to adjust it. Screenshots preserve the signed colors even on
pixels with zero rendered opacity.

For Python diagnostics, enable `debug_images=True` and set
`debug_surfel_index=first` and `debug_surfel_last_index=last` for an inclusive
range. Omit the last ID for a single surfel or use `debug_all_surfels=True`.
Pass a unit RGB image to `render_backward` to obtain these sensitivities.

## Transport contribution inspection

Press **R** to load an optimization snapshot, then select **Contribution scores**
in **Display**. The first analysis
renders every saved scene camera at its native resolution using the native
camera/shadow activity counters. Results are cached while orbiting. In **Display → View options**, choose a camera, or **All training cameras (one cycle)**, and choose
combined, camera-only, or shadow-only support. Held-out cameras are available
individually but excluded from the training aggregate.

**Passing score** defaults to 10. Pink surfels have scores strictly below the
threshold; green surfels pass. Changing the threshold or score source recolors
the cached data immediately. **X-ray affected centers** draws pink markers even
behind opaque blockers; click one to inspect its per-camera camera/shadow scores.
Markers for the selected editable surfel have a white ring. At most 20,000
on-screen markers are drawn; **Select next affected surfel** also reaches entries
beyond this display limit. Geometry from other point clouds is scored and drawn,
but picking follows the viewer's existing first editable point-cloud convention.

By default analysis reads traversal, lighting-sharing and sampling settings from
the saved run config beside the loaded snapshot (or a parent directory). Disable
**Use saved run settings** to analyze current viewer settings instead. **Recompute
contributions** refreshes the analysis; geometry and renderer-setting changes
invalidate it automatically. This is a preview: it does not change opacity,
training configuration, or delete points.

Camera support sums incoming transmission times local-layer member opacity
weight. Shadow support sums receiver weight times incoming shadow transmission
times blocker opacity. The combined training-camera aggregate uses the same score
rule as inactive-transport pruning. It recomputes the current snapshot, rather
than recovering historical training-cycle values: geometry changed during that
cycle, and sampled shadow rays may differ. These scores measure direct camera and
shadow support, not indirect-light importance or exact loss change on deletion.

### Terminal transmittance loss preview

Select **Terminal transmittance loss** in the display-mode menu (also available
through `+`/`-` cycling). This traces only camera rays using surfel footprints and
slab compositing; it does not change opacity or the training objective.

The unit-weight loss is `max(0, target_attenuation - (1 - T_exit))^2`, with a
90% target by default. **Display → View options → Target attenuation** adjusts it
from 80% to 100%. Rays with no attenuation are ignored, including intersections
with zero-opacity surfels. Empty rays, opaque mesh hits, and rays meeting the
target are black. Other escaping rays use the scalar colormap on a fixed range
from zero to the target squared: larger loss means more remaining transmission.
Magenta marks rays that exhaust the traversal budget before escape can be
established, rather than reporting a misleading loss. This diagnostic uses the
ordinary surfel slab representation, including when inspecting experimental
rendering modes.

### Linear display

Select **Primal Render** and open **View → Appearance**. Disable **Blender AgX**
if enabled, turn off **sRGB output**, set **Gamma** to 1 and **Exposure** to 0 EV.
The viewport still composites the background and grid. PNGs retain surface
alpha and clip to the 8-bit display range. For exact radiance, use a training EXR.

The training shortcut **s** always saves the original linear render to
`renders/linear_raw_final_<camera>.exr`. Enable `save_snapshot_linear_raw` for
scheduled EXRs too. With `save_snapshot_rgb_denoised`, each training camera's
EXR also has a `linear_denoised` companion.

### How the denoised training image affects the camera adjoint

The training filter uses OIDN `RT` in high-quality HDR mode on rendered
linear RGB alone. Input and output are float32 and can exceed one. OIDN's
automatic `inputScale` leaves the output on the original radiance scale.
The target never enters the filter. Only PNG export converts to display RGB.

`denoise_forward` selects the prediction used to report the RGB loss.
`denoise_adjoint_source` selects the prediction $P$ used for the camera
source. When both are on, the training step shares a single OIDN result.
For a linear half-MSE the source is $(P-T)/(3N)$, where $T$ is the original
target and $N$ is the pixel count. Target weighting multiplies this by
$s^2/(s^2+T^2)$ per channel. Asinh uses the transformed residual and the
derivative of the transform at $P$. Huber uses $\mathrm{clip}(P-T,-\delta,\delta)/(3N)$.
Relative Huber uses $w\,\mathrm{clip}(z,-\delta,\delta)/(3N)$ with $z=w(P-T)$.
With the `sqrt` tail and $|z|>\delta$, the channel loss is
$\delta^2(2\sqrt{|z|/\delta}-1.5)$ and the source above is multiplied by
$\sqrt{\delta/|z|}$. Both the loss and its slope are continuous at the threshold.
The tail choice leaves the regularizer weights unchanged.
In `unscaled` mode, optional relative densification weights follow $P$.

PRB measures and replays independent paths with this source held fixed.
There is no differentiation through OIDN or spatial filtering of the signed
residual. Denoising can erase a thin feature, suppress a stray surfel or
alter an emitter. Even a raw render that matches the target can yield a
nonzero denoised residual. Use raw linear RGB for held-out scores.

The CLI accepts `--[no-]denoise-forward` and `--[no-]denoise-adjoint-source`.
`rgb_objective.json` records both choices and the denoiser. Older checkpoints
inherit their saved `denoise_forward` value for both switches. If enabled,
continuation uses OIDN. The old target-guided blur has been removed.
