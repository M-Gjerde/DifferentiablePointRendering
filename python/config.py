from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from terminal_output import print_status


@dataclass
class RendererSettingsConfig:
    photons: float = 1e6
    bounces: int = 0  # Legacy photon-scattering depth. Zero gives direct lighting.
    adjoint_bounces: int | None = None
    forward_passes: int = 1
    primal_shadow_rays: int = 1  # Li
    adjoint_shadow_rays: int = 1  # Li
    gather_passes: int = 1
    adjoint_passes: int = 4  # Backward samples per pixel per update, overridden by adjoint_spp.
    adjoint_opacity_sampling: bool = True  # False restores fixed qNull/qReflect sampling.
    # qReflect = (1 - mix) * slab_opacity + mix/2; 0.2 keeps both branches >= 0.1.
    # 0 reproduces the pure-opacity experiment but loses derivative support at 0/1.
    adjoint_opacity_uniform_mix: float = 0.0
    enable_adjoint_shadow_rays: bool = True
    adjoint_shadow_path_rays: int = 1  # p_i
    logging: int = 3
    local_layer_depth_mode: str = "symmetric_ray_depth"

    def training_path_sample_stride(self, config: "OptimizationConfig") -> int:
        stride = max(config.path_samples, self.adjoint_passes)
        if config.integrator == "hybrid":
            # CameraLightSamples reuses one direct-light draw for four consecutive
            # path indices. Each optimizer step needs a new group at its current scene.
            stride += (-stride) % 4
        return stride

    def as_dict(self, config: "OptimizationConfig") -> dict:
        if not math.isfinite(self.adjoint_opacity_uniform_mix) or not 0.0 <= self.adjoint_opacity_uniform_mix <= 1.0:
            raise ValueError("adjoint_opacity_uniform_mix must be finite and in [0, 1]")
        config.validate_surfel_bsdf()
        settings = asdict(self)
        settings.update(integrator=config.integrator, path_bounces=config.path_bounces,
                        path_samples=config.path_samples, path_light_samples=config.path_light_samples,
                        path_roulette_start=config.path_roulette_start)
        if config.adjoint_bounces is not None:
            settings["adjoint_bounces"] = config.adjoint_bounces
        elif self.adjoint_bounces is None:
            settings["adjoint_bounces"] = config.path_bounces if config.integrator in ("hybrid", "path_tracing") else 1
        if config.adjoint_shadow_footprint_samples is not None:
            settings["adjoint_shadow_footprint_samples"] = config.adjoint_shadow_footprint_samples
        if config.emitter_samples is not None:
            if config.emitter_samples < 1:
                raise ValueError("emitter_samples must be positive")
            settings["primal_shadow_rays"] = config.emitter_samples
            settings["adjoint_shadow_path_rays"] = config.emitter_samples
        settings.update({
            "surfel_bsdf": config.surfel_bsdf,
            "stable_ggx": config.stable_ggx,
            "seed": config.renderer_seed,
            "depth_distort_weight": config.depth_distort_weight,
            "depth_distort_world_space": config.depth_distort_world_space,
            "depth_distort_squared": config.depth_distort_squared,
            "normal_consistency_weight": config.normal_consistency_weight,
            "normal_from_depth_use_mean_depth": config.normal_from_depth_use_mean_depth,
            "surface_depth_use_slab_consensus": config.surface_depth_use_slab_consensus,
            "median_depth_retain_last_hit": config.median_depth_retain_last_hit,
            "intra_slab_depth_weight": config.intra_slab_depth_weight,
            "share_local_layer_direct_lighting": config.share_local_layer_direct_lighting,
            "enable_primal_activity_tracking": (
                config.prune_interval > 0 and config.inactive_transport_min_score > 0
            ),
        })
        if config.emitter_response_matrix is not None:
            matrix = config.emitter_response_matrix
            if (len(matrix) != 3 or any(len(row) != 3 for row in matrix)
                    or any(not math.isfinite(v) or v < 0 for row in matrix for v in row)):
                raise ValueError("emitter_response_matrix requires three rows of three finite nonnegative sensitivities")
            settings["emitter_response_matrix"] = config.emitter_response_matrix
        if config.local_layer_depth_epsilon is not None:
            settings["local_layer_depth_epsilon"] = config.local_layer_depth_epsilon
        return settings

@dataclass
class OptimizationConfig:
    # Inputs and run location
    assets_root: Path = Path("../Assets")
    scene_xml: str = "cbox_custom.xml"
    pointcloud_ply: str = "initial.ply"
    dataset_path: Path = Path("./Output/target")
    emitter_response_matrix: list[list[float]] | None = None
    target_color_space: str = "linear"
    rgb_objective: str = "asinh" # "linear" or "asinh" objective function
    # None (JSON null) sets the scale to the 75th percentile of positive linear luminance
    # across the training images. The run records it as "resolved_asinh_scale" in rgb_objective.json.
    rgb_asinh_scale: float | None = None
    output_dir: Path = Path("OptimizationOutput")
    checkpoint: Path | None = None

    # Execution
    device: str = "cpu"
    iterations: int = 30_000
    optimizer_type: str = "adam"
    use_device_training_step: bool = True
    skip_zero_gradient_surfels: bool = False # Sparse-adam like implementation
    # Device optimizer only: False selects additive physical-radius updates.
    use_log_scale: bool = True

    # Optimizer: base learning rates
    # Uniform multiplier applied to every component learning rate below.
    learning_rate: float = 1.0
    learning_rate_position: float = 0.00016
    use_position_lr_scene_scale: bool = True  # Multiply position LR by 1.1 * training-camera radius.
    learning_rate_rotation: float = 0.005
    learning_rate_scale: float = 0.004
    learning_rate_emission: float = 0.0
    learning_rate_albedo: float = 0.001
    learning_rate_opacity: float = 0.003
    learning_rate_beta: float = 0.0005
    # Positive material rates require surfel_bsdf="ggx".
    learning_rate_roughness: float = 0.001
    learning_rate_metalness: float = 0.001
    optimize_emitter_geometry: bool = False

    # Optimizer: learning-rate schedules
    # All parameter groups receive the optional exponential global scale;
    # position optionally receives a second scale with selectable decay shape.
    use_global_lr_decay: bool = False
    global_lr_scale_init: float = 1.0
    global_lr_scale_final: float = 1.0
    use_position_lr_decay: bool = True
    position_lr_decay_exponential: bool = True  # True: exponential (2DGS); False: linear.
    position_lr_scale_init: float = 1.0
    position_lr_scale_final: float = 0.01
    lr_decay_start_iteration: int = 0
    # Decay duration independent of training length; hold final scales afterward.
    lr_decay_max_steps: int = 30_000

    depth_distort_weight: float = 0.0075
    depth_distort_world_space: bool = True  # Use camera-forward depth in scene units. False selects 2DGS NDC.
    depth_distort_squared: bool = True  # Use absolute world-space depth differences. NDC is always squared.
    depth_distort_start_iteration: int = 3_000
    normal_consistency_weight: float = 0.001  # PGSR single-view componentwise L1, with uniform pixel weights.
    normal_consistency_start_iteration: int = 2_000
    normal_from_depth_use_mean_depth: bool = False
    surface_depth_use_slab_consensus: bool = False  # Fit ray depth to surfel planes in the opacity-selected layer.
    median_depth_retain_last_hit: bool = False  # Training median depth and depth-derived normals: retain sub-threshold last hits.
    # Differentiates opacity and footprint geometry; zero disables this term.
    alpha_loss_weight: float = 0.0
    alpha_loss_start_iteration: int = 0  # Global iteration at which alpha loss becomes active.
    alpha_loss_absolute: bool = True  # True: absolute alpha error; False: half squared alpha error.
    alpha_loss_opacity_only: bool = True  # True : Detach position, rotation, scales, and beta for alpha loss.

    intra_slab_depth_weight: float = 0.0e-5

    # The surfel BSDF is independent of the integrator. For diffuse-only reflection
    # use "lambertian" and set learning_rate_roughness and learning_rate_metalness to 0.
    surfel_bsdf: str = "ggx"
    minimum_roughness: float = 0.12  # Perceptual GGX roughness for trainable materials.
    stable_ggx: bool = True
    # Choose a string here. The numbers are native IntegratorKind IDs.
    # "direct"       (4, photonMapping) uses the original gather and adjoint.
    # "path_tracing" (8) traces camera paths and uses Path Replay Backpropagation (PRB).
    # "hybrid"      (16) combines a direct-light gather with path tracing and PRB.
    integrator: str = "hybrid"
    # These four settings apply to "path_tracing" and "hybrid".
    path_bounces: int = 2  # Max scattering vertices (1–12). Two can show a lit object in a mirror.
    path_samples: int = 1  # Forward paths per pixel per update.
    path_light_samples: int = 1  # Explicit light samples per traced vertex (0–256).
    path_roulette_start: int = 2  # First depth eligible for Russian roulette. 13 disables it.
    # None inherits the renderer preset. Without a preset, PRB uses the full depth and direct uses 1.
    # A smaller PRB cap differentiates fewer vertices while still tracing the full incident light.
    adjoint_bounces: int | None = None
    # Filter both linear RGB images before evaluating the training loss. A symmetric 3x3
    # filter uses the fixed target to preserve edges. Its transpose acts on the RGB
    # loss gradient. Raw EXRs, linear error metrics and alpha use the unfiltered image.
    denoise_forward: bool = True
    adjoint_shadow_footprint_samples: int | None = None
    renderer_seed: int = 137
    adjoint_spp: int | None = None  # None preserves RendererSettingsConfig defaults.
    emitter_samples: int | None = None  # Per light and shading vertex in the forward and adjoint passes.
    local_layer_depth_epsilon: float | None = None  # None preserves the native h default.
    share_local_layer_direct_lighting: bool = False

    # Camera sampling
    one_camera_per_iteration: bool = True
    camera_sampling_mode: str = "round_robin"  # "round_robin" or "random": Random will still loop all cameras but in no particular order
    camera_sampling_seed: int = 0
    scale_single_camera_gradients: bool = False

    # Pruning and topology maintenance
    min_surfel_area: float = math.pi * 1.0e-4
    min_surfel_opacity: float = 0.2  # Strict opacity < threshold; 0 disables opacity pruning.
    topology_freeze_last_iterations: int = 0  # 0 disables the final densification/pruning freeze.
    # Pruning and topology maintenance
    prune_interval: int = 100
    prune_after: int = 0
    # Mean support per camera pass over the pruning interval; 0 disables transport pruning.
    inactive_transport_min_score: float = 10.0

    # Densification: schedule
    densification_seed: int | None = 42  # Torch seed for placing split and clone children.
    densification_interval: int = 200
    densify_after: int = 0
    densification_stats_skip_interval_start: bool = False # Only collect stats during the last half of the densification interval

    # Densification: gradient signal
    # Auxiliary relative half-MSE statistics; parameter updates retain the RGB loss.
    densification_image_space: bool = True  # Normalized [-1,1] image translation score; False: world-space tangent score.
    densification_relative_error: bool = True
    densification_radiance_floor: float = 0.1  # linear RGB radiance units
    densification_full_position: bool = False    # False uses only the surfel's local footprint-translation derivative as the clone signal, not just last camera to scene propagation.
    densification_downweight_normal_gradients: bool = True # Project signal to tangent planes before using as signal
    densification_max_new_fraction: float = 1.0
    densification_verbose: bool = False
    # Optional per-camera decision attribution in metrics.csv and NPZ snapshots.
    # Requires device training with one camera per iteration; never changes selection.
    densification_diagnostics: bool = True

    # Threshold units follow densification_image_space (normalized image or world).
    densification_grad_abs_min: float = 0.0002
    densification_grad_abs_min_final: float = 0.0002
    densification_grad_abs_min_decay_start_iteration: int = 0
    densification_grad_abs_min_decay_end_iteration: int = 0
    densification_split_scale_factor: float = 1.6 # 1.6 matches 3DGS split procedure.
    densification_scale_min: float = math.sqrt(min_surfel_area / math.pi)
    densification_use_cloning: bool = True  # Small eligible surfels clone within their beta footprint; larger ones split.
    densification_clone_scale_fraction: float = 0.003 # Clone when max(su,sv) <= this * training-camera extent.

    densification_clone_second_view_ratio: float = 0.30  # Zero disables the second-view requirement.
    densification_clone_second_view_start_iteration: int = 0

    rebuild_bvh_interval: int = densification_interval
    # Mesh extraction and evaluation
    mesh_extraction_interval: int = 1_000
    mesh_tsdf_settings: Path | None = None
    mesh_extraction_depth_key: str = "median_depth"
    mesh_extraction_use_slab_consensus: bool | None = None
    mesh_extraction_median_depth_retain_last_hit: bool = False
    mesh_extraction_mesh_res: int = 2048
    mesh_extraction_num_cluster: int = 0  # Keep all components with at least 50 triangles.
    mesh_albedo_texture_size: int = 1024
    mesh_uv_partitions: int = 30
    mesh_uv_threads: int = 8
    mesh_export_lights: bool = True
    mesh_export_cameras: bool = False
    save_final_mesh: bool = True
    ground_truth: Path | None = None
    auto_dataset_ground_truth: bool = True
    geometry_samples: int = 5_000_000
    geometry_seed: int = 0

    # Output and monitoring
    log_interval: int = 25
    # Save selected images every N updates and on the last update. 0 skips those
    # periodic saves. Initial, first-update and final snapshots are separate.
    save_interval: int = 5
    # When enabled (> 0), also save the first iteration, matching image snapshots.
    save_ply_files_interval: int = 100
    # Debug snapshots at the iteration immediately before the next scheduled
    # densification, replacing periodic PLY saves. Interval 0 still disables saves.
    save_ply_before_densification: bool = False
    save_snapshot_rgb: bool = False  # Display PNG of the unfiltered forward render.
    save_snapshot_rgb_denoised: bool = False  # Filtered PNG for cameras with a target, even if denoise_forward=False.
    save_snapshot_linear_raw: bool = False  # Raw float32 EXR. Also save filtered EXR if save_snapshot_rgb_denoised.
    save_snapshot_median_depth: bool = False
    save_snapshot_depth_distortion: bool = False
    save_snapshot_visible_normal: bool = False
    save_snapshot_normal_from_depth: bool = False
    save_snapshot_grad: bool = False
    enable_metrics: bool = True
    enable_image_preview: bool = False

    # Internal CLI/checkpoint state
    output_dir_is_explicit: bool = False
    scene_xml_is_explicit: bool = False
    pointcloud_ply_is_explicit: bool = False
    resume_iteration_offset: int = 0
    viewer_workspace: Path | None = None
    viewer_session: Path | None = None
    viewer_live_interval: float = 1.0

    def validate_clone_second_view(self) -> None:
        if not 0.0 <= self.densification_clone_second_view_ratio <= 1.0:
            raise ValueError("densification_clone_second_view_ratio must be in [0, 1]")
        if self.densification_clone_second_view_start_iteration < 0:
            raise ValueError("densification_clone_second_view_start_iteration must be non-negative")

    def validate_surfel_bsdf(self) -> None:
        if self.surfel_bsdf not in ("lambertian", "ggx"):
            raise ValueError("surfel_bsdf must be 'lambertian' or 'ggx'")
        if self.surfel_bsdf != "ggx" and (
            self.learning_rate_roughness > 0.0 or self.learning_rate_metalness > 0.0
        ):
            raise ValueError("Positive roughness or metalness learning rates require --surfel-bsdf ggx")


def resolve_learning_rates(config: OptimizationConfig) -> None:
    learning_rate_fields = (
        "learning_rate_position",
        "learning_rate_rotation",
        "learning_rate_scale",
        "learning_rate_albedo",
        "learning_rate_emission",
        "learning_rate_opacity",
        "learning_rate_beta",
        "learning_rate_roughness",
        "learning_rate_metalness",
    )
    multiplier = float(config.learning_rate)
    if not math.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError(f"learning_rate must be finite and non-negative, got {multiplier}")

    for field_name in learning_rate_fields:
        base_learning_rate = float(getattr(config, field_name))
        if not math.isfinite(base_learning_rate) or base_learning_rate < 0.0:
            raise ValueError(
                f"{field_name} must be finite and non-negative, got {base_learning_rate}"
            )
        setattr(config, field_name, base_learning_rate * multiplier)


def _load_checkpoint_run_config(checkpoint_dir: Path) -> dict:
    run_config_path = checkpoint_dir / "run_config.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(f"--checkpoint run directory is missing run_config.json: {run_config_path}")

    with run_config_path.open("r", encoding="utf-8") as run_config_file:
        return json.load(run_config_file)


def _checkpoint_config_value(run_config: dict, key: str):
    if key in run_config:
        value = run_config[key]
    else:
        optimization_config = run_config.get("optimization_config", {})
        value = optimization_config.get(key) if isinstance(optimization_config, dict) else None

    # Sampling may come from the renderer preset even when the optimization
    # override was null. Resume the effective settings used by that run.
    if value is None and key in (
        "path_bounces", "path_samples", "path_light_samples", "path_roulette_start", "adjoint_shadow_footprint_samples",
        "adjoint_bounces", "adjoint_spp",
    ):
        renderer_settings = run_config.get("renderer_settings", {})
        if isinstance(renderer_settings, dict):
            return renderer_settings.get("adjoint_passes" if key == "adjoint_spp" else key)
    if value is None:
        # Historical stock checkpoints predate HDR objectives and the configurable GGX floor.
        renderer = run_config.get("renderer_settings", {})
        if key == "integrator":
            return renderer.get(key, "direct")
        if key == "surfel_bsdf":
            return renderer.get(key, "lambertian")
        if key in ("learning_rate_roughness", "learning_rate_metalness"):
            if _checkpoint_config_value(run_config, "surfel_bsdf") == "lambertian":
                return 0.0
        if key in ("denoise_forward", "save_snapshot_rgb_denoised"):
            return False
        if key == "rgb_objective":
            return "linear"
        if key == "minimum_roughness":
            return 0.01
        if key == "stable_ggx":
            return renderer.get("stable_ggx", False)
        if key == "renderer_seed":
            return renderer.get("seed", 42)
    return value


def _last_metrics_iteration(checkpoint_dir: Path) -> int | None:
    metrics_csv_path = checkpoint_dir / "metrics.csv"
    if not metrics_csv_path.is_file():
        return None

    last_iteration: int | None = None
    with metrics_csv_path.open("r", encoding="utf-8", newline="") as metrics_file:
        for row in csv.DictReader(metrics_file):
            value = row.get("iteration")
            if value is None:
                continue
            try:
                last_iteration = max(last_iteration or 0, int(float(value)))
            except ValueError:
                continue

    return last_iteration


def _checkpoint_resume_iteration_offset(checkpoint_dir: Path, run_config: dict) -> int:
    last_metrics_iteration = _last_metrics_iteration(checkpoint_dir)
    if last_metrics_iteration is not None:
        return max(0, int(last_metrics_iteration))

    configured_iterations = _checkpoint_config_value(run_config, "iterations")
    if configured_iterations is None:
        return 0

    try:
        prior_offset = _checkpoint_config_value(run_config, "resume_iteration_offset")
        if prior_offset is None:
            prior_offset = 0
        return max(0, int(prior_offset) + int(configured_iterations))
    except (TypeError, ValueError):
        return 0


def configure_checkpoint(config: OptimizationConfig, cli_overrides: set[str]) -> None:
    if config.checkpoint is None:
        return

    if config.checkpoint == Path("__output__"):
        if "output_dir" not in cli_overrides:
            raise ValueError("--checkpoint without a path requires -o/--output-dir")
        config.checkpoint = config.output_dir
    checkpoint_dir = config.checkpoint.expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise NotADirectoryError(f"--checkpoint is not an existing run directory: {checkpoint_dir}")

    run_config = _load_checkpoint_run_config(checkpoint_dir)
    if {"pointcloud_ply", "resume_iteration_offset"} <= cli_overrides:
        checkpoint_points_path = Path(config.pointcloud_ply).expanduser().resolve()
        if not checkpoint_points_path.is_file() or checkpoint_points_path.stat().st_size == 0:
            raise FileNotFoundError(f"No saved point-cloud checkpoint at {checkpoint_points_path}")
        saved_iteration = config.resume_iteration_offset
    else:
        snapshots = []
        for path in (checkpoint_dir / "points").glob("iter_*_points.ply"):
            match = re.fullmatch(r"iter_(\d+)_points\.ply", path.name)
            if match and path.is_file() and path.stat().st_size > 0:
                snapshots.append((int(match.group(1)), path))
        final_points = checkpoint_dir / "points_final.ply"
        if final_points.is_file():
            snapshots.append((_checkpoint_resume_iteration_offset(checkpoint_dir, run_config), final_points))
        if not snapshots:
            raise FileNotFoundError(f"No saved point-cloud checkpoints found in {checkpoint_dir}")
        saved_iteration, checkpoint_points_path = max(snapshots, key=lambda item: item[0])

    # A run records its initial configuration plus acknowledged iteration-boundary
    # changes. Restore the configuration that actually generated this checkpoint.
    history_path = checkpoint_dir / "parameter_changes.jsonl"
    if history_path.is_file():
        from viewer_session import validate_patch
        for line in history_path.read_text().splitlines():
            try:
                change = json.loads(line)
                if int(change["iteration"]) <= saved_iteration:
                    patch = validate_patch(change["parameters"])
                    run_config.setdefault("optimization_config", {}).update(patch)
                    for key, value in patch.items():
                        if key in run_config:
                            run_config[key] = value
            except (ValueError, KeyError, TypeError):
                continue  # An interrupted final journal append cannot corrupt a saved PLY.

    # Restore saved training settings; paths and bookkeeping are handled below.
    excluded = {
        "checkpoint", "output_dir", "pointcloud_ply", "iterations",
        "resume_iteration_offset", "output_dir_is_explicit",
        "scene_xml_is_explicit", "pointcloud_ply_is_explicit",
        "assets_root", "scene_xml", "dataset_path", "target_color_space",
        "viewer_session", "viewer_live_interval", "viewer_workspace",
    }
    for field_name in type(config).__dataclass_fields__:
        if field_name in excluded or field_name in cli_overrides:
            continue
        value = _checkpoint_config_value(run_config, field_name)
        if field_name == "densification_seed" and value is None:
            config.densification_seed = None  # Legacy runs used the ambient Torch generator.
        if value is not None:
            if field_name in ("ground_truth", "mesh_tsdf_settings"):
                value = Path(value)
            # Saved per-parameter rates already include the old multiplier.
            if field_name.startswith("learning_rate_"):
                old_multiplier = float(_checkpoint_config_value(run_config, "learning_rate") or 1.0)
                value = float(value) / old_multiplier
            setattr(config, field_name, value)

    inherited_fields = (
        ("assets_root", Path, False),
        ("scene_xml", str, True),
        ("dataset_path", Path, True),
        ("target_color_space", str, False),
    )
    for field_name, convert, required in inherited_fields:
        if field_name in cli_overrides:
            continue
        value = _checkpoint_config_value(run_config, field_name)
        if value is None:
            if required:
                raise KeyError(
                    f"Checkpoint run_config.json is missing {field_name}: "
                    f"{checkpoint_dir / 'run_config.json'}"
                )
            continue
        setattr(config, field_name, convert(value))

    if "scene_xml" not in cli_overrides:
        config.scene_xml_is_explicit = True

    config.checkpoint = checkpoint_dir
    config.pointcloud_ply = str(checkpoint_points_path)
    config.pointcloud_ply_is_explicit = True
    if "resume_iteration_offset" not in cli_overrides:
        config.resume_iteration_offset = saved_iteration
    target_iteration = int(config.iterations)
    if "iterations" not in cli_overrides:
        # A shorter fresh-run default should still finish a saved longer schedule.
        saved_steps = _checkpoint_config_value(run_config, "iterations")
        if saved_steps is not None:
            saved_offset = _checkpoint_config_value(run_config, "resume_iteration_offset") or 0
            target_iteration = max(target_iteration, int(saved_offset) + int(saved_steps))
    if config.resume_iteration_offset < 0 or target_iteration <= config.resume_iteration_offset:
        raise ValueError(
            f"Target --iterations ({target_iteration}) must exceed checkpoint iteration "
            f"({config.resume_iteration_offset}), which must be non-negative."
        )
    config.iterations = target_iteration - config.resume_iteration_offset

    # prepare_run clears its destination: never let it delete the source run.
    destination = config.output_dir.expanduser().resolve()
    if "output_dir" not in cli_overrides or destination == checkpoint_dir:
        destination = checkpoint_dir.with_name(
            f"{checkpoint_dir.name}_resume_{config.resume_iteration_offset:05d}"
        )
        base_destination = destination
        suffix = 1
        while destination.exists():
            destination = base_destination.with_name(f"{base_destination.name}_{suffix}")
            suffix += 1
        config.output_dir = destination
        config.output_dir_is_explicit = True
    elif destination in checkpoint_dir.parents or checkpoint_dir in destination.parents:
        raise ValueError("Checkpoint output must be separate from the source run directory")

    print_status(f"[checkpoint] Target iteration   : {target_iteration}")
    print_status(f"[checkpoint] Output directory   : {config.output_dir}")
    print_status("[checkpoint] Restoring PLY parameters; optimizer moments and RNG state restart.")

    print_status(f"[checkpoint] Run directory       : {checkpoint_dir}")
    print_status(f"[checkpoint] Scene XML           : {config.scene_xml}")
    print_status(f"[checkpoint] Dataset path        : {config.dataset_path}")
    print_status(f"[checkpoint] Initial point cloud : {checkpoint_points_path}")
    print_status(f"[checkpoint] Resume iteration   : {config.resume_iteration_offset}")


def _add_typed_fields(parser, value_type, *field_names: str) -> None:
    for field_name in field_names:
        parser.add_argument(f"--{field_name.replace('_', '-')}", type=value_type)


def _add_boolean_argument(parser, *flags: str, **kwargs) -> None:
    parser.add_argument(
        *flags,
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        **kwargs,
    )


def parse_args(config_type: type[OptimizationConfig] = OptimizationConfig) -> OptimizationConfig:
    parser = argparse.ArgumentParser(
        description="Optimize point positions using a custom differentiable renderer.",
        argument_default=argparse.SUPPRESS,
    )

    inputs = parser.add_argument_group("inputs and run")
    inputs.add_argument("--assets-root", type=Path)
    inputs.add_argument("--scene", "--scene-xml", dest="scene_xml", type=str)
    inputs.add_argument("--pointcloud", "--ply", dest="pointcloud_ply", type=str)
    inputs.add_argument("-s", "--dataset-path", type=Path)
    inputs.add_argument(
        "--target-color-space",
        choices=["auto", "srgb", "linear"],
        help=(
            "Target image encoding (default: linear). 'auto' uses ICC metadata, "
            "decodes untagged integer images as sRGB, and treats EXR/HDR as linear; "
            "all targets are converted to linear sRGB for preview, optimization itself uses linear."
        ),
    )
    inputs.add_argument("--output", "-o", "-m", "--output-dir", dest="output_dir", type=Path)
    inputs.add_argument(
        "--checkpoint",
        type=Path,
        nargs="?",
        const=Path("__output__"),
        help=(
            "Resume the latest saved point cloud from a run directory (defaults to -o). "
            "Restores saved settings and continues to --iterations total. The default target is "
            f"the larger of {config_type.iterations} and the saved schedule's end. "
            "Use --ply and --resume-iteration-offset together to select a specific checkpoint. "
            "Optimizer moments restart; output defaults to a new sibling directory."
        ),
    )
    inputs.add_argument(
        "--resume-iteration-offset",
        type=int,
        help=(
            "Global iteration offset for resumed schedules. Defaults to the "
            "selected snapshot iteration; final PLYs use metrics.csv or run_config."
        ),
    )
    inputs.add_argument("--device", type=str)
    inputs.add_argument("--emitter-response-matrix", type=json.loads,
                        help="JSON 3 by 3 matrix mapping R/G/B emitter amplitudes to linear camera channels.")

    optimizer = parser.add_argument_group("optimizer and learning-rate schedule")
    optimizer.add_argument(
        "--iterations", type=int,
        help=f"Total target iteration, including checkpoint iterations (default: {config_type.iterations}).",
    )
    optimizer.add_argument(
        "--optimizer",
        dest="optimizer_type",
        type=str,
        choices=["adam", "sgd"],
    )
    optimizer.add_argument(
        "--lr",
        "--learning-rate",
        dest="learning_rate",
        type=float,
        help="Uniform multiplier applied to all component learning rates defined in config.py.",
    )
    for suffix, field_name in (
        ("pos", "position"),
        ("rot", "rotation"),
        ("scale", "scale"),
        ("albedo", "albedo"),
        ("emission", "emission"),
        ("opacity", "opacity"),
        ("beta", "beta"),
        ("roughness", "roughness"),
        ("metalness", "metalness"),
    ):
        optimizer.add_argument(f"--lr-{suffix}", dest=f"learning_rate_{field_name}", type=float)
    _add_boolean_argument(
        optimizer, "--log-scale", dest="use_log_scale",
        help=(
            "Device optimizer: optimize log radii (default). "
            "--no-log-scale uses additive physical-radius updates. "
            "Retune --lr-scale when switching; host optimizer is unchanged."
        ),
    )
    _add_boolean_argument(optimizer, "--global-lr-decay", dest="use_global_lr_decay")
    _add_boolean_argument(optimizer, "--position-lr-decay", dest="use_position_lr_decay")
    _add_boolean_argument(optimizer, "--position-lr-scene-scale", dest="use_position_lr_scene_scale")
    _add_boolean_argument(
        optimizer, "--position-lr-decay-exponential",
        help="Use exponential position LR decay; --no-position-lr-decay-exponential selects linear.",
    )
    _add_boolean_argument(
        optimizer,
        "--skip-zero-gradient-surfels",
        help="Device Adam: preserve a surfel and its moments when all enabled parameter gradients are zero; retain global bias correction.",
    )
    _add_boolean_argument(optimizer, "--optimize-emitter-geometry",
                          help="Refine existing emitter positions, rotations and radii at their respective learning rates.")
    _add_typed_fields(
        optimizer,
        float,
        "global_lr_scale_init",
        "global_lr_scale_final",
        "position_lr_scale_init",
        "position_lr_scale_final",
    )
    optimizer.add_argument(
        "--lr-decay-start-iteration",
        "--global-lr-start-iteration",
        dest="lr_decay_start_iteration",
        type=int,
    )
    optimizer.add_argument(
        "--lr-decay-max-steps",
        "--global-lr-max-steps",
        dest="lr_decay_max_steps",
        type=int,
    )
    _add_boolean_argument(
        optimizer,
        "--device-training-step",
        dest="use_device_training_step",
        help="Use the device-resident fixed-topology RGB optimizer path when compatible.",
    )

    objective = parser.add_argument_group("objective and regularizers")
    objective.add_argument("--rgb-objective", choices=("asinh", "linear"),
                           help="Asinh compresses highlight residuals to reduce gradient spikes. Linear uses raw radiance half-MSE.")
    objective.add_argument("--rgb-asinh-scale", type=float,
                           help="Positive radiance scale. By default use training luminance percentile 75.")
    _add_boolean_argument(
        objective, "--alpha-loss-absolute",
        help="Use absolute alpha error instead of half squared error (zero gradient at an exact match).",
    )
    _add_boolean_argument(
        objective, "--alpha-loss-opacity-only",
        help="Apply camera alpha loss only to stored opacity; detach all footprint geometry and beta for this loss.",
    )
    _add_typed_fields(
        objective,
        float,
        "normal_consistency_weight",
        "depth_distort_weight",
        "alpha_loss_weight",
        "intra_slab_depth_weight",
    )
    _add_boolean_argument(
        objective,
        "--depth-distort-world-space",
        help="Use camera-forward depth differences in scene units instead of 2DGS squared NDC differences; retune --depth-distort-weight when switching.",
    )
    _add_boolean_argument(
        objective, "--depth-distort-squared",
        help="Square world-space depth differences (NDC always uses squared differences).",
    )
    objective.add_argument("--alpha-loss-start-iteration", type=int)
    objective.add_argument("--depth-distort-start-iteration", type=int)
    objective.add_argument("--normal-consistency-start-iteration", type=int)
    _add_boolean_argument(
        objective,
        "--normal-from-depth-use-mean-depth",
        dest="normal_from_depth_use_mean_depth",
    )

    _add_boolean_argument(
        objective, "--median-depth-retain-last-hit",
        help="Retain sub-threshold last-hit depths during training, including median-depth normal regularization.",
    )
    _add_boolean_argument(
        objective, "--surface-depth-use-slab-consensus",
        help="Estimate surface depth from the planes in the opacity-selected layer for depth normals and mesh extraction.",
    )

    rendering = parser.add_argument_group("rendering")
    rendering.add_argument("--minimum-roughness", type=float,
                           help="Lower bound for trainable perceptual GGX roughness.")
    rendering.add_argument("--renderer-seed", type=int, help="Path-tracing random seed.")
    _add_boolean_argument(rendering, "--stable-ggx",
                          help="Evaluate the GGX lobe and its directional derivatives using cross products.")
    rendering.add_argument("--surfel-bsdf", choices=["lambertian", "ggx"],
                           help=f"Surfel BSDF for any integrator (default {config_type.surfel_bsdf}).")
    rendering.add_argument("--integrator", choices=["direct", "path_tracing", "hybrid"],
                           help="Direct uses the original adjoint. Path tracing and hybrid use PRB. "
                                f"Hybrid gathers primary direct lighting (default {config_type.integrator}).")
    rendering.add_argument("--path-bounces", type=int, help="Forward scattering depth (1–12).")
    rendering.add_argument("--path-samples", type=int, help="Forward paths per pixel.")
    _add_boolean_argument(rendering, "--denoise-forward",
                          help="For the RGB loss, apply the same target-guided 3x3 filter to the render "
                               "and the reference. Backpropagate through the render filter. Raw metrics stay unfiltered.")
    rendering.add_argument("--path-light-samples", type=int, help="Area-light samples per path vertex.")
    rendering.add_argument("--path-roulette-start", type=int, help="First scattering depth eligible for roulette (13 disables it).")
    rendering.add_argument("--adjoint-bounces", type=int, help="Number of scattering vertices differentiated per path. Path replay defaults to the full forward depth.")
    rendering.add_argument("--adjoint-spp", type=int, help="Override adjoint samples per pixel.")
    rendering.add_argument("--adjoint-shadow-footprint-samples", type=int,
                           help="Material-chart draws for steep opacity gradients on explicit light and continuous scattering connections (default 1, 0 disables).")
    rendering.add_argument("--emitter-samples", type=int, help="Area samples per light and shading vertex.")
    rendering.add_argument("--local-layer-depth-epsilon", type=float,
                           help="Override slab depth h in scene units; must exceed 1e-6.")
    _add_boolean_argument(
        rendering,
        "--share-local-layer-direct-lighting",
        dest="share_local_layer_direct_lighting",
        help="Share one area-light transport vertex and shadow connection across each local slab.",
    )

    densification_schedule = parser.add_argument_group("densification: schedule")
    densification_schedule.add_argument("--densification-seed", type=int,
                                         help="Random seed for split and clone placement.")
    _add_typed_fields(
        densification_schedule,
        int,
        "densification_interval",
        "densify_after",
    )
    _add_boolean_argument(
        densification_schedule,
        "--densification-stats-skip-interval-start",
        "--densification-stats-warmup",
        dest="densification_stats_skip_interval_start",
        help=(
            "Ignore densification gradient stats from the first half of each "
            "densification interval. The older --densification-stats-warmup "
            "spelling is accepted as an alias."
        ),
    )

    densification_signal = parser.add_argument_group("densification: gradient signal")
    _add_boolean_argument(
        densification_signal, "--densification-relative-error",
        help="Use a frozen per-pixel relative-MSE source for densification and disable the albedo boost.",
    )
    _add_boolean_argument(
        densification_signal, "--densification-image-space",
        help="Threshold the footprint translation gradient in normalized [-1,1] image coordinates; disable for world-space scoring.",
    )
    _add_boolean_argument(
        densification_signal, "--densification-full-position",
        help="Include all position derivatives in relative statistics; disable to retain the local footprint signal.",
    )
    densification_signal.add_argument(
        "--densification-radiance-floor", type=float,
        help="Positive linear-RGB floor in the symmetric relative-error normalizer.",
    )
    _add_boolean_argument(
        densification_signal,
        "--densification-downweight-normal-gradients",
        help=(
            "Downweight tangent densification statistics when position gradients "
            "point mostly along the surfel normal. Disabled by default."
        ),
    )

    densification_selection = parser.add_argument_group("densification: candidate selection")
    _add_typed_fields(
        densification_selection,
        float,
        "densification_grad_abs_min",
        "densification_grad_abs_min_final",
    )
    densification_selection.add_argument(
        "--densification-grad-abs-min-decay-start-iteration",
        "--densification-grad-abs-min-iter-start",
        dest="densification_grad_abs_min_decay_start_iteration",
        type=int,
    )
    densification_selection.add_argument(
        "--densification-grad-abs-min-decay-end-iteration",
        "--densification-grad-abs-min-iter-end",
        dest="densification_grad_abs_min_decay_end_iteration",
        type=int,
    )



    densification_split = parser.add_argument_group("densification: split policy")
    _add_typed_fields(
        densification_split,
        float,
        "densification_scale_min",
        "densification_split_scale_factor",
        "densification_max_new_fraction",
        "densification_clone_scale_fraction",
    )
    _add_boolean_argument(
        densification_split, "--densification-use-cloning",
        help="Sample clones of small eligible surfels within their beta footprint, using a scene-relative clone/split size boundary.",
    )
    densification_split.add_argument(
        "--densification-clone-second-view-ratio", type=float,
        help="Minimum second-largest / largest camera score for clones. Zero disables the requirement.",
    )
    densification_split.add_argument(
        "--densification-clone-second-view-start-iteration", type=int,
        help="First global densification decision subject to the second-view requirement.",
    )
    _add_boolean_argument(densification_split, "--densification-verbose")
    _add_boolean_argument(
        densification_split, "--densification-diagnostics",
        help="Record exact per-camera density-window attribution in metrics.csv and NPZ files; requires native one-camera training.",
    )

    pruning = parser.add_argument_group("pruning and topology maintenance")
    pruning.add_argument(
        "--min-surfel-opacity",
        type=float,
        help="Prune trainable surfels with stored opacity strictly below this threshold (default: 0.3); 0 disables opacity pruning.",
    )
    _add_typed_fields(
        pruning,
        int,
        "prune_interval",
        "prune_after",
        "rebuild_bvh_interval",
        "topology_freeze_last_iterations",
    )
    _add_typed_fields(
        pruning,
        float,
        "min_surfel_area",
        "inactive_transport_min_score",
    )

    output = parser.add_argument_group("output and monitoring")
    _add_boolean_argument(output, "--dataset-ground-truth", dest="auto_dataset_ground_truth",
                          help="Use gt.ply from the selected dataset when --gt is omitted.")
    output.add_argument("--viewer-workspace", type=Path, help=argparse.SUPPRESS)
    output.add_argument("--viewer-session", type=Path, help=argparse.SUPPRESS)
    output.add_argument("--viewer-live-interval", type=float, default=1.0,
                        help="Minimum seconds between viewer live scene publications.")
    _add_typed_fields(output, int, "log_interval", "save_interval", "save_ply_files_interval")
    _add_boolean_argument(output, "--save-snapshot-rgb", help="Save the unfiltered forward render as PNG.")
    _add_boolean_argument(output, "--save-snapshot-rgb-denoised",
                          help="Save a denoised training-view PNG from the same forward samples. "
                               "Works independently of --denoise-forward.")
    _add_boolean_argument(
        output, "--save-snapshot-linear-raw",
        help="Save linear raw RGB as float32 EXR and include a denoised EXR if denoised snapshots are enabled.",
    )
    _add_boolean_argument(
        output, "--save-ply-before-densification",
        help="Save PLY one iteration before each scheduled densification instead of periodically; --save-ply-files-interval 0 disables these saves.",
    )
    _add_boolean_argument(
        output,
        "--metrics",
        dest="enable_metrics",
        help="Launch analyze/view_metrics_live.py alongside the optimization.",
    )
    _add_boolean_argument(
        output,
        "--image-preview",
        dest="enable_image_preview",
        help="Launch the live image preview helper while optimizing.",
    )

    mesh = parser.add_argument_group("mesh extraction and evaluation")
    mesh.add_argument(
        "--mesh-extraction-interval",
        "--mesh-checkpoint-interval",
        "--mesh-save-interval",
        "--mesh-interval",
        "--mesh-interval-save",
        dest="mesh_extraction_interval",
        type=int,
        help="Save a mesh checkpoint every N iterations. Use 0 to disable intermediate mesh checkpoints.",
    )
    mesh.add_argument("--mesh-extraction-depth-key", type=str, choices=["median_depth", "mean_depth"])
    _add_boolean_argument(mesh, "--mesh-extraction-use-slab-consensus",
                          help="Use a fitted layer depth for median-depth mesh exports. Omit to inherit the training estimator.")
    mesh.add_argument("--mesh-tsdf-settings", type=Path, metavar="EXTRACTION_JSON",
                      help="Reuse a reference mesh's voxel size, SDF truncation and depth cutoff for all training mesh exports.")
    _add_boolean_argument(mesh, "--mesh-extraction-median-depth-retain-last-hit",
                          help="Keep last-hit depths below the opacity threshold during mesh extraction.")
    mesh.add_argument(
        "--mesh-res", "--mesh-extraction-mesh-res",
        dest="mesh_extraction_mesh_res",
        type=int,
        help="Override mesh extraction resolution (default: 2048).",
    )
    _add_typed_fields(mesh, int, "mesh_extraction_num_cluster",
                      "mesh_albedo_texture_size", "mesh_uv_partitions", "mesh_uv_threads")
    _add_boolean_argument(
        mesh, "--mesh-export-lights",
        help="Include beta-surfel area lights in exported reconstruction GLBs.",
    )
    _add_boolean_argument(
        mesh, "--mesh-export-cameras",
        help="Include scene cameras in exported reconstruction GLBs.",
    )
    _add_boolean_argument(mesh, "--save-final-mesh")
    mesh.add_argument(
        "--ground-truth",
        "--gt",
        dest="ground_truth",
        type=Path,
        help=(
            "Optional ground-truth mesh or point cloud. When set, extracted mesh "
            "checkpoints are evaluated into geometry_metrics.csv."
        ),
    )
    _add_typed_fields(mesh, int, "geometry_samples", "geometry_seed")

    args = parser.parse_args()
    cli_overrides = set(vars(args).keys())

    config = config_type()

    for parameter_name, parameter_value in vars(args).items():
        if not hasattr(config, parameter_name):
            raise RuntimeError(f"CLI argument produced unknown config field: {parameter_name}")
        setattr(config, parameter_name, parameter_value)

    config.output_dir_is_explicit = (
        config.output_dir_is_explicit or "output_dir" in cli_overrides
    )
    config.scene_xml_is_explicit = "scene_xml" in cli_overrides
    config.pointcloud_ply_is_explicit = "pointcloud_ply" in cli_overrides

    configure_checkpoint(config, cli_overrides)
    if not 0.01 <= config.minimum_roughness <= 1.0:
        parser.error("--minimum-roughness must be in [0.01, 1]")
    if config.rgb_asinh_scale is not None and (not math.isfinite(config.rgb_asinh_scale) or config.rgb_asinh_scale <= 0):
        parser.error("--rgb-asinh-scale must be finite and positive")
    if config.densification_seed is not None and not 0 <= config.densification_seed < 2**64:
        parser.error("--densification-seed must be an unsigned 64-bit integer")
    if not 0 <= config.renderer_seed <= 2**31 - 1:
        parser.error("--renderer-seed must be a nonnegative 32-bit signed integer")
    if not (1 <= config.path_bounces <= 12 and 1 <= config.path_samples <= 65536
            and 0 <= config.path_light_samples <= 256 and 1 <= config.path_roulette_start <= 13):
        parser.error("Path sampling settings exceed the renderer's supported ranges")
    if config.adjoint_bounces is not None:
        if config.adjoint_bounces < 0 or (config.integrator != "direct" and config.adjoint_bounces == 0):
            parser.error("--adjoint-bounces must be positive for path replay and nonnegative for direct lighting")
    if config.adjoint_spp is not None and config.adjoint_spp < 1:
        parser.error("--adjoint-spp must be positive")
    if config.adjoint_shadow_footprint_samples is not None and not 0 <= config.adjoint_shadow_footprint_samples <= 256:
        parser.error("--adjoint-shadow-footprint-samples must lie between 0 and 256")
    if config.local_layer_depth_epsilon is not None and (
        not math.isfinite(config.local_layer_depth_epsilon) or config.local_layer_depth_epsilon <= 1e-6
    ):
        parser.error("--local-layer-depth-epsilon must be finite and greater than 1e-6")
    if not math.isfinite(config.min_surfel_opacity) or not 0.0 <= config.min_surfel_opacity <= 1.0:
        parser.error("--min-surfel-opacity must be finite and in [0, 1]")
    if not math.isfinite(config.inactive_transport_min_score) or config.inactive_transport_min_score < 0:
        parser.error("--inactive-transport-min-score must be finite and non-negative")
    if config.topology_freeze_last_iterations < 0:
        parser.error("--topology-freeze-last-iterations must be non-negative")


    if not math.isfinite(config.alpha_loss_weight) or config.alpha_loss_weight < 0:
        parser.error("--alpha-loss-weight must be finite and nonnegative")
    if not math.isfinite(config.densification_radiance_floor) or config.densification_radiance_floor <= 0:
        parser.error("--densification-radiance-floor must be finite and positive")

    if config.densification_image_space and config.densification_full_position:
        parser.error("--densification-image-space requires --no-densification-full-position")
    if not math.isfinite(config.densification_clone_scale_fraction) or config.densification_clone_scale_fraction <= 0:
        parser.error("--densification-clone-scale-fraction must be finite and positive")

    resolve_learning_rates(config)
    try:
        config.validate_clone_second_view()
        config.validate_surfel_bsdf()
    except ValueError as error:
        parser.error(str(error))

    return config
