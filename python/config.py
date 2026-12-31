"""PBdR defaults and validation for rendering and reconstruction."""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass, field, fields
from pathlib import Path

from config_cli import (
    ADJOINT_QUALITY, DENSIFICATION_SPLIT_METHODS, MESH_DEPTH_KEYS, NORMAL_CONSISTENCY_MODES, RGB_OBJECTIVES,
    MAX_LOCAL_SURFEL_HITS, MAX_SPLAT_EVENTS_PER_RAY, RGB_RELATIVE_NORMALIZATIONS, build_parser, parse_overrides,
)


@dataclass(kw_only=True)
class RendererSettingsConfig:
    """Lighting, sampling and surface outputs for the forward and replay passes."""

    integrator: str = "path_tracing"  # direct, hybrid or path_tracing
    logging: int = 3
    # The surfel BSDF is independent of the integrator. For diffuse-only reflection
    # use "lambertian" and set learning_rate_roughness and learning_rate_metalness to 0.
    surfel_bsdf: str = "ggx"
    minimum_roughness: float = 0.16  # Perceptual GGX roughness for trainable materials.
    stable_ggx: bool = True
    ggx_slab_shading_normal: bool = False  # Opacity-weighted shading, retaining each hit's geometry and material.
    # Independently select OIDN(render) or raw linear RGB for each comparison to the
    # original target. Alpha, raw error metrics and snapshot selection are unaffected.
    denoise_forward: bool = True  # Prediction used to report the forward RGB loss.
    denoise_adjoint_source: bool = True  # Prediction used for independent PRB. No OIDN derivative.
    emitter_response_matrix: list[list[float]] | None = None

    # Surface diagnostics and mesh extraction
    surface_depth_use_slab_consensus: bool = False  # Fit ray depth to surfel planes in the opacity-selected layer.
    median_depth_retain_last_hit: bool = False  # Training median depth and depth-derived normals: retain sub-threshold last hits.

    # Camera samples per pixel (SPP), for each active camera. Each adjoint sample
    # measures and replays its own path in PRB, independent of the noisy forward image.
    path_samples: int = 1  # Forward SPP (1–65536). Camera paths for PRB, gather passes for direct.
    adjoint_spp: int = 4  # Backward SPP, independent of denoising.
    renderer_seed: int = 137  # Seed for renderer sampling, independent of camera order.
    path_sample_offset: int = 0  # First PRB sample index. Training advances it each update.
    # Path length for "hybrid" and "path_tracing". The first scattering vertex is depth 1.
    path_bounces: int = 2  # 1–12 vertices. A mirror followed by a lit object needs at least 2.
    # None follows path_bounces. A cap of k differentiates up to k scattering events.
    # Replay visits the next hit automatically for the last connection's geometry and
    # emission. No +1 is needed. A cap above path_bounces is clamped to path_bounces.
    # A shorter cap still includes the full incident light but omits deeper derivatives.
    # Direct lighting always replays the primary gather at depth one.
    adjoint_bounces: int | None = None
    # Up to 3 scatters, store hits and build incident radiance backward by multiplication.
    # False uses streaming PRB with division at every depth. True also skips empty rim sampling.
    adjoint_short_path_cache: bool = True
    # First scattering depth eligible for Russian roulette (1–13). Survivors are reweighted.
    # A value >= path_bounces disables roulette. 13 disables it at every supported depth.
    path_roulette_start: int = 2

    # Light sampling. These counts apply inside a camera sample.
    path_light_samples: int = 1  # PRB explicit light draws per traced vertex (0–256). 0 uses path hits.
    # Direct and hybrid primary gather draws per emitter. Hybrid shares each estimate
    # across four paths. 0 disables the gather and hybrid traces that light.
    emitter_samples: int = 1
    # Optional importance sampling for geometry gradients inside sharp surfel footprints.
    # 0 uses ordinary replay. 1–256 draws target the thin outer ring when 4*exp(beta) <= 0.5
    # on light and continuous scattering connections. PRB recovers incident radiance either way.
    # Ordinary samples can miss almost all of a moving sharp blocker's gradient.
    adjoint_shadow_footprint_samples: int = 0

    # Ray traversal in both passes. A layer groups nearby surfel hits along one ray.
    # Passing through a transparent layer spends a layer visit without a scattering bounce.
    max_splat_events_per_ray: int = 16  # Layer visits per ray segment. A low cap can hide deeper hits.
    max_local_surfel_hits: int = 20     # Members blended in one layer. 1 keeps just one surfel.
    point_hit_batch_size: int = 8       # Core hits per BVH query (1–8). 1 uses scalar traversal.
    # Fetch up to max_local_surfel_hits - 1 additional hits to finish the last layer.
    # Disabling lookahead may split that layer at a batch boundary.
    point_hit_batch_lookahead: bool = True
    # Measure h along the geometric normal or along the ray. This controls both
    # slab membership and the distance skipped by shadow and continuation rays.
    local_layer_depth_mode: str = "normal_distance"
    local_layer_depth_epsilon: float | None = None  # h in scene units (>1e-6). None uses native 0.005.
    local_layer_min_view_cosine: float = 0.05  # normal_distance only. Cap grazing ray length at h / this value.
    local_layer_normal_cosine_threshold: float = -1.0  # Minimum dot of ray-facing normals (−1 to 1). −1 accepts all.
    share_local_layer_direct_lighting: bool = False  # Approximate the gather with one lighting evaluation per layer.
    parallel_bvh_refit: bool = True  # Update the bounding volume hierarchy in parallel after geometry moves.

    @property
    def forward_depth(self) -> int:
        return 1 if self.integrator == "direct" else self.path_bounces

    def path_stride(self) -> int:
        stride = max(self.path_samples, self.adjoint_spp)
        if self.integrator == "hybrid":
            # CameraLightSamples shares a direct-light draw across four indices.
            # Reserve every group touched by either pass, even with a partial first group.
            stride += self.path_sample_offset % 4
            stride += (-stride) % 4
        return stride

    def validate(self, config: OptimizationConfig) -> None:
        if self.integrator not in ("direct", "path_tracing", "hybrid"):
            raise ValueError("integrator must be direct, path_tracing or hybrid")
        int_max = 2**31 - 1
        ranges = {
            "path_samples": (1, 65536), "adjoint_spp": (1, int_max),
            "renderer_seed": (0, int_max), "path_sample_offset": (0, int_max),
            "path_bounces": (1, 12), "path_roulette_start": (1, 13),
            "path_light_samples": (0, 256), "emitter_samples": (0, int_max),
            "adjoint_shadow_footprint_samples": (0, 256),
            "max_splat_events_per_ray": (1, MAX_SPLAT_EVENTS_PER_RAY),
            "max_local_surfel_hits": (1, MAX_LOCAL_SURFEL_HITS), "point_hit_batch_size": (1, 8),
        }
        if self.adjoint_bounces is not None:
            ranges["adjoint_bounces"] = (1, int_max)
        for key, (lo, hi) in ranges.items():
            value = getattr(self, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
        if self.local_layer_depth_mode not in ("symmetric_ray_depth", "normal_distance"):
            raise ValueError("local_layer_depth_mode must be symmetric_ray_depth or normal_distance")
        if not 1e-6 <= self.local_layer_min_view_cosine <= 1:
            raise ValueError("local_layer_min_view_cosine must be in [1e-6, 1]")
        if self.local_layer_depth_epsilon is not None and (
                not math.isfinite(self.local_layer_depth_epsilon) or self.local_layer_depth_epsilon <= 1e-6):
            raise ValueError("local_layer_depth_epsilon must be finite and greater than 1e-6")
        if not -1 <= self.local_layer_normal_cosine_threshold <= 1:
            raise ValueError("local_layer_normal_cosine_threshold must be in [-1, 1]")
        if self.surfel_bsdf not in ("lambertian", "ggx"):
            raise ValueError("surfel_bsdf must be 'lambertian' or 'ggx'")
        if self.ggx_slab_shading_normal and (self.integrator != "path_tracing" or self.surfel_bsdf != "ggx"):
            raise ValueError("--ggx-slab-shading-normal requires --integrator path_tracing and --surfel-bsdf ggx")
        if self.surfel_bsdf != "ggx" and (
            config.learning_rate_roughness > 0.0 or config.learning_rate_metalness > 0.0
        ):
            raise ValueError("Positive roughness or metalness learning rates require --surfel-bsdf ggx")
        if not 0.01 <= self.minimum_roughness <= 1.0:
            raise ValueError("--minimum-roughness must be in [0.01, 1]")
        if self.emitter_response_matrix is not None:
            matrix = self.emitter_response_matrix
            if (len(matrix) != 3 or any(len(row) != 3 for row in matrix)
                    or any(not math.isfinite(v) or v < 0 for row in matrix for v in row)):
                raise ValueError("emitter_response_matrix requires three rows of three finite nonnegative sensitivities")

    def as_dict(self, config: OptimizationConfig) -> dict:
        """Resolve automatic depth and return only settings consumed by the native engine."""
        self.validate(config)
        settings = {key: getattr(self, key) for key in NATIVE_RENDERER_FIELDS
                    if getattr(self, key) is not None}
        settings.update({key: getattr(config, key) for key in REGULARIZER_FIELDS})
        settings.update(
            path_bounces=self.forward_depth,
            adjoint_bounces=min(self.adjoint_bounces or self.forward_depth, self.forward_depth),
            enable_primal_activity_tracking=config.prune_interval > 0 and config.inactive_transport_min_score > 0,
        )
        return settings


RENDERER_FIELDS = tuple(f.name for f in fields(RendererSettingsConfig))
NATIVE_RENDERER_FIELDS = tuple(
    key for key in RENDERER_FIELDS if key not in ("minimum_roughness", "denoise_forward", "denoise_adjoint_source")
)
REGULARIZER_FIELDS = (
    "depth_distort_weight", "depth_distort_world_space",
    "normal_consistency_mode", "normal_consistency_weight", "normal_from_depth_use_mean_depth",
    "intra_slab_depth_weight",
)


@dataclass
class OptimizationConfig:
    """Training inputs, objectives, optimizer, topology schedule and outputs."""

    renderer_settings: RendererSettingsConfig = field(default_factory=RendererSettingsConfig, kw_only=True)

    # Camera selection per update.
    # To use every view, set this and densification_diagnostics to False.
    one_camera_per_iteration: bool = True
    camera_sampling_mode: str = "round_robin"  # "round_robin" visits in order. "random" shuffles each cycle.
    camera_sampling_seed: int = 0  # Seed for the shuffled camera order.

    # Inputs and run location
    assets_root: Path = Path("../Assets")
    scene_xml: str = "cbox_custom.xml"
    pointcloud_ply: str = "initial.ply"
    dataset_path: Path = Path("./Output/target")
    target_color_space: str = "linear"
    rgb_objective: str = "linear"
    rgb_huber_delta: float = 0.1  # Threshold after any relative normalization.
    rgb_relative_huber_tail: str = "linear"  # Above delta for relative_huber only.
    rgb_relative_normalization: str = "reference"  # Shared RGB RMS scale for relative_huber.
    rgb_relative_anchor: float = 0.1  # Residual scale for relative Huber and relative L2.
    rgb_relative_floor: float = 0.02  # Smooth floor on RMS radiance.
    output_dir: Path = Path("OptimizationOutput")
    checkpoint: Path | None = None

    # Execution
    device: str = "cpu"
    iterations: int = 30_000
    optimizer_type: str = "adam"
    use_device_training_step: bool = True
    profile_iterations: bool = False

    # Optimizer: base learning rates
    # Uniform multiplier applied to every component learning rate below.
    learning_rate: float = 1.0
    learning_rate_position: float = 0.00016
    use_position_lr_scene_scale: bool = True  # Multiply position LR by 1.1 * training-camera radius.
    learning_rate_rotation: float = 0.01
    learning_rate_scale: float = 0.004
    learning_rate_albedo: float = 0.001
    learning_rate_opacity: float = 0.003
    learning_rate_beta: float = 0.0005
    # Positive material rates require surfel_bsdf="ggx".
    learning_rate_roughness: float = 0.001
    learning_rate_metalness: float = 0.0005
    learning_rate_emission: float = 0.0
    optimize_emitter_geometry: bool = False

    # Position learning-rate schedule
    use_position_lr_decay: bool = True
    position_lr_decay_exponential: bool = True  # Use exponential position decay. False selects linear decay.
    position_lr_scale_init: float = 1.0
    position_lr_scale_final: float = 0.01
    lr_decay_start_iteration: int = 0
    lr_decay_max_steps: int = 30_000  # Hold the final position rate after this many decay steps.

    # Surface regularizers and camera coverage
    depth_distort_weight: float = 0.05
    depth_distort_world_space: bool = True  # Use camera-forward depth in scene units. False selects 2DGS NDC.
    depth_distort_start_iteration: int = 2_000
    normal_consistency_mode: str = "2dgs"
    normal_consistency_weight: float = 0.002
    normal_from_depth_use_mean_depth: bool = False
    normal_consistency_start_iteration: int = 2_000
    # PGSR round-trip pixel reprojection on a second training view.
    multi_view_geo_weight: float = 0.0
    multi_view_geo_start_iteration: int = 7_001
    multi_view_pixel_noise_th: float = 1.0
    multi_view_num: int = 8
    multi_view_max_angle: float = 30.0  # Degrees between camera forward directions.
    multi_view_min_dis: float = 0.01  # Camera baseline limits in scene units.
    multi_view_max_dis: float = 1.5
    # Differentiates opacity and footprint geometry; zero disables this term.
    alpha_loss_weight: float = 0.0
    alpha_loss_start_iteration: int = 1000  # Global iteration at which alpha loss becomes active.
    alpha_loss_absolute: bool = True  # False selects half squared error.
    alpha_loss_opacity_only: bool = True  # Detach position, rotation, scales, and beta for alpha loss.
    alpha_loss_beta_gradients: bool = True  # Ignored when alpha_loss_opacity_only is enabled.
    alpha_loss_black_background: bool = False  # Infer zero target coverage for black RGB pixels.
    use_opacity_masks: bool = False  # Use explicit coverage targets (PNG emitter masks or ORB coverage arrays).
    intra_slab_depth_weight: float = 0.0

    # Pruning and topology maintenance
    min_surfel_area: float = math.pi * 1.0e-4  # Absolute pruning threshold when delayed refinement is off.
    min_surfel_opacity: float = 0.2  # Strict opacity < threshold; 0 disables opacity pruning.
    topology_freeze_last_iterations: int = 0  # 0 disables the final densification/pruning freeze.
    prune_interval: int = 100
    prune_after: int = 0
    prune_near_frustum: float | None = None  # Axial depth in scene units. None uses each near_clip, 0 disables.
    # Mean support per sampled view, counting misses as zero. Set to 0 to disable pruning by transport.
    inactive_transport_min_score: float = 0.625
    # Delayed refinement only. An automatic end follows the change in footprint area.
    inactive_transport_min_score_start: float = 0.625
    inactive_transport_min_score_end: float | None = None

    # Densification: schedule
    # Schedule split radius, pruning area, clone boundary and enabled transport pruning from the cameras.
    densification_delayed_refinement: bool = True
    # Global steps. Omitted endpoints use one third and two thirds of the full run.
    densification_delayed_refinement_start_iteration: int | None = None
    densification_delayed_refinement_end_iteration: int | None = None
    densification_seed: int | None = 42  # Torch seed for placing split and clone children.
    densification_interval: int = 200
    rebuild_bvh_interval: int = 0  # Minimum steps between rebuilds at densification checks. 0 skips optional rebuilds.
    densify_after: int = 0
    densification_stats_skip_interval_start: bool = False  # Only collect stats during the last half of the densification interval

    # Densification: gradient signal
    densification_image_space: bool = True  # Use normalized [-1,1] image translation coordinates.
    densification_abs_gradient: bool = False  # Rectify x and y per pixel before camera reduction.
    densification_downweight_normal_gradients: bool = False  # Signed scores only. Ignored for AbsGrad.
    densification_max_new_fraction: float = 1.0
    densification_min_observation_fraction: float = 0.0
    densification_verbose: bool = False
    # Optional per-camera decision attribution in metrics.csv and NPZ snapshots.
    # Requires device training with one camera per iteration; never changes selection.
    densification_diagnostics: bool = True

    # Threshold units follow densification_image_space (normalized image or world).
    densification_grad_abs_min: float = 0.00004
    densification_grad_abs_min_final: float = 0.00004
    densification_grad_abs_min_decay_start_iteration: int = 0
    densification_grad_abs_min_decay_end_iteration: int = 0
    densification_split_scale_factor: float = 1.6  # Radius divisor for beta_footprint splitting.
    densification_scale_min: float = 0.0  # Minimum child radius per axis. Zero keeps only the numerical limit.
    densification_use_cloning: bool = True  # Split eligible surfels. Enable to clone small ones within their beta footprint.
    densification_clone_scale_fraction: float = 0.003  # Clone when max(su,sv) <= this * training-camera extent.
    densification_clone_second_view_ratio: float = 0.40  # Zero disables the second-view requirement.
    densification_clone_second_view_start_iteration: int = 0
    densification_split_max_camera_share: float = 1.0  # 1 disables the split-only limit.

    # Mesh extraction and evaluation
    mesh_extraction_interval: int = 0  # Final export is controlled separately by save_final_mesh.
    mesh_min_free_vram_gib: float = 5.0
    mesh_vram_wait_seconds: float = 600.0
    mesh_oom_retries: int = 2
    mesh_tsdf_settings: Path | None = None
    mesh_extraction_depth_key: str = "median_depth"
    mesh_export_learned_normals: bool = False
    mesh_extraction_use_slab_consensus: bool | None = None
    mesh_extraction_median_depth_retain_last_hit: bool = False
    mesh_extraction_mesh_res: int = 2048
    mesh_extraction_num_cluster: int = 0  # Zero keeps all triangles in training exports.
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
    metrics_flush_interval: int = 1  # Batch CSV and MLS writes for non-interactive training.
    # Save selected images every N updates and on the last update. 0 skips those
    # periodic saves. Initial, first-update and final snapshots are separate.
    save_interval: int = 5
    # When enabled (> 0), also save the first iteration, matching image snapshots.
    save_ply_files_interval: int = 100
    # Debug snapshots at the iteration immediately before the next scheduled
    # densification, replacing periodic PLY saves. Interval 0 still disables saves.
    save_ply_before_densification: bool = False
    save_snapshot_rgb: bool = False  # Display PNG of the unfiltered forward render.
    save_snapshot_rgb_denoised: bool = False  # OIDN prediction for training views, independent of both loss switches.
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
    viewer_live_interval: float = 10.0

    # Pass the following settings by name to preserve the existing positional arguments.
    _: KW_ONLY

    # Auxiliary linear RGB loss on patch sums, normalized by each view's target energy.
    multiscale_hdr_weight: float = 0.0
    multiscale_hdr_scales: list[int] = field(default_factory=lambda: [4, 8, 16])
    multiscale_hdr_exclude_emitters: bool = True  # Omit masks/<camera>.png only from this term.

    # Fit the emitter surfels against the camera silhouettes without any fixed scene geometry.
    emitter_reconstruction: bool = False
    # Use a fitted lamp as fixed lighting for an ordinary scene reconstruction.
    emitter_reconstruction_output: Path | None = None
    emitter_representation: str = "surfels"

    # Global quadratic patch regularizer, independent of the camera losses.
    mls_weight: float = 0.003112014732766925
    mls_start_iteration: int = 7_000
    mls_full_iteration: int = 20_000
    mls_eta: float = 0.25
    mls_radius_scale: float = 1.0
    mls_candidates: int = 32
    mls_rebuild_interval: int = 50
    mls_align_signs: bool = False
    mls_diagnostics: bool = False

    densification_split_method: str = "ev_split"
    densification_ev_split_reduce_opacity: bool = True  # Preserve integrated opacity across both children.

    def delayed_refinement_window(self, total_iterations: int) -> tuple[float, float]:
        """Resolve the global interval, including steps before a checkpoint."""
        start = self.densification_delayed_refinement_start_iteration
        end = self.densification_delayed_refinement_end_iteration
        if any(v is not None and (type(v) is not int or v < 0) for v in (start, end)):
            raise ValueError("Delayed refinement endpoints must be nonnegative integer steps")
        if start is None:
            start = total_iterations / 3
        if end is None:
            end = 2 * total_iterations / 3
        if end <= start:
            raise ValueError("Delayed refinement end iteration must be greater than its start iteration")
        return start, end

    def supports_mls(self) -> bool:
        return self.use_device_training_step and self.optimizer_type.lower() == "adam"

    def multiscale_hdr_options(self) -> dict:
        """Shared native training and NumPy snapshot settings, absent for legacy runs."""
        if not self.multiscale_hdr_weight:
            return {}
        return {
            "multiscale_hdr_weight": self.multiscale_hdr_weight,
            "multiscale_hdr_scales": self.multiscale_hdr_scales,
            "multiscale_hdr_exclude_emitters": self.multiscale_hdr_exclude_emitters,
        }

    def validate(self) -> None:
        if self.emitter_representation not in ("mesh", "surfels"):
            raise ValueError("emitter_representation must be mesh or surfels")
        if self.emitter_representation == "mesh" and self.emitter_reconstruction_output is None:
            raise ValueError("Mesh lighting requires --emitter-reconstruction-output")
        if self.emitter_reconstruction_output is not None:
            if self.emitter_reconstruction:
                raise ValueError("Cannot fit emitters and use a fixed emitter reconstruction in the same run")
            self.learning_rate_emission = 0.0
            self.optimize_emitter_geometry = False
        self.renderer_settings.validate(self)
        if self.normal_consistency_mode not in NORMAL_CONSISTENCY_MODES:
            raise ValueError(f"normal_consistency_mode must be one of {NORMAL_CONSISTENCY_MODES}")
        if self.normal_consistency_mode == "pgsr_plane" and self.normal_from_depth_use_mean_depth:
            raise ValueError("pgsr_plane requires normal_from_depth_use_mean_depth: false")
        if not math.isfinite(self.multi_view_geo_weight) or self.multi_view_geo_weight < 0:
            raise ValueError("multi_view_geo_weight must be finite and nonnegative")
        for name in ("multi_view_geo_start_iteration", "multi_view_num"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.multi_view_pixel_noise_th) or self.multi_view_pixel_noise_th <= 0:
            raise ValueError("multi_view_pixel_noise_th must be finite and positive")
        if not 0 < self.multi_view_max_angle <= 180:
            raise ValueError("multi_view_max_angle must be in (0, 180] degrees")
        if not 0 <= self.multi_view_min_dis < self.multi_view_max_dis < math.inf:
            raise ValueError("Expected finite 0 <= multi_view_min_dis < multi_view_max_dis")
        if self.multi_view_geo_weight:
            if not (self.one_camera_per_iteration and self.use_device_training_step and self.optimizer_type.lower() == "adam"):
                raise ValueError("Multi-view geometry requires one_camera_per_iteration and device Adam")
            if (self.normal_consistency_mode != "pgsr_plane" or not 0 < self.normal_consistency_weight < math.inf
                    or self.multi_view_geo_start_iteration < self.normal_consistency_start_iteration):
                raise ValueError("Multi-view geometry requires active pgsr_plane normal consistency from its first step")
        if self.mesh_extraction_depth_key not in MESH_DEPTH_KEYS:
            raise ValueError(f"mesh_extraction_depth_key must be one of {MESH_DEPTH_KEYS}")
        for name in ("mesh_min_free_vram_gib", "mesh_vram_wait_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.mesh_oom_retries) is not int or self.mesh_oom_retries < 0:
            raise ValueError("mesh_oom_retries must be a nonnegative integer")
        if self.densification_split_method not in DENSIFICATION_SPLIT_METHODS:
            raise ValueError(f"densification_split_method must be one of {DENSIFICATION_SPLIT_METHODS}")
        if type(self.rebuild_bvh_interval) is not int or self.rebuild_bvh_interval < 0:
            raise ValueError("rebuild_bvh_interval must be a nonnegative integer")
        if type(self.metrics_flush_interval) is not int or self.metrics_flush_interval < 1:
            raise ValueError("metrics_flush_interval must be a positive integer")
        if not 0.0 <= self.densification_min_observation_fraction <= 1.0:
            raise ValueError("densification_min_observation_fraction must be in [0, 1]")
        if not 0.0 <= self.densification_clone_second_view_ratio <= 1.0:
            raise ValueError("densification_clone_second_view_ratio must be in [0, 1]")
        if not 0.0 < self.densification_split_max_camera_share <= 1.0:
            raise ValueError("densification_split_max_camera_share must be in (0, 1]")
        if self.densification_clone_second_view_start_iteration < 0:
            raise ValueError("densification_clone_second_view_start_iteration must be non-negative")

        if self.camera_sampling_mode not in ("round_robin", "random"):
            raise ValueError("camera_sampling_mode must be round_robin or random")
        if not isinstance(self.camera_sampling_seed, int) or self.camera_sampling_seed < 0:
            raise ValueError("camera_sampling_seed must be a nonnegative integer")

        if self.rgb_objective not in RGB_OBJECTIVES:
            raise ValueError(f"rgb_objective must be one of {RGB_OBJECTIVES}")
        if self.rgb_objective in ("relative_huber", "relative_l2") and self.target_color_space != "linear":
            raise ValueError("Relative RGB objectives require linear RGB targets")
        if self.rgb_relative_huber_tail not in ("linear", "sqrt"):
            raise ValueError("rgb_relative_huber_tail must be 'linear' or 'sqrt'")
        if self.rgb_relative_normalization not in RGB_RELATIVE_NORMALIZATIONS:
            raise ValueError(f"rgb_relative_normalization must be one of {RGB_RELATIVE_NORMALIZATIONS}")
        for name in ("rgb_relative_anchor", "rgb_relative_floor"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")
        if not math.isfinite(self.rgb_huber_delta) or self.rgb_huber_delta <= 0:
            raise ValueError("--rgb-huber-delta must be finite and positive")
        if (type(self.multiscale_hdr_weight) not in (int, float)
                or not math.isfinite(self.multiscale_hdr_weight) or self.multiscale_hdr_weight < 0):
            raise ValueError("multiscale_hdr_weight must be finite and nonnegative")
        scales = self.multiscale_hdr_scales
        if (not isinstance(scales, list) or not scales
                or any(type(side) is not int or not 1 <= side <= 65535 for side in scales)
                or len(set(scales)) != len(scales)):
            raise ValueError("multiscale_hdr_scales must be a nonempty list of distinct integers in [1, 65535]")
        if type(self.multiscale_hdr_exclude_emitters) is not bool:
            raise ValueError("multiscale_hdr_exclude_emitters must be a boolean")
        if self.densification_seed is not None and not 0 <= self.densification_seed < 2**64:
            raise ValueError("--densification-seed must be an unsigned 64-bit integer")
        if not math.isfinite(self.min_surfel_opacity) or not 0.0 <= self.min_surfel_opacity <= 1.0:
            raise ValueError("--min-surfel-opacity must be finite and in [0, 1]")
        if not math.isfinite(self.min_surfel_area) or self.min_surfel_area < 0:
            raise ValueError("--min-surfel-area must be finite and non-negative")
        validate_near_frustum_threshold(self.prune_near_frustum)
        if not math.isfinite(self.densification_scale_min) or self.densification_scale_min < 0:
            raise ValueError("--densification-scale-min must be finite and non-negative")
        if not math.isfinite(self.inactive_transport_min_score) or self.inactive_transport_min_score < 0:
            raise ValueError("--inactive-transport-min-score must be finite and non-negative")
        for name in ("inactive_transport_min_score_start", "inactive_transport_min_score_end"):
            value = getattr(self, name)
            if value is None and name == "inactive_transport_min_score_end":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.densification_delayed_refinement:
            self.delayed_refinement_window(self.resume_iteration_offset + self.iterations)
        if self.topology_freeze_last_iterations < 0:
            raise ValueError("--topology-freeze-last-iterations must be non-negative")
        if not math.isfinite(self.alpha_loss_weight) or self.alpha_loss_weight < 0:
            raise ValueError("--alpha-loss-weight must be finite and nonnegative")
        if self.emitter_reconstruction and not self.use_opacity_masks:
            raise ValueError("Emitter reconstruction requires --use-opacity-masks for masks/<camera>.png")
        if self.use_opacity_masks:
            if self.alpha_loss_black_background:
                raise ValueError("Explicit opacity masks cannot be combined with --alpha-loss-black-background")
            if self.alpha_loss_weight == 0:
                raise ValueError("--use-opacity-masks requires a positive --alpha-loss-weight")
        if not math.isfinite(self.mls_weight) or self.mls_weight < 0:
            raise ValueError("--mls-weight must be finite and nonnegative")
        if not math.isfinite(self.mls_eta) or self.mls_eta <= 0:
            raise ValueError("--mls-eta must be finite and positive")
        if not math.isfinite(self.mls_radius_scale) or self.mls_radius_scale <= 0:
            raise ValueError("--mls-radius-scale must be finite and positive")
        if type(self.mls_candidates) is not int or not 6 <= self.mls_candidates <= 32:
            raise ValueError("--mls-candidates must be an integer in [6, 32]")
        if type(self.mls_rebuild_interval) is not int or self.mls_rebuild_interval < 1:
            raise ValueError("--mls-rebuild-interval must be a positive integer")
        if (type(self.mls_start_iteration) is not int or type(self.mls_full_iteration) is not int
                or not 0 <= self.mls_start_iteration <= self.mls_full_iteration):
            raise ValueError("MLS requires 0 <= mls_start_iteration <= mls_full_iteration")
        if (self.mls_weight or self.mls_diagnostics) and not self.supports_mls():
            raise ValueError("Quadratic MLS requires the device Adam training step. "
                             "Use --mls-weight 0 --no-mls-diagnostics to disable it.")
        if self.mls_diagnostics and self.alpha_loss_weight and not self.alpha_loss_opacity_only:
            raise ValueError("MLS RGB calibration requires alpha geometry gradients disabled")
        if self.densification_abs_gradient and not self.densification_image_space:
            raise ValueError("--densification-abs-gradient requires --densification-image-space")
        rs = self.renderer_settings
        if self.densification_abs_gradient and (
            rs.integrator != "path_tracing" or not rs.adjoint_short_path_cache
            or rs.path_bounces > 3 or rs.adjoint_spp > 32 or rs.adjoint_shadow_footprint_samples
        ):
            raise ValueError("--densification-abs-gradient requires grouped path replay "
                             "(cached path tracing, <=3 bounces, <=32 adjoint spp, no shadow rim draws)")
        if not math.isfinite(self.densification_clone_scale_fraction) or self.densification_clone_scale_fraction <= 0:
            raise ValueError("--densification-clone-scale-fraction must be finite and positive")


def validate_near_frustum_threshold(threshold: float | None) -> None:
    if threshold is not None and (type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0):
        raise ValueError("--prune-near-frustum must be a finite non-negative distance or null")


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


def parse_args(config_type: type[OptimizationConfig] = OptimizationConfig, *,
               argv: list[str] | None = None) -> OptimizationConfig:
    """Apply YAML and then CLI overrides to fresh or restored settings."""
    config = config_type()
    parser = build_parser(config)
    overrides = parse_overrides(parser, argv)
    config_path = overrides.pop("config", None)
    if config_path is not None:
        from config_yaml import load_yaml_overrides
        overrides = load_yaml_overrides(config_path.expanduser(), config, parser) | overrides
    for key, value in overrides.items():
        target = config.renderer_settings if key in RENDERER_FIELDS else config
        if not hasattr(target, key):
            raise RuntimeError(f"Unknown config field from CLI: {key}")
        setattr(target, key, value)

    config.output_dir_is_explicit |= "output_dir" in overrides
    config.scene_xml_is_explicit |= "scene_xml" in overrides
    config.pointcloud_ply_is_explicit |= "pointcloud_ply" in overrides
    if config.checkpoint is not None:
        from config_checkpoint import configure_checkpoint
        configure_checkpoint(config, set(overrides))
    elif "mls_weight" not in overrides and not config.supports_mls():
        # Host training and SGD have no MLS implementation. Still reject explicit requests.
        config.mls_weight = 0.0

    # Record the effective normalization even when resuming an older Huber preset.
    if config.rgb_objective == "relative_l2":
        config.rgb_relative_normalization = "detached_max"

    if config.renderer_settings.integrator == "direct" and (
        overrides.get("path_bounces", 1) != 1 or overrides.get("adjoint_bounces") not in (None, 1)
    ):
        parser.error("Direct lighting uses one bounce. Choose hybrid or path_tracing to set a longer path.")
    try:
        resolve_learning_rates(config)
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    return config
