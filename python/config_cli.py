"""Command-line options and sampling presets for PBdR training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import OptimizationConfig

ADJOINT_QUALITY = dict(draft=1, preview=2, balanced=4, final=8)
MAX_SPLAT_EVENTS_PER_RAY = 64
MAX_LOCAL_SURFEL_HITS = 32
DENSIFICATION_SPLIT_METHODS = ("beta_footprint", "ev_split")
NORMAL_CONSISTENCY_MODES = ("pgsr", "2dgs")
MESH_DEPTH_KEYS = ("median_depth", "mean_depth", "front_depth")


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


def _add_sampling_arguments(parser) -> None:
    sampling = parser.add_argument_group("sampling and work")
    sampling.add_argument("--forward-spp", "--path-samples", dest="path_samples", type=int,
                          help="Forward paths or direct gathers per pixel per update (1–65536).")
    adjoint = sampling.add_mutually_exclusive_group()
    adjoint.add_argument("--adjoint-spp", type=int, help="Independent backward samples per pixel per update.")
    adjoint.add_argument("--adjoint-quality", choices=ADJOINT_QUALITY,
                         help="Full-depth path replay with 1, 2, 4 or 8 independent samples per pixel.")
    sampling.add_argument("--training-order", type=int, choices=(2, 3),
                          help="Path tracing with matched replay depth, 1 forward and 1 adjoint SPP, "
                               "1 light draw, 1 rim draw, no early roulette, OIDN prediction with target-weighted "
                               "loss. Explicit sampling and loss flags override these defaults.")
    sampling.add_argument("--renderer-seed", type=int, help="Random seed for the renderer.")
    sampling.add_argument("--path-sample-offset", type=int, help="First PRB path index. Advances each update.")
    sampling.add_argument("--path-bounces", type=int, help="Maximum scattering vertices per camera path (1–12).")
    sampling.add_argument("--adjoint-bounces", type=lambda v: None if v in ("full", "auto") else int(v),
                          help="PRB scattering derivative depth. 'full' follows forward depth. Replay adds the endpoint automatically.")
    _add_boolean_argument(sampling, "--adjoint-short-path-cache",
                          help="Reuse vertices for orders 1–3. Disable for reference replay without rim screening.")
    sampling.add_argument("--path-roulette-start", type=int,
                          help="First continuation depth eligible for Russian roulette (1–13). 13 disables it.")
    sampling.add_argument("--path-light-samples", type=int, help="Explicit light draws per traced vertex (0–256).")
    sampling.add_argument("--emitter-samples", type=int, help="Gather draws per emitter. 0 disables the gather.")
    sampling.add_argument("--adjoint-shadow-footprint-samples", type=int,
                          help="Optional geometry-gradient draws near sharp surfel rims (0–256). 0 uses ordinary replay.")
    sampling.add_argument("--max-splat-events-per-ray", type=int,
                          help=f"Layer visits per ray segment (1–{MAX_SPLAT_EVENTS_PER_RAY}).")
    sampling.add_argument("--max-local-surfel-hits", type=int,
                          help=f"Surfel hits blended per layer (1–{MAX_LOCAL_SURFEL_HITS}).")
    sampling.add_argument("--point-hit-batch-size", type=int, help="Core BVH hits per query. 1 uses scalar traversal (1–8).")
    _add_boolean_argument(sampling, "--point-hit-batch-lookahead", help="Fetch extra hits to finish the last layer in a batch.")
    sampling.add_argument("--local-layer-depth-mode", choices=["symmetric_ray_depth", "normal_distance"],
                          help="Group hits by distance along the ray or to the anchor plane.")
    sampling.add_argument("--local-layer-depth-epsilon", type=float, help="Layer tolerance h in scene units (>1e-6).")
    sampling.add_argument("--local-layer-min-view-cosine", type=float,
                          help="In normal_distance mode, cap the grazing ray interval at h divided by this value "
                               "(1e-6 to 1, default 0.05 for 20h).")
    sampling.add_argument("--local-layer-normal-cosine-threshold", type=float,
                          help="Minimum dot of ray-facing layer normals (-1 disables rejection).")
    _add_boolean_argument(sampling, "--share-local-layer-direct-lighting",
                          help="Approximate the gather with one lighting evaluation per layer.")
    _add_boolean_argument(sampling, "--parallel-bvh-refit", help="Refit the BVH in parallel after moving geometry.")
    _add_boolean_argument(sampling, "--one-camera-per-iteration",
                          help="Use one training view per update. All views require --no-densification-diagnostics.")
    sampling.add_argument("--camera-sampling-mode", choices=["round_robin", "random"], help="Cycle in order or shuffle each cycle.")
    sampling.add_argument("--camera-sampling-seed", type=int, help="Seed for shuffled view order.")
    _add_boolean_argument(sampling, "--scale-single-camera-gradients", help="Scale single-view gradients by the view count.")


def _add_inputs_arguments(parser, config) -> None:
    inputs = parser.add_argument_group("inputs and run")
    inputs.add_argument("--config", type=Path, metavar="FILE",
                        help="Load training hyperparameters from a YAML preset. "
                             "Explicit command-line options take precedence.")
    inputs.add_argument("--assets-root", type=Path)
    inputs.add_argument("--scene", "--scene-xml", dest="scene_xml", type=str)
    inputs.add_argument("--pointcloud", "--ply", dest="pointcloud_ply", type=str)
    inputs.add_argument("-s", "--dataset-path", type=Path)
    _add_boolean_argument(inputs, "--emitter-reconstruction",
                          help="Fit emitter_surfels.ply using only scene cameras and masks/<camera>.png. "
                               "See config/emitter_default.yaml for the associated training settings.")
    inputs.add_argument("--emitter-reconstruction-output", type=Path, metavar="RUN_OR_PLY",
                        help="Replace scene mesh lights and prior emitting points with fixed surfels "
                             "from an emitter reconstruction directory or emitter-only PLY.")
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
            f"the larger of {config.iterations} and the saved schedule's end, "
            "except that emitter runs keep their saved target. "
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


def _add_optimizer_arguments(parser, config) -> None:
    optimizer = parser.add_argument_group("optimizer and learning-rate schedule")
    optimizer.add_argument(
        "--iterations", type=int,
        help=f"Total target iteration, including checkpoint iterations (default: {config.iterations}).",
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


def _add_objective_arguments(parser, config) -> None:
    objective = parser.add_argument_group("objective and regularizers")
    objective.add_argument("--rgb-objective", choices=("asinh", "linear", "target", "huber", "relative_huber"),
                           help="Asinh compresses highlight residuals. Target weights linear residuals "
                                "using the asinh slope at the reference. Linear uses radiance half-MSE. "
                                "Relative Huber multiplies RGB residuals by anchor / hypot(target RMS, floor) before Huber.")
    objective.add_argument("--radiance-scaling", choices=("known_lighting", "unscaled"),
                           help="Known lighting uses emitted flux for RGB and independent normalized weight pairs "
                                "for regularization and densification. Unscaled keeps preset units.")
    objective.add_argument("--densification-flux-weight", type=float,
                           help="Flux weight in the geometric mean for densification, paired with the P75 weight.")
    objective.add_argument("--densification-p75-weight", type=float,
                           help="Target RGB RMS 75th percentile weight in the geometric mean for densification.")
    objective.add_argument("--regularization-flux-weight", type=float,
                           help="Flux weight in the arithmetic mean for penalties, paired with the median weight.")
    objective.add_argument("--regularization-median-weight", type=float,
                           help="Target RGB RMS median weight in the arithmetic mean for penalties.")
    objective.add_argument("--rgb-relative-anchor", type=float,
                           help="Global radiance anchor before lighting scaling (relative Huber).")
    objective.add_argument("--rgb-relative-floor", type=float,
                           help="Smooth reference RMS floor before lighting scaling (relative Huber).")
    objective.add_argument("--rgb-huber-delta", type=float,
                           help="Positive Huber threshold in linear radiance units.")
    objective.add_argument("--rgb-relative-huber-tail", choices=("linear", "sqrt"),
                           help="Above delta, relative Huber uses a constant slope (linear) or a slope "
                                "that falls with the inverse square root of the normalized error (sqrt).")
    _add_boolean_argument(objective, "--rgb-highlight-weighting",
                          help="Weight each pixel's RGB loss and adjoint using its target luminance "
                               "and the initialized emitters' direct diffuse bound.")
    objective.add_argument("--rgb-highlight-floor", type=float,
                           help="Minimum RGB adjoint weight for bright highlights throughout the run.")
    objective.add_argument("--rgb-highlight-bound-fraction", type=float,
                           help="Fraction of the direct white diffuse bound used as the brightness reference. "
                                "Smaller values dampen fainter highlights. Use 1 for the full bound.")
    _add_boolean_argument(objective, "--rgb-highlight-use-initialization-bounds",
                          help="Limit the diffuse lighting bound along each training ray to the volume in "
                               "initialization.json. Use only if this box contains the reconstructed surfaces.")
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
    _add_boolean_argument(
        objective, "--alpha-loss-beta-gradients",
        help="Allow the camera alpha loss to update beta when geometry gradients are enabled.",
    )
    _add_boolean_argument(
        objective, "--use-opacity-masks",
        help="Use opacity_masks/<camera>.alpha.npz, or masks/<camera>.png for emitter reconstruction.",
    )
    _add_boolean_argument(
        objective, "--alpha-loss-black-background",
        help="Treat pixels with no positive linear RGB channel as transparent for the alpha loss. "
             "Use only for images captured against black. The default assumes opaque RGB targets.",
    )
    _add_typed_fields(
        objective,
        float,
        "normal_consistency_weight",
        "depth_distort_weight",
        "alpha_loss_weight",
        "intra_slab_depth_weight",
    )
    objective.add_argument("--mls-weight", type=float,
                           help=f"Peak quadratic MLS weight (default {config.mls_weight}). Use 0 to disable the loss.")
    objective.add_argument("--mls-start-iteration", type=int,
                           help=f"Start the linear ramp after this global iteration (default {config.mls_start_iteration}).")
    objective.add_argument("--mls-full-iteration", type=int,
                           help=f"First full-strength global iteration (default {config.mls_full_iteration}).")
    objective.add_argument("--mls-eta", type=float, help="Normal to height weight inside each patch (0.25).")
    objective.add_argument("--mls-radius-scale", type=float,
                           help="Multiply the MLS support radius 3 * sqrt(su * sv) within the candidate list (1.0).")
    objective.add_argument("--mls-candidates", type=int, help="Nearest non-emissive centers including self (6–32).")
    objective.add_argument("--mls-rebuild-interval", type=int, help="Maximum active steps per neighbor search (50).")
    _add_boolean_argument(objective, "--mls-align-signs", help="Align unoriented normals subject to a sheet offset test.")
    _add_boolean_argument(objective, "--mls-diagnostics",
                          help="Measure unweighted MLS and RGB norms from the start iteration, even at zero weight.")
    objective.add_argument("--alpha-loss-start-iteration", type=int)
    objective.add_argument("--depth-distort-start-iteration", type=int)
    objective.add_argument("--normal-consistency-start-iteration", type=int)
    objective.add_argument("--normal-consistency-mode", choices=NORMAL_CONSISTENCY_MODES,
                           help="Use PGSR camera-space L1 or 2DGS opacity-weighted normal alignment.")
    _add_boolean_argument(
        objective,
        "--depth-distort-world-space",
        help="Use camera-forward depth differences in scene units instead of 2DGS squared NDC differences; retune --depth-distort-weight when switching.",
    )
    _add_boolean_argument(
        objective, "--depth-distort-squared",
        help="Square world-space depth differences (NDC always uses squared differences).",
    )
    _add_boolean_argument(
        objective,
        "--normal-from-depth-use-mean-depth",
        help="Use mean depth for the normal consistency term. The default is median depth.",
    )


def _add_renderer_arguments(parser, config) -> None:
    rendering = parser.add_argument_group("rendering")
    _add_boolean_argument(
        rendering, "--median-depth-retain-last-hit",
        help="Retain sub-threshold last-hit depths during training, including median-depth normal regularization.",
    )
    _add_boolean_argument(
        rendering, "--surface-depth-use-slab-consensus",
        help="Estimate surface depth from the planes in the opacity-selected layer for depth normals and mesh extraction.",
    )

    rendering.add_argument("--minimum-roughness", type=float,
                           help="Lower bound for trainable perceptual GGX roughness.")
    _add_boolean_argument(rendering, "--stable-ggx",
                          help="Evaluate the GGX lobe and its directional derivatives using cross products.")
    _add_boolean_argument(rendering, "--ggx-slab-shading-normal",
                          help="Use the opacity-weighted slab normal for GGX path tracing and its gradients.")
    rendering.add_argument("--surfel-bsdf", choices=["lambertian", "ggx"],
                           help=f"Surfel BSDF for any integrator (default {config.renderer_settings.surfel_bsdf}).")
    rendering.add_argument("--integrator", choices=["direct", "path_tracing", "hybrid"],
                           help="All modes use PRB. Direct lighting replays the primary gather. "
                                "Hybrid gathers primary direct lighting. "
                                f"The default is {config.renderer_settings.integrator}.")
    _add_boolean_argument(rendering, "--denoise-forward",
                          help="Report the forward RGB loss using the OIDN prediction and original target. "
                               "Independent of --denoise-adjoint-source and snapshot selection.")
    _add_boolean_argument(rendering, "--denoise-adjoint-source",
                          help="Estimate the RGB adjoint source from OIDN on the linear HDR render and the "
                               "original target. Independent PRB skips the OIDN derivative. Raw metrics stay unfiltered.")


def _add_densification_arguments(parser) -> None:
    densification_schedule = parser.add_argument_group("densification: schedule")
    _add_boolean_argument(
        densification_schedule, "--densification-delayed-refinement",
        help="Reduce the split radius, pruning area, clone boundary and enabled transport pruning "
             "threshold using training-camera extent and focal length.",
    )
    densification_schedule.add_argument(
        "--densification-delayed-refinement-start-iteration", type=int,
        help="Global step to begin reducing size and pruning limits (default one third of the run).",
    )
    densification_schedule.add_argument(
        "--densification-delayed-refinement-end-iteration", type=int,
        help="Global step to reach the final limits (default two thirds of the run).",
    )
    densification_schedule.add_argument("--rebuild-bvh-interval", type=int,
        help="Minimum updates between full BVH rebuilds at densification checks. 0 skips optional rebuilds.")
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
        dest="densification_stats_skip_interval_start",
        help=(
            "Ignore densification gradient stats from the first half of each "
            "densification interval."
        ),
    )

    densification_signal = parser.add_argument_group("densification: gradient signal")
    _add_boolean_argument(
        densification_signal, "--densification-relative-error",
        help="Use a per-pixel radiance denominator for unscaled training. Known lighting always uses global scaling.",
    )
    _add_boolean_argument(
        densification_signal, "--densification-image-space",
        help="Threshold the footprint translation gradient in normalized [-1,1] image coordinates; disable for world-space scoring.",
    )
    _add_boolean_argument(
        densification_signal, "--densification-full-gradient-norm",
        help="Use the full 3D gradient norm for world-space scoring. By default, use the tangent-plane norm.",
    )
    _add_boolean_argument(
        densification_signal, "--densification-full-position",
        help="Include all position derivatives in relative statistics; disable to retain the local footprint signal.",
    )
    _add_boolean_argument(
        densification_signal, "--densification-fixed-radiance",
        help="Score camera footprints with outgoing radiance held fixed. Keep all shading gradients for optimization.",
    )
    densification_signal.add_argument(
        "--densification-radiance-floor", type=float,
        help="Positive linear-RGB floor for per-pixel densification weighting in unscaled mode.",
    )
    _add_boolean_argument(
        densification_signal,
        "--densification-downweight-normal-gradients",
        help=(
            "Multiply the densification score by the ratio of tangent-plane norm "
            "to full 3D norm. Disabled by default."
        ),
    )

    densification_selection = parser.add_argument_group("densification: candidate selection")
    densification_selection.add_argument(
        "--densification-min-observation-fraction", type=float,
        help="Floor the score denominator at this fraction of accumulated steps (0 to disable).",
    )
    _add_typed_fields(
        densification_selection,
        float,
        "densification_grad_abs_min",
        "densification_grad_abs_min_final",
    )
    densification_selection.add_argument(
        "--densification-grad-abs-min-decay-start-iteration",
        dest="densification_grad_abs_min_decay_start_iteration",
        type=int,
    )
    densification_selection.add_argument(
        "--densification-grad-abs-min-decay-end-iteration",
        dest="densification_grad_abs_min_decay_end_iteration",
        type=int,
    )


    densification_split = parser.add_argument_group("densification: split policy")
    densification_split.add_argument(
        "--densification-split-method", choices=DENSIFICATION_SPLIT_METHODS,
        help="Use ev_split (default) to match opacity moments on each half of the parent "
             "or beta_footprint to sample two independent children.",
    )
    densification_split.add_argument(
        "--densification-split-scale-factor", type=float,
        help="Divisor for both child radii with beta_footprint splitting (default: 1.6).",
    )
    densification_split.add_argument(
        "--densification-scale-min", type=float,
        help="Minimum child radius per axis when delayed refinement is off. Zero keeps only the numerical limit.",
    )
    _add_typed_fields(densification_split, float, "densification_max_new_fraction")
    densification_split.add_argument(
        "--densification-clone-scale-fraction", type=float, metavar="F",
        help="With delayed refinement off, clone eligible surfels whose largest radius is at most "
             "F times the training-camera extent. Delayed refinement uses four times the scheduled radius.",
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


def _add_pruning_arguments(parser) -> None:
    pruning = parser.add_argument_group("pruning and topology maintenance")
    pruning.add_argument(
        "--min-surfel-area", type=float,
        help="Absolute pruning threshold for ellipse area when delayed refinement is off.",
    )
    pruning.add_argument(
        "--min-surfel-opacity",
        type=float,
        help="Prune trainable surfels with stored opacity strictly below this threshold. Zero disables opacity pruning.",
    )
    _add_typed_fields(
        pruning,
        int,
        "prune_interval",
        "prune_after",
        "topology_freeze_last_iterations",
    )
    pruning.add_argument(
        "--inactive-transport-min-score", type=float,
        help="Fixed transport cutoff without delayed refinement. Zero disables transport pruning in either mode.",
    )
    pruning.add_argument(
        "--inactive-transport-min-score-start", type=float,
        help="Transport cutoff at the beginning of delayed refinement (default 10).",
    )
    pruning.add_argument(
        "--inactive-transport-min-score-end", type=lambda v: None if v == "auto" else float(v),
        help="Final transport cutoff during delayed refinement. The default 'auto' scales with footprint area.",
    )
    pruning.add_argument(
        "--prune-near-frustum", type=float, nargs="?", const=None, metavar="DEPTH",
        help="Prune disks entering a training frustum at depths between zero and DEPTH in scene units. "
             "Omit DEPTH to use each camera's near_clip (default). Zero disables this rule.",
    )
    pruning.add_argument("--no-prune-near-frustum", dest="prune_near_frustum",
                         action="store_const", const=0.0, help=argparse.SUPPRESS)


def _add_output_arguments(parser) -> None:
    output = parser.add_argument_group("output and monitoring")
    _add_boolean_argument(output, "--profile-iterations",
                          help="Log synchronized viewer timers for each fused update to iteration_profile.jsonl.")
    _add_boolean_argument(output, "--dataset-ground-truth", dest="auto_dataset_ground_truth",
                          help="Use gt.ply from the selected dataset when --gt is omitted.")
    output.add_argument("--viewer-workspace", type=Path, help=argparse.SUPPRESS)
    output.add_argument("--viewer-session", type=Path, help=argparse.SUPPRESS)
    output.add_argument("--viewer-live-interval", type=float,
                        help="Minimum seconds between viewer live scene publications.")
    _add_typed_fields(output, int, "log_interval", "save_interval", "save_ply_files_interval")
    output.add_argument("--metrics-flush-interval", type=int,
                        help="Flush metrics.csv and mls.jsonl every N steps. Default 1. Live viewers always flush.")
    _add_boolean_argument(output, "--save-snapshot-rgb", help="Save the unfiltered forward render as PNG.")
    _add_boolean_argument(output, "--save-snapshot-rgb-denoised",
                          help="Save the OIDN training-view PNG from the same forward samples. "
                               "Works independently of --denoise-forward and --denoise-adjoint-source.")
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


def _add_mesh_arguments(parser) -> None:
    mesh = parser.add_argument_group("mesh extraction and evaluation")
    mesh.add_argument(
        "--mesh-extraction-interval",
        dest="mesh_extraction_interval",
        type=int,
        help="Save a mesh checkpoint every N iterations. Use 0 to disable intermediate mesh checkpoints.",
    )
    mesh.add_argument("--mesh-min-free-vram-gib", type=float,
                      help="Wait for this much free GPU memory before each export (default 5 GiB, 0 disables the check).")
    mesh.add_argument("--mesh-vram-wait-seconds", type=float,
                      help="Maximum time to wait for free GPU memory per mesh job (default 600 seconds).")
    mesh.add_argument("--mesh-oom-retries", type=int,
                      help="Additional attempts after GPU allocation failure (default 2).")
    mesh.add_argument("--mesh-extraction-depth-key", choices=MESH_DEPTH_KEYS,
                      help="front_depth selects 35%% opacity on rays reaching 65%% during export only.")
    _add_boolean_argument(mesh, "--mesh-export-learned-normals",
                          help="Transfer fitted surfel normals to the post-processed PLY and GLB.")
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


def build_parser(config: OptimizationConfig) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimize point positions using a custom differentiable renderer.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    _add_inputs_arguments(parser, config)
    _add_optimizer_arguments(parser, config)
    _add_objective_arguments(parser, config)
    _add_renderer_arguments(parser, config)
    _add_sampling_arguments(parser)
    _add_densification_arguments(parser)
    _add_pruning_arguments(parser)
    _add_output_arguments(parser)
    _add_mesh_arguments(parser)
    return parser


def parse_overrides(parser: argparse.ArgumentParser, argv: list[str] | None) -> dict:
    args = vars(parser.parse_args(argv))
    quality = args.pop("adjoint_quality", None)
    order = args.pop("training_order", None)
    if quality is not None or order is not None:
        if args.get("adjoint_bounces", None) is not None:
            parser.error("Path training and adjoint presets require --adjoint-bounces full")
        args["adjoint_bounces"] = None
    if quality is not None:
        args["adjoint_spp"] = ADJOINT_QUALITY[quality]
    if order is not None:
        if args.get("integrator", "path_tracing") != "path_tracing" or args.get("path_bounces", order) != order:
            parser.error("--training-order requires path tracing at the selected depth")
        defaults = dict(integrator="path_tracing", path_bounces=order, path_roulette_start=order,
                        path_samples=1, adjoint_spp=ADJOINT_QUALITY["draft"],
                        path_light_samples=1, adjoint_shadow_footprint_samples=1,
                        share_local_layer_direct_lighting=False, denoise_forward=True,
                        denoise_adjoint_source=True, rgb_objective="target")
        for key, value in defaults.items():
            args.setdefault(key, value)
    return args
