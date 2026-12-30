"""Read PBdR checkpoints and restore a run without changing the source files."""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import fields
from pathlib import Path

from config import NATIVE_RENDERER_FIELDS, REGULARIZER_FIELDS, RENDERER_FIELDS, OptimizationConfig
from run_config import load_run_config, saved_near_frustum_threshold, saved_transport_settings
from terminal_output import print_status


_NATIVE_FIELDS = frozenset((*NATIVE_RENDERER_FIELDS, *REGULARIZER_FIELDS,
    "enable_primal_activity_tracking", "median_depth_threshold", "surface_overlap_normal_distance",
    "surface_overlap_depth_tolerance", "preview_intra_slab_ray_depth", "debug_images",
    "debug_all_surfels", "debug_surfel_index", "debug_surfel_last_index",
))

# Defaults in runs recorded before these settings were introduced.
_CHECKPOINT_DEFAULTS = {
    "integrator": "direct", "surfel_bsdf": "lambertian", "renderer_seed": 42,
    "adjoint_spp": 4, "path_bounces": 2, "path_roulette_start": 2, "adjoint_shadow_footprint_samples": 1,
    "denoise_forward": False, "save_snapshot_rgb_denoised": False, "rgb_objective": "linear",
    "rgb_relative_huber_tail": "linear",
    "rgb_relative_normalization": "reference",
    "minimum_roughness": 0.01, "stable_ggx": False, "ggx_slab_shading_normal": False,
    "densification_split_method": "beta_footprint",
    "densification_split_max_camera_share": 1.0,
    "alpha_loss_black_background": False,
    "use_opacity_masks": False,
    "alpha_loss_beta_gradients": True,
    "mls_weight": 0.0,
}


def saved_renderer_settings(run: dict) -> dict:
    """Import effective render settings from disk. Never pass retired options to the engine."""
    saved = dict(run.get("renderer_settings") or {})
    for old, new in (("primal_shadow_rays", "emitter_samples"), ("adjoint_passes", "adjoint_spp"),
                     ("seed", "renderer_seed")):
        if old in saved:
            saved.setdefault(new, saved.pop(old))
    if saved.get("integrator", "direct") == "direct":
        # Old direct renders used a separate gather budget even when path_samples was saved.
        if "gather_passes" in saved:
            saved["path_samples"] = saved["gather_passes"]
        saved.update(path_bounces=1, adjoint_bounces=1)
    return {key: value for key, value in saved.items() if key in _NATIVE_FIELDS and value is not None}


def _load_checkpoint_run_config(checkpoint_dir: Path) -> dict:
    run = load_run_config(checkpoint_dir)
    run["optimization_config"] = saved_transport_settings(run)
    previous = run.get("renderer_settings") or {}
    if "rebuild_bvh_interval" in previous:
        run.setdefault("optimization_config", {}).setdefault("rebuild_bvh_interval", previous["rebuild_bvh_interval"])
    run["renderer_settings"] = saved_renderer_settings(run)
    return run


def _checkpoint_config_value(run_config: dict, key: str):
    renderer = run_config["renderer_settings"]
    training = run_config.get("optimization_config") or {}
    requested = run_config.get("renderer_config") or training.get("renderer_settings") or {}
    if key == "densification_delayed_refinement" and "min_surfel_scale_fraction" in training:
        return training.get(key, False)  # Legacy snapshots stored a fixed pruning area.
    if key == "prune_near_frustum":
        return saved_near_frustum_threshold(run_config if key in run_config else training)
    value = run_config.get(key, training.get(key))
    if key in RENDERER_FIELDS:
        if key == "adjoint_bounces" and renderer.get("integrator", "direct") == "direct":
            return None
        if key in ("path_samples", "adjoint_spp", "emitter_samples", "renderer_seed") and key in renderer:
            # Older runs could record an inherited or inactive budget in renderer_config.
            return renderer[key]
        if key in requested:
            return requested[key]  # Including None for automatic depth.
        if key == "denoise_adjoint_source" and value is None:
            # Before the split, one saved switch controlled both passes.
            return _checkpoint_config_value(run_config, "denoise_forward")
        if value is None:
            value = renderer.get(key, value)
        if key == "adjoint_bounces" and value == renderer.get("path_bounces"):
            return None
    elif value is None and (key in REGULARIZER_FIELDS or key == "rebuild_bvh_interval"):
        value = requested.get(key, renderer.get(key))
    if value is None:
        if key in ("learning_rate_roughness", "learning_rate_metalness"):
            if _checkpoint_config_value(run_config, "surfel_bsdf") == "lambertian":
                return 0.0
        return _CHECKPOINT_DEFAULTS.get(key)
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
    # A preset may contain a null path, or repeat the original selection. Neither
    # should unfreeze the lamp or require the original files to still exist.
    saved_emitter = _checkpoint_config_value(run_config, "emitter_reconstruction_output")
    lamp = Path(saved_emitter) if saved_emitter else None
    if config.emitter_reconstruction_output is not None:
        requested = config.emitter_reconstruction_output.expanduser().resolve()
        run = lamp.parent if lamp else None
        if run and run.name == "points":
            run = run.parent
        if requested not in (lamp, run):
            raise ValueError("Choose the emitter reconstruction when starting a new run. "
                             "A checkpoint already contains its lighting.")
    config.emitter_reconstruction_output = lamp
    # Older fixed-light runs always embedded their emitters in the point cloud.
    representation = _checkpoint_config_value(run_config, "emitter_representation") or "surfels"
    if "emitter_representation" in cli_overrides and config.emitter_representation != representation:
        raise ValueError("Choose the emitter representation when starting a new run. "
                         "A checkpoint already contains its lighting.")
    config.emitter_representation = representation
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
        "checkpoint", "output_dir", "pointcloud_ply", "iterations", "emitter_reconstruction_output",
        "emitter_representation",
        "resume_iteration_offset", "output_dir_is_explicit",
        "scene_xml_is_explicit", "pointcloud_ply_is_explicit",
        "assets_root", "scene_xml", "dataset_path", "target_color_space",
        "viewer_session", "viewer_live_interval", "viewer_workspace", "profile_iterations", "renderer_settings",
    }
    for field_name in (*(f.name for f in fields(config)), *RENDERER_FIELDS):
        if field_name in excluded or field_name in cli_overrides:
            continue
        value = _checkpoint_config_value(run_config, field_name)
        target = config.renderer_settings if field_name in RENDERER_FIELDS else config
        if field_name == "densification_seed" and value is None:
            config.densification_seed = None  # Legacy runs used the ambient Torch generator.
        if field_name in ("adjoint_bounces", "prune_near_frustum") and value is None:
            setattr(target, field_name, None)
        elif value is not None:
            if field_name in ("ground_truth", "mesh_tsdf_settings"):
                value = Path(value)
            # Saved per-parameter rates already include the old multiplier.
            if field_name.startswith("learning_rate_"):
                old_multiplier = float(_checkpoint_config_value(run_config, "learning_rate") or 1.0)
                value = float(value) / old_multiplier
            setattr(target, field_name, value)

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
                raise KeyError(f"Checkpoint run config is missing {field_name}: {checkpoint_dir}")
            continue
        setattr(config, field_name, convert(value))

    if "scene_xml" not in cli_overrides:
        # A Blender dataset may have been resampled or switched back to surfel
        # lamps. Resume with the fixed geometry and radiance saved in this run.
        snapshot = checkpoint_dir / Path(config.scene_xml).name
        if snapshot.is_file() and (config.emitter_reconstruction or config.emitter_reconstruction_output is not None or
                                   ET.parse(snapshot).find("shape[@pbdr_generated='mesh_emitter']") is not None):
            config.scene_xml = str(snapshot)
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
            saved_target = int(saved_offset) + int(saved_steps)
            # The shorter emitter schedule must not expand to the full 30k scene fit.
            target_iteration = saved_target if config.emitter_reconstruction else max(target_iteration, saved_target)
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
