from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pale
import torch
from tqdm import tqdm

import density_control as density
import io_utils
import losses
import optimizers
import render_hooks as render
import training_helpers as helpers
from config import OptimizationConfig
from geometry_metrics import GeometryMetricsTrail
from iteration_profile import profiled_step
from mesh_subprocess import run_mesh_subprocess
from metrics_schema import METRICS_COLUMNS, MetricsCSVWriter, flush_training_logs
from known_lighting import resolve_radiance, scaled_regularizer_weights
from densification_diagnostics import DensificationDiagnostics
from terminal_output import print_status, supports_color
from training_progress import make_training_progress_postfix


def extract_mesh_from_point_cloud(
        config: OptimizationConfig,
        points_path: Path,
        mesh_output_subdir: Path,
        log_prefix: str,
        export_gltf: bool = False,
        cancel_wait: Event | None = None,
) -> Path | None:
    extract_mesh_script = Path(__file__).resolve().with_name("extract_mesh.py")
    mesh_output_dir = config.output_dir / mesh_output_subdir
    mesh_output_dir.mkdir(parents=True, exist_ok=True)
    extraction_log_path = mesh_output_dir / "extraction.log"

    command = [
        sys.executable,
        "-u",
        str(extract_mesh_script),
        "--run-dir",
        str(config.output_dir),
        "--ply",
        str(points_path),
        "--mesh-output-subdir",
        str(mesh_output_subdir),
        "--depth-key",
        str(config.mesh_extraction_depth_key),
        "--learned-normals" if config.mesh_export_learned_normals else "--no-learned-normals",
        "--mesh-res",
        str(int(config.mesh_extraction_mesh_res)),
        "--min-cluster-triangles", "0",
        "--num-cluster",
        str(int(config.mesh_extraction_num_cluster)),
    ]
    if config.mesh_tsdf_settings is not None:
        command.extend(["--tsdf-settings", str(config.mesh_tsdf_settings)])
    if config.mesh_extraction_use_slab_consensus is not None:
        command.append("--surface-depth-use-slab-consensus" if config.mesh_extraction_use_slab_consensus
                       else "--no-surface-depth-use-slab-consensus")
    command.append("--median-depth-retain-last-hit"
                   if config.mesh_extraction_median_depth_retain_last_hit
                   else "--no-median-depth-retain-last-hit")
    command.append("--export-gltf" if export_gltf else "--no-export-gltf")
    if export_gltf:
        command.extend(["--texture-size", str(int(config.mesh_albedo_texture_size))])
        command.extend(["--uv-partitions", str(int(config.mesh_uv_partitions)),
                        "--uv-threads", str(int(config.mesh_uv_threads))])
        command.append("--export-lights" if config.mesh_export_lights else "--no-export-lights")
        command.append("--export-cameras" if config.mesh_export_cameras else "--no-export-cameras")

    if not run_mesh_subprocess(config, command, extract_mesh_script.parent, extraction_log_path,
                               log_prefix, cancel_wait or Event()):
        return None

    mesh_path = mesh_output_dir / "fuse_post.ply"
    if not mesh_path.is_file():
        print_status(f"{log_prefix} Mesh extraction completed but did not create {mesh_path}")
        return None
    return mesh_path


def extract_mesh_checkpoint(
        config: OptimizationConfig, iteration: int, points_path: Path,
        *, export_gltf: bool = False, cancel_wait: Event | None = None,
) -> Path | None:
    mesh_path = extract_mesh_from_point_cloud(
        config=config,
        points_path=points_path,
        mesh_output_subdir=Path("mesh_checkpoints") / f"iter_{iteration:05d}",
        log_prefix=f"[Iter {iteration:04d}]",
        export_gltf=export_gltf,
        cancel_wait=cancel_wait,
    )
    if mesh_path is None:
        return None

    latest_mesh_path = config.output_dir / "fuse_post.ply"
    temporary_latest_mesh_path = config.output_dir / ".fuse_post.ply.tmp"
    shutil.copy2(mesh_path, temporary_latest_mesh_path)
    temporary_latest_mesh_path.replace(latest_mesh_path)
    return mesh_path


def extract_final_mesh(
        config: OptimizationConfig, points_path: Path, *, cancel_wait: Event | None = None,
) -> Path | None:
    return extract_mesh_from_point_cloud(
        config=config,
        points_path=points_path,
        mesh_output_subdir=Path("mesh"),
        log_prefix="[Final]",
        export_gltf=True,
        cancel_wait=cancel_wait,
    )


def log_geometry_checkpoint(
        geometry_metrics: GeometryMetricsTrail | None,
        config: OptimizationConfig,
        mesh_path: Path | None,
        iteration: int,
) -> None:
    if geometry_metrics is None:
        return
    geometry_metrics.evaluate(
        mesh_path=mesh_path,
        ground_truth_path=config.ground_truth,
        iteration=iteration,
        samples=int(config.geometry_samples),
        seed=int(config.geometry_seed),
    )


class MeshCheckpointWorker:
    """Serialize mesh exports and keep only the latest queued periodic extraction."""

    def __init__(
            self,
            config: OptimizationConfig,
            geometry_metrics: GeometryMetricsTrail | None,
    ) -> None:
        self._config = config
        self._geometry_metrics = geometry_metrics
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mesh-checkpoint",
        )
        self._futures: list[Future[Any]] = []
        self._latest_periodic: tuple[Future[None], Event] | None = None
        self._cancel_exports = Event()
        self._closed = False

    def submit(
            self,
            iteration: int,
            points_path: Path,
            *,
            export_gltf: bool = False,
    ) -> None:
        if self._closed:
            raise RuntimeError("Cannot submit work after the mesh checkpoint worker has closed.")

        if self._latest_periodic is not None:
            previous, cancel_wait = self._latest_periodic
            # Future.cancel() alone cannot wake a job already waiting for VRAM.
            cancel_wait.set()
            previous.cancel()
        cancel_wait = self._cancel_exports if export_gltf else Event()
        future = self._executor.submit(
            self._extract_and_evaluate,
            iteration,
            Path(points_path),
            export_gltf,
            cancel_wait,
        )
        self._futures.append(future)
        # Honor explicit textured exports even if another checkpoint is queued.
        self._latest_periodic = None if export_gltf else (future, cancel_wait)

    def submit_final(self, points_path: Path) -> Future[Path | None]:
        """Queue the final export without blocking or replacing pending checkpoints."""
        if self._closed:
            raise RuntimeError("Cannot submit work after the mesh checkpoint worker has closed.")
        future = self._executor.submit(extract_final_mesh, self._config, Path(points_path),
                                       cancel_wait=self._cancel_exports)
        self._futures.append(future)
        return future

    def _extract_and_evaluate(
            self,
            iteration: int,
            points_path: Path,
            export_gltf: bool,
            cancel_wait: Event,
    ) -> None:
        mesh_path = extract_mesh_checkpoint(
            self._config,
            iteration,
            points_path,
            export_gltf=export_gltf,
            cancel_wait=cancel_wait,
        )
        if mesh_path is None:
            return
        log_geometry_checkpoint(
            self._geometry_metrics,
            self._config,
            mesh_path,
            iteration,
        )

    def flush(self) -> None:
        """Finish submitted meshes while leaving the worker available for later steps."""
        pending_count = sum(not future.done() for future in self._futures)
        if pending_count:
            print_status(
                f"Waiting for {pending_count} background mesh checkpoint "
                f"{'task' if pending_count == 1 else 'tasks'}..."
            )
        for future in self._futures:
            if future.cancelled():
                continue
            try:
                future.result()
            except Exception as exception:
                print_status(f"[mesh-checkpoint] Background task failed: {exception}")
        self._futures.clear()

    def wait(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        self.flush()

    def cancel_pending(self) -> None:
        self._closed = True
        self._cancel_exports.set()
        if self._latest_periodic is not None:
            self._latest_periodic[1].set()
        self._executor.shutdown(wait=False, cancel_futures=True)


@dataclass
class IterationGradientResult:
    active_camera_name: str
    forward_out: dict[str, dict] | None
    loss_state: dict[str, Any]
    averaged_loss_state: dict[str, Any]
    photo_gradients: dict[str, np.ndarray]
    depth_regularizer_gradients: dict[str, np.ndarray]
    normal_regularizer_gradients: dict[str, np.ndarray]
    intra_slab_depth_gradients: dict[str, np.ndarray]
    surface_regularizer_gradients: dict[str, np.ndarray]
    total_gradients: dict[str, np.ndarray]
    photo_gradient_surfel_stats: dict[str, Any]


DENSIFICATION_ORIGIN_INITIAL = np.uint8(0)
DENSIFICATION_ORIGIN_CLONE = np.uint8(1)
DENSIFICATION_ORIGIN_POSITION_SPLIT = np.uint8(2)


def primitive_ages_from_birth_iterations(
        birth_iterations: np.ndarray,
        current_iteration: int,
) -> np.ndarray:
    """Return checkpoint-safe uint32 ages without unsigned underflow."""
    birth = np.asarray(birth_iterations, dtype=np.uint64).reshape(-1)
    now = np.uint64(max(0, int(current_iteration)))
    ages = np.where(birth <= now, now - birth, np.uint64(0))
    return np.minimum(ages, np.iinfo(np.uint32).max).astype(np.uint32)


def mark_split_sources_as_new(
        primitive_birth_iteration_np: np.ndarray,
        densification_result: dict | None,
        current_iteration: int,
) -> None:
    """A split changes the retained source as well as creating a child."""
    if densification_result is None:
        return
    update_source = densification_result.get("update_source")
    if not isinstance(update_source, dict):
        return
    indices = np.asarray(
        update_source.get("index", np.zeros((0,), dtype=np.int64)),
        dtype=np.int64,
    ).reshape(-1)
    valid = indices[(indices >= 0) & (indices < primitive_birth_iteration_np.shape[0])]
    if valid.size > 0:
        primitive_birth_iteration_np[valid] = np.uint32(max(0, int(current_iteration)))


def make_new_densification_origin_np(densification_result: dict | None, n_new: int) -> np.ndarray:
    new_origin_np = np.full((int(n_new),), DENSIFICATION_ORIGIN_INITIAL, dtype=np.uint8)
    if densification_result is None or n_new <= 0:
        return new_origin_np

    clone_count = max(0, int(densification_result.get("clone_count", 0)))
    split_count = max(0, int(densification_result.get("split_count", 0)))
    clone_count = min(clone_count, n_new)
    split_count = min(split_count, n_new - clone_count)

    if clone_count > 0:
        new_origin_np[:clone_count] = DENSIFICATION_ORIGIN_CLONE
    if split_count > 0:
        split_origins = np.full(
            (split_count,),
            DENSIFICATION_ORIGIN_POSITION_SPLIT,
            dtype=np.uint8,
        )
        new_origin_np[clone_count:clone_count + split_count] = split_origins

    return new_origin_np


def active_densification_origin_counts(
        densification_origin_np: np.ndarray,
) -> tuple[int, int, int]:
    clone_count = int(np.count_nonzero(densification_origin_np == DENSIFICATION_ORIGIN_CLONE))
    position_split_count = int(
        np.count_nonzero(densification_origin_np == DENSIFICATION_ORIGIN_POSITION_SPLIT)
    )
    return (
        clone_count,
        position_split_count,
        position_split_count,
    )


def densification_stats_skip_for_interval(config: OptimizationConfig, densification_interval: int) -> int:
    if not config.densification_stats_skip_interval_start:
        return 0
    return max(int(densification_interval) // 2, 0)


def next_densification_iteration_after(
        current_iteration: int,
        densify_after: int,
        densification_interval: int,
        stop_after_iteration: int | None = None,
) -> int | None:
    """Return the next global N * interval + 1 boundary, with N >= 1."""
    if densification_interval <= 0:
        return None
    interval = int(densification_interval)
    earliest_iteration = max(
        int(current_iteration) + 1, int(densify_after), interval + 1,
    )
    cycle = (earliest_iteration - 1 + interval - 1) // interval
    next_iteration = cycle * interval + 1
    if stop_after_iteration is not None and next_iteration > stop_after_iteration:
        return None
    return next_iteration


def update_bvh_at_densification(
    renderer, config: OptimizationConfig, iteration: int, last_rebuild: int,
    densification_due: bool, topology_changed: bool,
) -> int:
    """Between topology edits, refit moved surfels and rebuild only on a density check."""
    if topology_changed:
        # Native insertions and removals already rebuilt the tree and resized its buffers.
        return iteration
    interval = config.rebuild_bvh_interval
    if densification_due and interval > 0 and iteration - last_rebuild >= interval:
        renderer.rebuild_bvh()
        return iteration
    return last_rebuild


def active_camera_name_for_iteration(
        active_training_camera_ids: Sequence[str],
        one_camera_per_iteration: bool,
) -> str:
    return active_training_camera_ids[0] if one_camera_per_iteration else "ALL_CAMERAS"


def make_rgb_loss_state(
        active_training_camera_ids: Sequence[str],
        adjoint_images: dict[str, Any],
) -> dict[str, Any]:
    loss_state = helpers.make_zero_loss_values()
    loss_state.update({
        "depth_distortion_grad_images": {},
        "visible_normal_adjoints": {},
        "depth_normal_adjoints": {},
        "depth_distortion_maps_for_logging": {},
        "per_camera_loss_values": {},
    })

    rgb_loss_values = adjoint_images.get("rgb_loss_values")
    if rgb_loss_values is None:
        rgb_loss_values = adjoint_images.get("l2_loss_values", adjoint_images.get("loss_values", {}))
    rgb_l2_loss_values = adjoint_images.get("l2_loss_values", rgb_loss_values)
    alpha_loss_values = adjoint_images.get("alpha_loss_values", {})
    for camera_name in active_training_camera_ids:
        rgb_loss_value = float(rgb_loss_values[camera_name])
        rgb_l2_loss_value = float(rgb_l2_loss_values[camera_name])
        alpha_loss_value = float(alpha_loss_values.get(camera_name, 0.0))
        camera_loss_values = helpers.make_zero_loss_values()
        camera_loss_values["total_rgb_loss_value"] = rgb_loss_value
        camera_loss_values["total_rgb_l2_loss_value"] = rgb_l2_loss_value
        camera_loss_values["total_alpha_loss_weighted"] = alpha_loss_value
        camera_loss_values["total_loss_value"] = rgb_loss_value + alpha_loss_value
        loss_state["per_camera_loss_values"][camera_name] = camera_loss_values
        loss_state["total_rgb_loss_value"] += rgb_loss_value
        loss_state["total_rgb_l2_loss_value"] += rgb_l2_loss_value
        loss_state["total_alpha_loss_weighted"] += alpha_loss_value
        loss_state["total_loss_value"] += rgb_loss_value + alpha_loss_value

    return loss_state


def add_regularizer_loss_state(
        loss_state: dict[str, Any],
        regularizer_loss_state: dict[str, Any],
) -> None:
    for loss_key in helpers.LOSS_VALUE_KEYS:
        # Device regularizer results contain only regularizer terms.
        # RGB diagnostics are absent and contribute zero during this merge.
        loss_state[loss_key] += float(regularizer_loss_state.get(loss_key, 0.0))

    for camera_name, camera_loss_values in regularizer_loss_state["per_camera_loss_values"].items():
        existing_camera_loss_values = loss_state["per_camera_loss_values"].setdefault(
            camera_name,
            helpers.make_zero_loss_values(),
        )
        for loss_key in helpers.LOSS_VALUE_KEYS:
            existing_camera_loss_values[loss_key] += float(
                camera_loss_values.get(loss_key, 0.0)
            )

    loss_state["depth_distortion_grad_images"] = regularizer_loss_state["depth_distortion_grad_images"]
    loss_state["visible_normal_adjoints"] = regularizer_loss_state["visible_normal_adjoints"]
    loss_state["depth_normal_adjoints"] = regularizer_loss_state["depth_normal_adjoints"]
    loss_state["depth_distortion_maps_for_logging"] = regularizer_loss_state["depth_distortion_maps_for_logging"]
    loss_state["intra_slab_depth_maps_for_logging"] = regularizer_loss_state.get(
        "intra_slab_depth_maps_for_logging", {}
    )


def mls_step_options(config: OptimizationConfig, iteration: int, topology_changed: bool) -> dict[str, Any]:
    """The ramp uses the global iteration, including the checkpoint offset."""
    start, full = config.mls_start_iteration, config.mls_full_iteration
    if iteration < start:
        return {}
    fraction = 1.0 if iteration >= full else (iteration - start) / (full - start)
    weight = config.mls_weight * fraction
    if not weight and not config.mls_diagnostics:
        return {}
    return dict(mls_weight=weight, mls_eta=config.mls_eta, mls_candidates=config.mls_candidates,
                mls_radius_scale=config.mls_radius_scale,
                mls_align_signs=config.mls_align_signs, mls_rebuild_interval=config.mls_rebuild_interval,
                mls_diagnostics=config.mls_diagnostics, mls_topology_changed=topology_changed)


def make_device_training_step_options(
        config: OptimizationConfig,
        active_learning_rates: dict[str, float],
        camera_batch_scale: float,
        return_gradient_stats: bool = False,
        accumulate_densification_stats: bool = False,
        include_depth_distortion: bool = False,
        include_normal_consistency: bool = False,
        include_intra_slab_depth: bool = False,
        rgb_asinh_scale: float = 0.0,
        rgb_target_scale: float = 0.0,
        rgb_huber_delta: float = 0.0,
        rgb_relative_anchor: float = 0.0,
        rgb_relative_floor: float = 0.0,
        rgb_relative_huber_tail: str = "linear",
) -> dict[str, Any]:
    renderer_settings = config.renderer_settings
    return {
        "optimizer": config.optimizer_type,
        "minimum_roughness": renderer_settings.minimum_roughness,
        "rgb_asinh_scale": rgb_asinh_scale,
        "rgb_target_scale": rgb_target_scale,
        "rgb_huber_delta": rgb_huber_delta,
        "rgb_relative_anchor": rgb_relative_anchor,
        "rgb_relative_floor": rgb_relative_floor,
        "rgb_relative_huber_tail": rgb_relative_huber_tail,
        "denoise_forward": renderer_settings.denoise_forward,
        "denoise_adjoint_source": renderer_settings.denoise_adjoint_source,
        "skip_zero_gradient_surfels": bool(config.skip_zero_gradient_surfels),
        "use_log_scale": bool(config.use_log_scale),
        "optimize_emitter_geometry": bool(config.optimize_emitter_geometry),
        "emitter_reconstruction": config.emitter_reconstruction,
        "learning_rate_position": active_learning_rates.get(
            "position",
            float(config.learning_rate_position),
        ),
        "learning_rate_rotation": active_learning_rates.get(
            "rotation",
            float(config.learning_rate_rotation),
        ),
        "learning_rate_scale": active_learning_rates.get(
            "scale",
            float(config.learning_rate_scale),
        ),
        "learning_rate_albedo": active_learning_rates.get(
            "albedo",
            float(config.learning_rate_albedo),
        ),
        "learning_rate_opacity": active_learning_rates.get(
            "opacity",
            float(config.learning_rate_opacity),
        ),
        "learning_rate_beta": active_learning_rates.get(
            "beta",
            float(config.learning_rate_beta),
        ),
        "learning_rate_emission": active_learning_rates.get("emission", config.learning_rate_emission),
        "learning_rate_roughness": active_learning_rates.get("roughness", config.learning_rate_roughness),
        "learning_rate_metalness": active_learning_rates.get("metalness", config.learning_rate_metalness),
        "camera_batch_scale": camera_batch_scale,
        "return_gradient_stats": return_gradient_stats,
        "accumulate_densification_stats": accumulate_densification_stats,
        "densification_downweight_normal_gradients": bool(config.densification_downweight_normal_gradients),
        "densification_relative_error": bool(config.densification_relative_error and
                                              (return_gradient_stats or accumulate_densification_stats)),
        "densification_radiance_floor": float(config.densification_radiance_floor),
        "alpha_loss_weight": float(config.alpha_loss_weight),
        "alpha_loss_opacity_only": bool(config.alpha_loss_opacity_only),
        "alpha_loss_beta_gradients": bool(config.alpha_loss_beta_gradients),
        "alpha_loss_absolute": bool(config.alpha_loss_absolute),
        "densification_full_position": bool(config.densification_full_position),
        "densification_fixed_radiance": bool(config.densification_fixed_radiance),
        "densification_image_space": bool(config.densification_image_space),
        "densification_full_gradient_norm": bool(config.densification_full_gradient_norm),
        "include_depth_distortion": include_depth_distortion,
        "include_normal_consistency": include_normal_consistency,
        "include_intra_slab_depth": include_intra_slab_depth,
    }


def surfel_scores_from_primal_transport(
        primal_activity_stats: dict[str, Any],
        point_count: int,
) -> np.ndarray:
    """Combine transmission-weighted camera and shadow support for one render.

    Accumulate these scores over a complete camera cycle before thresholding.
    Counts remain diagnostic only: a nearly occluded hit must not earn a full point.
    """
    camera_score = primal_activity_stats.get("camera_surface_score")
    shadow_score = primal_activity_stats.get("shadow_occluder_score")
    if camera_score is None or shadow_score is None:
        raise RuntimeError(
            "Inactive-surfel pruning requires camera_surface_score and "
            "shadow_occluder_score from get_primal_activity_stats(). "
            "Rebuild the pale module for transmission-weighted activity scores."
        )

    camera_score = np.asarray(camera_score, dtype=np.float64).reshape(-1)
    shadow_score = np.asarray(shadow_score, dtype=np.float64).reshape(-1)
    if camera_score.size != point_count or shadow_score.size != point_count:
        raise RuntimeError(
            "Primal-activity shape mismatch: "
            f"expected {point_count}, got camera={camera_score.size}, "
            f"shadow={shadow_score.size}"
        )
    if (not np.all(np.isfinite(camera_score)) or not np.all(np.isfinite(shadow_score)) or
            np.any(camera_score < 0.0) or np.any(shadow_score < 0.0)):
        raise RuntimeError("Primal-activity scores must be finite and non-negative")
    return camera_score + shadow_score


def compute_iteration_gradients(
        renderer: pale.Renderer,
        active_training_camera_ids: Sequence[str],
        latest_loss_values_by_camera: dict[str, dict[str, float]],
        training_camera_ids: Sequence[str],
        iteration: int,
        one_camera_per_iteration: bool,
        use_depth_distortion_gradients: bool,
        use_depth_distortion: bool,
        use_normal_consistency: bool,
        use_intra_slab_depth: bool,
        active_depth_distortion_weight: float,
        normal_consistency_weight: float,
        intra_slab_depth_weight: float,
        densification_relative_error: bool = False,
        densification_radiance_floor: float = 0.01,
        # False retains the local footprint-translation clone signal; True replaces
        # it with the complete position gradient, including transport derivatives.
        densification_full_position: bool = False,
        densification_image_space: bool = False,
        alpha_loss_weight: float = 0.0,
        alpha_loss_opacity_only: bool = False,
        alpha_loss_beta_gradients: bool = True,
        alpha_loss_absolute: bool = False,
        rgb_asinh_scale: float = 0.0,
        denoise_forward: bool = False,
        rgb_target_scale: float = 0.0,
        denoise_adjoint_source: bool = False,
        normal_consistency_mode: str = "pgsr",
        rgb_huber_delta: float = 0.0,
        rgb_relative_anchor: float = 0.0,
        rgb_relative_floor: float = 0.0,
        densification_fixed_radiance: bool = False,
        emitter_reconstruction: bool = False,
        optimize_emitter_geometry: bool = False,
        rgb_relative_huber_tail: str = "linear",
) -> IterationGradientResult:
    active_camera_name = active_camera_name_for_iteration(
        active_training_camera_ids,
        one_camera_per_iteration,
    )
    photo_gradients, adjoint_images = renderer.render_rgb_loss_backward(
        list(active_training_camera_ids),
        {
            "rgb_asinh_scale": rgb_asinh_scale,
            "rgb_target_scale": rgb_target_scale,
            "rgb_huber_delta": rgb_huber_delta,
            "rgb_relative_anchor": rgb_relative_anchor,
            "rgb_relative_floor": rgb_relative_floor,
            "rgb_relative_huber_tail": rgb_relative_huber_tail,
            "denoise_forward": denoise_forward,
            "denoise_adjoint_source": denoise_adjoint_source,
            "densification_relative_error": densification_relative_error,
            "densification_radiance_floor": densification_radiance_floor,
            "densification_full_position": densification_full_position,
            "densification_fixed_radiance": densification_fixed_radiance,
            "densification_image_space": densification_image_space,
            "emitter_reconstruction": emitter_reconstruction,
            "optimize_emitter_geometry": optimize_emitter_geometry,
            "alpha_loss_weight": alpha_loss_weight,
            "alpha_loss_opacity_only": alpha_loss_opacity_only,
            "alpha_loss_beta_gradients": alpha_loss_beta_gradients,
            "alpha_loss_absolute": alpha_loss_absolute,
        },
    )
    loss_state = make_rgb_loss_state(active_training_camera_ids, adjoint_images)

    forward_out = None
    depth_regularizer_gradients: dict[str, np.ndarray] = {}
    normal_regularizer_gradients: dict[str, np.ndarray] = {}
    intra_slab_depth_gradients: dict[str, np.ndarray] = {}
    surface_regularizer_gradients: dict[str, np.ndarray] = {}

    if (use_depth_distortion_gradients or use_normal_consistency or
            use_intra_slab_depth):
        if (
                hasattr(renderer, "render_forward_surface_regularizer_loss_and_adjoint")
                and hasattr(renderer, "render_surface_regularizers_backward_from_current_adjoint")
        ):
            regularizer_loss_state = renderer.render_forward_surface_regularizer_loss_and_adjoint(
                list(active_training_camera_ids),
                {
                    "depth_distortion_weight": active_depth_distortion_weight,
                    "normal_consistency_weight": normal_consistency_weight,
                    "normal_consistency_mode": normal_consistency_mode,
                    "intra_slab_depth_weight": intra_slab_depth_weight,
                    "use_depth_distortion": use_depth_distortion,
                    "use_normal_consistency": use_normal_consistency,
                    "use_intra_slab_depth": use_intra_slab_depth,
                },
            )
            add_regularizer_loss_state(loss_state, regularizer_loss_state)

            surface_regularizer_components = renderer.render_surface_regularizers_backward_from_current_adjoint(
                list(active_training_camera_ids),
                True,
            )
        else:
            forward_out = (
                renderer.render_forward(active_camera_name)
                if one_camera_per_iteration
                else renderer.render_forward()
            )

            regularizer_loss_state = helpers.compute_surface_regularizer_losses_and_adjoints(
                forward_out=forward_out,
                training_camera_ids=list(active_training_camera_ids),
                depth_distortion_weight=active_depth_distortion_weight,
                normal_consistency_weight=normal_consistency_weight,
                normal_consistency_mode=normal_consistency_mode,
                intra_slab_depth_weight=intra_slab_depth_weight,
                use_depth_distortion=use_depth_distortion,
                use_normal_consistency=use_normal_consistency,
                use_intra_slab_depth=use_intra_slab_depth,
            )
            add_regularizer_loss_state(loss_state, regularizer_loss_state)

            surface_regularizer_components = renderer.render_surface_regularizers_backward(
                list(active_training_camera_ids),
                loss_state["depth_distortion_grad_images"],
                loss_state["visible_normal_adjoints"],
                loss_state["depth_normal_adjoints"],
                loss_state["intra_slab_depth_grad_images"],
            )
        depth_regularizer_gradients = surface_regularizer_components["depth_distortion"]
        normal_regularizer_gradients = surface_regularizer_components["normal_consistency"]
        intra_slab_depth_gradients = surface_regularizer_components.get("intra_slab_depth", {})

        helpers.repair_nonfinite_gradient_dict_inplace("depth_regularizer_gradients", depth_regularizer_gradients, iteration)
        helpers.repair_nonfinite_gradient_dict_inplace("normal_regularizer_gradients", normal_regularizer_gradients, iteration)
        helpers.repair_nonfinite_gradient_dict_inplace(
            "intra_slab_depth_gradients", intra_slab_depth_gradients, iteration
        )
        surface_regularizer_gradients = helpers.sum_gradient_dicts(
            depth_regularizer_gradients,
            normal_regularizer_gradients,
            intra_slab_depth_gradients,
        )

    photo_gradient_surfel_stats = adjoint_images.get("gradient_stats", {})

    helpers.repair_nonfinite_gradient_dict_inplace("photo_gradients", photo_gradients, iteration)
    helpers.repair_nonfinite_gradient_dict_inplace(
        "surface_regularizer_gradients",
        surface_regularizer_gradients,
        iteration,
    )
    total_gradients = helpers.sum_gradient_dicts(photo_gradients, surface_regularizer_gradients)

    for camera_name, camera_loss_values in loss_state["per_camera_loss_values"].items():
        latest_loss_values_by_camera[camera_name] = dict(camera_loss_values)

    averaged_loss_state = helpers.make_averaged_loss_state_from_camera_cache(
        latest_loss_values_by_camera=latest_loss_values_by_camera,
        expected_camera_ids=list(training_camera_ids),
    )

    return IterationGradientResult(
        active_camera_name=active_camera_name,
        forward_out=forward_out,
        loss_state=loss_state,
        averaged_loss_state=averaged_loss_state,
        photo_gradients=photo_gradients,
        depth_regularizer_gradients=depth_regularizer_gradients,
        normal_regularizer_gradients=normal_regularizer_gradients,
        intra_slab_depth_gradients=intra_slab_depth_gradients,
        surface_regularizer_gradients=surface_regularizer_gradients,
        total_gradients=total_gradients,
        photo_gradient_surfel_stats=photo_gradient_surfel_stats,
    )


def configure_surfel_sizes(
        config: OptimizationConfig, training_camera_ids: Sequence[str], final_iteration: int,
) -> tuple[float | None, helpers.DelayedRefinement | None]:
    """Resolve fixed limits or a camera-based schedule without overwriting the saved preset."""
    extent = None
    schedule = None
    schedule_info = {}
    if config.use_position_lr_scene_scale or config.densification_use_cloning or config.densification_delayed_refinement:
        from extract_mesh import load_scene_xml_cameras
        cameras = load_scene_xml_cameras(Path(config.scene_xml))
        training_cameras = [cameras[name] for name in training_camera_ids]
        origins = [np.linalg.inv(camera.world_to_camera)[:3, 3] for camera in training_cameras]
        extent = optimizers.camera_extent_lr_scale(origins)
        if config.densification_delayed_refinement:
            schedule = helpers.DelayedRefinement.from_cameras(extent, training_cameras, final_iteration)
            start, end = config.delayed_refinement_window(final_iteration)
            # Report sizes at the start of this segment, even when resuming in the middle.
            first_score, last_score = schedule.transport_limits(config)
            final = schedule.at(config, final_iteration)
            config = schedule.at(config, config.resume_iteration_offset)
            schedule_info = {"delayed_refinement": {
                "initial_iteration": config.resume_iteration_offset,
                "total_iterations": final_iteration,
                "start_iteration": start,
                "end_iteration": end,
                "median_focal_pixels": schedule.median_focal_pixels,
                "start_fraction": schedule.start_fraction,
                "end_fraction": schedule.end_fraction,
                "final_split_radius": final.densification_scale_min,
                "final_pruning_area": final.min_surfel_area,
                "final_clone_max_scale": helpers.cloning_max_scale_for_config(final, extent),
                "transport_min_score_start": first_score,
                "transport_min_score_end": last_score,
                "final_transport_min_score": final.inactive_transport_min_score,
            }}
            print_status(f"Delayed refinement: split radius {config.densification_scale_min:.6g} "
                         f"to {final.densification_scale_min:.6g}, transport cutoff {first_score:g} "
                         f"to {last_score:g} over global steps {start:g}–{end:g}.")
    clone_max_scale = helpers.cloning_max_scale_for_config(config, extent)
    (config.output_dir / "densification_size_policy.json").write_text(json.dumps({
        **schedule_info,
        "use_cloning": config.densification_use_cloning,
        "clone_scale_fraction": config.densification_clone_scale_fraction,
        "scene_extent": extent,
        "clone_max_scale": clone_max_scale,
        "split_method": config.densification_split_method,
        "densification_scale_min": config.densification_scale_min,
        "min_surfel_area": config.min_surfel_area,
        "inactive_transport_min_score": config.inactive_transport_min_score,
        "definition": "When cloning is enabled, clone if max(su, sv) <= clone_max_scale, otherwise split.",
        "minimum_definition": ("Prune at ellipse area <= pi * scheduled split radius squared."
                               if schedule else "Prune at ellipse area <= min_surfel_area."),
        "split_minimum_definition": "Minimum child radius per axis is densification_scale_min. "
                                    "Zero keeps only the numerical limit.",
    }, indent=2))
    if clone_max_scale is not None:
        print_status(f"Cloning enabled: max(su,sv) <= {clone_max_scale:.6g}, scene extent={extent:.6g}")
    return extent, schedule


def _training_surfel_groups(config: OptimizationConfig, powers: np.ndarray) -> tuple[str, ...]:
    if not config.emitter_reconstruction and config.emitter_reconstruction_output is None:
        return ()
    # Emitters stay at the front when scene rows are pruned and children appended.
    # Ranges extending into the scene would become stale as its topology changes.
    emitters = powers.reshape(-1) > 0
    count = int(np.count_nonzero(emitters))
    if not count or not emitters[:count].all():
        raise ValueError(f"Expected all emitter surfels at the start of {config.pointcloud_ply}")
    return io_utils.read_surfel_groups(Path(config.pointcloud_ply), count)


def run_optimization(renderer: pale.Renderer, config: OptimizationConfig, viewer_session=None) -> None:
    if config.emitter_reconstruction and not getattr(pale, "SUPPORTS_EMITTER_RECONSTRUCTION", False):
        raise RuntimeError(f"Rebuild the pale training module at {pale.__file__} for emitter reconstruction")
    fit_emitters = config.emitter_reconstruction and config.optimize_emitter_geometry
    if fit_emitters and config.densification_interval > 0 and not getattr(pale, "SUPPORTS_EMITTER_DENSIFICATION", False):
        raise RuntimeError(f"Rebuild the pale training module at {pale.__file__} for emitter densification")
    mls_enabled = config.mls_weight > 0 or config.mls_diagnostics
    if mls_enabled and not getattr(pale, "SUPPORTS_QUADRATIC_MLS", False):
        raise RuntimeError("Quadratic MLS requires rebuilding the pale module")
    if viewer_session:
        viewer_session.set_activity("Preparing training cameras, targets and optimizer")
    renderer_settings = config.renderer_settings
    stride = renderer_settings.path_stride()
    # Both passes use the same starting index. Leave room for the larger budget
    # and wrap only when the next complete block would exceed native uint32 indices.
    sample_blocks = max(1, (2**32 - renderer_settings.path_sample_offset) // stride)
    if config.densification_image_space and (
        not getattr(pale, "IMAGE_SPACE_DENSIFICATION", False)
        or getattr(pale, "IMAGE_SPACE_DENSIFICATION_COORDINATES", None) != "ndc"
    ):
        raise RuntimeError("Normalized image-space densification requires rebuilding the pale module")
    if config.densification_fixed_radiance and not getattr(pale, "SUPPORTS_FIXED_RADIANCE_DENSIFICATION", False):
        raise RuntimeError(f"Fixed-radiance densification requires rebuilding the pale module at {pale.__file__}")
    if (config.mls_weight or config.mls_diagnostics) and config.mls_radius_scale != 1.0 and not getattr(
            pale, "SUPPORTS_MLS_RADIUS_SCALE", False):
        raise RuntimeError(f"Changing the MLS radius requires rebuilding the pale module at {pale.__file__}")
    if not np.isfinite(config.min_surfel_opacity) or not 0.0 <= config.min_surfel_opacity <= 1.0:
        raise ValueError(f"min_surfel_opacity must be finite and in [0, 1], got {config.min_surfel_opacity}")
    if config.topology_freeze_last_iterations < 0:
        raise ValueError("topology_freeze_last_iterations must be non-negative")
    if (not config.alpha_loss_opacity_only and not config.alpha_loss_beta_gradients
            and not getattr(pale, "SUPPORTS_ALPHA_LOSS_BETA_GRADIENTS", False)):
        raise RuntimeError(f"Disabling alpha gradients for beta requires rebuilding the pale module at {pale.__file__}")
    target_images, training_camera_ids, all_camera_ids = helpers.load_target_images(
        renderer,
        Path(config.dataset_path),
        target_color_space=config.target_color_space,
    )
    if config.emitter_reconstruction:
        target_images = losses.emitter_loss_targets(target_images, Path(config.dataset_path) / "masks")
        print_status(f"Emitter visible in {len(target_images)}/{len(training_camera_ids)} training views")
        training_camera_ids = list(target_images)
        all_camera_ids = training_camera_ids
    config, radiance = resolve_radiance(config, target_images)
    if radiance is not None:
        if not getattr(pale, "SUPPORTS_DENSIFICATION_GRADIENT_SCALE", False):
            raise RuntimeError(f"Rebuild the pale module for global densification scaling at {pale.__file__}")
        print_status(f"Known-light flux ratio {radiance['ratio']:.8g}, "
                     f"total emitted flux {radiance['emitted_flux']:.8g}, "
                     f"target median ratio {radiance['median_ratio']:.8g}, "
                     f"regularization ratio {radiance['regularization_ratio']:.8g} "
                     f"(flux {radiance['regularization_flux_weight']:.4g}, "
                     f"median {radiance['regularization_median_weight']:.4g}), "
                     f"densification ratio {radiance['densification_ratio']:.8g} "
                     f"(flux {radiance['densification_flux_weight']:.4g}, "
                     f"P75 {radiance['densification_p75_weight']:.4g}), "
                     f"densification gradient scale {radiance['densification_gradient_scale']:.8g}, "
                     f"Adam epsilon {radiance['adam_epsilon']:.8g}")
    rgb_weights = {}
    highlight_receiver_bounds = None
    if config.rgb_highlight_weighting:
        if not hasattr(renderer, "get_rgb_highlight_reference_luminance"):
            raise RuntimeError(f"RGB highlight weighting requires rebuilding the pale module at {pale.__file__}")
        options = {}
        if config.rgb_highlight_use_initialization_bounds:
            if not getattr(pale, "SUPPORTS_HIGHLIGHT_RECEIVER_BOUNDS", False):
                raise RuntimeError(f"Bounded highlight weighting requires rebuilding the pale module at {pale.__file__}")
            highlight_receiver_bounds = losses.highlight_receiver_bounds(Path(config.dataset_path))
            options["receiver_bounds"] = highlight_receiver_bounds
            print_status(f"Limiting the diffuse lighting reference to {highlight_receiver_bounds}.")
        rgb_weights = losses.compute_rgb_highlight_weights(
            target_images, renderer.get_rgb_highlight_reference_luminance(config.rgb_highlight_bound_fraction, **options),
            config.rgb_highlight_floor, offset=radiance["highlight_offset"] if radiance else 0.01,
        )
        if rgb_weights:
            print_status(f"Computed RGB highlight weights from initialized emitters for {len(rgb_weights)} cameras "
                         f"(bound fraction {config.rgb_highlight_bound_fraction:g}, floor {config.rgb_highlight_floor:g}).")
        else:
            print_status("No initialized emitter has positive radiance and area. Using uniform RGB weights.")

    highlight_weighted = bool(rgb_weights)
    if config.emitter_reconstruction:
        # Fit HDR radiance only on the emitter. The alpha loss still sees the
        # full silhouette, including background pixels outside the emitter.
        rgb_weights = {name: image[..., 3] * rgb_weights.get(name, 1.0)
                       for name, image in target_images.items()}
    exposure = io_utils.training_exposure(Path(config.dataset_path))
    if exposure and exposure.get("ignore_saturation"):
        rgb_weights = io_utils.mask_saturated_targets(target_images, rgb_weights, exposure)
        masked = sum(np.count_nonzero(w == 0) for w in rgb_weights.values())
        total = sum(w.size for w in rgb_weights.values())
        print_status(f"Linear sensor gain {exposure['multiplier']:g}. Excluded {masked}/{total} RGB pixels ({masked/total:.2%}).")

    rgb_asinh_scale = losses.resolve_rgb_asinh_scale(
        target_images.values(), config.rgb_objective, config.rgb_asinh_scale,
    )
    rgb_target_scale = 0.0
    relative = config.rgb_objective == "relative_huber"
    rgb_relative_anchor = config.rgb_relative_anchor if relative else 0.0
    rgb_relative_floor = config.rgb_relative_floor if relative else 0.0
    rgb_relative_huber_tail = config.rgb_relative_huber_tail if relative else "linear"
    rgb_huber_delta = config.rgb_huber_delta if relative or config.rgb_objective == "huber" else 0.0
    if relative and not getattr(pale, "SUPPORTS_RELATIVE_HUBER_RGB", False):
        raise RuntimeError(f"Relative Huber requires a newer pale module than {pale.__file__}. Rebuild pale.")
    if rgb_relative_huber_tail == "sqrt" and not getattr(pale, "SUPPORTS_RELATIVE_HUBER_SQRT_TAIL", False):
        raise RuntimeError(f"Rebuild {pale.__file__} to use the square-root relative Huber tail.")
    if rgb_huber_delta and not getattr(pale, "SUPPORTS_HUBER_RGB", False):
        raise RuntimeError(f"Huber RGB requires a newer pale module than {pale.__file__}. Rebuild pale.")
    if config.rgb_objective == "target":
        if not getattr(pale, "SUPPORTS_TARGET_WEIGHTED_RGB", False):
            raise RuntimeError(f"Fixed-target HDR requires a newer pale module than {pale.__file__}. Rebuild pale.")
        rgb_target_scale, rgb_asinh_scale = rgb_asinh_scale, 0.0
    needs_denoiser = (renderer_settings.denoise_forward or renderer_settings.denoise_adjoint_source
                      or config.save_snapshot_rgb_denoised)
    if needs_denoiser and not getattr(pale, "SUPPORTS_OIDN_TRAINING", False):
        raise RuntimeError(
            f"Rebuild {pale.__file__} with PALE_TRAINING_OIDN=ON for OIDN reconstruction and snapshots, "
            "or use --no-denoise-forward --no-denoise-adjoint-source --no-save-snapshot-rgb-denoised."
        )
    if renderer_settings.ggx_slab_shading_normal and not getattr(pale, "SUPPORTS_GGX_SLAB_SHADING_NORMAL", False):
        raise RuntimeError(f"Rebuild {pale.__file__} to enable opacity-blended GGX normal gradients.")
    if (rgb_asinh_scale or renderer_settings.stable_ggx or renderer_settings.minimum_roughness != 0.01) and not getattr(pale, "SUPPORTS_HDR_TRAINING", False):
        raise RuntimeError(
            f"The pale module loaded from {pale.__file__} lacks the configured HDR and GGX training support. "
            "Use a current pale build."
        )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if radiance is not None:
        (config.output_dir / "radiance_scaling.json").write_text(json.dumps(radiance, indent=2, allow_nan=False))
    (config.output_dir / "rgb_objective.json").write_text(json.dumps({
        "objective": config.rgb_objective,
        "denoise_forward": renderer_settings.denoise_forward,
        "denoise_adjoint_source": renderer_settings.denoise_adjoint_source,
        "denoiser": "oidn_rt_hdr" if needs_denoiser else None,
        "resolved_asinh_scale": rgb_asinh_scale,
        "resolved_target_scale": rgb_target_scale,
        "resolved_huber_delta": rgb_huber_delta,
        "resolved_relative_anchor": rgb_relative_anchor,
        "resolved_relative_floor": rgb_relative_floor,
        "rgb_relative_huber_tail": rgb_relative_huber_tail if relative else None,
        "rgb_highlight_weighting": config.rgb_highlight_weighting,
        "rgb_highlight_source": "initial_emitter_direct_diffuse_bound" if highlight_weighted else None,
        "sensor_exposure": exposure,
        "rgb_highlight_floor": config.rgb_highlight_floor,
        "rgb_highlight_bound_fraction": config.rgb_highlight_bound_fraction,
        "rgb_highlight_receiver_bounds": highlight_receiver_bounds,
        "scale_source": ("linear" if config.rgb_objective == "linear" else
                         "rgb_huber_delta" if rgb_huber_delta else
                         "explicit" if config.rgb_asinh_scale is not None else "positive_training_luminance_p75"),
    }, indent=2))

    depth_distortion_base_weight = float(config.depth_distort_weight)
    depth_distortion_start_iteration = int(config.depth_distort_start_iteration)

    normal_consistency_weight = float(config.normal_consistency_weight)
    normal_consistency_start_iteration = int(config.normal_consistency_start_iteration)
    intra_slab_depth_weight = float(config.intra_slab_depth_weight)
    save_ply_files_interval = int(config.save_ply_files_interval)
    # Skip the extra all-camera render when no iteration images are requested.
    save_iteration_images = any((
        config.save_snapshot_rgb, config.save_snapshot_rgb_denoised, config.save_snapshot_linear_raw,
        config.save_snapshot_median_depth, config.save_snapshot_depth_distortion,
        config.save_snapshot_visible_normal, config.save_snapshot_normal_from_depth, config.save_snapshot_grad,
    ))
    mesh_extraction_interval = int(config.mesh_extraction_interval)

    if save_ply_files_interval < 0:
        raise ValueError(f"save_ply_files_interval must be >= 0, got {save_ply_files_interval}")
    if mesh_extraction_interval < 0:
        raise ValueError(f"mesh_extraction_interval must be >= 0, got {mesh_extraction_interval}")

    use_depth_distortion = depth_distortion_base_weight != 0.0
    use_normal_consistency = normal_consistency_weight != 0.0
    use_intra_slab_depth = intra_slab_depth_weight != 0.0

    rgb_description = (f"{config.rgb_objective}, delta={rgb_huber_delta:.8g}" if rgb_huber_delta else
                       f"{config.rgb_objective} half-MSE, hdr_scale={max(rgb_asinh_scale, rgb_target_scale):.8g}")
    if relative:
        rgb_description += (f", anchor={rgb_relative_anchor:.8g}, floor={rgb_relative_floor:.8g}, "
                            f"tail={rgb_relative_huber_tail}")
    print_status(
        "Loss terms: "
        f"rgb={rgb_description}, "
        f"denoise_forward={renderer_settings.denoise_forward}, denoise_adjoint_source={renderer_settings.denoise_adjoint_source}, "
        f"alpha_weight={config.alpha_loss_weight:.3e}, "
        f"alpha_start_iter={config.alpha_loss_start_iteration}, "
        f"alpha_black_background={config.alpha_loss_black_background}, "
        f"use_opacity_masks={config.use_opacity_masks}, "
        f"alpha_opacity_only={config.alpha_loss_opacity_only}, "
        f"alpha_beta_gradients={config.alpha_loss_beta_gradients and not config.alpha_loss_opacity_only}, "
        f"depth_distortion={use_depth_distortion} "
        f"base_weight={depth_distortion_base_weight:.3e} "
        f"start_iter={depth_distortion_start_iteration}, "
        f"normal_consistency={use_normal_consistency} mode={config.normal_consistency_mode} "
        f"weight={normal_consistency_weight:.3e} "
        f"start_iter={normal_consistency_start_iteration}, "
        f"intra_slab_depth={use_intra_slab_depth} weight={intra_slab_depth_weight:.3e}, "
    )
    if mls_enabled:
        print_status(f"Quadratic MLS weight={config.mls_weight:g}, eta={config.mls_eta:g}, "
                     f"radius scale={config.mls_radius_scale:g}, "
                     f"ramp={config.mls_start_iteration}..{config.mls_full_iteration}, "
                     f"candidates={config.mls_candidates}, rebuild interval={config.mls_rebuild_interval}, "
                     f"align signs={config.mls_align_signs}, diagnostics={config.mls_diagnostics}")
    if ((config.prune_interval > 0 and config.inactive_transport_min_score > 0) and
            not hasattr(renderer, "get_primal_activity_stats")):
        raise RuntimeError(
            "Inactive-surfel pruning now requires deterministic forward activity "
            "statistics. Rebuild the pale module to expose "
            "get_primal_activity_stats()."
        )
    upload_targets = target_images if config.emitter_reconstruction else losses.camera_loss_targets(
        target_images, black_background=config.alpha_loss_black_background,
        opacity_mask_dir=Path(config.dataset_path) / "opacity_masks" if config.use_opacity_masks else None,
    )
    if rgb_weights:
        renderer.upload_training_targets(upload_targets, rgb_weights=rgb_weights)
    else:
        renderer.upload_training_targets(upload_targets)
    del upload_targets

    initial_params = render.fetch_parameters(renderer)
    surfel_groups = _training_surfel_groups(config, initial_params["power"])
    print_status(f"Fetched {initial_params['position'].shape[0]} initial points from PLY.")

    device = torch.device(config.device)
    densification_generator = None
    if config.densification_seed is not None:
        densification_generator = torch.Generator(device=device).manual_seed(config.densification_seed)

    positions, rotations, scales, albedos, opacities, betas, powers = helpers.create_torch_parameters_from_initial(
        initial_params, device)
    rotation_delta = torch.nn.Parameter(torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32))

    trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
    frozen_surfel_count = int((~trainable_surfel_mask).sum().item())
    emitter_amplitudes = torch.nn.Parameter(torch.tensor(
        initial_params["emission"][initial_params["power"].reshape(-1) > 0], device=device))
    get_emitter_cones = getattr(renderer, "get_emitter_cone_angles", None)
    emitter_cone_angles = get_emitter_cones() if get_emitter_cones is not None else None
    if emitter_cone_angles is not None and np.all(emitter_cone_angles == 180):
        emitter_cone_angles = None
    light_geometry = "trainable" if config.optimize_emitter_geometry else "fixed"
    print_status(f"Emitter geometry {light_geometry} for {frozen_surfel_count} of {int(trainable_surfel_mask.numel())} surfels")

    helpers.verify_parameters_inplane(
        positions,
        rotations,
        scales,
        albedos,
        opacities,
        betas,
        trainable_surfel_mask=trainable_surfel_mask,
    )

    render.apply_point_parameters(renderer, positions, rotations, scales, albedos, opacities, betas, powers)

    positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
        helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
    )
    rotation_delta = torch.nn.Parameter(torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32))
    config.output_dir.mkdir(parents=True, exist_ok=True)

    geometry_metrics = (
        GeometryMetricsTrail(config.output_dir)
        if config.ground_truth is not None
        else None
    )
    if geometry_metrics is not None:
        print_status(f"Geometry metrics trail: {geometry_metrics.path}")
    mesh_checkpoint_worker = MeshCheckpointWorker(config, geometry_metrics)

    optimizer = optimizers.create_masked_optimizer(
        config, positions, rotation_delta, scales, albedos, opacities, betas, powers,
        roughness=roughness, metalness=metalness,
    )
    resume_iteration_offset = max(0, int(config.resume_iteration_offset))
    final_global_iteration = resume_iteration_offset + int(config.iterations)
    training_scene_extent, refinement = configure_surfel_sizes(config, training_camera_ids, final_global_iteration)
    position_scene_scale = training_scene_extent if config.use_position_lr_scene_scale else 1.0
    learning_rate_schedules = optimizers.create_learning_rate_schedules(config, position_scene_scale)
    (config.output_dir / "position_lr_scene_scale.json").write_text(json.dumps({
        "enabled": config.use_position_lr_scene_scale,
        "scene_scale": position_scene_scale,
        "definition": "1.1 * max distance of training cameras from their mean position",
        "training_cameras": list(training_camera_ids),
        "scaled_base_position_lr": learning_rate_schedules["base_learning_rates"]["position"],
    }, indent=2))
    print_status(f"Position LR scene scale={position_scene_scale:.6g}, "
                 f"scaled base LR={learning_rate_schedules['base_learning_rates']['position']:.6g}")
    if resume_iteration_offset > 0:
        print_status(
            "[checkpoint] Continuing iteration-dependent schedules from "
            f"iteration {resume_iteration_offset}; this run will end at "
            f"global iteration {final_global_iteration}."
        )
    active_learning_rates = optimizers.update_optimizer_learning_rates(
        optimizer,
        learning_rate_schedules,
        resume_iteration_offset,
    )

    if viewer_session:
        viewer_session.set_activity("Rendering and evaluating initial camera images")
    initial_depth_distortion_weight = helpers.scheduled_regularizer_weight(
        depth_distortion_base_weight,
        iteration=resume_iteration_offset,
        start_iteration=depth_distortion_start_iteration,
    )

    initial_normal_consistency_weight = helpers.scheduled_regularizer_weight(
        normal_consistency_weight,
        iteration=resume_iteration_offset,
        start_iteration=normal_consistency_start_iteration,
    )

    initial_alpha_loss_weight = helpers.scheduled_regularizer_weight(
        config.alpha_loss_weight,
        iteration=resume_iteration_offset,
        start_iteration=config.alpha_loss_start_iteration,
    )
    initial_loss_tuple = helpers.compute_initial_losses_and_save_outputs(
        output_dir=config.output_dir, renderer=renderer, target_images=target_images,
        all_camera_ids=all_camera_ids, positions=positions, rotations=rotations,
        scales=scales, albedos=albedos, opacities=opacities, betas=betas, powers=powers,
        depth_distortion_weight=initial_depth_distortion_weight,
        normal_consistency_weight=initial_normal_consistency_weight,
        normal_consistency_mode=config.normal_consistency_mode,
        intra_slab_depth_weight=intra_slab_depth_weight,
        use_depth_distortion=use_depth_distortion,
        use_normal_consistency=use_normal_consistency,
        use_intra_slab_depth=use_intra_slab_depth,
        save_rgb=config.save_snapshot_rgb,
        save_rgb_denoised=config.save_snapshot_rgb_denoised,
        save_linear_raw=config.save_snapshot_linear_raw,
        alpha_loss_weight=initial_alpha_loss_weight,
        alpha_loss_absolute=config.alpha_loss_absolute,
        rgb_weights=rgb_weights,
        rgb_asinh_scale=rgb_asinh_scale,
        rgb_target_scale=rgb_target_scale,
        rgb_huber_delta=rgb_huber_delta,
        rgb_relative_anchor=rgb_relative_anchor,
        rgb_relative_floor=rgb_relative_floor,
        rgb_relative_huber_tail=rgb_relative_huber_tail,
        denoise_forward=renderer_settings.denoise_forward,
        emitter_amplitudes=emitter_amplitudes.detach().cpu().numpy(),
        surfel_groups=surfel_groups,
        emitter_cone_angles=emitter_cone_angles,
        roughness=roughness,
        metalness=metalness,
    )

    helpers.print_loss_summary("Initial", *initial_loss_tuple)
    if viewer_session:
        viewer_session.set_activity("Preparing the optimizer and initial preview")

    densification_interval = int(config.densification_interval)
    topology_stop_after_iteration = final_global_iteration - int(config.topology_freeze_last_iterations)
    prune_interval = int(config.prune_interval)
    densify_after = config.densify_after if config.densify_after >= 0 else densification_interval
    prune_after = config.prune_after if config.prune_after >= 0 else prune_interval
    densification_cycle_start_iteration = resume_iteration_offset
    density_window_steps = 0
    densification_cycle_interval = densification_interval
    densification_stats_skip_iterations = densification_stats_skip_for_interval(
        config=config,
        densification_interval=densification_cycle_interval,
    )
    next_densification_iteration = next_densification_iteration_after(
        current_iteration=resume_iteration_offset,
        densify_after=densify_after,
        densification_interval=densification_interval,
        stop_after_iteration=topology_stop_after_iteration,
    )

    transport_pruning_enabled = prune_interval > 0 and config.inactive_transport_min_score > 0
    near_frustum = None
    if prune_interval > 0 and config.prune_near_frustum != 0:
        from near_frustum import NearFrustumPruner
        threshold = config.prune_near_frustum
        near_frustum = NearFrustumPruner.from_scene(Path(config.scene_xml), training_camera_ids, threshold)
        limit = "each camera's near_clip" if threshold is None else f"{threshold:g} scene units"
        print_status(f"Near-frustum pruning for {len(near_frustum.origins)}/{len(training_camera_ids)} "
                     f"training cameras up to {limit} every {prune_interval} iterations.")
    inactive_transport_min_score = float(config.inactive_transport_min_score)
    if not np.isfinite(inactive_transport_min_score) or inactive_transport_min_score < 0.0:
        raise ValueError("inactive_transport_min_score must be finite and non-negative")
    if transport_pruning_enabled:
        if refinement:
            inactive_transport_min_score = refinement.at(config, resume_iteration_offset).inactive_transport_min_score
        print_status(
            f"Transport pruning: mean camera-pass score < {inactive_transport_min_score:g}; "
            f"every {prune_interval} iterations; "
            "score sums transmission-weighted camera and shadow contributions."
        )
    densification_verbose = bool(config.densification_verbose)
    densification_grad_abs_min = float(config.densification_grad_abs_min)
    densification_grad_abs_min_final = float(config.densification_grad_abs_min_final)
    densification_grad_abs_min_decay_start_iteration = int(config.densification_grad_abs_min_decay_start_iteration)
    densification_grad_abs_min_decay_end_iteration = int(config.densification_grad_abs_min_decay_end_iteration)
    densification_downweight_normal_gradients = config.densification_downweight_normal_gradients
    last_bvh_rebuild = int(config.resume_iteration_offset)
    use_device_training_step = config.use_device_training_step
    device_training_disabled_reasons: list[str] = []
    required_device_training_methods = (
        "render_training_step",
        "get_densification_stats",
        "reset_densification_stats",
        "upload_densification_stats",
        "sync_point_parameters_from_gpu",
        "capture_device_adam_state",
        "upload_device_adam_state",
    )
    missing_device_training_methods = [
        method_name
        for method_name in required_device_training_methods
        if not hasattr(renderer, method_name)
    ]
    if missing_device_training_methods:
        device_training_disabled_reasons.append(
            "renderer binding is missing "
            + ", ".join(missing_device_training_methods)
        )
    if str(config.optimizer_type).lower() != "adam":
        device_training_disabled_reasons.append("device path currently matches Adam only")
    use_device_training_step = use_device_training_step and not device_training_disabled_reasons
    if radiance is not None and not use_device_training_step:
        raise RuntimeError("Radiance scaling requires device Adam")
    if mls_enabled and not use_device_training_step:
        raise RuntimeError("Quadratic MLS requires the fused device Adam training step")
    if use_device_training_step and config.densification_full_gradient_norm and not getattr(
        pale, "SUPPORTS_FULL_GRADIENT_NORM_DENSIFICATION", False
    ):
        raise RuntimeError("Full 3D densification scoring on device requires rebuilding the pale module")
    emission_optimizer = None
    if not use_device_training_step and emitter_amplitudes.numel():
        if config.optimizer_type.lower() == "sgd":
            emission_optimizer = torch.optim.SGD([emitter_amplitudes], lr=config.learning_rate_emission, momentum=0.8)
        elif isinstance(optimizer, optimizers.MaskedAdam):
            emission_optimizer = optimizers.MaskedAdam([{"params": [emitter_amplitudes], "lr": config.learning_rate_emission}])
        else:
            emission_optimizer = torch.optim.Adam([emitter_amplitudes], lr=config.learning_rate_emission)

    def snapshot_emission():
        if use_device_training_step:
            return renderer.get_emitter_amplitudes()
        return emitter_amplitudes.detach().cpu().numpy()

    def remap_emitters(keep, sources):
        nonlocal surfel_groups, emitter_cone_angles, emitter_amplitudes
        # Emitter fits contain only lights, so the topology indices address
        # both the complete point cloud and the packed emission arrays.
        surfel_groups = io_utils.remap_surfel_groups(surfel_groups, keep, sources)
        if emitter_cone_angles is not None:
            emitter_cone_angles = renderer.get_emitter_cone_angles()
        if emission_optimizer is not None:
            emitter_amplitudes = helpers.remap_emission_optimizer(
                emission_optimizer, emitter_amplitudes, keep, sources)

    if config.skip_zero_gradient_surfels:
        if not use_device_training_step:
            raise RuntimeError(
                "--skip-zero-gradient-surfels requires the device training path with "
                "--optimizer adam; refusing to fall back to dense host Adam."
            )
        supports_skipping = getattr(renderer, "supports_zero_gradient_surfel_skipping", None)
        if not callable(supports_skipping) or not supports_skipping():
            raise RuntimeError(
                "The loaded pale module does not support zero-gradient surfel skipping. "
                "Rebuild and load the updated C++ binding."
            )
    if use_device_training_step:
        supports_optional_log_scale = getattr(renderer, "supports_optional_log_scale", None)
        if not callable(supports_optional_log_scale) or not supports_optional_log_scale():
            raise RuntimeError(
                "The loaded pale module does not support optional log-scale optimization. "
                "Rebuild and load the updated C++ binding."
            )
        if config.use_log_scale:
            scale_parameterization = "logarithmic rho=log(s)"
        else:
            scale_parameterization = "linear physical radius"
        print_status(f"[scale-optimization] Device scale parameterization: {scale_parameterization}.")
        print_status("[device-training-step] Enabled device-resident optimizer path.")
        print_status(
            f"[device-training-step] skip_zero_gradient_surfels={config.skip_zero_gradient_surfels}; "
            "global Adam bias correction retained."
        )
    elif config.use_device_training_step:
        print_status(
            "[device-training-step] Disabled: "
            + "; ".join(device_training_disabled_reasons)
        )

    if not use_device_training_step:
        print_status(
            "[scale-optimization] Host optimizer unchanged; "
            "--log-scale/--no-log-scale control only the device optimizer."
        )

    track_clone_cameras = (config.densification_use_cloning and config.densification_clone_second_view_ratio > 0
                           and densification_interval > 0
                           and topology_stop_after_iteration >= config.densification_clone_second_view_start_iteration)
    if track_clone_cameras and use_device_training_step and not hasattr(renderer, "get_densification_camera_sums"):
        raise RuntimeError("Rebuild the pale module to enable the per-camera clone requirement")
    camera_sum = None
    densify_position_grad_accum_np = np.zeros((positions.shape[0], 1), dtype=np.float32)
    densify_position_grad_denom_np = np.zeros((positions.shape[0], 1), dtype=np.float32)
    snapshot_densification_position_signal_np = np.zeros(
        (positions.shape[0],), dtype=np.float32,
    )
    snapshot_densification_position_sample_count_np = np.zeros(
        (positions.shape[0],), dtype=np.uint32,
    )
    snapshot_densification_position_threshold = float(np.float32(
        max(densification_grad_abs_min, float(np.finfo(np.float32).tiny))))
    # Signed world-space sums are retained for gradient diagnostics.
    densify_position_grad_vector_accum_np = np.zeros(tuple(positions.shape), dtype=np.float32)
    if use_device_training_step:
        renderer.reset_densification_stats()

    def refresh_current_densification_snapshot(gradient_threshold: float) -> None:
        """Read diagnostic values without resetting the optimizer's density window."""
        nonlocal densify_position_grad_accum_np, densify_position_grad_denom_np
        nonlocal densify_position_grad_vector_accum_np
        nonlocal snapshot_densification_position_signal_np, snapshot_densification_position_sample_count_np
        nonlocal snapshot_densification_position_threshold
        if use_device_training_step:
            (
                densify_position_grad_accum_np, densify_position_grad_denom_np,
                densify_position_grad_vector_accum_np,
            ) = helpers.download_densification_statistics(renderer, int(positions.shape[0]))
        (
            snapshot_densification_position_signal_np,
            snapshot_densification_position_sample_count_np,
            snapshot_densification_position_threshold,
        ) = helpers.position_densification_snapshot_statistics(
            densify_position_grad_accum_np=densify_position_grad_accum_np,
            densify_position_grad_denom_np=densify_position_grad_denom_np,
            trainable_surfel_mask=trainable_surfel_mask,
            densification_grad_abs_min=gradient_threshold,
            min_observations=density_window_steps * config.densification_min_observation_fraction,
        )

    transport_score_during_prune_window_np = np.zeros((positions.shape[0],), dtype=np.float64)
    transport_camera_samples_np = np.zeros((positions.shape[0],), dtype=np.uint32, )
    loaded_densification_origin_np = np.asarray(
        initial_params.get(
            "densification_origin",
            np.full((positions.shape[0],), DENSIFICATION_ORIGIN_INITIAL, dtype=np.uint8),
        ),
        dtype=np.float32,
    ).reshape(-1)
    if loaded_densification_origin_np.shape[0] == positions.shape[0]:
        densification_origin_np = np.clip(
            np.rint(np.nan_to_num(loaded_densification_origin_np, nan=0.0)),
            DENSIFICATION_ORIGIN_INITIAL,
            DENSIFICATION_ORIGIN_POSITION_SPLIT,
        ).astype(np.uint8)
    else:
        densification_origin_np = np.full(
            (positions.shape[0],),
            DENSIFICATION_ORIGIN_INITIAL,
            dtype=np.uint8,
        )
    loaded_primitive_age_np = initial_params.get("primitive_age")
    if loaded_primitive_age_np is not None:
        loaded_primitive_age_np = np.asarray(
            loaded_primitive_age_np, dtype=np.float64,
        ).reshape(-1)
    if (
            loaded_primitive_age_np is not None
            and loaded_primitive_age_np.shape[0] == positions.shape[0]
    ):
        loaded_primitive_age_np = np.nan_to_num(
            loaded_primitive_age_np,
            nan=0.0,
            posinf=float(resume_iteration_offset),
            neginf=0.0,
        )
        loaded_primitive_age_np = np.clip(
            np.rint(loaded_primitive_age_np), 0, max(0, resume_iteration_offset),
        ).astype(np.uint64)
        primitive_birth_iteration_np = (
            np.uint64(max(0, resume_iteration_offset)) - loaded_primitive_age_np
        ).astype(np.uint32)
    else:
        # Initial primitives predate iteration zero. Old PLYs without age metadata
        # therefore remain correctly cold after a checkpoint continuation.
        primitive_birth_iteration_np = np.zeros((positions.shape[0],), dtype=np.uint32)
    visited_training_camera_ids_this_cycle: set[str] = set()

    metrics_csv_path = config.output_dir / "metrics.csv"
    total_start_time = time.perf_counter()
    iteration = 0
    latest_loss_values_by_camera: dict[str, dict[str, float]] = {}
    densification_clone_points_total = 0
    densification_split_points_total = 0
    densification_position_split_points_total = 0

    pre_topology_mesh_points_path: Path | None = None
    final_mesh_future: Future[Path | None] | None = None

    def save_image_snapshots_if_due(step: int, first_iteration: bool, forward_out=None) -> None:
        if not save_iteration_images or not helpers.should_save_image_snapshot(
            iteration=step, save_interval=config.save_interval, final_iteration=final_global_iteration,
            next_densification_iteration=next_densification_iteration, first_iteration=first_iteration,
        ):
            return
        # The host fallback may already have the complete batch. Otherwise
        # finish each view (including its optional backward pass) before reuse.
        reuse_forward = forward_out is not None and not config.one_camera_per_iteration and not config.save_snapshot_grad
        for camera_name in all_camera_ids:
            images = forward_out if reuse_forward else renderer.render_forward(camera_name)
            adjoints = {}
            if config.save_snapshot_grad:
                adjoints = helpers.compute_snapshot_adjoint_images(
                    renderer=renderer, forward_out=images, target_images=target_images,
                    rgb_weights=rgb_weights, camera_ids=[camera_name],
                    rgb_asinh_scale=rgb_asinh_scale, rgb_target_scale=rgb_target_scale,
                    rgb_huber_delta=rgb_huber_delta, rgb_relative_anchor=rgb_relative_anchor,
                    rgb_relative_floor=rgb_relative_floor,
                    rgb_relative_huber_tail=rgb_relative_huber_tail,
                    denoise_adjoint_source=renderer_settings.denoise_adjoint_source,
                )
            helpers.save_iteration_outputs(
                output_dir=config.output_dir, iteration=step, save_interval=config.save_interval,
                final_iteration=final_global_iteration, all_camera_ids=[camera_name],
                forward_out=images, adjoint_images=adjoints, renderer_settings=renderer_settings,
                save_rgb=config.save_snapshot_rgb, save_rgb_denoised=config.save_snapshot_rgb_denoised,
                target_images=target_images, save_linear_raw=config.save_snapshot_linear_raw,
                save_median_depth=config.save_snapshot_median_depth,
                save_depth_distortion=config.save_snapshot_depth_distortion,
                save_visible_normal=config.save_snapshot_visible_normal,
                save_normal_from_depth=config.save_snapshot_normal_from_depth,
                save_grad=config.save_snapshot_grad, force=True,
            )

    def launch_meshes_before_topology_update(
            global_iteration: int,
            point_parameters: tuple[torch.Tensor, ...],
    ) -> Path:
        nonlocal final_mesh_future
        # Meshes read a frozen copy from before pruning/densification. Resumable
        # checkpoints retain the later training state.
        points_path = (
            config.output_dir / "mesh_inputs"
            / f"iter_{global_iteration:05d}_before_topology_update.ply"
        )
        points_path.parent.mkdir(parents=True, exist_ok=True)
        if density_diagnostics:
            density_diagnostics.snapshot_ids(global_iteration, 'mesh_input')
        io_utils.save_gaussians_to_ply(
            points_path, *point_parameters,
            densification_origins=densification_origin_np,
            primitive_ages=primitive_ages_from_birth_iterations(
                primitive_birth_iteration_np, global_iteration,
            ),
            surfel_groups=surfel_groups,
            emitter_amplitudes=snapshot_emission(), emitter_cone_angles=emitter_cone_angles,
            roughness=roughness, metalness=metalness,
        )
        if mesh_checkpoint_is_due:
            mesh_checkpoint_worker.submit(global_iteration, points_path)
        if final_mesh_is_due:
            final_mesh_future = mesh_checkpoint_worker.submit_final(points_path)
        return points_path

    def publish_viewer_state(global_step, state, count, seconds, *, force=False):
        if viewer_session is None:
            return
        viewer_session.progress(global_step, state, count, seconds)
        if force or viewer_session.preview_due():
            if use_device_training_step:
                renderer.sync_point_parameters_from_gpu()
                current = render.fetch_parameters(renderer)
                values = tuple(current[key] for key in
                               ("position", "rotation", "scale", "albedo", "opacity", "beta", "power",
                                "roughness", "metalness"))
            else:
                values = (positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness)
            metadata={}
            if len(densification_origin_np)==len(values[0]) and len(primitive_birth_iteration_np)==len(values[0]):
                metadata={"densification_origin":densification_origin_np,
                          "primitive_age":primitive_ages_from_birth_iterations(primitive_birth_iteration_np,global_step)}
            metadata["emitter_amplitudes"] = snapshot_emission()
            if surfel_groups:
                metadata["surfel_groups"] = surfel_groups
            if emitter_cone_angles is not None:
                metadata["emitter_cone_angles"] = emitter_cone_angles
            viewer_session.publish(global_step, values, force=force,metadata=metadata)

    if viewer_session:
        publish_viewer_state(resume_iteration_offset, {}, int(positions.shape[0]), 0.0)

    density_diagnostics = None
    if config.densification_diagnostics:
        if not use_device_training_step or not config.one_camera_per_iteration:
            raise ValueError("Density diagnostics require native one-camera training")
        density_diagnostics = DensificationDiagnostics(
            config.output_dir, training_camera_ids, int(positions.shape[0]),
            start_iteration=resume_iteration_offset,
        )
    if config.profile_iterations and not use_device_training_step:
        raise ValueError("Iteration profiling requires native fused training")
    # Preserve per-step visibility for both viewers. On network filesystems
    # batch writers can otherwise spend more time on flushes than rendering.
    flush_every = 1 if viewer_session or config.enable_metrics else config.metrics_flush_interval
    with open(metrics_csv_path, "w", newline="", buffering=131072 if flush_every > 1 else -1) as csv_file, (
        (config.output_dir / "iteration_profile.jsonl").open("w", buffering=1)
        if config.profile_iterations else nullcontext()
    ) as profile_file, (
        (config.output_dir / "mls.jsonl").open("w", buffering=131072 if flush_every > 1 else 1)
        if mls_enabled else nullcontext()
    ) as mls_file:
        csv_writer = csv.writer(csv_file)
        mls_topology_changed = True
        mls_columns = ("loss_mls_raw", "loss_mls_weighted", "mls_valid", "mls_rebuilt") if mls_enabled else ()
        metrics_columns = (*METRICS_COLUMNS, *mls_columns, *(density_diagnostics.columns if density_diagnostics else ()))
        csv_writer.writerow(metrics_columns)
        metrics_writer = MetricsCSVWriter(csv_writer, metrics_columns)
        progress_bar = tqdm(
            range(1, config.iterations + 1),
            desc="Optimizing",
            initial=resume_iteration_offset,
            total=final_global_iteration,
            unit="iter",
            dynamic_ncols=True,
            colour="cyan" if supports_color(sys.stderr) else None,
        )

        try:
            for iteration in progress_bar:
                iteration_start = time.perf_counter()
                if density_diagnostics:
                    density_diagnostics.begin_iteration()
                global_iteration = resume_iteration_offset + iteration
                offset = renderer_settings.path_sample_offset + ((global_iteration - 1) % sample_blocks) * stride
                renderer.set_forward_path_sampling(renderer_settings.forward_depth, renderer_settings.path_samples, offset)
                if viewer_session:
                    patch = viewer_session.boundary(config, global_iteration - 1)
                    if viewer_session.stop_requested:
                        mesh_checkpoint_worker.cancel_pending()
                        return
                    if iteration == 1:
                        viewer_session.set_activity(f"Running first optimizer step (iteration {global_iteration})")
                    if patch:
                        # The viewer supplies base weights. Only rescale edited values.
                        if radiance is not None:
                            weights = scaled_regularizer_weights(patch, radiance["regularization_weight_scale"])
                            for name, value in weights.items():
                                setattr(config, name, value)
                        learning_rate_schedules = optimizers.create_learning_rate_schedules(config, position_scene_scale)
                        depth_distortion_base_weight = float(config.depth_distort_weight)
                        normal_consistency_weight = float(config.normal_consistency_weight)
                        intra_slab_depth_weight = float(config.intra_slab_depth_weight)
                        use_depth_distortion = depth_distortion_base_weight != 0.0
                        use_normal_consistency = normal_consistency_weight != 0.0
                        use_intra_slab_depth = intra_slab_depth_weight != 0.0
                topology_updates_enabled = helpers.topology_updates_allowed(
                    global_iteration, final_global_iteration, int(config.topology_freeze_last_iterations),
                )
                accumulate_density = topology_updates_enabled and helpers.should_accumulate_densification_statistics(
                    global_iteration, densification_cycle_interval,
                    densification_cycle_start_iteration, densification_stats_skip_iterations,
                )
                # Count steps, including zero scores. The first, resumed and
                # skipped windows can have different lengths from the interval.
                if accumulate_density:
                    density_window_steps += 1
                min_observations = density_window_steps * config.densification_min_observation_fraction
                densification_is_due = (
                    topology_updates_enabled and densification_interval > 0
                    and next_densification_iteration is not None and global_iteration >= next_densification_iteration
                )
                should_check_prune = (
                    topology_updates_enabled and prune_interval > 0
                    and global_iteration >= prune_after and global_iteration % prune_interval == 0
                )
                should_check_inactive_prune = should_check_prune and transport_pruning_enabled
                # The material mask still excludes emitters. Only a dedicated
                # emitter fit may change their topology.
                topology_mask = trainable_surfel_mask
                if fit_emitters and (should_check_prune or densification_is_due or not use_device_training_step):
                    topology_mask = torch.ones_like(trainable_surfel_mask)
                near_frustum_indices = ()
                # Both optimizer paths use the same limits. Only resolve them on topology decisions.
                topology_config = config
                if refinement and (densification_is_due or should_check_prune):
                    topology_config = refinement.at(config, global_iteration)
                    inactive_transport_min_score = topology_config.inactive_transport_min_score
                pre_topology_mesh_points_path = None
                final_mesh_is_due = config.save_final_mesh and global_iteration == final_global_iteration
                save_checkpoint_mesh = False
                should_save_point_cloud = helpers.should_save_point_cloud_snapshot(
                    iteration=global_iteration,
                    save_interval=save_ply_files_interval,
                    next_densification_iteration=next_densification_iteration,
                    before_densification=bool(config.save_ply_before_densification),
                    first_iteration=iteration == 1,
                )

                if viewer_session and viewer_session.save_requested:
                    should_save_point_cloud = True
                    save_checkpoint_mesh = viewer_session.save_mesh_requested
                    viewer_session.save_requested = False
                    viewer_session.save_mesh_requested = False
                # A requested export uses the same PLY as the resumable checkpoint.
                mesh_checkpoint_is_due = (
                    not save_checkpoint_mesh
                    and mesh_extraction_interval > 0
                    and global_iteration % mesh_extraction_interval == 0
                )
                needs_pre_topology_mesh = mesh_checkpoint_is_due or final_mesh_is_due

                # Collect the entire window leading to the first gated decision.
                track_camera_window = (track_clone_cameras and next_densification_iteration is not None
                                       and next_densification_iteration >= config.densification_clone_second_view_start_iteration)
                active_training_camera_ids = helpers.select_active_training_camera_ids(
                    training_camera_ids=training_camera_ids,
                    iteration=global_iteration,
                    config=config,
                )

                active_alpha_loss_weight = helpers.scheduled_regularizer_weight(
                    config.alpha_loss_weight,
                    iteration=global_iteration,
                    start_iteration=config.alpha_loss_start_iteration,
                )
                active_depth_distortion_weight = helpers.scheduled_regularizer_weight(
                    depth_distortion_base_weight,
                    iteration=global_iteration,
                    start_iteration=depth_distortion_start_iteration,
                )
                active_normal_consistency_weight = helpers.scheduled_regularizer_weight(
                    normal_consistency_weight,
                    iteration=global_iteration,
                    start_iteration=normal_consistency_start_iteration,
                )
                use_normal_consistency_gradients = active_normal_consistency_weight != 0.0
                active_densification_grad_abs_min = helpers.scheduled_densification_grad_abs_min(
                    initial_threshold=densification_grad_abs_min,
                    final_threshold=densification_grad_abs_min_final,
                    iteration=global_iteration,
                    start_iteration=densification_grad_abs_min_decay_start_iteration,
                    end_iteration=densification_grad_abs_min_decay_end_iteration,
                )

                use_depth_distortion_gradients = active_depth_distortion_weight != 0.0
                if use_device_training_step:
                    active_learning_rates = optimizers.update_optimizer_learning_rates(
                        optimizer,
                        learning_rate_schedules,
                        global_iteration,
                    )
                    active_camera_name = active_camera_name_for_iteration(
                        active_training_camera_ids,
                        config.one_camera_per_iteration,
                    )
                    camera_batch_scale = (
                        float(len(training_camera_ids)) / float(len(active_training_camera_ids))
                        if config.one_camera_per_iteration and config.scale_single_camera_gradients
                        else 1.0
                    )
                    device_step_options = make_device_training_step_options(
                        config=config,
                        active_learning_rates=active_learning_rates,
                        camera_batch_scale=camera_batch_scale,
                        accumulate_densification_stats=accumulate_density,
                        rgb_asinh_scale=rgb_asinh_scale,
                        rgb_target_scale=rgb_target_scale,
                        rgb_huber_delta=rgb_huber_delta,
                        rgb_relative_anchor=rgb_relative_anchor,
                        rgb_relative_floor=rgb_relative_floor,
                        rgb_relative_huber_tail=rgb_relative_huber_tail,
                    )
                    if radiance is not None:
                        device_step_options["adam_epsilon"] = radiance["adam_epsilon"]
                        device_step_options["densification_gradient_scale"] = radiance["densification_gradient_scale"]
                    device_step_options.update({
                        "track_densification_cameras": track_camera_window,
                        "alpha_loss_weight": active_alpha_loss_weight,
                        "depth_distortion_weight": active_depth_distortion_weight,
                        "normal_consistency_weight": active_normal_consistency_weight,
                        "normal_consistency_mode": config.normal_consistency_mode,
                        "intra_slab_depth_weight": intra_slab_depth_weight,
                        "use_depth_distortion": use_depth_distortion_gradients,
                        "use_normal_consistency": use_normal_consistency_gradients,
                        "use_intra_slab_depth": use_intra_slab_depth,
                    })
                    if mls_enabled:
                        device_step_options.update(mls_step_options(config, global_iteration, mls_topology_changed))
                    # RGB backward records density statistics in the generating
                    # tangent frame before regularizers and Adam change geometry.
                    density_before = (
                        renderer.get_densification_stats()
                        if density_diagnostics and accumulate_density else None
                    )
                    if profile_file is None:
                        adjoint_images = renderer.render_training_step(
                            list(active_training_camera_ids), device_step_options,
                        )
                    else:
                        adjoint_images, profile = profiled_step(
                            renderer, list(active_training_camera_ids), device_step_options, global_iteration)
                    if density_before is not None:
                        density_diagnostics.observe(
                            active_training_camera_ids[0], density_before,
                            renderer.get_densification_stats(),
                        )
                    loss_state = make_rgb_loss_state(active_training_camera_ids, adjoint_images)
                    regularizer_loss_state = adjoint_images.get("regularizer_loss_state")
                    if regularizer_loss_state is not None:
                        add_regularizer_loss_state(loss_state, regularizer_loss_state)

                    for camera_name, camera_loss_values in loss_state["per_camera_loss_values"].items():
                        latest_loss_values_by_camera[camera_name] = dict(camera_loss_values)

                    averaged_loss_state = helpers.make_averaged_loss_state_from_camera_cache(
                        latest_loss_values_by_camera=latest_loss_values_by_camera,
                        expected_camera_ids=list(training_camera_ids),
                    )
                    # Only camera terms belong in the rolling cache. Add the current
                    # global objective once, after averaging the cached camera values.
                    mls_values = []
                    if mls_file is not None:
                        if "mls_weight" in device_step_options:
                            mls = adjoint_images["mls"]
                            mls_topology_changed = False
                            print(json.dumps(dict(iteration=global_iteration, **mls), allow_nan=False), file=mls_file)
                            averaged_loss_state["total_mls_loss_weighted"] = mls["weighted_loss"]
                            averaged_loss_state["total_loss_value"] += mls["weighted_loss"]
                            mls_values = [mls["loss"], mls["weighted_loss"], mls["valid"], int(mls["rebuilt"])]
                        else:
                            mls_values = [0.0, 0.0, 0, 0]
                    if topology_updates_enabled and transport_pruning_enabled:
                        transport_score_during_prune_window_np += surfel_scores_from_primal_transport(
                            renderer.get_primal_activity_stats(),
                            point_count=int(positions.shape[0]),
                        )
                        transport_camera_samples_np += len(active_training_camera_ids)
                    visited_training_camera_ids_this_cycle.update(active_training_camera_ids)
                    camera_cycle_complete = (
                            len(visited_training_camera_ids_this_cycle) == len(training_camera_ids)
                    )

                    density_window_downloaded = False
                    if densification_interval > 0 and (densification_is_due or should_save_point_cloud):
                        (
                            densify_position_grad_accum_np, densify_position_grad_denom_np,
                            densify_position_grad_vector_accum_np,
                        ) = helpers.download_densification_statistics(renderer, int(positions.shape[0]))
                        density_window_downloaded = True

                    if needs_pre_topology_mesh or densification_is_due or should_check_prune:
                        renderer.sync_point_parameters_from_gpu()
                        positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
                            helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
                        )
                        rotation_delta = torch.nn.Parameter(
                            torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32)
                        )
                        trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
                        helpers.verify_parameters_inplane(
                            positions,
                            rotations,
                            scales,
                            albedos,
                            opacities,
                            betas,
                            trainable_surfel_mask=trainable_surfel_mask,
                        )

                    if needs_pre_topology_mesh:
                        pre_topology_mesh_points_path = launch_meshes_before_topology_update(
                            global_iteration,
                            (positions, rotations, scales, albedos, opacities, betas, powers),
                        )
                    densification_result = None
                    scale_prune_indices = []
                    opacity_prune_indices = []
                    indices_to_remove_list = []
                    transport_prune_indices_np = np.zeros((0,), dtype=np.int64)
                    prune_scale_area_points = 0
                    prune_opacity_points = 0
                    prune_inactive_transport_points = 0

                    if should_check_prune:
                        scale_prune_indices, opacity_prune_indices, indices_to_remove_list = helpers.maybe_make_prune_indices(
                            iteration=global_iteration, config=topology_config, scales=scales, opacities=opacities,
                            trainable_surfel_mask=topology_mask, prune_after=prune_after,
                            prune_interval=prune_interval,
                        )
                        if near_frustum is not None:
                            near_frustum_indices = near_frustum.indices(positions, rotations, scales, topology_mask)
                            indices_to_remove_list.extend(near_frustum_indices.tolist())

                    if should_check_inactive_prune:
                        trainable_surfel_mask_np = (
                            topology_mask.detach().cpu().numpy().astype(bool).reshape(-1))
                        transport_prune_indices_np = helpers.transport_prune_indices(
                            transport_score_during_prune_window_np, transport_camera_samples_np,
                            len(training_camera_ids), inactive_transport_min_score, trainable_surfel_mask_np,
                        )

                        if transport_prune_indices_np.size > 0:
                            indices_to_remove_list.extend(int(index) for index in transport_prune_indices_np)

                    camera_sum = None
                    if track_camera_window and (densification_is_due or indices_to_remove_list):
                        camera_sum = renderer.get_densification_camera_sums()
                    if densification_is_due:
                        densification_result = helpers.maybe_make_densification_result(
                            iteration=global_iteration, config=topology_config, positions=positions, rotations=rotations,
                            scales=scales, albedos=albedos, opacities=opacities,
                            betas=betas, powers=powers, trainable_surfel_mask=topology_mask,
                            densify_position_grad_accum_np=densify_position_grad_accum_np,
                            densify_position_grad_denom_np=densify_position_grad_denom_np,
                            densify_after=densify_after,
                            densification_interval=densification_interval,
                            densification_verbose=densification_verbose,
                            densification_grad_abs_min=active_densification_grad_abs_min,
                            min_observations=min_observations,
                            force_densification=True,
                            densification_scene_extent=training_scene_extent,
                            scheduled_prune_indices=indices_to_remove_list, camera_sum=camera_sum,
                            generator=densification_generator,
                            roughness=roughness, metalness=metalness,
                            emitter_amplitudes=snapshot_emission() if fit_emitters else None,
                            emitter_cone_angles=emitter_cone_angles if fit_emitters else None,
                        )

                    if densification_is_due and density_diagnostics:
                        density_diagnostics.decision(
                            global_iteration,
                            dict(position=positions, rotation=rotations, scale=scales,
                                 albedo=albedos, opacity=opacities, beta=betas, power=powers),
                            densification_result, densify_position_grad_accum_np,
                            densify_position_grad_denom_np,
                            vector_sum=densify_position_grad_vector_accum_np,
                            threshold=active_densification_grad_abs_min,
                            min_observations=min_observations,
                            topology_mask=topology_mask,
                        )

                    if indices_to_remove_list or densification_result is not None:
                        mls_topology_changed = True
                        # A pruning check alone needs no gradient window. Read
                        # it only once removal is known, before rebuild clears it.
                        if densification_interval > 0 and not density_window_downloaded:
                            (
                                densify_position_grad_accum_np, densify_position_grad_denom_np,
                                densify_position_grad_vector_accum_np,
                            ) = helpers.download_densification_statistics(renderer, int(positions.shape[0]))
                            density_window_downloaded = True
                        old_point_count_for_topology = int(positions.shape[0])
                        keep_mask_np = np.ones(old_point_count_for_topology, dtype=bool)
                        device_adam_state_snapshot = None

                        n_new_for_topology = 0
                        if densification_result is not None:
                            new_block_for_topology = densification_result.get("new", None)
                            if new_block_for_topology is not None:
                                n_new_for_topology = int(new_block_for_topology["position"].shape[0])

                        if indices_to_remove_list or n_new_for_topology > 0:
                            device_adam_state_snapshot = renderer.capture_device_adam_state()

                        if densification_result is not None:
                            helpers.apply_densification_source_updates_inplace(
                                densification_result, positions, rotations, scales,
                                albedos, opacities, betas, powers,
                            )
                            mark_split_sources_as_new(
                                primitive_birth_iteration_np,
                                densification_result,
                                global_iteration,
                            )
                            helpers.verify_parameters_inplane(
                                positions, rotations, scales, albedos, opacities, betas,
                                trainable_surfel_mask=trainable_surfel_mask,
                            )
                            render.apply_point_parameters(
                                renderer, positions, rotations, scales,
                                albedos, opacities, betas, powers,
                            )

                        if indices_to_remove_list:
                            scale_prune_set = set(int(i) for i in scale_prune_indices)
                            opacity_prune_set = set(int(i) for i in opacity_prune_indices)
                            indices_to_remove = np.unique(np.asarray(indices_to_remove_list, dtype=np.int64))

                            transport_prune_set = set(int(index) for index in transport_prune_indices_np)
                            removed_index_set = set(int(index) for index in indices_to_remove)
                            prune_scale_area_points = len(scale_prune_set & removed_index_set)
                            prune_opacity_points = len(opacity_prune_set & removed_index_set)
                            prune_inactive_transport_points = len(transport_prune_set & removed_index_set)

                            if config.densification_verbose:
                                print_status(
                                    f"[Iter {global_iteration:04d}] Pruning {indices_to_remove.size} unique surfels | "
                                    f"scale={len(scale_prune_set)}, "
                                    f"near_frustum={len(near_frustum_indices)}, "
                                    f"opacity={len(opacity_prune_set)} (opacity < {config.min_surfel_opacity:g}), "
                                    f"inactive_transport={len(transport_prune_set)} "
                                    f"(mean camera-pass score < {inactive_transport_min_score:g})"
                                )

                            keep_mask_np[indices_to_remove] = False
                            render.remove_points(renderer, indices_to_remove)
                            densify_position_grad_accum_np = densify_position_grad_accum_np[keep_mask_np]
                            densify_position_grad_denom_np = densify_position_grad_denom_np[keep_mask_np]
                            densify_position_grad_vector_accum_np = densify_position_grad_vector_accum_np[keep_mask_np]
                            transport_score_during_prune_window_np = transport_score_during_prune_window_np[keep_mask_np]
                            transport_camera_samples_np = transport_camera_samples_np[keep_mask_np]
                            densification_origin_np = densification_origin_np[keep_mask_np]
                            primitive_birth_iteration_np = primitive_birth_iteration_np[keep_mask_np]

                        source_index_for_new_np = None
                        if densification_result is not None:
                            new_block = densification_result.get("new", None)
                            if new_block is not None:
                                n_new = int(new_block["position"].shape[0])
                                render.add_new_points(renderer, densification_result)

                                source_index_for_new_np = np.asarray(
                                    densification_result.get("source_index", np.zeros((0,), dtype=np.int64)),
                                    dtype=np.int64,
                                ).reshape(-1)

                                if source_index_for_new_np.shape[0] != n_new:
                                    source_index_for_new_np = None

                                densify_position_grad_accum_np = np.concatenate(
                                    [densify_position_grad_accum_np, np.zeros((n_new, 1), dtype=np.float32)], axis=0)
                                densify_position_grad_denom_np = np.concatenate(
                                    [densify_position_grad_denom_np, np.zeros((n_new, 1), dtype=np.float32)], axis=0)
                                densify_position_grad_vector_accum_np = np.concatenate(
                                    [densify_position_grad_vector_accum_np, np.zeros((n_new, 3), dtype=np.float32)],
                                    axis=0)
                                # New surfels have not had a complete camera cycle yet.
                                transport_score_during_prune_window_np = np.concatenate(
                                    [transport_score_during_prune_window_np,
                                     np.zeros((n_new,), dtype=np.float64)], axis=0)
                                transport_camera_samples_np = np.concatenate(
                                    [transport_camera_samples_np, np.zeros((n_new,), dtype=np.uint32), ], axis=0)
                                densification_origin_np = np.concatenate(
                                    [
                                        densification_origin_np,
                                        make_new_densification_origin_np(densification_result, n_new),
                                    ],
                                    axis=0,
                                )
                                primitive_birth_iteration_np = np.concatenate(
                                    [
                                        primitive_birth_iteration_np,
                                        np.full(
                                            (n_new,),
                                            global_iteration,
                                            dtype=np.uint32,
                                        ),
                                    ],
                                    axis=0,
                                )

                        if fit_emitters:
                            remap_emitters(keep_mask_np, source_index_for_new_np)
                        if density_diagnostics:
                            density_diagnostics.remap(
                                keep_mask_np, n_new_for_topology, iteration=global_iteration,
                                result=densification_result,
                                prune_reasons=dict(scale=scale_prune_indices, opacity=opacity_prune_indices,
                                                   near_frustum=near_frustum_indices,
                                                   inactive_transport=transport_prune_indices_np))
                        positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
                            helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
                        )
                        rotation_delta = torch.nn.Parameter(
                            torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32))

                        if densify_position_grad_accum_np.shape[0] != positions.shape[0]:
                            raise RuntimeError(
                                "Densification scalar accumulator length mismatch after topology change: "
                                f"{densify_position_grad_accum_np.shape[0]} vs {positions.shape[0]}"
                            )

                        if densify_position_grad_vector_accum_np.shape[0] != positions.shape[0]:
                            raise RuntimeError(
                                "Densification vector accumulator length mismatch after topology change: "
                                f"{densify_position_grad_vector_accum_np.shape[0]} vs {positions.shape[0]}"
                            )


                        if densification_origin_np.shape[0] != positions.shape[0]:
                            raise RuntimeError(
                                "Densification origin length mismatch after topology change: "
                                f"{densification_origin_np.shape[0]} vs {positions.shape[0]}"
                            )
                        if primitive_birth_iteration_np.shape[0] != positions.shape[0]:
                            raise RuntimeError(
                                "Primitive birth-iteration length mismatch after topology change: "
                                f"{primitive_birth_iteration_np.shape[0]} vs {positions.shape[0]}"
                            )

                        trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
                        helpers.verify_parameters_inplane(
                            positions, rotations, scales, albedos, opacities, betas,
                            trainable_surfel_mask=trainable_surfel_mask,
                        )
                        render.apply_point_parameters(renderer, positions, rotations, scales, albedos, opacities, betas,
                                               powers)

                        migrated_device_adam_state = helpers.migrate_device_adam_state_snapshot(
                            device_adam_state_snapshot,
                            keep_mask_np=keep_mask_np,
                            new_point_count=int(positions.shape[0]),
                            source_index_for_new_np=source_index_for_new_np,
                            copy_source_state_to_new=False,
                        )
                        if migrated_device_adam_state is not None:
                            renderer.upload_device_adam_state(migrated_device_adam_state)
                        # Pruning can occur between split windows. Preserve the
                        # remaining rows and initialize appended children at zero.
                        if camera_sum is not None:
                            camera_sum = helpers.remap_densification_camera_sums(camera_sum, keep_mask_np, n_new_for_topology)
                        helpers.upload_densification_statistics(
                            renderer, densify_position_grad_accum_np, densify_position_grad_denom_np,
                            densify_position_grad_vector_accum_np, camera_sum,
                        )
                        # Even a disabled density window needs resized export
                        # metadata after pruning changes the canonical rows.
                        density_window_downloaded = True

                        optimizer = optimizers.create_masked_optimizer(
                            config,
                            positions,
                            rotation_delta,
                            scales,
                            albedos,
                            opacities,
                            betas,
                            powers,
                            roughness=roughness, metalness=metalness,
                        )
                        active_learning_rates = optimizers.update_optimizer_learning_rates(
                            optimizer,
                            learning_rate_schedules,
                            global_iteration,
                        )
                        trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
                        frozen_surfel_count = int((~trainable_surfel_mask).sum().item())

                    if should_check_prune:
                        transport_score_during_prune_window_np.fill(0)
                        transport_camera_samples_np.fill(0)
                    if camera_cycle_complete:
                        visited_training_camera_ids_this_cycle.clear()

                    if should_save_point_cloud:
                        # Scheduled exports at this boundary describe the
                        # completed decision window, before its pending reset.
                        (
                            snapshot_densification_position_signal_np,
                            snapshot_densification_position_sample_count_np,
                            snapshot_densification_position_threshold,
                        ) = helpers.position_densification_snapshot_statistics(
                            densify_position_grad_accum_np=densify_position_grad_accum_np,
                            densify_position_grad_denom_np=densify_position_grad_denom_np,
                            trainable_surfel_mask=trainable_surfel_mask,
                            densification_grad_abs_min=active_densification_grad_abs_min,
                            min_observations=min_observations,
                        )

                    last_bvh_rebuild = update_bvh_at_densification(
                        renderer, config, global_iteration, last_bvh_rebuild, densification_is_due,
                        bool(indices_to_remove_list) or densification_result is not None,
                    )
                    if densification_is_due:
                        renderer.reset_densification_stats()
                        if density_diagnostics:
                            density_diagnostics.reset()
                        densify_position_grad_accum_np[:] = 0.0
                        densify_position_grad_denom_np[:] = 0.0
                        densify_position_grad_vector_accum_np[:] = 0.0
                        densification_cycle_start_iteration = global_iteration
                        density_window_steps = 0
                        densification_cycle_interval = densification_interval
                        densification_stats_skip_iterations = densification_stats_skip_for_interval(
                            config=config,
                            densification_interval=densification_cycle_interval,
                        )
                        next_densification_iteration = next_densification_iteration_after(
                            current_iteration=global_iteration,
                            densify_after=densify_after,
                            densification_interval=densification_interval,
                            stop_after_iteration=topology_stop_after_iteration,
                        )

                    grad_position_renderer_norm = 0.0
                    grad_position_renderer_max = 0.0
                    grad_position_surface_regularizer_norm = 0.0
                    grad_position_surface_regularizer_max = 0.0
                    grad_position_total_norm = 0.0
                    grad_position_total_max = 0.0
                    grad_opacity_total_norm = 0.0
                    grad_opacity_total_max = 0.0

                    save_image_snapshots_if_due(global_iteration, iteration == 1)
                    if should_save_point_cloud:
                        renderer.sync_point_parameters_from_gpu()
                        positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
                            helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
                        )
                        rotation_delta = torch.nn.Parameter(
                            torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32)
                        )
                        trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
                        helpers.verify_parameters_inplane(
                            positions,
                            rotations,
                            scales,
                            albedos,
                            opacities,
                            betas,
                            trainable_surfel_mask=trainable_surfel_mask,
                        )

                    if should_save_point_cloud:
                        if density_diagnostics:
                            density_diagnostics.snapshot_ids(global_iteration, 'points')
                        saved_points_path = helpers.save_iteration_point_cloud_snapshot(
                            config.output_dir,
                            global_iteration,
                            positions,
                            rotations,
                            scales,
                            albedos,
                            opacities,
                            betas,
                            powers,
                            densification_origins=densification_origin_np,
                            primitive_ages=primitive_ages_from_birth_iterations(
                                primitive_birth_iteration_np, global_iteration,
                            ),
                            densification_position_signals=
                                snapshot_densification_position_signal_np,
                            densification_position_sample_counts=
                                snapshot_densification_position_sample_count_np,
                            densification_position_threshold=
                                snapshot_densification_position_threshold,
                            surfel_groups=surfel_groups,
                            emitter_amplitudes=snapshot_emission(), emitter_cone_angles=emitter_cone_angles,
                            roughness=roughness, metalness=metalness,
                        )
                        if save_checkpoint_mesh:
                            mesh_checkpoint_worker.submit(global_iteration, saved_points_path, export_gltf=True)


                    num_points = int(positions.shape[0])
                    iteration_end = time.perf_counter()
                    iteration_time = iteration_end - iteration_start
                    if profile_file is not None:
                        profile["iteration_ms"] = 1000 * iteration_time
                        profile["stages_ms"]["Outside fused step"] = profile["iteration_ms"] - profile["step_ms"]
                        print(json.dumps(profile, allow_nan=False), file=profile_file)
                        if viewer_session:
                            viewer_session.state["profile_ms"] = profile["stages_ms"]
                    total_time = iteration_end - total_start_time
                    densification_clone_points = (
                        int(densification_result.get("clone_count", 0))
                        if densification_result is not None
                        else 0
                    )
                    densification_split_points = (
                        int(densification_result.get("split_count", 0))
                        if densification_result is not None
                        else 0
                    )
                    densification_position_split_points = (
                        int(densification_result.get("position_split_count", 0))
                        if densification_result is not None
                        else 0
                    )
                    densification_new_points = densification_clone_points + densification_split_points
                    densification_clone_points_total += densification_clone_points
                    densification_split_points_total += densification_split_points
                    densification_position_split_points_total += densification_position_split_points
                    (
                        densification_clone_points_active,
                        densification_split_points_active,
                        densification_position_split_points_active,
                    ) = active_densification_origin_counts(densification_origin_np)

                    metrics_writer.writerow(
                        [
                            global_iteration,
                            active_camera_name,
                            len(active_training_camera_ids),
                            averaged_loss_state["loss_metric_camera_count"],
                            averaged_loss_state["loss_metric_expected_camera_count"],
                            averaged_loss_state["loss_metric_is_complete"],
                            averaged_loss_state["total_rgb_loss_value"],
                            averaged_loss_state["total_rgb_l2_loss_value"],
                            averaged_loss_state["total_alpha_loss_weighted"],
                            averaged_loss_state["total_depth_distortion_loss_raw"],
                            averaged_loss_state["total_depth_distortion_loss_weighted"],
                            averaged_loss_state["total_normal_loss_raw"],
                            averaged_loss_state["total_normal_loss_weighted"],
                            averaged_loss_state["total_intra_slab_depth_loss_raw"],
                            averaged_loss_state["total_intra_slab_depth_loss_weighted"],
                            averaged_loss_state["total_loss_value"],
                            num_points,
                            densification_new_points,
                            densification_clone_points,
                            densification_split_points,
                            densification_position_split_points,
                            densification_clone_points_total,
                            densification_split_points_total,
                            densification_position_split_points_total,
                            densification_clone_points_active,
                            densification_split_points_active,
                            densification_position_split_points_active,
                            prune_scale_area_points,
                            prune_opacity_points,
                            prune_inactive_transport_points,
                            len(near_frustum_indices),
                            iteration_time,
                            total_time,
                            grad_position_renderer_norm,
                            grad_position_renderer_max,
                            grad_position_surface_regularizer_norm,
                            grad_position_surface_regularizer_max,
                            grad_position_total_norm,
                            grad_position_total_max,
                            grad_opacity_total_norm,
                            grad_opacity_total_max,
                        ] + mls_values + (density_diagnostics.values if density_diagnostics else [])
                    )
                    flush_training_logs(csv_file, mls_file, iteration, flush_every, config.iterations)
                    if viewer_session:
                        if should_save_point_cloud:
                            viewer_session.state["saved_iteration"] = global_iteration
                        publish_viewer_state(global_iteration, averaged_loss_state, num_points, iteration_time)

                    log_interval = int(config.log_interval)
                    if (
                            iteration == 1
                            or iteration == config.iterations
                            or (log_interval > 0 and iteration % log_interval == 0)
                    ):
                        hotkey = helpers.poll_hotkey()
                        if hotkey == "s":
                            renderer.sync_point_parameters_from_gpu()
                            positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
                                helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
                            )
                            rotation_delta = torch.nn.Parameter(
                                torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32)
                            )
                            refresh_current_densification_snapshot(active_densification_grad_abs_min)
                            manual_points_path = helpers.save_manual_snapshot(
                                renderer,
                                config.output_dir,
                                global_iteration,
                                positions,
                                rotations,
                                scales,
                                albedos,
                                opacities,
                                betas,
                                powers,
                                training_camera_ids,
                                save_rgb=config.save_snapshot_rgb,
                                save_rgb_denoised=config.save_snapshot_rgb_denoised,
                                target_images=target_images,
                                densification_origins=densification_origin_np,
                                primitive_ages=primitive_ages_from_birth_iterations(
                                    primitive_birth_iteration_np, global_iteration,
                                ),
                                densification_position_signals=
                                    snapshot_densification_position_signal_np,
                                densification_position_sample_counts=
                                    snapshot_densification_position_sample_count_np,
                                densification_position_threshold=
                                    snapshot_densification_position_threshold,
                                surfel_groups=surfel_groups,
                                emitter_amplitudes=snapshot_emission(), emitter_cone_angles=emitter_cone_angles,
                                roughness=roughness, metalness=metalness,
                            )
                            if not save_checkpoint_mesh:
                                mesh_checkpoint_worker.submit(
                                    global_iteration,
                                    pre_topology_mesh_points_path or manual_points_path,
                                    export_gltf=True,
                                )
                        elif hotkey == "g":
                            print_status(
                                "[device-training-step] Gradient snapshot skipped; host gradients were not downloaded.")

                        progress_bar.set_postfix(
                            make_training_progress_postfix(
                                averaged_loss_state,
                                geometry_metrics.latest_row if geometry_metrics is not None else None,
                            ),
                            refresh=False,
                        )

                    continue

                iteration_gradients = compute_iteration_gradients(
                    renderer=renderer,
                    active_training_camera_ids=active_training_camera_ids,
                    latest_loss_values_by_camera=latest_loss_values_by_camera,
                    training_camera_ids=training_camera_ids,
                    iteration=global_iteration,
                    one_camera_per_iteration=config.one_camera_per_iteration,
                    use_depth_distortion_gradients=use_depth_distortion_gradients,
                    use_depth_distortion=use_depth_distortion,
                    use_normal_consistency=use_normal_consistency_gradients,
                    use_intra_slab_depth=use_intra_slab_depth,
                    active_depth_distortion_weight=active_depth_distortion_weight,
                    normal_consistency_weight=active_normal_consistency_weight,
                    normal_consistency_mode=config.normal_consistency_mode,
                    intra_slab_depth_weight=intra_slab_depth_weight,
                    densification_relative_error=bool(config.densification_relative_error and densification_interval > 0),
                    densification_radiance_floor=float(config.densification_radiance_floor),
                    rgb_asinh_scale=rgb_asinh_scale,
                    rgb_target_scale=rgb_target_scale,
                    rgb_huber_delta=rgb_huber_delta,
                    rgb_relative_anchor=rgb_relative_anchor,
                    rgb_relative_floor=rgb_relative_floor,
                    rgb_relative_huber_tail=rgb_relative_huber_tail,
                    denoise_forward=renderer_settings.denoise_forward,
                    denoise_adjoint_source=renderer_settings.denoise_adjoint_source,
                    alpha_loss_weight=active_alpha_loss_weight,
                    alpha_loss_opacity_only=bool(config.alpha_loss_opacity_only),
                    alpha_loss_beta_gradients=bool(config.alpha_loss_beta_gradients),
                    alpha_loss_absolute=bool(config.alpha_loss_absolute),
                    densification_full_position=bool(config.densification_full_position),
                    densification_fixed_radiance=bool(config.densification_fixed_radiance),
                    densification_image_space=bool(config.densification_image_space),
                    emitter_reconstruction=config.emitter_reconstruction,
                    optimize_emitter_geometry=config.optimize_emitter_geometry,
                )

                active_camera_name = iteration_gradients.active_camera_name
                forward_out = iteration_gradients.forward_out
                loss_state = iteration_gradients.loss_state
                averaged_loss_state = iteration_gradients.averaged_loss_state
                photo_gradients = iteration_gradients.photo_gradients
                depth_regularizer_gradients = iteration_gradients.depth_regularizer_gradients
                normal_regularizer_gradients = iteration_gradients.normal_regularizer_gradients
                intra_slab_depth_gradients = iteration_gradients.intra_slab_depth_gradients
                surface_regularizer_gradients = iteration_gradients.surface_regularizer_gradients
                total_gradients = iteration_gradients.total_gradients
                photo_gradient_surfel_stats = iteration_gradients.photo_gradient_surfel_stats

                if topology_updates_enabled and transport_pruning_enabled:
                    # Support comes from transmission-weighted forward camera/slab and
                    # shadow contributions, never from stochastic adjoint event selection.
                    transport_score_during_prune_window_np += surfel_scores_from_primal_transport(
                        renderer.get_primal_activity_stats(),
                        point_count=int(positions.shape[0]),
                    )
                    transport_camera_samples_np += len(active_training_camera_ids)
                visited_training_camera_ids_this_cycle.update(active_training_camera_ids)
                camera_cycle_complete = (len(visited_training_camera_ids_this_cycle) == len(training_camera_ids))

                camera_batch_scale = (
                    float(len(training_camera_ids)) / float(len(active_training_camera_ids))
                    if config.one_camera_per_iteration and config.scale_single_camera_gradients
                    else 1.0
                )

                if camera_batch_scale != 1.0:
                    photo_gradients = helpers.scale_gradient_dict(photo_gradients, camera_batch_scale)
                    depth_regularizer_gradients = helpers.scale_gradient_dict(
                        depth_regularizer_gradients,
                        camera_batch_scale,
                    )
                    normal_regularizer_gradients = helpers.scale_gradient_dict(
                        normal_regularizer_gradients,
                        camera_batch_scale,
                    )
                    intra_slab_depth_gradients = helpers.scale_gradient_dict(
                        intra_slab_depth_gradients,
                        camera_batch_scale,
                    )
                    surface_regularizer_gradients = helpers.scale_gradient_dict(
                        surface_regularizer_gradients,
                        camera_batch_scale,
                    )
                    total_gradients = helpers.sum_gradient_dicts(
                        photo_gradients,
                        surface_regularizer_gradients,
                    )

                (grad_position_np, grad_rotation_np, grad_scales_np, grad_albedos_np, grad_opacities_np,
                 grad_betas_np,) = helpers.extract_total_gradient_arrays(total_gradients)

                grad_opacity_total_norm = helpers.gradient_l2_norm(grad_opacities_np)
                grad_opacity_total_max = helpers.max_point_norm(grad_opacities_np)

                grad_position_renderer_norm, grad_position_renderer_max = helpers.position_gradient_norm_stats_or_zero(
                    photo_gradients)

                grad_position_surface_regularizer_norm, grad_position_surface_regularizer_max = helpers.position_gradient_norm_stats_or_zero(
                    surface_regularizer_gradients
                )
                grad_position_total_norm = helpers.gradient_l2_norm(grad_position_np)
                grad_position_total_max = helpers.max_point_norm(grad_position_np)

                if grad_position_np.shape != tuple(positions.shape):
                    raise RuntimeError(
                        f"Gradient shape mismatch for position: expected {tuple(positions.shape)}, got {grad_position_np.shape}")

                clone_signal_per_camera_np = photo_gradient_surfel_stats.get("clone_signal_per_camera", None)
                clone_signal_record_count_per_camera_np = photo_gradient_surfel_stats.get(
                    "clone_signal_record_count_per_camera",
                    None,
                )
                if track_camera_window and camera_sum is None:
                    camera_sum = np.zeros_like(clone_signal_record_count_per_camera_np, dtype=np.float32)
                helpers.update_densification_statistics(
                    camera_sum=camera_sum if track_camera_window else None,
                    iteration=global_iteration,
                    densification_interval=densification_cycle_interval if topology_updates_enabled else 0,
                    densification_cycle_start_iteration=densification_cycle_start_iteration,
                    densification_stats_skip_iterations=densification_stats_skip_iterations,
                    densify_position_grad_accum_np=densify_position_grad_accum_np,
                    densify_position_grad_denom_np=densify_position_grad_denom_np,
                    densify_position_grad_vector_accum_np=densify_position_grad_vector_accum_np,
                    rotations=rotations,
                    trainable_surfel_mask=topology_mask,
                    densification_image_space=bool(config.densification_image_space),
                    densify_image_grad_per_camera_np=photo_gradient_surfel_stats.get("clone_image_signal_per_camera"),
                    densify_position_grad_per_camera_np=clone_signal_per_camera_np,
                    densify_position_grad_per_camera_count_np=clone_signal_record_count_per_camera_np,
                    densification_downweight_normal_gradients=densification_downweight_normal_gradients,
                    densification_full_gradient_norm=config.densification_full_gradient_norm,
                )

                optimizer.zero_grad(set_to_none=True)

                helpers.zero_frozen_surfel_gradients_np(
                    trainable_surfel_mask, grad_position_np, grad_rotation_np,
                    grad_scales_np, grad_albedos_np, grad_opacities_np, grad_betas_np,
                    optimize_emitter_geometry=config.optimize_emitter_geometry,
                )

                helpers.assign_numpy_gradients_to_tensors(
                    device, positions, rotation_delta, scales, albedos, opacities, betas,
                    grad_position_np, grad_rotation_np, grad_scales_np,
                    grad_albedos_np, grad_opacities_np, grad_betas_np,
                )

                active_learning_rates = optimizers.update_optimizer_learning_rates(
                    optimizer,
                    learning_rate_schedules,
                    global_iteration,
                )
                active_material_parameters = {}
                for name, parameter in (("roughness", roughness), ("metalness", metalness)):
                    if active_learning_rates[name] > 0.0:
                        parameter.grad = torch.tensor(total_gradients[name], device=device, dtype=torch.float32)
                        parameter.grad.masked_fill_(~trainable_surfel_mask, 0.0)
                        active_material_parameters[name] = parameter
                update_emission = emission_optimizer is not None and active_learning_rates["emission"] > 0
                if update_emission:
                    emission_optimizer.param_groups[0]["lr"] = active_learning_rates["emission"]
                    emission_optimizer.zero_grad(set_to_none=True)
                    emitter_amplitudes.grad = torch.as_tensor(total_gradients["emission"], device=device)[~trainable_surfel_mask]
                    if isinstance(emission_optimizer, optimizers.MaskedAdam):
                        emitter_amplitudes.surfelMask = emitter_amplitudes.grad.ne(0).any(dim=1)
                        emitter_amplitudes.updateMask = emitter_amplitudes.surfelMask[:, None]
                    emission_optimizer.step()
                    with torch.no_grad():
                        emitter_amplitudes.clamp_(min=0)
                optimizer.step()
                with torch.no_grad():
                    for name, parameter in active_material_parameters.items():
                        minimum = renderer_settings.minimum_roughness if name == "roughness" else 0.0
                        parameter[trainable_surfel_mask] = parameter[trainable_surfel_mask].clamp(minimum, 1.0)
                density.apply_local_rotation_update_to_quaternions_inplace(
                    rotations,
                    rotation_delta,
                    trainable_surfel_mask=None if config.optimize_emitter_geometry else trainable_surfel_mask,
                )

                if needs_pre_topology_mesh:
                    helpers.verify_parameters_inplane(
                        positions, rotations, scales, albedos, opacities, betas,
                        trainable_surfel_mask=trainable_surfel_mask,
                    )
                    pre_topology_mesh_points_path = launch_meshes_before_topology_update(
                        global_iteration,
                        (positions, rotations, scales, albedos, opacities, betas, powers),
                    )

                helpers.verify_parameters_inplane(positions, rotations, scales, albedos, opacities, betas,
                                          trainable_surfel_mask=trainable_surfel_mask)
                render.apply_point_parameters(
                    renderer, positions, rotations, scales, albedos, opacities, betas, powers,
                    emitter_amplitudes=emitter_amplitudes if update_emission else None,
                    **active_material_parameters,
                )

                densification_result = None
                scale_prune_indices = []
                opacity_prune_indices = []
                indices_to_remove_list = []
                transport_prune_indices_np = np.zeros((0,), dtype=np.int64)
                prune_scale_area_points = 0
                prune_opacity_points = 0
                prune_inactive_transport_points = 0

                if should_check_prune:
                    scale_prune_indices, opacity_prune_indices, indices_to_remove_list = helpers.maybe_make_prune_indices(
                        iteration=global_iteration, config=topology_config, scales=scales, opacities=opacities,
                        trainable_surfel_mask=topology_mask, prune_after=prune_after,
                        prune_interval=prune_interval,
                    )
                    if near_frustum is not None:
                        near_frustum_indices = near_frustum.indices(positions, rotations, scales, topology_mask)
                        indices_to_remove_list.extend(near_frustum_indices.tolist())

                if should_check_inactive_prune:
                    trainable_surfel_mask_np = (
                        topology_mask.detach().cpu().numpy().astype(bool).reshape(-1))
                    transport_prune_indices_np = helpers.transport_prune_indices(
                        transport_score_during_prune_window_np, transport_camera_samples_np,
                        len(training_camera_ids), inactive_transport_min_score, trainable_surfel_mask_np,
                    )

                    if transport_prune_indices_np.size > 0:
                        indices_to_remove_list.extend(int(index) for index in transport_prune_indices_np)

                if densification_is_due:
                    densification_result = helpers.maybe_make_densification_result(
                        iteration=global_iteration, config=topology_config, positions=positions, rotations=rotations,
                        scales=scales, albedos=albedos, opacities=opacities,
                        betas=betas, powers=powers, trainable_surfel_mask=topology_mask,
                        densify_position_grad_accum_np=densify_position_grad_accum_np,
                        densify_position_grad_denom_np=densify_position_grad_denom_np,
                        densify_after=densify_after,
                        densification_interval=densification_interval, densification_verbose=densification_verbose,
                        densification_grad_abs_min=active_densification_grad_abs_min,
                        min_observations=min_observations,
                        force_densification=True,
                        densification_scene_extent=training_scene_extent,
                        scheduled_prune_indices=indices_to_remove_list, camera_sum=camera_sum,
                        generator=densification_generator,
                        roughness=roughness, metalness=metalness,
                        emitter_amplitudes=snapshot_emission() if fit_emitters else None,
                        emitter_cone_angles=emitter_cone_angles if fit_emitters else None,
                    )

                if indices_to_remove_list or densification_result is not None:
                    old_params_for_optimizer = helpers.make_named_parameter_dict(
                        positions, rotation_delta, scales, albedos, opacities, betas, powers,
                        roughness=roughness, metalness=metalness,
                    )
                    old_optimizer_for_migration = optimizer
                    old_point_count_for_migration = int(positions.shape[0])
                    keep_mask_np = np.ones(old_point_count_for_migration, dtype=bool)

                    if densification_result is not None:
                        helpers.apply_densification_source_updates_inplace(densification_result, positions, rotations, scales,
                                                                   albedos, opacities, betas, powers, )
                        mark_split_sources_as_new(
                            primitive_birth_iteration_np,
                            densification_result,
                            global_iteration,
                        )
                        helpers.verify_parameters_inplane(positions, rotations, scales, albedos, opacities, betas,
                                                  trainable_surfel_mask=trainable_surfel_mask, )
                        render.apply_point_parameters(renderer, positions, rotations, scales, albedos, opacities, betas,
                                               powers, )

                    if indices_to_remove_list:
                        scale_prune_set = set(int(i) for i in scale_prune_indices)
                        opacity_prune_set = set(int(i) for i in opacity_prune_indices)
                        indices_to_remove = np.unique(np.asarray(indices_to_remove_list, dtype=np.int64))

                        transport_prune_set = set(int(index) for index in transport_prune_indices_np)
                        removed_index_set = set(int(index) for index in indices_to_remove)
                        prune_scale_area_points = len(scale_prune_set & removed_index_set)
                        prune_opacity_points = len(opacity_prune_set & removed_index_set)
                        prune_inactive_transport_points = len(transport_prune_set & removed_index_set)
                        if config.densification_verbose:
                            print_status(
                                f"[Iter {global_iteration:04d}] Pruning {indices_to_remove.size} unique surfels | "
                                f"scale={len(scale_prune_set)}, "
                                f"near_frustum={len(near_frustum_indices)}, "
                                f"opacity={len(opacity_prune_set)} (opacity < {config.min_surfel_opacity:g}), "
                                f"inactive_transport={len(transport_prune_set)} "
                                f"(mean camera-pass score < {inactive_transport_min_score:g})"
                            )

                        keep_mask_np[indices_to_remove] = False
                        render.remove_points(renderer, indices_to_remove)
                        densify_position_grad_accum_np = densify_position_grad_accum_np[keep_mask_np]
                        densify_position_grad_denom_np = densify_position_grad_denom_np[keep_mask_np]
                        densify_position_grad_vector_accum_np = densify_position_grad_vector_accum_np[keep_mask_np]
                        transport_score_during_prune_window_np = transport_score_during_prune_window_np[keep_mask_np]
                        transport_camera_samples_np = (transport_camera_samples_np[keep_mask_np])
                        densification_origin_np = densification_origin_np[keep_mask_np]
                        primitive_birth_iteration_np = primitive_birth_iteration_np[keep_mask_np]
                    source_index_for_new_np = None

                    if densification_result is not None:
                        new_block = densification_result.get("new", None)
                        if new_block is not None:
                            n_new = int(new_block["position"].shape[0])
                            render.add_new_points(renderer, densification_result)

                            source_index_for_new_np = np.asarray(
                                densification_result.get("source_index", np.zeros((0,), dtype=np.int64)),
                                dtype=np.int64,
                            ).reshape(-1)

                            if source_index_for_new_np.shape[0] != n_new:
                                source_index_for_new_np = None

                            densify_position_grad_accum_np = np.concatenate(
                                [densify_position_grad_accum_np, np.zeros((n_new, 1), dtype=np.float32)], axis=0)
                            densify_position_grad_denom_np = np.concatenate(
                                [densify_position_grad_denom_np, np.zeros((n_new, 1), dtype=np.float32)], axis=0)
                            densify_position_grad_vector_accum_np = np.concatenate(
                                [densify_position_grad_vector_accum_np, np.zeros((n_new, 3), dtype=np.float32)], axis=0)
                            # New surfels have not had a complete camera cycle yet.
                            transport_score_during_prune_window_np = np.concatenate(
                                [transport_score_during_prune_window_np,
                                 np.zeros((n_new,), dtype=np.float64)], axis=0)
                            transport_camera_samples_np = np.concatenate(
                                [transport_camera_samples_np, np.zeros((n_new,), dtype=np.uint32), ], axis=0, )
                            densification_origin_np = np.concatenate(
                                [
                                    densification_origin_np,
                                    make_new_densification_origin_np(densification_result, n_new),
                                ],
                                axis=0,
                            )
                            primitive_birth_iteration_np = np.concatenate(
                                [
                                    primitive_birth_iteration_np,
                                    np.full(
                                        (n_new,),
                                        global_iteration,
                                        dtype=np.uint32,
                                    ),
                                ],
                                axis=0,
                            )

                    if fit_emitters:
                        remap_emitters(keep_mask_np, source_index_for_new_np)
                    positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
                        helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
                    )
                    rotation_delta = torch.nn.Parameter(
                        torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32))

                    if densify_position_grad_accum_np.shape[0] != positions.shape[0]:
                        raise RuntimeError(
                            "Densification scalar accumulator length mismatch after topology change: "
                            f"{densify_position_grad_accum_np.shape[0]} vs {positions.shape[0]}"
                        )

                    if densify_position_grad_vector_accum_np.shape[0] != positions.shape[0]:
                        raise RuntimeError(
                            "Densification vector accumulator length mismatch after topology change: "
                            f"{densify_position_grad_vector_accum_np.shape[0]} vs {positions.shape[0]}"
                        )


                    if densification_origin_np.shape[0] != positions.shape[0]:
                        raise RuntimeError(
                            "Densification origin length mismatch after topology change: "
                            f"{densification_origin_np.shape[0]} vs {positions.shape[0]}"
                        )
                    if primitive_birth_iteration_np.shape[0] != positions.shape[0]:
                        raise RuntimeError(
                            "Primitive birth-iteration length mismatch after topology change: "
                            f"{primitive_birth_iteration_np.shape[0]} vs {positions.shape[0]}"
                        )

                    trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
                    helpers.verify_parameters_inplane(positions, rotations, scales, albedos, opacities, betas,
                                              trainable_surfel_mask=trainable_surfel_mask, )

                    render.apply_point_parameters(renderer, positions, rotations, scales, albedos, opacities, betas, powers, )

                    new_params_for_optimizer = helpers.make_named_parameter_dict(
                        positions, rotation_delta, scales, albedos, opacities, betas, powers,
                        roughness=roughness, metalness=metalness,
                    )
                    if camera_sum is not None:
                        new_count = len(positions) - int(keep_mask_np.sum())
                        camera_sum = helpers.remap_densification_camera_sums(camera_sum, keep_mask_np, new_count)
                    optimizer = helpers.rebuild_optimizer_preserving_state(
                        config=config, old_optimizer=old_optimizer_for_migration,
                        old_params=old_params_for_optimizer, new_params=new_params_for_optimizer,
                        keep_mask_np=keep_mask_np, source_index_for_new_np=source_index_for_new_np,
                        copy_source_state_to_new=False,
                    )

                    active_learning_rates = optimizers.update_optimizer_learning_rates(
                        optimizer,
                        learning_rate_schedules,
                        global_iteration,
                    )
                    trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
                    frozen_surfel_count = int((~trainable_surfel_mask).sum().item())

                if should_check_prune:
                    transport_score_during_prune_window_np.fill(0)
                    transport_camera_samples_np.fill(0)
                if camera_cycle_complete:
                    visited_training_camera_ids_this_cycle.clear()

                if should_save_point_cloud:
                    (
                        snapshot_densification_position_signal_np,
                        snapshot_densification_position_sample_count_np,
                        snapshot_densification_position_threshold,
                    ) = helpers.position_densification_snapshot_statistics(
                        densify_position_grad_accum_np=densify_position_grad_accum_np,
                        densify_position_grad_denom_np=densify_position_grad_denom_np,
                        trainable_surfel_mask=trainable_surfel_mask,
                        densification_grad_abs_min=active_densification_grad_abs_min,
                        min_observations=min_observations,
                    )

                last_bvh_rebuild = update_bvh_at_densification(
                    renderer, config, global_iteration, last_bvh_rebuild, densification_is_due,
                    bool(indices_to_remove_list) or densification_result is not None,
                )
                if densification_is_due:
                    if camera_sum is not None:
                        camera_sum.fill(0.0)
                    densify_position_grad_accum_np[:] = 0.0
                    densify_position_grad_denom_np[:] = 0.0
                    densify_position_grad_vector_accum_np[:] = 0.0
                    densification_cycle_start_iteration = global_iteration
                    density_window_steps = 0
                    densification_cycle_interval = densification_interval
                    densification_stats_skip_iterations = densification_stats_skip_for_interval(
                        config=config,
                        densification_interval=densification_cycle_interval,
                    )
                    next_densification_iteration = next_densification_iteration_after(
                        current_iteration=global_iteration,
                        densify_after=densify_after,
                        densification_interval=densification_interval,
                        stop_after_iteration=topology_stop_after_iteration,
                    )

                save_image_snapshots_if_due(global_iteration, iteration == 1, forward_out)

                if should_save_point_cloud:
                    saved_points_path = helpers.save_iteration_point_cloud_snapshot(
                        config.output_dir,
                        global_iteration,
                        positions,
                        rotations,
                        scales,
                        albedos,
                        opacities,
                        betas,
                        powers,
                        densification_origins=densification_origin_np,
                        primitive_ages=primitive_ages_from_birth_iterations(
                            primitive_birth_iteration_np, global_iteration,
                        ),
                        densification_position_signals=
                            snapshot_densification_position_signal_np,
                        densification_position_sample_counts=
                            snapshot_densification_position_sample_count_np,
                        densification_position_threshold=
                            snapshot_densification_position_threshold,
                        surfel_groups=surfel_groups,
                        emitter_amplitudes=snapshot_emission(), emitter_cone_angles=emitter_cone_angles,
                        roughness=roughness, metalness=metalness,
                    )
                    if save_checkpoint_mesh:
                        mesh_checkpoint_worker.submit(global_iteration, saved_points_path, export_gltf=True)


                num_points = positions.shape[0]
                iteration_end = time.perf_counter()
                iteration_time = iteration_end - iteration_start
                total_time = iteration_end - total_start_time
                densification_clone_points = (
                    int(densification_result.get("clone_count", 0))
                    if densification_result is not None
                    else 0
                )
                densification_split_points = (
                    int(densification_result.get("split_count", 0))
                    if densification_result is not None
                    else 0
                )
                densification_position_split_points = (
                    int(densification_result.get("position_split_count", 0))
                    if densification_result is not None
                    else 0
                )
                densification_new_points = densification_clone_points + densification_split_points
                densification_clone_points_total += densification_clone_points
                densification_split_points_total += densification_split_points
                densification_position_split_points_total += densification_position_split_points
                (
                    densification_clone_points_active,
                    densification_split_points_active,
                    densification_position_split_points_active,
                ) = active_densification_origin_counts(densification_origin_np)

                metrics_writer.writerow(
                    [
                        global_iteration,
                        active_camera_name,
                        len(active_training_camera_ids),
                        averaged_loss_state["loss_metric_camera_count"],
                        averaged_loss_state["loss_metric_expected_camera_count"],
                        averaged_loss_state["loss_metric_is_complete"],
                        averaged_loss_state["total_rgb_loss_value"],
                        averaged_loss_state["total_rgb_l2_loss_value"],
                        averaged_loss_state["total_alpha_loss_weighted"],
                        averaged_loss_state["total_depth_distortion_loss_raw"],
                        averaged_loss_state["total_depth_distortion_loss_weighted"],
                        averaged_loss_state["total_normal_loss_raw"],
                        averaged_loss_state["total_normal_loss_weighted"],
                        averaged_loss_state["total_intra_slab_depth_loss_raw"],
                        averaged_loss_state["total_intra_slab_depth_loss_weighted"],
                        averaged_loss_state["total_loss_value"],
                        num_points,
                        densification_new_points,
                        densification_clone_points,
                        densification_split_points,
                        densification_position_split_points,
                        densification_clone_points_total,
                        densification_split_points_total,
                        densification_position_split_points_total,
                        densification_clone_points_active,
                        densification_split_points_active,
                        densification_position_split_points_active,
                        prune_scale_area_points,
                        prune_opacity_points,
                        prune_inactive_transport_points,
                        len(near_frustum_indices),
                        iteration_time,
                        total_time,
                        grad_position_renderer_norm,
                        grad_position_renderer_max,
                        grad_position_surface_regularizer_norm,
                        grad_position_surface_regularizer_max,
                        grad_position_total_norm,
                        grad_position_total_max,
                        grad_opacity_total_norm,
                        grad_opacity_total_max,
                    ]
                )

                flush_training_logs(csv_file, mls_file, iteration, flush_every, config.iterations)
                if viewer_session:
                    if should_save_point_cloud:
                        viewer_session.state["saved_iteration"] = global_iteration
                    publish_viewer_state(global_iteration, averaged_loss_state, num_points, iteration_time)

                log_interval = int(config.log_interval)
                if (
                        iteration == 1
                        or iteration == config.iterations
                        or (log_interval > 0 and iteration % log_interval == 0)
                ):
                    hotkey = helpers.poll_hotkey()
                    if hotkey == "s":
                        refresh_current_densification_snapshot(active_densification_grad_abs_min)
                        manual_points_path = helpers.save_manual_snapshot(
                            renderer,
                            config.output_dir,
                            global_iteration,
                            positions,
                            rotations,
                            scales,
                            albedos,
                            opacities,
                            betas,
                            powers,
                            training_camera_ids,
                            save_rgb=config.save_snapshot_rgb,
                            save_rgb_denoised=config.save_snapshot_rgb_denoised,
                            target_images=target_images,
                            densification_origins=densification_origin_np,
                            primitive_ages=primitive_ages_from_birth_iterations(
                                primitive_birth_iteration_np, global_iteration,
                            ),
                            densification_position_signals=
                                snapshot_densification_position_signal_np,
                            densification_position_sample_counts=
                                snapshot_densification_position_sample_count_np,
                            densification_position_threshold=
                                snapshot_densification_position_threshold,
                            surfel_groups=surfel_groups,
                            emitter_amplitudes=snapshot_emission(), emitter_cone_angles=emitter_cone_angles,
                            roughness=roughness, metalness=metalness,
                        )
                        if not save_checkpoint_mesh:
                            mesh_checkpoint_worker.submit(
                                global_iteration,
                                pre_topology_mesh_points_path or manual_points_path,
                                export_gltf=True,
                            )
                    elif hotkey == "g":
                        helpers.save_gradients_snapshot(config.output_dir, global_iteration, grad_position_np, grad_rotation_np,
                                                grad_scales_np, grad_albedos_np, grad_opacities_np,
                                                grad_betas_np)

                    progress_bar.set_postfix(
                        make_training_progress_postfix(
                            averaged_loss_state,
                            geometry_metrics.latest_row if geometry_metrics is not None else None,
                        ),
                        refresh=False,
                    )

        except KeyboardInterrupt:
            progress_bar.close()
            elapsed = time.perf_counter() - total_start_time
            stopped_global_iteration = resume_iteration_offset + int(iteration)
            print_status(
                f"\nCtrl+C detected at iteration {stopped_global_iteration:04d}. "
                f"Total elapsed time: {elapsed:.1f} s. "
                "Stopping optimization loop and saving current result..."
            )
        except BaseException:
            mesh_checkpoint_worker.cancel_pending()
            raise
        finally:
            progress_bar.close()

    if viewer_session:
        viewer_session.finalizing()
    if use_device_training_step:
        renderer.sync_point_parameters_from_gpu()
        positions, rotations, scales, albedos, opacities, betas, powers, roughness, metalness = (
            helpers.refetch_parameters_as_torch(renderer, device, include_material=True)
        )
        rotation_delta = torch.nn.Parameter(torch.zeros((positions.shape[0], 3), device=device, dtype=torch.float32))
        trainable_surfel_mask = helpers.make_trainable_surfel_mask_from_powers(powers)
    else:
        render.apply_point_parameters(renderer, positions, rotations, scales, albedos, opacities, betas, powers)
    final_rgb_loss = 0.0
    final_depth_distortion_loss_raw = 0.0
    final_depth_distortion_loss_weighted = 0.0
    final_normal_loss_raw = 0.0
    final_normal_loss_weighted = 0.0
    final_intra_slab_depth_loss_raw = 0.0
    final_intra_slab_depth_loss_weighted = 0.0
    final_alpha_loss = 0.0
    final_alpha_loss_weight = helpers.scheduled_regularizer_weight(
        config.alpha_loss_weight,
        iteration=final_global_iteration,
        start_iteration=config.alpha_loss_start_iteration,
    )
    final_total_loss = 0.0

    final_depth_distortion_weight = helpers.scheduled_regularizer_weight(
        depth_distortion_base_weight,
        iteration=resume_iteration_offset + int(iteration),
        start_iteration=depth_distortion_start_iteration,
    )

    final_normal_consistency_weight = helpers.scheduled_regularizer_weight(
        normal_consistency_weight,
        iteration=resume_iteration_offset + int(iteration),
        start_iteration=normal_consistency_start_iteration,
    )

    renders_dir = helpers.renders_output_dir(config.output_dir)
    for camera_name in training_camera_ids:
        final_images = renderer.render_forward(camera_name)
        final_alpha_loss += helpers.current_alpha_loss(
            renderer, camera_name, final_alpha_loss_weight, config.alpha_loss_absolute)
        img_linear_np = render.get_forward_linear_rgb(final_images, camera_name)
        tgt_np = target_images[camera_name]
        denoised_rgb = pale.denoise_training_rgb(img_linear_np) if renderer_settings.denoise_forward else None
        rgb_loss_cam = losses.compute_l2_loss(
            denoised_rgb if denoised_rgb is not None else img_linear_np,
            tgt_np[..., :3],
            rgb_asinh_scale,
            rgb_target_scale=rgb_target_scale,
            rgb_huber_delta=rgb_huber_delta,
            rgb_relative_anchor=rgb_relative_anchor,
            rgb_relative_floor=rgb_relative_floor,
            rgb_relative_huber_tail=rgb_relative_huber_tail,
            rgb_weights=rgb_weights.get(camera_name),
        )
        final_rgb_loss += rgb_loss_cam
        final_total_loss += rgb_loss_cam
        helpers.save_rgb_snapshots(
            renders_dir, "final", camera_name, final_images, tgt_np,
            save_rgb=config.save_snapshot_rgb, save_rgb_denoised=config.save_snapshot_rgb_denoised,
            save_linear_raw=config.save_snapshot_linear_raw, denoised_rgb=denoised_rgb,
        )

        if use_depth_distortion:
            dist_np = render.get_forward_depth_distortion(final_images, camera_name)
            dist_loss_cam_raw = float(dist_np.mean())
            dist_loss_cam_weighted = final_depth_distortion_weight * dist_loss_cam_raw
            final_depth_distortion_loss_raw += dist_loss_cam_raw
            final_depth_distortion_loss_weighted += dist_loss_cam_weighted
            final_total_loss += dist_loss_cam_weighted
            helpers.save_depth_distortion_snapshot(renders_dir / f"depth_distortion_final_{camera_name}.png", dist_np,
                                           quantile=0.99, save_npy=False)

        if use_normal_consistency:
            median_depth = render.get_forward_median_depth(final_images, camera_name)
            visible_normal = render.get_forward_visible_normal(final_images, camera_name)
            normal_from_depth = render.get_forward_normal_from_depth(final_images, camera_name)
            normal_loss_cam_raw, _, _ = helpers.compute_normal_consistency_loss_and_adjoints(
                visible_normal, normal_from_depth, 1.0, final_images[camera_name]["world_to_camera_rotation"],
                normal_consistency_mode=config.normal_consistency_mode,
            )
            normal_loss_cam_weighted = final_normal_consistency_weight * normal_loss_cam_raw

            final_normal_loss_raw += normal_loss_cam_raw
            final_normal_loss_weighted += normal_loss_cam_weighted
            final_total_loss += normal_loss_cam_weighted

            helpers.save_median_depth_snapshot(renders_dir / f"median_depth_final_{camera_name}.png", median_depth,
                                       save_npy=False)
            helpers.save_normal_map_snapshot(renders_dir / f"visible_normal_final_{camera_name}.png", visible_normal,
                                     save_npy=False)
            helpers.save_normal_map_snapshot(renders_dir / f"normal_from_depth_final_{camera_name}.png",
                                     normal_from_depth, save_npy=False)


        if use_intra_slab_depth:
            intra_slab_depth_map = render.get_forward_intra_slab_depth(final_images, camera_name)
            intra_slab_active_count = max(
                1,
                int(render.get_forward_intra_slab_depth_active_slab_count(
                    final_images,
                    camera_name,
                ).sum(dtype=np.uint64)),
            )
            intra_slab_depth_cam_raw = float(
                intra_slab_depth_map.sum() / intra_slab_active_count
            )
            intra_slab_depth_cam_weighted = (
                intra_slab_depth_weight * intra_slab_depth_cam_raw
            )
            final_intra_slab_depth_loss_raw += intra_slab_depth_cam_raw
            final_intra_slab_depth_loss_weighted += intra_slab_depth_cam_weighted
            final_total_loss += intra_slab_depth_cam_weighted

    final_total_loss += final_alpha_loss
    helpers.print_loss_summary("Initial", *initial_loss_tuple)
    helpers.print_loss_summary(
        "Final",
        final_rgb_loss,
        final_depth_distortion_loss_raw,
        final_depth_distortion_loss_weighted,
        final_normal_loss_raw,
        final_normal_loss_weighted,
        final_intra_slab_depth_loss_raw,
        final_intra_slab_depth_loss_weighted,
        final_total_loss,
        final_alpha_loss,
    )
    refresh_current_densification_snapshot(helpers.scheduled_densification_grad_abs_min(
        initial_threshold=densification_grad_abs_min,
        final_threshold=densification_grad_abs_min_final,
        iteration=resume_iteration_offset + int(iteration),
        start_iteration=densification_grad_abs_min_decay_start_iteration,
        end_iteration=densification_grad_abs_min_decay_end_iteration,
    ))
    ply_path = config.output_dir / "points_final.ply"
    io_utils.save_gaussians_to_ply(ply_path, positions, rotations, scales, albedos, opacities, betas, powers,
                          densification_origins=densification_origin_np,
                          primitive_ages=primitive_ages_from_birth_iterations(
                              primitive_birth_iteration_np,
                              resume_iteration_offset + int(iteration),
                          ),
                          densification_position_signals=
                              snapshot_densification_position_signal_np,
                          densification_position_sample_counts=
                              snapshot_densification_position_sample_count_np,
                          densification_position_threshold=snapshot_densification_position_threshold,
                          surfel_groups=surfel_groups,
                          emitter_amplitudes=snapshot_emission(), emitter_cone_angles=emitter_cone_angles,
                          roughness=roughness, metalness=metalness)

    if viewer_session:
        completed_step = resume_iteration_offset + int(iteration)
        viewer_session.state["saved_iteration"] = completed_step
        publish_viewer_state(completed_step, {"total_loss_value": final_total_loss,
                                              "total_rgb_loss_value": final_rgb_loss},
                             int(positions.shape[0]), 0.0, force=True)

    if config.save_final_mesh and final_mesh_future is None:
        # A Ctrl+C save has no pre-topology job. Keep its GPU waits on the worker too.
        final_mesh_future = mesh_checkpoint_worker.submit_final(ply_path)
    if final_mesh_future is not None and not final_mesh_future.done():
        print_status(
            "[Final] Waiting for mesh extraction and textured GLB export to finish. "
            "This can take a few minutes; progress log: "
            f"{config.output_dir / 'mesh' / 'extraction.log'}",
            flush=True,
        )
    mesh_checkpoint_worker.wait()

    print_status(f"Final parameters written to PLY: {ply_path}")
    final_mesh_path = None
    # The worker reports any background extraction failure during wait().
    if final_mesh_future is not None and final_mesh_future.exception() is None:
        final_mesh_path = final_mesh_future.result()

    completed_global_iteration = resume_iteration_offset + int(iteration)
    log_geometry_checkpoint(
        geometry_metrics,
        config,
        final_mesh_path,
        completed_global_iteration,
    )

    print_status("\nOptimization completed.")
    print_status(f"Outputs saved in: {config.output_dir.resolve()}")
    print_status(f"Total optimization wall time: {time.perf_counter() - total_start_time:.1f} s")
