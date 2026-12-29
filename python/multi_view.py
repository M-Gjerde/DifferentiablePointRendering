"""PGSR neighbor selection and geometric consistency scheduling."""
from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from config import OptimizationConfig


LOG_COLUMNS = (
    "iteration", "source", "neighbor", "multi_view_valid_count", "multi_view_geo_raw",
    "multi_view_geo_loss", "multi_view_geo_weight", "learning_rate_position",
)


def training_neighbors(config: OptimizationConfig, training_ids: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Keep the closest eligible training cameras, breaking distance ties by angle."""
    if not config.multi_view_geo_weight:
        return {}
    from extract_mesh import load_scene_xml_cameras

    cameras = load_scene_xml_cameras(Path(config.scene_xml))
    if len(training_ids) < 2:
        raise ValueError("Multi-view geometry requires at least two training cameras")
    # Match the float32 camera poses used for PGSR's distance sort.
    poses = np.linalg.inv(np.stack([cameras[name].world_to_camera for name in training_ids])).astype(np.float32)
    centers = poses[:, :3, 3]
    forwards = poses[:, :3, 2]
    neighbors = {}
    for i, name in enumerate(training_ids):
        distance = np.linalg.norm(centers - centers[i], axis=1)
        angle = np.degrees(np.arccos(np.clip(forwards @ forwards[i], -1, 1)))
        eligible = ((angle < config.multi_view_max_angle)
                    & (distance > config.multi_view_min_dis) & (distance < config.multi_view_max_dis))
        order = np.lexsort((angle, distance))
        neighbors[name] = tuple(training_ids[j] for j in order[eligible[order]][:config.multi_view_num])
    if not any(neighbors.values()):
        raise ValueError("No training camera pairs satisfy the multi-view angle and distance limits")
    return neighbors


def step_options(config: OptimizationConfig, neighbors: dict[str, tuple[str, ...]], source: str,
                 iteration: int, normal_weight: float) -> dict[str, str | float]:
    if not config.multi_view_geo_weight or iteration < config.multi_view_geo_start_iteration:
        return {}
    if not normal_weight > 0 or config.normal_consistency_mode != "pgsr_plane":
        raise ValueError("Multi-view geometry requires active pgsr_plane normal consistency")
    if not neighbors[source]:
        return {}
    # Avoid consuming the source-view or densification RNG. Resumes use the same pair.
    rng = random.Random(f"{config.camera_sampling_seed}:{iteration}")
    return {
        "multi_view_neighbor": rng.choice(neighbors[source]),
        "multi_view_geo_weight": config.multi_view_geo_weight,
        "multi_view_pixel_noise_th": config.multi_view_pixel_noise_th,
    }


def log_step(writer, iteration: int, source: str, options: dict, result: dict) -> float:
    """Log the paired step and return its already weighted contribution to the objective."""
    if "multi_view_geo_loss" not in result:
        raise RuntimeError("Missing multi-view geometric loss. Rebuild the pale module with multi-view support.")
    weighted = result["multi_view_geo_loss"]
    writer.writerow((iteration, source, options["multi_view_neighbor"], result["multi_view_valid_count"],
                     result["multi_view_geo_raw"], weighted, options["multi_view_geo_weight"],
                     options["learning_rate_position"]))
    return weighted
