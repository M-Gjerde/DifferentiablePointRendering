"""Hard pruning in the calibrated empty space in front of training cameras."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.distance import cdist

from config import validate_near_frustum_threshold
from density_control import quaternion_to_tangent_frame_torch


def _intersects_disk(gap: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Does the open unit disk overlap the interior of all the half-spaces?

    In surfel coordinates each plane requires gap + axes @ (u, v) > 0.
    If the origin is outside and an overlap exists, a segment from the origin
    to an interior point must enter through a violated plane. Clip each such
    plane's chord against the other planes. Independent plane tests alone
    can falsely remove ellipses which miss a corner of the frustum.
    """
    radius = np.linalg.norm(axes, axis=2)
    possible = (gap + radius > 0).all(axis=1)
    hit = (gap > 0).all(axis=1)
    for i in range(gap.shape[1]):
        rows = np.flatnonzero(possible & ~hit & (gap[:, i] <= 0))
        if not rows.size:
            continue
        normal = axes[rows, i] / radius[rows, i, None]
        distance = -gap[rows, i] / radius[rows, i]
        foot = normal * distance[:, None]
        tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
        half_length = np.sqrt(np.maximum(0., 1. - distance**2))
        # A point on the chord is foot + t * tangent, |t| < half_length.
        intercept = gap[rows] + np.einsum("ijk,ik->ij", axes[rows], foot)
        slope = np.einsum("ijk,ik->ij", axes[rows], tangent)
        intercept[:, i], slope[:, i] = 1., 0.
        crossing = np.divide(-intercept, slope, out=np.zeros_like(slope), where=slope != 0)
        low = np.maximum(-half_length, np.where(slope > 0, crossing, -np.inf).max(axis=1))
        high = np.minimum(half_length, np.where(slope < 0, crossing, np.inf).min(axis=1))
        hit[rows] = (low < high) & ((slope != 0) | (intercept > 0)).all(axis=1)
    return hit


@dataclass(frozen=True)
class NearFrustumPruner:
    origins: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    radii: np.ndarray

    @classmethod
    def from_scene(cls, scene_xml: Path, training_ids: Sequence[str],
                   threshold: float | None = None) -> NearFrustumPruner:
        """Build the open interval 0 < camera z < threshold inside each training frustum."""
        from extract_mesh import get_named_float, get_named_integer, lookat_to_opencv_world_to_camera, parse_vector3

        validate_near_frustum_threshold(threshold)
        sensors = {s.get("id"): s for s in ET.parse(scene_xml).findall("sensor")}
        origins, normals, offsets, radii = [], [], [], []
        for name in training_ids:
            sensor = sensors[name]
            depth = threshold
            if depth is None:
                clip = sensor.find("float[@name='near_clip']")
                if clip is None:
                    continue  # No calibrated clearance for this view.
                depth = float(clip.attrib["value"])
                if not np.isfinite(depth) or depth < 0:
                    raise ValueError(f"Invalid near_clip for training camera {name}")
            if depth == 0:
                continue
            pose = sensor.find("transform[@name='to_world']/lookat")
            origin, target, up = (parse_vector3(pose.attrib[k]) for k in ("origin", "target", "up"))
            rotation = lookat_to_opencv_world_to_camera(origin, target, up)[:3, :3]
            # Local coordinates are right, down, forward. Film edges are half
            # a pixel outside the integer sample centers of the pinhole camera.
            if sensor.get("type") == "orthographic":
                keys = ("left", "right", "bottom", "top")
                if any(sensor.find(f"float[@name='{k}']") is not None for k in keys):
                    left, right, bottom, top = (get_named_float(sensor, k) for k in keys)
                else:
                    left, right, bottom, top = -1., 1., -1., 1.
                sides = np.array([-left, right, top, -bottom])
                slope, bias, reach = np.zeros(4), sides, sides
            else:
                film = sensor.find("film")
                w, h = (get_named_integer(film, k) for k in ("width", "height"))
                fx, fy, cx, cy = (get_named_float(sensor, k) for k in ("fx", "fy", "cx", "cy"))
                if min(fx, fy, w, h) <= 0:
                    raise ValueError(f"Invalid intrinsics for training camera {name}")
                slope = np.array([(cx + .5) / fx, (w - .5 - cx) / fx, (cy + .5) / fy, (h - .5 - cy) / fy])
                bias, reach = np.zeros(4), depth * slope
            planes = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.],
                               [0., 0., 1.], [0., 0., -1.]])
            planes[:4, 2] = slope
            origins.append(origin)
            normals.append(planes @ rotation)
            offsets.append([*bias, 0., depth])
            radii.append(np.linalg.norm([max(abs(reach[:2])), max(abs(reach[2:])), depth]))
        return cls(np.asarray(origins), np.asarray(normals), np.asarray(offsets), np.asarray(radii))

    @torch.no_grad()
    def indices(self, positions: torch.Tensor, rotations: torch.Tensor, scales: torch.Tensor,
                trainable: torch.Tensor) -> np.ndarray:
        """Return unique original indices, excluding lights and other fixed geometry."""
        if not len(self.origins):
            return np.empty(0, dtype=np.int64)
        centers = positions.detach().cpu().numpy()
        extent = scales.detach().cpu().numpy().max(axis=1)
        eligible = trainable.detach().cpu().numpy().reshape(-1)
        remove = np.zeros(len(centers), dtype=bool)
        # Bound the temporary distance table independently of scene size.
        block = max(1, 1_000_000 // len(self.origins))
        for start in range(0, len(centers), block):
            sl = slice(start, start + block)
            dist = cdist(centers[sl], self.origins, metric="sqeuclidean")
            pairs = dist < (extent[sl, None] + self.radii)**2
            rows, cams = np.nonzero(pairs & eligible[sl, None])
            if not rows.size:
                continue
            rows += start
            ids, inverse = np.unique(rows, return_inverse=True)
            idx = torch.as_tensor(ids, device=rotations.device)
            u, v, _ = quaternion_to_tangent_frame_torch(rotations[idx].double())
            basis = (torch.stack((u, v), dim=2) * scales[idx, None, :]).cpu().numpy()
            delta = centers[rows] - self.origins[cams]
            plane = self.normals[cams]
            gap = np.einsum("ijk,ik->ij", plane, delta) + self.offsets[cams]
            hit = _intersects_disk(gap, plane @ basis[inverse])
            remove[rows[hit]] = True
        return np.flatnonzero(remove)
