"""Geometry shared by emitter triangulation and calibrated capture."""

import numpy as np


def axis_center(cameras: np.ndarray) -> np.ndarray:
    """Find the least-squares intersection of forward rays given as (origin, direction) pairs."""
    if len(cameras) < 2:
        raise ValueError("Need at least two training views")
    o, d = cameras.transpose(1, 0, 2)
    lengths = np.linalg.norm(d, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Zero camera direction")
    d = d / lengths[:, None]
    p = np.eye(3) - d[:, :, None] * d[:, None, :]
    if np.linalg.cond(p.sum(axis=0)) > 1e6:
        raise ValueError("Optical axes do not determine a stable center")
    center = np.linalg.solve(p.sum(axis=0), np.einsum("ijk,ik->j", p, o))
    if np.any(np.sum((center - o) * d, axis=1) <= 0):
        raise ValueError("Capture does not face a common viewing region")
    return center
