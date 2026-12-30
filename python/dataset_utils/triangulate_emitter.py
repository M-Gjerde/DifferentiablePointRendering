#!/usr/bin/env python3
"""Reconstruct one emitter as a world-space PLY mesh from scene.xml and masks/<camera>.png."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkMarchingCubes
from vtkmodules.vtkIOPLY import vtkPLYWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_utils.camera_geometry import axis_center
from dataset_utils.emitter_masks import DEFAULT_DATASET
from extract_mesh import load_scene_xml_cameras


@dataclass
class View:
    mask: np.ndarray
    projection: np.ndarray
    centroid: np.ndarray
    ray: np.ndarray
    span: float


def silhouette_view(camera, mask: np.ndarray) -> View:
    """Project one isolated emitter, which may have disconnected bright regions."""
    y, x = np.nonzero(mask)
    if not len(x) or mask.shape != (camera.height, camera.width):
        raise ValueError(f"Expected a nonempty camera-sized mask for {camera.name}")
    if camera.fx <= 0 or camera.fy <= 0:
        raise ValueError(f"Invalid focal length for {camera.name}")
    span = max((np.ptp(x) + 1) / camera.fx, (np.ptp(y) + 1) / camera.fy)

    # In scene.xml the top-left pixel center is (0.5, 0.5).
    uv = np.array([x.mean(), y.mean()]) + 0.5
    rotation = camera.world_to_camera[:3, :3]
    origin = -rotation.T @ camera.world_to_camera[:3, 3]
    direction = rotation.T @ [(uv[0] - camera.cx) / camera.fx,
                              (uv[1] - camera.cy) / camera.fy, 1.0]
    projection = camera.intrinsic().intrinsic_matrix @ camera.world_to_camera[:3]
    return View(mask.astype(bool, copy=False), projection, uv, np.stack([origin, direction]), span)


def load_views(dataset: Path) -> list[View]:
    cameras = load_scene_xml_cameras(dataset / "scene.xml")
    views = []
    for camera in cameras.values():
        path = dataset / "masks" / f"{camera.name}.png"
        if not path.is_file():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (camera.height, camera.width):
            raise ValueError(f"Expected a {camera.width} x {camera.height} mask at {path}")

        # A fully occluded view provides no silhouette. Ignore isolated highlights
        # by using the largest foreground component for this single emitter.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count == 1:
            continue
        main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        views.append(silhouette_view(camera, labels == main))

    print(f"Using {len(views)} nonempty masks from {len(cameras)} cameras")
    if len(views) < 2:
        raise ValueError(f"Need at least two nonempty camera masks in {dataset / 'masks'}")
    return views


def triangulate(views: list[View]) -> tuple[np.ndarray, float]:
    """Intersect centroid rays, then reduce the influence of partially occluded views."""
    initial = axis_center(np.stack([v.ray for v in views]))
    projections = np.stack([v.projection for v in views])
    centroids = np.stack([v.centroid for v in views])

    def residuals(point):
        uvz = projections @ np.append(point, 1.0)
        return (uvz[:, :2] / uvz[:, 2:] - centroids).ravel()

    fit = least_squares(residuals, initial, loss="soft_l1", f_scale=2.0)
    depths = projections[:, 2] @ np.append(fit.x, 1.0)
    if not fit.success or np.any(depths <= 0):
        raise ValueError("Could not triangulate a common emitter in front of the cameras")
    errors = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    print(f"Triangulated center {fit.x}, median reprojection error {np.median(errors):.2f} px")

    # Estimate a world-space diameter at the fitted depth and leave room for
    # foreshortening and shifts between the visible and true centers.
    diameter = np.median(depths * [v.span for v in views])
    return fit.x, 2.0 * diameter


def carve(views: list[View], first: np.ndarray, step: float, resolution: int,
          min_support: float) -> np.ndarray:
    """Vote on voxel centers one XY slice at a time, keeping memory bounded."""
    axis = np.arange(resolution) * step
    x, y = np.meshgrid(first[0] + axis, first[1] + axis)
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size), np.ones(x.size)])
    occupied = np.empty((resolution,) * 3, dtype=np.uint8)
    for k, z in enumerate(first[2] + axis):
        points[2] = z
        hits = np.zeros(x.size, dtype=np.int32)
        visible = np.zeros_like(hits)
        for view in views:
            u, v, depth = view.projection @ points
            with np.errstate(divide="ignore", invalid="ignore"):
                u /= depth
                v /= depth
            h, w = view.mask.shape
            valid = (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            visible += valid
            hits[valid] += view.mask[v[valid].astype(int), u[valid].astype(int)]
        keep = (hits >= 2) & (hits >= min_support * visible)
        occupied[k] = keep.reshape(x.shape)

    labels, count = ndimage.label(occupied)
    if not count:
        raise ValueError("Empty visual hull. Check the masks or lower --min-support")
    if count > 1:
        largest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
        occupied = (labels == largest).astype(np.uint8)
    if any(occupied.take([0, -1], axis=i).any() for i in range(3)):
        raise ValueError("The visual hull touches the grid boundary. Increase --grid-size")
    return occupied


def save_mesh(occupied: np.ndarray, first: np.ndarray, step: float, output: Path) -> None:
    # C-order [z, y, x] has X varying fastest, as expected by VTK.
    volume = vtkImageData()
    volume.SetDimensions(*occupied.shape[::-1])
    volume.SetOrigin(*first)
    volume.SetSpacing(step, step, step)
    volume.GetPointData().SetScalars(numpy_to_vtk(occupied.ravel()))
    surface = vtkMarchingCubes()
    surface.SetInputData(volume)
    surface.SetValue(0, 0.5)
    surface.Update()
    mesh = surface.GetOutput()
    if not mesh.GetNumberOfPolys():
        raise ValueError("Marching Cubes produced no triangles")

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = vtkPLYWriter()
    writer.SetFileName(str(output))
    writer.SetInputData(mesh)
    writer.SetFileTypeToBinary()
    if not writer.Write() or writer.GetErrorCode():
        raise OSError(f"Could not write {output}")
    print(f"Saved {mesh.GetNumberOfPoints()} vertices and {mesh.GetNumberOfPolys()} triangles to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--dataset-path", type=Path, default=DEFAULT_DATASET,
                        help="Dataset with scene.xml and masks/ (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="Output PLY (default: <dataset>/emitter_mesh.ply)")
    parser.add_argument("--resolution", type=int, default=64, help="Voxels per axis (default: 128)")
    parser.add_argument("--grid-size", type=float, help="Cube side length in world units (default: automatic)")
    parser.add_argument("--min-support", type=float, default=0.8,
                        help="Required fraction of in-frame masks voting for a voxel (default: 0.8)")
    args = parser.parse_args()
    dataset = args.dataset_path.expanduser()
    output = args.output.expanduser() if args.output else dataset / "emitter_mesh.ply"
    if output.suffix.lower() != ".ply":
        parser.error("--output must end in .ply")
    if args.resolution < 3:
        parser.error("--resolution must be at least 3")
    if args.grid_size is not None and not 0 < args.grid_size < np.inf:
        parser.error("--grid-size must be finite and positive")
    if not 0 < args.min_support <= 1:
        parser.error("--min-support must be in (0, 1]")

    try:
        views = load_views(dataset)
        center, auto_size = triangulate(views)
        size = args.grid_size or auto_size
        step = size / args.resolution
        first = center - 0.5 * (size - step)
        print(f"Grid {args.resolution}³, side length {size:.6g}, voxel size {step:.6g}", flush=True)
        occupied = carve(views, first, step, args.resolution, args.min_support)
        save_mesh(occupied, first, step, output)
    except (ValueError, OSError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
