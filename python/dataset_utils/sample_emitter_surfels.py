#!/usr/bin/env python3
"""Cover a reconstructed emitter with emissive PALE surfels, or sample an exact count."""

import argparse
from importlib.machinery import PathFinder
from importlib.util import find_spec
import os
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.cluster.vq import kmeans2
from scipy.optimize import nnls
from scipy.spatial import cKDTree
import trimesh

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_utils.emitter_masks import DEFAULT_DATASET, hdr_images, read_hdr_bgr
from dataset_utils.sample_mesh_surfels import FIELDS, area_samples, even_samples, load_meshes, quaternions
import cv2


BETA = -1.5
DEFAULT_COVERAGE = 0.1
DEFAULT_MAX_COUNT = 4096
VIEWER_BUILD = Path(__file__).resolve().parents[2] / "tools/realtime_viewer/cmake-build-release/pale-training"


def estimate_radiance(dataset: Path) -> np.ndarray:
    """Give each nonempty view equal weight and exclude mixed pixels at the silhouette."""
    medians = []
    for source in hdr_images(dataset):
        path = dataset / "masks" / f"{source.stem}.png"
        if not path.is_file():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError(f"Could not read mask {path}")
        if not mask.any():
            continue
        bgr = read_hdr_bgr(source)
        if mask.shape != bgr.shape[:2]:
            raise ValueError(f"Image and mask dimensions differ for {source.stem}")
        inside = cv2.erode(mask, np.ones((3, 3), np.uint8))
        pixels = bgr[(inside if inside.any() else mask) > 0][:, ::-1]
        pixels = pixels[np.isfinite(pixels).all(axis=1)]
        if len(pixels):
            medians.append(np.median(pixels, axis=0))
    if not medians:
        raise ValueError("No matching HDR images with nonempty masks. Supply --radiance R G B")
    print(f"Estimated linear RGB from {len(medians)} masked views")
    return np.median(medians, axis=0)


def _pale_directory() -> str | None:
    """Prefer PALE_DIR, explicit Python paths, the viewer build, then site packages."""
    if "pale" in sys.modules:
        return None  # Loading a second native build can register duplicate pybind types.
    if override := os.environ.get("PALE_DIR"):
        directory = os.path.expanduser(override)
        if PathFinder.find_spec("pale", [directory]) is None:
            raise ValueError(f"PALE_DIR does not contain a pale module: {directory}")
        return directory
    spec = find_spec("pale")
    if spec is None or {"site-packages", "dist-packages"}.intersection(Path(spec.origin or "").parts):
        if PathFinder.find_spec("pale", [str(VIEWER_BUILD)]) is not None:
            return str(VIEWER_BUILD)
    return None


def emitter_response() -> np.ndarray:
    directory = _pale_directory()
    if directory is not None:
        sys.path.insert(0, directory)
    try:
        import pale
    except ImportError as exc:
        raise ValueError(f"Cannot import pale ({exc}). Set PALE_DIR to the PBdR training build directory.") from exc
    finally:
        if directory is not None:
            sys.path.remove(directory)
    if not hasattr(pale, "default_emitter_response"):
        raise ValueError(f"{pale.__file__} lacks default_emitter_response. "
                         "Set PALE_DIR to a current PBdR training build and restart Python.")
    return np.asarray(pale.default_emitter_response())


def emission_amplitudes(rgb: np.ndarray) -> np.ndarray:
    if not np.isfinite(rgb).all() or np.any(rgb < 0) or not np.any(rgb > 0):
        raise ValueError("Radiance must be finite, nonnegative and nonzero")
    # PALE stores spectral basis coefficients. Its camera response maps them to RGB.
    response = emitter_response()
    amplitudes, residual = nnls(response, rgb)
    print(f"Linear RGB {rgb}, emission amplitudes {amplitudes}")
    if residual > 1e-5 * np.linalg.norm(rgb):
        print(f"Closest nonnegative fit gives RGB {response @ amplitudes}", file=sys.stderr)
    return amplitudes


def surface_normals(mesh, faces, bary):
    # Interpolate Marching Cubes normals so the discs follow the smooth silhouette.
    normals = np.einsum("ni,nij->nj", bary, mesh.vertex_normals[mesh.faces[faces]])
    face_normals = mesh.face_normals[faces]
    invalid = np.sum(normals * face_normals, axis=1) <= 1e-8
    normals[invalid] = face_normals[invalid]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals


def cover_surface(mesh, radius, rng, target, max_count):
    """Place discs on uncovered area samples until the measured coverage reaches target."""
    # Reserve the second half for checking coverage. Only place centers there
    # if candidate points run out and small uncovered regions remain.
    probe_count = 50_000
    points, faces, bary = area_samples(mesh, 2 * probe_count, rng)
    normals = surface_normals(mesh, faces, bary)
    tree = cKDTree(points)
    covered = np.zeros(len(points), dtype=bool)
    selected = []

    # Leave about two sampling standard errors of headroom for fresh probes.
    goal = min(1.0, target + 2 * np.sqrt(target * (1 - target) / probe_count))

    # PALE's alpha = (1 - (d/radius)^2)^(4 exp(beta)). Use the 99% contour.
    tangent_limit_sq = radius**2 * -np.expm1(np.log(0.99) / (4 * np.exp(BETA)))
    depth_limit = 0.2 * radius
    search_radius = np.hypot(radius, depth_limit)
    for i, point in enumerate(points):
        if covered[i]:
            continue
        selected.append(i)
        neighbors = np.asarray(tree.query_ball_point(point, search_radius))
        neighbors = neighbors[~covered[neighbors]]
        delta = points[neighbors] - point
        depth = delta @ normals[i]
        tangent_sq = np.einsum("ij,ij->i", delta, delta) - depth**2
        # A nearby surfel on another sheet or facing away cannot cover this patch.
        inside = ((np.abs(depth) <= depth_limit) & (tangent_sq <= tangent_limit_sq)
                  & (normals[neighbors] @ normals[i] >= 0.75))
        covered[neighbors[inside]] = True
        coverage = np.count_nonzero(covered[probe_count:]) / probe_count
        if coverage >= goal or (len(selected) == max_count and coverage >= target):
            print(f"Estimated surface coverage {coverage:.3%} on {probe_count:,} area probes")
            return points[selected], normals[selected], faces[selected]
        if len(selected) == max_count:
            raise ValueError(f"Coverage {coverage:.3%} below {target:.3%} at {max_count} surfels. "
                             "Increase --max-count or --radius")
    raise ValueError("Could not reach the requested coverage. Check mesh normals")


def grouped_surfels(mesh, faces, points, vertices, clusters, rng):
    """Keep each emitter in a contiguous vertex range for the viewer's PLY groups."""
    if clusters is None:
        components = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
        labels = components[faces]
    else:
        if not 1 <= clusters <= len(points):
            raise ValueError(f"--clusters must be between 1 and the sampled surfel count ({len(points)})")
        _, labels = kmeans2(points, clusters, minit="++", seed=rng)
        if len(np.unique(labels)) != clusters:
            raise ValueError("Could not form the requested number of nonempty spatial clusters")

    _, sizes = np.unique(labels, return_counts=True)
    comments = []
    first = 0
    for i, size in enumerate(sizes, start=1):
        name = "Reconstructed emitter" if len(sizes) == 1 else f"Reconstructed emitter {i}"
        comments.append(f"group {first} {size} {name}")
        first += size
    return vertices[np.argsort(labels, kind="stable")], comments


def sample_emitter(mesh, count: int | None, seed: int, radius_factor: float | None,
                   amplitudes: np.ndarray, *, radius=None, target_coverage=DEFAULT_COVERAGE,
                   max_count=DEFAULT_MAX_COUNT, clusters=None) -> tuple[np.ndarray, list[str]]:
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    rng = np.random.default_rng(seed)
    if count is None:
        # Hold the footprint fixed as we fill holes. Shrinking it with the
        # running count would reopen previously covered regions.
        if radius is None:
            radius = (radius_factor or 1.0) * 0.3 * mesh.extents.max()
        points, normals, faces = cover_surface(mesh, radius, rng, target_coverage, max_count)
        count = len(points)
    else:
        points, faces, bary, _ = even_samples(mesh, count, rng)
        normals = surface_normals(mesh, faces, bary)
        if radius is None:
            radius = (radius_factor or 1.1) * np.sqrt(mesh.area / count)

    vertices = np.zeros(count, dtype=[(field, "<f4") for field in FIELDS])
    for name, values in zip("xyz", points.T):
        vertices[name] = values
    for name, values in zip("wxyz", quaternions(normals).T):
        vertices[f"rot_{name}"] = values
    vertices["su"] = vertices["sv"] = radius
    vertices["opacity"] = 1
    vertices["beta"] = BETA  # Nearly flat interior with a narrow edge taper.
    vertices["power"] = 1  # Emitter flag. Albedo stays black.
    for name, value in zip("rgb", amplitudes):
        vertices[f"emission_{name}"] = value
    if not np.isfinite(vertices.view("<f4")).all() or vertices["su"][0] <= 0:
        raise ValueError("Invalid surfel parameters. Check mesh scale, radius and radiance")
    print(f"Mesh area {mesh.area:.6g}, surfel radius {radius:.6g}")
    return grouped_surfels(mesh, faces, points, vertices, clusters, rng)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--dataset-path", type=Path, default=DEFAULT_DATASET,
                        help="Dataset with images/ and masks/ (default: %(default)s)")
    parser.add_argument("--mesh", type=Path, help="Input mesh (default: <dataset>/emitter_mesh.ply)")
    parser.add_argument("--output", type=Path, help="Output PLY (default: <dataset>/emitter_surfels.ply)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--target-coverage", type=float, default=DEFAULT_COVERAGE,
                      help="Fraction of sampled surface area to cover (default: %(default)s)")
    mode.add_argument("-n", "--count", type=int, help="Use an exact number of surfels instead of adaptive coverage")
    parser.add_argument("--max-count", type=int, default=DEFAULT_MAX_COUNT,
                        help="Stop adaptive sampling with an error at this limit (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--clusters", type=int,
                        help="Number of spatial emitter groups (default: one per sampled mesh component)")
    footprint = parser.add_mutually_exclusive_group()
    footprint.add_argument("--radius", type=float, help="Disc radius in world units")
    footprint.add_argument("--radius-factor", type=float,
                           help="Multiply 10%% of the longest bounding box side (default: 1), "
                                "or sqrt(mesh area / count) with --count (default: 1.1)")
    parser.add_argument("--radiance", type=float, nargs=3, metavar=("R", "G", "B"),
                        help="Linear camera RGB override (default: estimate from masked HDR pixels)")
    args = parser.parse_args()
    dataset = args.dataset_path.expanduser()
    source = args.mesh.expanduser() if args.mesh else dataset / "emitter_mesh.ply"
    output = args.output.expanduser() if args.output else dataset / "emitter_surfels.ply"
    if output.suffix.lower() != ".ply" or output.resolve() == source.resolve():
        parser.error("--output must be a .ply file distinct from the input mesh")
    if (args.count is not None and args.count < 1) or args.max_count < 1 or args.seed < 0:
        parser.error("Counts must be positive and seed must be nonnegative")
    if not 0 < args.target_coverage <= 1:
        parser.error("--target-coverage must be in (0, 1]")
    if any(v is not None and not 0 < v < np.inf for v in (args.radius, args.radius_factor)):
        parser.error("Radius and radius factor must be positive and finite")

    try:
        meshes = load_meshes(source)
        mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        rgb = estimate_radiance(dataset) if args.radiance is None else np.asarray(args.radiance)
        vertices, groups = sample_emitter(
            mesh, args.count, args.seed, args.radius_factor, emission_amplitudes(rgb),
            radius=args.radius, target_coverage=args.target_coverage, max_count=args.max_count,
            clusters=args.clusters,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        ply = PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<", comments=groups)
        ply.write(str(output))
        print(f"Saved {len(vertices)} emissive surfels in {len(groups)} group(s) to {output}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
