"""Late multi-view refinement of a PBdR surfel checkpoint.

Split broad footprints with contrast in multiple training views. Fit tangent
directions using per-view reflectance maps or a calibrated direct GGX model,
then integrate them on a local surfel graph. No reference geometry is required.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from density_control import _ev_split_beta_footprints
from optimizers import camera_extent_lr_scale
from surfel_photometry import (SLOPE_STEP, appearance_groups, dot, fit_material, infer_from_images,
                               infer_normals, load_capture, observe, project, unit)


COLUMNS = ("x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b opacity beta power "
           "emission_r emission_g emission_b roughness metalness densification_origin primitive_age").split()


def surface_mask(points):
    return (points[:, 12] > 0) & (points[:, 14:18] == 0).all(axis=1)


def read_checkpoint(path):
    with path.open() as stream:
        if stream.readline().strip() != "ply" or stream.readline().strip() != "format ascii 1.0":
            raise ValueError("Expected a PBdR ASCII PLY")
        names, comments, count = [], [], 0
        for line in stream:
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            elif line.startswith("element "):
                raise ValueError("Expected a surfel checkpoint with only a vertex element")
            if line.startswith("property "):
                names.append(line.split()[-1])
            if line.startswith("comment normalize_emitter_area "):
                comments.append(line.strip())
            if line.strip() == "end_header":
                break
        if count <= 0 or not set(COLUMNS[:14]).issubset(names):
            raise ValueError("Missing PBdR surfel geometry or material fields")
        channels = set(COLUMNS[15:18]).intersection(names)
        if len(channels) not in (0, 3) or (not channels and "power" not in names):
            raise ValueError("Expected RGB emission or legacy power")
        raw = np.loadtxt(stream, ndmin=2)
    if raw.shape != (count, len(names)):
        raise ValueError("Vertex data does not match the PLY header")
    # Older checkpoints omit the optional light, material and age fields.
    columns = COLUMNS + [name for name in names if name not in COLUMNS]
    points = np.zeros((count, len(columns)))
    points[:, 18] = .5
    for i, key in enumerate(columns):
        if key in names:
            points[:, i] = raw[:, names.index(key)]
    if not np.isfinite(points).all() or np.any(points[surface_mask(points), 7:9] <= 0):
        raise ValueError("Invalid input surfels")
    # Native loading infers lamp radiance from power only when the file
    # contains no emission fields. Preserve that distinction on export.
    output_columns = [name for name in columns if name in names or name in COLUMNS[20:22]]
    return points, columns, output_columns, comments


def write(path, points, columns, comments=()):
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite surfel parameters")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["ply", "format ascii 1.0", *comments, f"element vertex {len(points)}"]
    if len(columns) != points.shape[1]:
        raise ValueError("Unexpected point attribute count")
    header += [f"property float {name}" for name in columns] + ["end_header"]
    np.savetxt(path, points, fmt="%.9g", header="\n".join(header), comments="")


def frames(points):
    return Rotation.from_quat(points[:, [4, 5, 6, 3]]).as_matrix()


def disc_visibility(points, threads, pixel):
    """Approximate occlusion by inscribed 12-gons at 15% peak kernel weight.

    These are independent two-sided discs, never connected across surfels.
    Allow two pixels of depth variation within the front layer.
    """
    axes = frames(points)[:, :, :2] * points[:, None, 7:9]
    radius = np.sqrt(1 - .15**(1 / (4 * np.exp(points[:, 13]))))
    phi = np.arange(12) * np.pi / 6
    ring = np.stack((np.cos(phi), np.sin(phi)))
    vertices = points[:, :3, None] + (axes @ ring) * radius[:, None, None]
    tri = np.stack((np.zeros(10), np.arange(1, 11), np.arange(2, 12)), 1)
    tri = (tri[None] + np.arange(len(points))[:, None, None] * 12).reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.core.Tensor(vertices.transpose(0, 2, 1).reshape(-1, 3).astype("f")),
                        o3d.core.Tensor(tri.astype("uint32")))

    def visible(xyz, direction):
        rays = np.concatenate((xyz + direction, -direction), axis=-1).astype("f")
        t = scene.cast_rays(o3d.core.Tensor(rays), nthreads=threads)["t_hit"].numpy()
        return (1 - t) * np.linalg.norm(direction, axis=1) < 2 * pixel
    return visible


def orient(points, capture, visible):
    xyz = points[:, :3]
    normal = frames(points)[:, :, 2]
    score = np.zeros(len(xyz))
    total = np.zeros(len(xyz))
    for camera, origin in zip(capture.cameras, capture.origins):
        vector = origin - xyz
        _, _, inside = project(camera, vector)
        facing = dot(unit(vector), normal)
        weight = (inside & visible(xyz, vector)) * facing**2
        score += weight * np.sign(facing)
        total += weight
    return normal * np.where(score < 0, -1., 1.)[:, None], np.abs(score) / total.clip(1e-8)


def refinement_mask(points, normals, sidedness, pixel):
    """Avoid fitting a one-sided direct model on sheets and coherent patches."""
    xyz = points[:, :3]
    distance, ids = cKDTree(xyz).query(xyz, k=list(range(1, min(len(xyz), 17) + 1)))
    weight = np.exp(-.5 * (distance / (3 * pixel))**2)
    cosine = np.abs(dot(normals[:, None], normals[ids]))
    # A few neighbors across a crease or a depth boundary should not cause
    # the entire patch to be reoriented. Ignore self in this vote.
    disagreement = cosine[:, 1:] < np.cos(np.deg2rad(14))
    varied = (disagreement * weight[:, 1:]).sum(1) > .5 * weight[:, 1:].sum(1)
    # Compare unsigned normals and use neighborhood support for thin sheets.
    consistent_side = (sidedness[ids] * weight).sum(1) / weight.sum(1)
    # A coarse slope grid cannot reliably sample narrow specular lobes.
    resolved = ((points[ids, 18]**2 >= SLOPE_STEP) * weight).sum(1) > .5 * weight.sum(1)
    return resolved & (consistent_side > .90) & (sidedness > .90) & varied


def split(points, args, capture, extent, pixel):
    """Rank broad parent footprints by image contrast across their two halves."""
    minimum = args.min_surfel_scale_fraction * extent
    budget = int(len(points) * args.max_multiplier)
    for level in range(args.levels):
        if len(points) >= budget:
            break
        visible = disc_visibility(points, args.threads, pixel)
        n, sidedness = orient(points, capture, visible)
        centers, scales, opacity = _ev_split_beta_footprints(
            *(torch.as_tensor(value) for value in (points[:, :3], points[:, 3:7],
              points[:, 7:9], points[:, 13], points[:, 12])))
        centers, scales, opacity = centers.numpy(), scales.numpy(), opacity.numpy()
        fwhm = 2 * points[:, 7:9].max(1) * np.sqrt(1 - .5**(1 / (4 * np.exp(points[:, 13]))))
        eligible = (scales.min(1) >= minimum) & (fwhm > args.width_px * pixel) & (opacity > .2)
        if args.protect:
            eligible &= refinement_mask(points, n, sidedness, pixel)
        idx = np.flatnonzero(eligible)
        if not len(idx):
            break
        xyz = centers[idx].reshape(-1, 3)
        weights, luminance = observe(xyz, n[idx].repeat(2, axis=0), capture, visible, lighting=False)
        shared = np.minimum(weights[::2], weights[1::2])
        contrast = np.abs(np.log((luminance[::2] + .03) / (luminance[1::2] + .03))) * shared
        # The second strongest view prevents a single glint triggering a split.
        evidence = np.partition(contrast, -2, axis=1)[:, -2]
        rank = evidence * fwhm[idx]
        chosen = np.flatnonzero((evidence >= args.contrast) & ((shared > 0).sum(axis=1) >= 2))
        keep = chosen[np.argsort(-rank[chosen])[:budget-len(points)]]
        parent = idx[keep]
        if not len(parent):
            break
        points[parent, 7:9] = scales[parent]
        points[parent, 12] = opacity[parent]
        points[parent, :3] = centers[parent, 0]
        children = points[parent].copy()
        children[:, :3] = centers[parent, 1]
        children[:, 20:22] = [2., 0.]
        points = np.concatenate((points, children))
        print(f"Pass {level+1}, split {len(parent)} of {len(idx)} eligible. Surface count {len(points)}")
    return points


def neighborhood(xyz, n, pixel):
    k = min(len(xyz), 13)
    distances, neighbors = cKDTree(xyz).query(xyz, k=list(range(1, k + 1)))
    i = np.repeat(np.arange(len(n)), k - 1)
    j = neighbors[:, 1:].ravel()
    length = distances[:, 1:].ravel()
    delta = xyz[j] - xyz[i]
    offset = np.maximum(np.abs(dot(delta, n[i])), np.abs(dot(delta, n[j])))
    cosine = dot(n[i], n[j])
    # Suppress edges across layers, discontinuities and holes.
    w = np.exp(-.5 * ((length / (2 * pixel))**2 + (offset / pixel)**2))
    w *= np.clip((cosine - .45) / .4, 0, 1)
    keep = w > .01
    i, j, w = i[keep], j[keep], w[keep]
    graph = sparse.csr_matrix((w, (i, j)), shape=(len(n), len(n)))
    graph = graph + graph.T
    degree = graph @ np.ones(len(n))
    return i, j, w, graph, degree


def align(points, args, capture, pixel):
    """Solve for normal-direction moves of centers and rotate the tangent frames."""
    xyz = points[:, :3]
    visible = disc_visibility(points, args.threads, pixel)
    n, sidedness = orient(points, capture, visible)
    i, j, w, graph, degree = neighborhood(xyz, n, pixel)
    prior = unit(graph @ n + n * (1 + .2 * degree[:, None]))
    obs, features = observe(xyz, prior, capture, visible)
    support = (obs[1] > .15).sum(1) >= 2
    if capture.lights:
        support &= obs[-1].max(1) > 0
    target = n.copy()
    supported = np.zeros(len(n), dtype=bool)
    for ids in appearance_groups(features, support):
        group = [attr[ids] for attr in obs]
        if not capture.lights:
            target[ids], supported[ids] = infer_from_images(prior[ids], group, args.prior)
            continue
        material = fit_material(prior[ids], group)
        if material is not None:
            target[ids] = infer_normals(prior[ids], group, material, args.prior)
            supported[ids] = True
    # Keep already planar patches stable in the presence of shadows and texture.
    agreement = dot(n, graph @ n) / degree.clip(1e-8)
    support = supported & (degree > .1) & (agreement < .99)
    if args.protect:
        support &= refinement_mask(points, n, sidedness, pixel)
    print("Centers selected", support.sum(), "of", len(n))
    if not support.any():
        return
    target = unit(target + .15 * (graph @ target) / (degree[:, None] + .01))
    target[~support] = n[~support]
    normal = unit(target[i] + target[j])
    slope = -dot(xyz[j] - xyz[i], normal) / np.maximum(dot((prior[i] + prior[j]) / 2, normal), .7)
    rhs = np.bincount(j, w*slope, len(n)) - np.bincount(i, w*slope, len(n))
    # Unsupported centers act as fixed boundary conditions.
    diag = degree * (1 + args.screen) + .01
    matrix = (sparse.diags(diag) - graph).tocsr()[support][:, support]
    step, info = cg(matrix, rhs[support], M=sparse.diags(1 / diag[support]), rtol=1e-5, maxiter=150)
    if info:
        raise RuntimeError(f"Center solve did not converge ({info})")
    xyz[support] += prior[support] * np.clip(step[:, None], -pixel, pixel) * .8
    # Shortest rotation between the two normals preserves in-plane anisotropy.
    v = np.cross(n[support], target[support])
    dq = Rotation.from_quat(np.column_stack((v, 1 + dot(n[support], target[support]))))
    old = Rotation.from_matrix(frames(points[support]))
    updated = Rotation.from_rotvec(.8 * dq.as_rotvec()) * old
    points[support, 3:7] = updated.as_quat(canonical=True)[:, [3, 0, 1, 2]]
    print("Center move p50 / p90", np.quantile(np.minimum(np.abs(step), pixel) * .8, [.5, .9]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--max-multiplier", type=float, default=4., help="Surface point budget relative to input")
    parser.add_argument("--min-surfel-scale-fraction", type=float, default=.0004)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--width-px", type=float, default=3.5)
    parser.add_argument("--contrast", type=float, default=.04)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lighting", choices=("images", "emitters"), default="images",
                        help="Use reflectance maps from RGB images (default), or calibrated PBdR mesh emitters.")
    parser.add_argument("--prior", type=float, default=.7)
    parser.add_argument("--screen", type=float, default=.09)
    parser.add_argument("--save-steps", action="store_true")
    parser.add_argument("--protect", action=argparse.BooleanOptionalAction, default=True,
                        help="Skip coherent, two-sided and very glossy neighborhoods (default on).")
    args = parser.parse_args()
    if (any(isinstance(v, float) and not np.isfinite(v) for v in vars(args).values())
            or args.threads < 1 or args.steps < 0 or args.levels < 0 or args.max_multiplier < 1
            or args.min_surfel_scale_fraction <= 0 or args.screen <= 0 or args.width_px <= 0
            or args.prior < 0 or args.contrast < 0):
        parser.error("Invalid refinement settings")
    torch.set_num_threads(args.threads)
    src, columns, output_columns, comments = read_checkpoint(args.points)
    output_ids = [columns.index(name) for name in output_columns]
    surface = surface_mask(src)
    points = src[surface].copy()
    if not len(points):
        parser.error("No non-emissive surfels to refine")
    capture = load_capture(args.dataset, use_emitters=args.lighting == "emitters" and args.steps > 0)
    if args.steps and not capture.lights and args.lighting == "emitters":
        parser.error("No calibrated PBdR mesh emitters. Use --lighting images for RGB-only refinement.")
    extent = camera_extent_lr_scale(capture.origins)
    center = np.median(points[:, :3], axis=0)
    pixel = np.median(np.linalg.norm(capture.origins-center, axis=1) / [c.fx for c in capture.cameras])
    print("Extent, radius floor, pixel", extent, extent * args.min_surfel_scale_fraction, pixel)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory to avoid overwriting a checkpoint")
    metadata = dict(vars(args), extent=extent, pixel=pixel, training_views=[c.name for c in capture.cameras],
                    emitters_used=len(capture.lights),
                    minimum_radius=extent * args.min_surfel_scale_fraction)
    (args.output / "refinement.json").write_text(json.dumps(metadata, indent=2, default=str))

    def save(name):
        out = src.copy()
        out[surface] = points[:surface.sum()]
        result = np.concatenate((out, points[surface.sum():]))
        write(args.output / name, result[:, output_ids], output_columns, comments)

    points = split(points, args, capture, extent, pixel)
    save("split_only.ply")
    for step in range(args.steps):
        align(points, args, capture, pixel)
        if args.save_steps:
            save(f"aligned_{step+1}.ply")
    save("points_final.ply")


if __name__ == "__main__":
    main()
