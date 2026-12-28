"""Multi-view evidence for late surfel refinement, independent of surface extraction.

Use training views to estimate per-view reflectance maps, or fit an effective
direct-light GGX model when calibrated emitters are available. Both approaches
pool observations by chromaticity and preserve the renderer's materials.
"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from extract_mesh import load_scene_xml_cameras, parse_vector3
from io_utils import dataset_image_directory, load_target_image, SUPPORTED_TARGET_IMAGE_SUFFIXES


LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
SLOPE_STEP = .115


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


@dataclass
class Capture:
    cameras: list
    origins: np.ndarray
    images: list
    lights: list
    radiance_scale: float


def xml_flag(node, default):
    if node is None:
        return default
    value = node.get("value", "").strip().lower()
    if value in ("false", "no", "off"):
        return False
    if value in ("true", "yes", "on"):
        return True
    return float(value) != 0


def emitter_transform(shape):
    """Match the renderer's scale, rotation, translation composition."""
    matrix = np.eye(4)
    tr = shape.find("transform[@name='to_world']")
    if tr is not None:
        scale = np.ones(3)
        rotation = np.eye(3)
        for node in tr:
            axis = np.array([float(node.get(k, 1 if node.tag == "scale" else 0)) for k in "xyz"])
            if node.tag == "translate":
                matrix[:3, 3] = axis
            elif node.tag == "rotate":
                rotation = Rotation.from_rotvec(unit(axis) * np.deg2rad(float(node.get("angle", 0)))).as_matrix()
            elif node.tag == "scale":
                scale = axis
            else:
                raise ValueError(f"Unsupported emitter transform {node.tag}")
        matrix[:3, :3] = rotation * scale
    return matrix


def load_capture(dataset, *, use_emitters=True):
    path = dataset / "scene.xml"
    scene = ET.parse(path)
    cameras = load_scene_xml_cameras(path)
    folder = dataset_image_directory(dataset)
    available = [p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_TARGET_IMAGE_SUFFIXES]
    active, images, medians = [], [], []
    for sensor in scene.findall("sensor[@type='perspective']"):
        flag = sensor.find("*[@name='adjoint_source']")
        if not xml_flag(flag, True):
            continue
        cam = cameras[sensor.get("id")]
        files = [p for p in available if p.stem == cam.name]
        if len(files) != 1:
            raise ValueError(f"Expected one training image for {cam.name} in {folder}")
        img = load_target_image(files[0], log_color_interpretation=False)
        if img.shape[:2] != (cam.height, cam.width) or not np.isfinite(img).all():
            raise ValueError(f"Invalid target image for {cam.name}")
        img = np.maximum(img, 0)
        active.append(cam)
        images.append(img)
        intensity = img @ LUMA
        if intensity.max() > 0:
            medians.append(np.median(intensity[intensity > 0]))
    if len(active) < 2 or not medians:
        raise ValueError("Multi-view refinement requires two training cameras and nonzero radiance")
    origins = np.array([np.linalg.inv(c.world_to_camera)[:3, 3] for c in active])
    lights = []
    shapes = scene.findall("shape[@pbdr_generated='mesh_emitter']") if use_emitters else []
    for shape in shapes:
        file = dataset / shape.find("string[@name='filename']").get("value")
        mesh = o3d.io.read_triangle_mesh(str(file))
        if not mesh.has_triangles():
            raise ValueError(f"Invalid emitter mesh {file}")
        # Integrate projected area over the triangles, using one direction to
        # the lamp centroid. This is a small-emitter approximation.
        mesh.transform(emitter_transform(shape))
        mesh.compute_triangle_normals()
        v = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
        areas = .5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=-1)
        if areas.sum() <= 0:
            raise ValueError(f"Degenerate emitter mesh {file}")
        center = np.average(v.mean(axis=1), weights=areas, axis=0)
        radiance = shape.find("emitter/rgb[@name='radiance']")
        if radiance is None:
            raise ValueError(f"Expected RGB radiance for {file}")
        emission = parse_vector3(radiance.get("value")) @ LUMA
        flag = shape.find("emitter/boolean[@name='two_sided']")
        both = xml_flag(flag, False)
        lights.append((center, np.array(mesh.triangle_normals), areas * emission, both))
    scale = .15 / max(float(np.median(medians)), 1e-12)
    return Capture(active, origins, images, lights, scale)


def project(camera, vector):
    """Project vectors from world-space positions to the camera origin."""
    x, y, z = (-vector @ camera.world_to_camera[:3, :3].T).T
    u = camera.fx * x / z.clip(1e-12) + camera.cx
    v = camera.fy * y / z.clip(1e-12) + camera.cy
    inside = (z > 0) & (u >= 0) & (u <= camera.width - 1) & (v >= 0) & (v <= camera.height - 1)
    return u, v, inside


def observe(xyz, normals, capture, visible, *, lighting=True):
    views, weights, images = [], [], []
    for camera, origin, img in zip(capture.cameras, capture.origins, capture.images):
        vector = origin - xyz
        view = unit(vector)
        u, v, inside = project(camera, vector)
        # Pack queries into rows to stay within OpenCV's dimension limit.
        uv = np.stack((u, v), -1).astype("f")
        grid = np.pad(uv, [(0, -len(uv) % 512), (0, 0)]).reshape(-1, 512, 2)
        rgb = cv2.remap(img, grid, None, cv2.INTER_LINEAR).reshape(-1, 3)[:len(uv)]
        weight = np.clip((dot(normals, view) - .22) / .55, 0, 1)
        weight *= inside & visible(xyz, vector) & (rgb.max(1) > 0)
        views.append(view)
        weights.append(weight)
        images.append(rgb * capture.radiance_scale)

    views, weights, rgb = [np.stack(x, axis=1).astype("f") for x in (views, weights, images)]
    luminance = rgb @ LUMA
    if not lighting:
        return weights, luminance
    lights, power = [], []
    for center, normals_l, energy, both in capture.lights:
        vector = center - xyz
        direction = unit(vector)
        projected = np.empty(len(vector))
        for start in range(0, len(vector), 2048):
            ids = slice(start, start + 2048)
            cos = -direction[ids] @ normals_l.T
            projected[ids] = (np.abs(cos) if both else cos.clip(0)) @ energy
        lights.append(direction)
        power.append(projected * visible(xyz, vector) * capture.radiance_scale / dot(vector, vector).clip(1e-16))
    # Robustly separate surfaces of different materials without a color mask.
    chroma = rgb / rgb.sum(-1, keepdims=True).clip(1e-8)
    mean = (weights[..., None] * chroma).sum(1) / weights.sum(1, keepdims=True).clip(1e-8)
    observations = (views, weights, luminance)
    if lights:
        observations += (np.stack(lights, axis=1).astype("f"), np.stack(power, axis=1).astype("f"))
    return observations, mean


def appearance_groups(features, valid, max_groups=6):
    """Cover observed chromaticities with a small deterministic set of modes."""
    centers = []
    remaining = np.flatnonzero(valid)
    for _ in range(max_groups):
        if not len(remaining):
            break
        colors = features[remaining]
        _, labels, counts = np.unique(np.floor(colors * 8), axis=0, return_inverse=True, return_counts=True)
        if centers and counts.max() < 32:
            break
        center = colors[labels.ravel() == counts.argmax()].mean(0)
        centers.append(center)
        remaining = remaining[np.linalg.norm(colors - center, axis=1) > .18]
    if centers:
        group = np.linalg.norm(features[:, None] - np.array(centers), axis=-1).argmin(1)
        for label in range(len(centers)):
            indices = np.flatnonzero(valid & (group == label))
            if len(indices):
                yield indices


def predict(params, nv, nl, nh, power):
    diffuse, specular, alpha, ambient = params
    a2 = alpha**2
    distribution = a2 / (1 - (1 - a2) * nh.clip(0, 1)**2)**2

    def smith(x):
        return x + np.sqrt(a2 + (1 - a2) * x**2)

    spec = specular * distribution / (smith(nl) * smith(nv))
    return ambient + ((diffuse + spec) * nl * power).sum(-1) / np.pi


def fit_material(normals, observations):
    views, weight, luminance, lights, power = observations
    i, j = np.nonzero(weight > .7)
    if len(i) < 16:
        return None
    sub = np.random.default_rng(42).choice(len(i), min(len(i), 40000), replace=False)
    i, j = i[sub], j[sub]
    n, v, l = normals[i, None], views[i, j, None], lights[i]
    nv = dot(n, v)
    nl = dot(n, l).clip(0)
    nh = dot(n, unit(v + l))
    target = np.log(luminance[i, j] + .03)

    def residual(params):
        return np.log(predict(params, nv, nl, nh, power[i]) + .03) - target

    params = least_squares(residual, [.08, .3, .15, .02], loss="soft_l1", f_scale=.3,
                           bounds=([0, .01, .04, 0], [1, 1, .5, .15])).x
    print("Effective diffuse, specular, GGX alpha and ambient", params, flush=True)
    return params


def slope_grid():
    """Sample a disk of slopes extending to about 30 degrees."""
    a = np.arange(-5, 6, dtype="f") * SLOPE_STEP
    slopes = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
    return slopes[dot(slopes, slopes) < .34]


def tangent_candidates(n, slopes):
    u = unit(np.cross(n, np.eye(3)[np.abs(n).argmin(axis=1)]))
    v = np.cross(n, u)
    return unit(n[:, None] + slopes @ np.stack((u, v), 1)).astype("f")


def infer_from_images(n, obs, prior):
    """Estimate per-view reflectance maps without using any light parameters.

    Pool observed log luminance by the current normal in an equal-area
    hemisphere projection. Kernel regression gives a smooth prediction for
    each candidate. Only views with enough observations vote.
    """
    views, weights, luminance = obs
    slopes = slope_grid()
    signal = np.log(luminance + .03)
    score = np.zeros((len(n), len(slopes)), dtype="f")
    votes = np.zeros(len(n), dtype=int)
    for j in range(views.shape[1]):
        ids = np.flatnonzero(weights[:, j] > .01)
        if len(ids) < 32:
            continue
        view = unit(views[ids, j].mean(0))
        tangent = unit(np.cross(view, np.eye(3)[np.abs(view).argmin()]))
        basis = np.stack((tangent, np.cross(view, tangent), view), 1).astype("f")

        def uv(direction):
            xyz = direction @ basis
            return (xyz[..., :2] / np.sqrt((1 + xyz[..., 2:3]).clip(.5)) + 1) * 32

        xy = np.rint(uv(n[ids])).astype(int).clip(0, 64)
        w, y = weights[ids, j], signal[ids, j]
        bins = np.zeros((65, 65, 2), dtype="f")
        np.add.at(bins, (xy[:, 1], xy[:, 0]), np.column_stack((w*y, w)))
        blurred = cv2.GaussianBlur(bins, (0, 0), 3., borderType=cv2.BORDER_CONSTANT)
        fallback = np.average(y, weights=w)
        for start in range(0, len(ids), 4096):
            batch = slice(start, start + 4096)
            k = ids[batch]
            grid = uv(tangent_candidates(n[k], slopes))
            img = cv2.remap(blurred, grid, None, cv2.INTER_LINEAR)
            estimate = (img[..., 0] + .003 * fallback) / (img[..., 1] + .003)
            score[k] += np.sqrt((estimate - y[batch, None])**2 + .2**2) * w[batch, None]
        votes[ids] += w > .15
    score += dot(slopes, slopes) * prior
    result = n.copy()
    ids = np.flatnonzero(votes >= 2)
    for start in range(0, len(ids), 4096):
        k = ids[start:start+4096]
        probabilities = np.exp(-(score[k] - score[k].min(1, keepdims=True)) / .12)
        result[k] = unit((probabilities[..., None] * tangent_candidates(n[k], slopes)).sum(1))
    return result, votes >= 2


def infer_normals(n, obs, params, prior):
    """Discrete tangent-plane search. Use a soft minimum for ambiguous glints."""
    views, weight, luminance, lights, power = obs
    normal = n.copy()
    slopes = slope_grid()
    diffuse, specular, alpha, ambient = params
    a2 = alpha**2
    valid = np.flatnonzero(((weight > .15).sum(1) >= 2) & (power.max(1) > 0))
    batch = max(1, min(4096, 200000 // (weight.shape[1] * lights.shape[1])))
    for start in range(0, len(valid), batch):
        idx = valid[start:start+batch]
        candidates = tangent_candidates(n[idx], slopes)
        rows, cols = np.nonzero(weight[idx] > .01)
        view = views[idx[rows], cols]
        light = lights[idx[rows]]
        half = unit(view[:, None] + light)
        # Compute all camera/light dot products in one batch per observation.
        vectors = np.concatenate((view[:, None], light, half), 1)
        cand = torch.tensor(candidates, dtype=torch.float32)
        cosines = torch.bmm(cand[rows], torch.from_numpy(vectors).transpose(1, 2))
        nv, nl, nh = cosines.clamp_(0, 1).split([1, light.shape[1], light.shape[1]], -1)
        denom = (1 - (1 - a2) * nh.square()).square_()
        denom *= nl + (a2 + (1 - a2) * nl.square()).sqrt_()
        denom *= nv + (a2 + (1 - a2) * nv.square()).sqrt_()
        brdf = denom.reciprocal_().mul_(specular * a2).add_(diffuse)
        estimate = (brdf * nl * torch.from_numpy(power[idx[rows], None])).sum(-1) / np.pi + ambient
        target = torch.from_numpy(luminance[idx[rows], cols, None])
        error = (estimate + .03).log_() - (target + .03).log_()
        cost = torch.sqrt(error.square_() + .2**2) * torch.from_numpy(weight[idx[rows], cols, None])
        score = torch.zeros(cand.shape[:2]).index_add_(0, torch.from_numpy(rows), cost)
        score += torch.from_numpy(dot(slopes, slopes)) * prior
        probabilities = torch.softmax(-score / .12, dim=1)
        normal[idx] = unit((probabilities[..., None] * cand).sum(1).numpy())
    return normal
