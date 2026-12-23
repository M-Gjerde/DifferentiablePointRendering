"""Direct illumination scale for calibrated, two-sided triangular area lights.

No points, RGB, reference surface or visibility queries are needed. The optical
axes must constrain a common viewing region. This measure ignores occlusion.
"""
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from plyfile import PlyData


def _vec(text):
    xyz = np.asarray([float(x) for x in text.split(",")])
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Expected three finite coordinates")
    return xyz


def load_rig(xml, assets_root):
    xml = Path(xml)
    root = ET.parse(xml)
    cameras, lamps = [], []
    for sensor in root.findall("sensor"):
        look = sensor.find("transform/lookat")
        if look is None:
            raise ValueError("Expected explicit camera axes")
        o = _vec(look.get("origin"))
        cameras.append((o, _vec(look.get("target")) - o))
    emitters = root.findall(".//emitter")
    for shape in root.findall("shape"):
        e = shape.find("emitter")
        if e is None:
            continue
        if (shape.get("type") != "ply" or shape.find("transform") is not None
                or e.get("type") != "area"
                or e.find("boolean[@name='two_sided']") is None
                or e.find("boolean[@name='two_sided']").get("value") != "true"):
            raise ValueError("Expected two-sided area lights in world coordinates")
        color = e.find("rgb[@name='radiance']")
        filename = shape.find("string[@name='filename']")
        if color is None or filename is None or e.find("float[@name='power']") is not None:
            raise ValueError("Expected area light mesh filename and explicit RGB radiance")
        rgb = _vec(color.attrib["value"])
        if min(rgb) < 0:
            raise ValueError("Radiance must be nonnegative")
        mesh = Path(filename.attrib["value"])
        path = xml.parent / mesh
        if not path.is_file() and not mesh.is_absolute():
            path = Path(assets_root) / mesh
        light = PlyData.read(path)
        xyz = np.column_stack([light["vertex"][n] for n in "xyz"]).astype("d")
        triangles = np.stack(light["face"]["vertex_indices"])
        if triangles.shape[1:] != (3,):
            raise ValueError("Triangulate emitter surfaces before measuring gain")
        lamps.append((xyz[triangles], float(rgb @ np.array([.2126, .7152, .0722]))))
    if not lamps or len(lamps) != len(emitters):
        raise ValueError("Every emitter must be supported")
    return np.asarray(cameras), lamps


def axis_center(cameras):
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


def _dot(x, y):
    return np.sum(x * y, axis=-1)


def angular_power(cameras, lamps):
    center = axis_center(cameras)
    total = 0.
    for vertices, luminance in lamps:
        offsets = vertices - center
        lengths = np.linalg.norm(offsets, axis=-1, keepdims=True)
        if np.any(lengths <= 0):
            raise ValueError("Optical center intersects an emitter vertex")
        a, b, c = (offsets / lengths).transpose(1, 0, 2)
        area = 2 * np.arctan2(np.abs(_dot(a, np.cross(b, c))),
                              1 + _dot(a, b) + _dot(b, c) + _dot(c, a))
        total += float(luminance * area.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Expected a finite positive illumination level")
    return total



# Median angular integral for the original specular training rigs.
REFERENCE_LEVEL = 12.73


def resolve_radiance(config):
    """Return a scaled copy. Saved run configs retain base units for reload and resume."""
    if config.radiance_scaling == "unscaled":
        return config, None
    if config.radiance_scaling != "known_lighting":
        raise ValueError(f"Unknown radiance scaling mode {config.radiance_scaling!r}")
    if (config.rgb_objective not in ("linear", "huber", "relative_huber") or config.target_color_space != "linear"
            or not config.use_device_training_step or config.optimizer_type != "adam"
            or config.learning_rate_emission != 0 or config.optimize_emitter_geometry
            or not config.densification_image_space or not config.densification_relative_error
            or config.densification_full_gradient_norm or config.densification_fixed_radiance):
        raise ValueError("Known lighting requires fixed lamps, linear RGB with Huber, relative Huber or L2, device Adam "
                         "and relative image-space densification. Otherwise use --radiance-scaling unscaled.")
    try:
        level = angular_power(*load_rig(config.scene_xml, config.assets_root))
    except (ValueError, KeyError, OSError, np.linalg.LinAlgError) as error:
        raise ValueError(f"Cannot calibrate known lighting from {config.scene_xml}: {error}. "
                         "Use --radiance-scaling unscaled for unsupported scenes.") from error
    ratio = float(np.float32(level) / np.float32(REFERENCE_LEVEL))
    # Huber and the density floor have radiance units. Gradients of the RGB
    # objective scale quadratically, as do the matching penalties and Adam epsilon.
    f = np.finfo(np.float32)
    if not (float(f.tiny) / 1e-8) ** 0.5 <= ratio <= float(f.max) ** 0.5:
        raise ValueError("Radiance ratio outside the supported float32 range")
    squared = ratio * ratio
    fields = {
        "rgb_huber_delta": config.rgb_huber_delta * ratio,
        "densification_radiance_floor": config.densification_radiance_floor * ratio,
    }
    if config.rgb_objective == "relative_huber":
        fields["rgb_relative_anchor"] = config.rgb_relative_anchor * ratio
        fields["rgb_relative_floor"] = config.rgb_relative_floor * ratio
    for name in ("alpha_loss_weight", "depth_distort_weight", "normal_consistency_weight",
                 "intra_slab_depth_weight", "mls_weight"):
        fields[name] = getattr(config, name) * squared
    if any(v != 0 and not f.tiny <= abs(v) <= f.max for v in fields.values()):
        raise ValueError("Scaled training settings outside the supported float32 range")
    effective = replace(config, **fields)
    effective.validate()
    return effective, {
        "mode": config.radiance_scaling,
        "ratio": ratio,
        "reference_level": REFERENCE_LEVEL,
        "illumination_level": level,
        "adam_epsilon": 1e-8 * squared,
        "highlight_offset": 0.01 * ratio,
        "effective": fields,
    }
