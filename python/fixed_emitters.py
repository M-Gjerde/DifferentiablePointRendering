"""Prepare a regular reconstruction with a saved emitter reconstruction as its light."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from plyfile import PlyData, PlyElement, PlyParseError

from run_config import find_run_config, read_run_config


_SURFEL = ("x", "y", "z", "rot_w", "rot_x", "rot_y", "rot_z", "su", "sv",
           "albedo_r", "albedo_g", "albedo_b", "opacity", "beta")
_RGB = ("emission_r", "emission_g", "emission_b")
_DENSIFICATION = {"densification_position_signal", "densification_position_sample_count",
                  "densification_position_threshold"}
_DEFAULTS = {"roughness": 0.5, "ior": 1.5, "emission_cone_deg": 180.0}


@dataclass
class FixedEmitterInputs:
    emitter_ply: Path
    emitter_count: int
    scene: ET.ElementTree
    points: PlyData

    def write(self, output_dir: Path) -> tuple[str, str]:
        directory = Path(output_dir).resolve()
        scene = directory / "scene.xml"
        points = directory / "scene_with_emitters.ply"
        with scene.open("xb") as xml, points.open("xb") as ply:
            self.scene.write(xml, encoding="utf-8", xml_declaration=True)
            self.points.write(ply)
        return str(scene), str(points)


def _read_surfels(path: Path, *, emitters: bool = False) -> tuple[PlyData, np.ndarray]:
    try:
        ply = PlyData.read(path)
        data = ply["vertex"].data
    except (PlyParseError, ValueError, KeyError) as error:
        raise ValueError(f"Cannot read surfel vertices from {path}: {error}") from error
    names = set(data.dtype.names)
    if not len(data) or not names.issuperset(_SURFEL) or data.dtype.hasobject:
        raise ValueError(f"Expected a nonempty quaternion surfel PLY at {path}")
    if not names.issuperset(_RGB) and (emitters or names.intersection(_RGB) or "power" not in names):
        raise ValueError(f"Expected explicit emission_r/g/b in {path}")
    if names.intersection(_DENSIFICATION) and not names.issuperset(_DENSIFICATION):
        raise ValueError(f"Incomplete position densification metadata in {path}")
    if any(not np.isfinite(data[name]).all() for name in names):
        raise ValueError(f"Non-finite surfel values in {path}")

    # Match PLYPointLoader, including power-marked lights optimized to zero RGB.
    lights = data["power"] > 0 if "power" in names else np.zeros(len(data), dtype=bool)
    if names.issuperset(_RGB):
        if any((data[name] < 0).any() for name in _RGB):
            raise ValueError(f"Negative emission in {path}")
        radiating = np.logical_or.reduce([data[name] > 0 for name in _RGB])
        lights |= radiating
        if emitters and (not lights.all() or not radiating.any()):
            raise ValueError(f"Expected an emitter-only PLY with positive radiance in {path}")
    if emitters and ((data["su"] <= 0).any() or (data["sv"] <= 0).any()):
        raise ValueError(f"Emitter surfels require positive scales in {path}")
    return ply, lights


def _load_emitters(source: Path) -> tuple[Path, PlyData]:
    if not source.exists():
        raise FileNotFoundError(f"Missing emitter reconstruction output: {source}")
    if source.is_file():
        return source, _read_surfels(source, emitters=True)[0]

    config = find_run_config(source)
    if config is not None:
        run = read_run_config(config)
        training = run.get("optimization_config") or {}
        if run.get("emitter_reconstruction", training.get("emitter_reconstruction")) is False:
            raise ValueError(f"Expected an emitter reconstruction run in {source}")

    final = source / "points_final.ply"
    snapshots = []
    for path in (source / "points").glob("iter_*_points.ply"):
        match = re.fullmatch(r"iter_(\d+)_points\.ply", path.name)
        if match and path.is_file():
            snapshots.append((int(match[1]), path))
    # A running or interrupted reconstruction may have an incomplete last save.
    candidates = ([final] if final.is_file() else []) + [p for _, p in sorted(snapshots, reverse=True)]
    if not candidates:
        raise FileNotFoundError(f"No points_final.ply or numbered emitter checkpoints in {source}")
    last_error = None
    for path in candidates:
        try:
            return path.resolve(), _read_surfels(path, emitters=True)[0]
        except ValueError as error:
            last_error = error
    raise ValueError(f"No valid emitter checkpoint in {source}: {last_error}") from last_error


def _emitter_comments(ply: PlyData):
    """Keep only index metadata bounded by the fixed prefix of the combined PLY."""
    count = ply["vertex"].count
    yield f"PBdR emitter_count {count}"
    for line in ply.comments:
        group = re.fullmatch(r"group\s+(\d+)\s+(\d+)\s+(.+)", line)
        area = re.fullmatch(r"normalize_emitter_area\s+(\d+)", line)
        if group and int(group[2]) > 0 and int(group[1]) + int(group[2]) <= count:
            yield line
        if area and int(area[1]) < count:
            yield line


def _merge(scene: PlyData, keep: np.ndarray, emitters: PlyData) -> PlyData:
    if not keep.any():
        raise ValueError("Regular reconstruction needs at least one non-emissive scene surfel")
    receivers = scene["vertex"].data
    if not keep.all():
        receivers = receivers[keep]
    lights = emitters["vertex"].data
    # Keep vector components contiguous and in native loader order even when
    # a legacy scene lacks RGB emission or a checkpoint adds material channels.
    fields = dict.fromkeys((*_SURFEL, "power", *_RGB, *receivers.dtype.names, *lights.dtype.names))
    merged = np.empty(len(receivers) + len(lights), dtype=[(name, "<f4") for name in fields])
    # Fixed lights stay at the front so their groups survive receiver pruning and splitting.
    for data, rows in ((lights, merged[:len(lights)]), (receivers, merged[len(lights):])):
        for field in fields:
            rows[field] = data[field] if field in data.dtype.names else _DEFAULTS.get(field, 0)
    merged["power"][:len(lights)] = 1
    return PlyData([PlyElement.describe(merged, "vertex")], comments=list(_emitter_comments(emitters)),
                   byte_order="<")


def scene_without_mesh_emitters(scene_xml: str | Path, assets_root: Path | None) -> ET.ElementTree:
    source = Path(scene_xml).expanduser().resolve()
    tree = ET.parse(source, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    if root.find("sensor") is None:
        raise ValueError(f"Missing camera sensors in {source}")
    for shape in root.findall("shape"):
        if shape.get("pbdr_generated") == "mesh_emitter" or shape.find("emitter") is not None:
            root.remove(shape)
    # SceneSerializer searches next to the original XML before the asset root.
    roots = [source.parent]
    if assets_root is not None:
        roots.append(Path(assets_root).expanduser())
    for node in root.findall(".//string[@name='filename']"):
        path = Path(node.get("value", ""))
        if not path.is_absolute():
            for directory in roots:
                if (directory / path).is_file():
                    node.set("value", str((directory / path).resolve()))
                    break
    return tree


def prepare_fixed_emitters(scene_xml: str | Path, pointcloud_ply: str | Path,
                           emitter_output: str | Path, assets_root: Path | None = None) -> FixedEmitterInputs:
    """Validate all inputs before the caller creates or clears the output directory."""
    path, emitters = _load_emitters(Path(emitter_output).expanduser().resolve())
    scene = scene_without_mesh_emitters(scene_xml, assets_root)
    points, lights = _read_surfels(Path(pointcloud_ply).expanduser().resolve())
    return FixedEmitterInputs(path, emitters["vertex"].count, scene, _merge(points, ~lights, emitters))
