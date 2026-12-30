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
EMITTER_MESH = Path("emitters/fuse_post.ply")


@dataclass
class FixedEmitterInputs:
    emitter_ply: Path
    emitter_count: int
    scene: ET.ElementTree
    points: PlyData
    mesh_ply: Path | None = None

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


def _merge(scene: PlyData, keep: np.ndarray, emitters: PlyData | None) -> PlyData:
    if not keep.any():
        raise ValueError("Regular reconstruction needs at least one non-emissive scene surfel")
    receivers = scene["vertex"].data
    if not keep.all():
        receivers = receivers[keep]
    if emitters is None:
        # Strip stale emitter counts and groups as well as the emitting rows.
        return PlyData([PlyElement.describe(receivers, "vertex")], byte_order="<")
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


def emitter_run(points: Path) -> Path:
    if points.parent.name == "points" and points.name.endswith("_points.ply"):
        return points.parent.parent
    return points.parent


def _validated_mesh(path: Path) -> Path:
    try:
        mesh = PlyData.read(path, known_list_len={"face": {"vertex_indices": 3}})
        vertices = mesh["vertex"].data
        faces = mesh["face"]["vertex_indices"]
        if faces.dtype.hasobject:  # ASCII PLY
            faces = np.stack(faces)
        if (len(vertices) < 3 or not len(faces) or faces.shape != (len(faces), 3)
                or faces.min() < 0 or faces.max() >= len(vertices)
                or not all(np.isfinite(vertices[c]).all() for c in "xyz")):
            raise ValueError("Expected a nonempty triangle mesh")
    except (PlyParseError, ValueError, KeyError) as error:
        raise ValueError(f"Cannot read emitter mesh {path}: {error}") from error
    return path.resolve()


def _saved_mesh(points: Path) -> Path | None:
    run = emitter_run(points)
    if points.name == "points_final.ply":
        candidates = [run / "mesh/fuse_post.ply"]
        # A periodic export also updates the run-level copy. Never pair that
        # earlier geometry with the fitted amplitudes of the final checkpoint.
        if not (run / "mesh_checkpoints").is_dir():
            candidates.append(run / "fuse_post.ply")
    elif points.parent.name == "points" and points.name.endswith("_points.ply"):
        step = points.name.removesuffix("_points.ply")
        candidates = [run / "mesh_checkpoints" / step / "fuse_post.ply"]
    else:
        candidates = []
    for candidate in candidates:
        if candidate.is_file():
            return _validated_mesh(candidate)
    if find_run_config(run) is None or not (run / "scene.xml").is_file():
        raise FileNotFoundError(f"No matching fuse_post.ply for {points}. Choose an emitter run with "
                                "saved cameras to extract the mesh, or select Surfels.")
    return None


def restore_mesh_emitter(scene: ET.ElementTree, checkpoint: Path) -> Path:
    """Keep the saved lamp even if the caller supplied a different scene XML."""
    snapshot = ET.parse(checkpoint / "scene.xml")
    shape = snapshot.find("shape[@pbdr_generated='mesh_emitter']")
    filename = shape.find("string[@name='filename']") if shape is not None else None
    if filename is None or not filename.get("value"):
        raise ValueError(f"Missing fixed mesh emitter in checkpoint {checkpoint}")
    path = _validated_mesh(checkpoint / filename.get("value"))
    filename.set("value", EMITTER_MESH.as_posix())
    scene.getroot().append(shape)
    return path


def _add_mesh_emitter(scene: ET.ElementTree, emitters: PlyData, response_matrix) -> None:
    # TSDF vertex colors are not radiance. Average the spectral amplitudes
    # over each beta footprint's integrated opacity, then apply the same
    # camera response as the surfel renderer. The common pi factor cancels.
    lights = emitters["vertex"].data
    weights = (lights["su"].astype(float) * lights["sv"] * lights["opacity"]
               / (1 + 4 * np.exp(np.minimum(lights["beta"].astype(float), -0.5))))
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Emitter mesh requires positive effective surfel area")
    if response_matrix is None:
        from pale import default_emitter_response
        response_matrix = default_emitter_response()
    amplitudes = np.column_stack([lights[c] for c in _RGB])
    rgb = np.asarray(response_matrix) @ np.average(amplitudes, axis=0, weights=weights)
    if not np.isfinite(rgb).all() or (rgb < 0).any() or not rgb.any():
        raise ValueError("Emitter mesh requires positive finite radiance")
    shape = ET.SubElement(scene.getroot(), "shape", type="ply", id="Reconstructed emitter",
                          pbdr_generated="mesh_emitter")
    ET.SubElement(shape, "string", name="filename", value=EMITTER_MESH.as_posix())
    ET.SubElement(shape, "boolean", name="visible_camera", value="true")
    emitter = ET.SubElement(shape, "emitter", type="area")
    ET.SubElement(emitter, "rgb", name="radiance", value=", ".join(f"{v:.9g}" for v in rgb))
    ET.SubElement(emitter, "boolean", name="two_sided", value="true")


def prepare_fixed_emitters(scene_xml: str | Path, pointcloud_ply: str | Path,
                           emitter_output: str | Path, assets_root: Path | None = None, *,
                           representation: str = "surfels", response_matrix=None) -> FixedEmitterInputs:
    """Validate all inputs before the caller creates or clears the output directory."""
    path, emitters = _load_emitters(Path(emitter_output).expanduser().resolve())
    scene = scene_without_mesh_emitters(scene_xml, assets_root)
    points, lights = _read_surfels(Path(pointcloud_ply).expanduser().resolve())
    if representation == "mesh":
        mesh = _saved_mesh(path)
        _add_mesh_emitter(scene, emitters, response_matrix)
        return FixedEmitterInputs(path, emitters["vertex"].count, scene, _merge(points, ~lights, None), mesh)
    return FixedEmitterInputs(path, emitters["vertex"].count, scene, _merge(points, ~lights, emitters))
