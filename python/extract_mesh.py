from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import open3d as o3d
import imageio.v3 as iio

from config_cli import MESH_DEPTH_KEYS
from run_config import find_run_config, load_run_config
from tsdf_settings import (
    DepthFrame, add_tsdf_arguments, clean_depth, post_process_mesh,
    print_tsdf_settings, resolve_tsdf_settings, validate_options,
)


def parse_vector3(value: str) -> np.ndarray:
    values = [float(part.strip()) for part in value.split(",")]
    if len(values) != 3:
        raise ValueError(f"Expected 3 comma-separated values, got: {value}")
    return np.asarray(values, dtype=np.float64)


def normalize_vector(vector: np.ndarray, name: str) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1.0e-12:
        raise ValueError(f"Cannot normalize near-zero vector: {name}")
    return vector / norm


def get_named_child(parent: ET.Element, tag: str, name: str) -> ET.Element:
    child = parent.find(f"{tag}[@name='{name}']")
    if child is None:
        raise ValueError(f"Missing <{tag} name=\"{name}\"> in XML element {parent.tag}")
    return child


def get_named_float(parent: ET.Element, name: str) -> float:
    return float(get_named_child(parent, "float", name).attrib["value"])


def get_named_integer(parent: ET.Element, name: str) -> int:
    return int(get_named_child(parent, "integer", name).attrib["value"])


def lookat_to_opencv_world_to_camera(origin: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    # XML/Mitsuba-style lookat (Z-Up world):
    #   forward = target - origin
    #   up      = world-space camera up
    #
    # Open3D/OpenCV camera convention:
    #   +X right
    #   +Y down
    #   +Z forward
    forward = normalize_vector(target - origin, "forward")
    world_up = normalize_vector(up, "up")

    camera_right = normalize_vector(np.cross(forward, world_up), "camera_right")
    camera_down = normalize_vector(np.cross(forward, camera_right), "camera_down")

    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, 0] = camera_right
    camera_to_world[:3, 1] = camera_down
    camera_to_world[:3, 2] = forward
    camera_to_world[:3, 3] = origin

    return np.linalg.inv(camera_to_world)


def load_scene_xml_cameras(scene_xml: Path) -> dict[str, Open3DCamera]:
    scene_xml = scene_xml.expanduser().resolve()
    root = ET.parse(scene_xml).getroot()

    cameras: dict[str, Open3DCamera] = {}

    for sensor in root.findall("sensor[@type='perspective']"):
        camera_name = sensor.attrib.get("id")
        if camera_name is None:
            raise ValueError("Found perspective sensor without id attribute.")

        film = sensor.find("film")
        if film is None:
            raise ValueError(f"Camera {camera_name} is missing <film>.")

        width = get_named_integer(film, "width")
        height = get_named_integer(film, "height")

        fx = get_named_float(sensor, "fx")
        fy = get_named_float(sensor, "fy")
        cx = get_named_float(sensor, "cx")
        cy = get_named_float(sensor, "cy")

        lookat = sensor.find("transform[@name='to_world']/lookat")
        if lookat is None:
            raise ValueError(f"Camera {camera_name} is missing transform/to_world/lookat.")

        origin = parse_vector3(lookat.attrib["origin"])
        target = parse_vector3(lookat.attrib["target"])
        up = parse_vector3(lookat.attrib["up"])

        world_to_camera = lookat_to_opencv_world_to_camera(
            origin=origin,
            target=target,
            up=up,
        )

        cameras[camera_name] = Open3DCamera(
            name=camera_name,
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            world_to_camera=world_to_camera,
        )

    if not cameras:
        raise ValueError(f"No perspective cameras found in {scene_xml}")

    return cameras


def infer_cameras_xml(args: argparse.Namespace, run_config: dict) -> Path:
    assets_root = Path(run_config["assets_root"]).expanduser().resolve()
    scene_xml = Path(run_config["scene_xml"]).expanduser()

    if not scene_xml.is_absolute():
        scene_xml = assets_root / scene_xml

    if not scene_xml.is_file():
        raise FileNotFoundError(f"Could not find scene XML: {scene_xml}")

    return scene_xml.resolve()


@dataclass(frozen=True)
class Open3DCamera:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_camera: np.ndarray

    def intrinsic(self) -> o3d.camera.PinholeCameraIntrinsic:
        return o3d.camera.PinholeCameraIntrinsic(
            self.width,
            self.height,
            self.fx,
            self.fy,
            self.cx,
            self.cy,
        )


def as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def find_run_and_points(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()
    else:
        output_root = args.output_root.expanduser().resolve()
        if not output_root.is_dir():
            raise NotADirectoryError(f"--output-root is not a directory: {output_root}")

        candidates = [
            metrics_path
            for metrics_path in output_root.rglob("metrics.csv")
            if find_run_config(metrics_path.parent) is not None
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No run directories with metrics.csv found under {output_root}. "
                "Pass --run-dir explicitly."
            )
        run_dir = max(
            candidates,
            key=lambda metrics_path: (
                metrics_path.stat().st_mtime_ns,
                str(metrics_path.parent),
            ),
        ).parent

    if not run_dir.is_dir():
        raise NotADirectoryError(f"--run-dir is not a directory: {run_dir}")
    if find_run_config(run_dir) is None:
        raise FileNotFoundError(f"--run-dir is missing a saved run config: {run_dir}")

    if args.ply is None:
        points_path = run_dir / "points_final.ply"
    else:
        points_path = args.ply.expanduser().resolve()

    if not points_path.is_file():
        raise FileNotFoundError(f"PLY file does not exist: {points_path}")

    return run_dir, points_path


def path_relative_to_assets(path: Path, assets_root: Path) -> str:
    path = path.resolve()
    assets_root = assets_root.resolve()

    try:
        return str(path.relative_to(assets_root))
    except ValueError:
        return str(path)


def format_ply_override_value(value: float) -> str:
    return f"{value:.9g}"


def format_suffix_value(value: float) -> str:
    return f"{value:.9g}".replace("-", "m").replace(".", "p")


def _check_vertex_width(path: Path, index: int, width: int, expected: int) -> None:
    if width != expected:
        raise ValueError(
            f"{path}: vertex row {index} has {width} values, "
            f"but the header declares {expected} vertex properties. "
            "Re-export the point cloud before extracting a mesh."
        )


def write_points_with_property_overrides(points_path: Path, output_path: Path,
                                         property_values: dict[str, float]) -> Path:
    points_path = points_path.resolve()
    output_path = output_path.resolve()

    if points_path == output_path:
        raise ValueError("Refusing to overwrite the input point cloud while applying property overrides.")

    lines = points_path.read_text(encoding="utf-8").splitlines(keepends=True)

    header_end_index = None
    for line_index, line in enumerate(lines):
        if line.strip() == "end_header":
            header_end_index = line_index
            break

    if header_end_index is None:
        raise ValueError(f"{points_path} does not contain a valid PLY end_header line.")

    header_lines = lines[:header_end_index + 1]
    body_lines = lines[header_end_index + 1:]

    vertex_count = None
    vertex_property_names: list[str] = []
    current_element = None

    for header_line in header_lines:
        parts = header_line.strip().split()
        if not parts:
            continue

        if parts[0] == "format" and (len(parts) < 2 or parts[1] != "ascii"):
            raise ValueError("Applying property overrides currently supports ASCII PLY files only.")

        if parts[0] == "element":
            if len(parts) < 3:
                raise ValueError(f"Malformed PLY element line: {header_line.strip()}")
            current_element = parts[1]
            if current_element == "vertex":
                vertex_count = int(parts[2])
            continue

        if parts[0] == "property" and current_element == "vertex":
            if len(parts) < 3:
                raise ValueError(f"Malformed PLY property line: {header_line.strip()}")
            vertex_property_names.append(parts[-1])

    if vertex_count is None:
        raise ValueError(f"{points_path} does not contain a vertex element.")

    if len(body_lines) < vertex_count:
        raise ValueError(f"{points_path} has fewer vertex rows than declared in the header.")

    missing_property_names = [property_name for property_name in property_values if
                              property_name not in vertex_property_names]
    if missing_property_names:
        raise ValueError(f"{points_path} does not contain vertex properties: {', '.join(missing_property_names)}")

    property_column_indices = {
        property_name: vertex_property_names.index(property_name)
        for property_name in property_values
    }
    formatted_property_values = {
        property_name: format_ply_override_value(property_value)
        for property_name, property_value in property_values.items()
    }

    modified_vertex_lines: list[str] = []

    for vertex_line_index, vertex_line in enumerate(body_lines[:vertex_count]):
        values = vertex_line.strip().split()
        _check_vertex_width(points_path, vertex_line_index, len(values), len(vertex_property_names))

        for property_name, column_index in property_column_indices.items():
            values[column_index] = formatted_property_values[property_name]

        if vertex_line.endswith("\r\n"):
            newline = "\r\n"
        elif vertex_line.endswith("\n"):
            newline = "\n"
        else:
            newline = ""

        modified_vertex_lines.append(" ".join(values) + newline)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(header_lines + modified_vertex_lines + body_lines[vertex_count:]),
        encoding="utf-8",
    )

    return output_path


def validate_quaternion_surfel_ply(points_path: Path) -> None:
    points_path = points_path.resolve()

    required_vertex_properties = {
        "x", "y", "z",
        "rot_w", "rot_x", "rot_y", "rot_z",
        "su", "sv",
        "albedo_r", "albedo_g", "albedo_b",
        "opacity", "beta",
    }

    current_element = None
    vertex_property_names: list[str] = []
    vertex_count: int | None = None
    preceding_rows = 0
    ply_format: str | None = None

    with points_path.open("rb") as file:
        for line in file:
            stripped = line.decode("utf-8").strip()
            parts = stripped.split()

            if not parts:
                continue

            if parts[0] == "format":
                if len(parts) < 2:
                    raise ValueError(f"Malformed PLY format line in {points_path}")
                ply_format = parts[1]
                continue

            if parts[0] == "element":
                if len(parts) < 3:
                    raise ValueError(f"Malformed PLY element line in {points_path}: {stripped}")
                current_element = parts[1]
                count = int(parts[2])
                if count < 0:
                    raise ValueError(f"Negative PLY element count in {points_path}: {stripped}")
                if current_element == "vertex":
                    vertex_count = count
                elif vertex_count is None:
                    preceding_rows += count
                continue

            if parts[0] == "property" and current_element == "vertex":
                if len(parts) < 3:
                    raise ValueError(f"Malformed PLY property line in {points_path}: {stripped}")
                if parts[1] == "list":
                    raise ValueError(f"{points_path}: expected scalar surfel vertex properties")
                vertex_property_names.append(parts[-1])
                continue

            if stripped == "end_header":
                break
        else:
            raise ValueError(f"Missing PLY end_header in {points_path}")

        if ply_format != "ascii":
            raise ValueError(f"{points_path} is {ply_format!r}. Mesh extraction expects ASCII PLY.")
        if vertex_count is None:
            raise ValueError(f"{points_path} does not contain a vertex element.")

        available = set(vertex_property_names)
        emission = {"emission_r", "emission_g", "emission_b"}
        required_vertex_properties |= emission if available & emission else {"power"}
        missing = sorted(required_vertex_properties - available)
        if missing:
            raise ValueError(
                f"{points_path} is not in the quaternion surfel format. Missing vertex properties: "
                + ", ".join(missing)
                + "."
            )

        # tinyply reads whitespace-delimited tokens across line boundaries.
        # Check each row before it can borrow values from the next surfel.
        for _ in range(preceding_rows):
            if not file.readline():
                raise ValueError(f"{points_path} ends before the vertex data.")
        expected = len(vertex_property_names)
        for index in range(vertex_count):
            _check_vertex_width(points_path, index, len(file.readline().split()), expected)


def resolve_extraction_consensus(run_config: dict, override: bool | None) -> bool:
    if override is not None:
        return override
    mesh_setting = run_config.get("optimization_config", {}).get("mesh_extraction_use_slab_consensus")
    if mesh_setting is not None:
        return mesh_setting
    return run_config["renderer_settings"].get("surface_depth_use_slab_consensus", False)


def load_renderer(run_dir: Path, points_path: Path, *, median_depth_retain_last_hit: bool = False,
                  surface_depth_use_slab_consensus: bool | None = None):
    import pale
    run_config = load_run_config(run_dir)

    assets_root = Path(run_config["assets_root"]).resolve()
    scene_xml = run_config["scene_xml"]
    from config_checkpoint import saved_renderer_settings
    renderer_settings = saved_renderer_settings(run_config)
    # Saved runs predating material selection used diffuse surfels.
    renderer_settings.setdefault("surfel_bsdf", "lambertian")
    # Extraction has its own policy; keep saved training/normal-map settings intact.
    renderer_settings["median_depth_retain_last_hit"] = median_depth_retain_last_hit
    renderer_settings["surface_depth_use_slab_consensus"] = resolve_extraction_consensus(
        run_config, surface_depth_use_slab_consensus)
    if getattr(pale, "SUPPORTS_SINGLE_CAMERA_BUFFERS", False):
        renderer_settings["single_camera_buffers"] = True
    pointcloud_path = path_relative_to_assets(points_path, assets_root)

    return pale.Renderer(
        str(assets_root),
        scene_xml,
        pointcloud_path,
        renderer_settings,
    ), run_config


def get_camera_names(renderer, args: argparse.Namespace) -> list[str]:
    if args.camera_names is not None:
        return [name.strip() for name in args.camera_names.split(",") if name.strip()]

    # render_hooks imports PyTorch, whose bundled ROCm libraries can conflict
    # with the system HIP runtime already loaded by this renderer.
    camera_names = renderer.get_training_camera_names()
    if isinstance(camera_names, dict):
        return list(camera_names.keys())

    return list(camera_names)


def sanitize_color(image: np.ndarray) -> np.ndarray:
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)

    if image.max(initial=0.0) <= 1.5:
        image = 255.0 * np.clip(image, 0.0, 1.0)
    else:
        image = np.clip(image, 0.0, 255.0)

    return np.ascontiguousarray(image.astype(np.uint8))


def depth_to_visualization(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    depth_u8 = np.zeros(depth.shape, dtype=np.uint8)

    if not np.any(valid):
        return depth_u8

    valid_depth = depth[valid]
    lower = float(valid_depth.min(initial=0.0))
    upper = float(valid_depth.max(initial=lower))

    if upper <= lower:
        depth_u8[valid] = 255
        return depth_u8

    normalized = np.clip((depth - lower) / (upper - lower), 0.0, 1.0)
    depth_u8[valid] = (255.0 * normalized[valid]).astype(np.uint8)
    return depth_u8


def save_extraction_render_images(
        output_dir: Path,
        camera_name: str,
        color: np.ndarray,
        depth: np.ndarray,
        depth_key: str,
        name_suffix: str,
) -> None:
    suffix = f"{name_suffix}_" if name_suffix else ""
    color_path = output_dir / f"render_{suffix}{camera_name}.png"
    depth_path = output_dir / f"{depth_key}_{suffix}{camera_name}.png"

    output_dir.mkdir(parents=True, exist_ok=True)
    iio.imwrite(color_path.as_posix(), color)
    iio.imwrite(depth_path.as_posix(), depth_to_visualization(depth))


class PaleExtractor:
    def __init__(
            self,
            renderer,
            cameras: dict[str, Open3DCamera],
            camera_names: list[str],
            depth_key: str,
            depth_provenance: bool = False,
    ):
        self.renderer = renderer
        self.cameras = cameras
        self.camera_names = camera_names
        self.depth_key = depth_key
        if depth_provenance and depth_key != 'median_depth':
            raise ValueError('Depth provenance requires median_depth')
        self.depth_provenance = depth_provenance
        self.forward_out = None

    def reconstruction(self) -> None:
        options = {}
        # TSDF needs color and the selected depth. The front-depth policy
        # additionally estimates its grid from median depth.
        fields = {"image", self.depth_key}
        if self.depth_provenance:
            options["depth_provenance"] = True
            fields.add("median_primitive_index")
        if self.depth_key == "front_depth":
            options["front_depth"] = True
            fields.add("median_depth")
        self.forward_out = {}
        for name in self.camera_names:
            if len(self.cameras) > 1:
                options["camera_name"] = name
            frame = self.renderer.render_forward(**options)[name]
            self.forward_out[name] = {key: frame[key] for key in fields}

    def depth_frames(self, depth_key: str | None = None) -> list[DepthFrame]:
        if self.forward_out is None:
            raise RuntimeError('Call reconstruction() before depth_frames().')
        depth_key = depth_key or self.depth_key
        frames = []
        for camera_name in self.camera_names:
            camera_output = self.forward_out.get(camera_name)
            if camera_output is None or depth_key not in camera_output:
                raise RuntimeError(f'{camera_name}: missing {depth_key} renderer output')
            camera = self.cameras[camera_name]
            depth = as_numpy(camera_output[depth_key])
            if depth.shape != (camera.height, camera.width):
                raise RuntimeError(f'{camera_name}: depth/camera size mismatch: {depth.shape}')
            frames.append(
                DepthFrame(camera_name, depth, camera.fx, camera.fy, camera.cx, camera.cy, camera.world_to_camera))
        return frames

    def extract_mesh_bounded(
            self,
            voxel_size: float,
            sdf_trunc: float,
            depth_trunc: float,
            render_output_dir: Path | None = None,
            render_name_suffix: str = "",
    ) -> o3d.geometry.TriangleMesh:
        if self.forward_out is None:
            raise RuntimeError("Call reconstruction() before extract_mesh_bounded().")

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

        integrated_count = 0

        for camera_name in self.camera_names:
            if camera_name not in self.forward_out:
                print(f"Skipping {camera_name}: missing renderer output")
                continue

            if camera_name not in self.cameras:
                print(f"Skipping {camera_name}: missing camera metadata")
                continue

            camera = self.cameras[camera_name]
            camera_output = self.forward_out[camera_name]

            color = as_numpy(camera_output["image"])[..., :3]
            depth = as_numpy(camera_output[self.depth_key])

            if depth.shape != (camera.height, camera.width):
                raise RuntimeError(
                    f"Depth/camera size mismatch for {camera_name}: "
                    f"depth={depth.shape}, camera={(camera.height, camera.width)}"
                )

            color = sanitize_color(color)
            depth = clean_depth(depth, depth_trunc)

            if self.depth_provenance:
                identities = as_numpy(camera_output['median_primitive_index'])
                if np.any(identities[depth > 0] == np.iinfo(np.uint32).max):
                    raise RuntimeError(f'{camera_name}: this renderer path does not supply depth identities')
                if render_output_dir is not None:
                    provenance_dir = render_output_dir / 'depth_provenance'
                    provenance_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(provenance_dir / f'{camera_name}{render_name_suffix}.npz',
                                        depth=depth, primitive_index=identities,
                                        world_to_camera=camera.world_to_camera,
                                        intrinsics=[camera.fx, camera.fy, camera.cx, camera.cy])

            if render_output_dir is not None:
                save_extraction_render_images(
                    output_dir=render_output_dir / "renders",
                    camera_name=camera_name,
                    color=color,
                    depth=depth,
                    depth_key=self.depth_key,
                    name_suffix=render_name_suffix,
                )

            if np.count_nonzero(depth) == 0:
                print(f"Skipping {camera_name}: no valid depth")
                continue

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(color),
                o3d.geometry.Image(depth),
                depth_scale=1.0,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
            )

            volume.integrate(
                rgbd,
                camera.intrinsic(),
                camera.world_to_camera,
            )

            integrated_count += 1

        if integrated_count == 0:
            raise RuntimeError("TSDF integration used zero cameras.")

        print(f"Integrated {integrated_count} RGB-D frames")

        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh


def reuse_voxel_size(args, mesh_path: Path) -> float:
    """Keep normal transfer in the units of the original fusion grid."""
    if args.voxel_size > 0:
        return args.voxel_size
    metadata = args.tsdf_settings
    if metadata is None:
        stem = mesh_path.stem
        suffix = ""
        for prefix in ("fuse_post", "fuse"):
            if stem == prefix or stem.startswith(prefix + "_"):
                suffix = stem[len(prefix):]
                break
        metadata = mesh_path.with_name(f"extraction{suffix}.json")
    if not metadata.is_file():
        raise ValueError("Learned normals on a reused mesh need extraction.json, --tsdf-settings or --voxel-size")
    data = json.loads(metadata.read_text())
    return float(data.get("tsdf", data)["voxel_size"])


def prepare_export_mesh(mesh, cluster_count: int, min_triangles: int):
    """Preserve every raw face unless component filtering was explicitly selected."""
    if cluster_count or min_triangles:
        return post_process_mesh(mesh, cluster_to_keep=cluster_count,
                                 min_cluster_triangles=min_triangles)
    mesh.compute_vertex_normals()
    return mesh


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PALE TSDF extraction with depth-driven scale selection for objects and scenes")

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "Optimization run directory containing a saved run config. If omitted, "
            "the run with the most recently updated metrics.csv is selected."
        ),
    )
    parser.add_argument(
        "--output-root",
        "-o",
        type=Path,
        default=Path("OptimizationOutput"),
        help="Root searched recursively for the latest metrics.csv when --run-dir is omitted.",
    )
    parser.add_argument(
        "--ply",
        type=Path,
        default=None,
        help=(
            "Use this PLY instead of <run-dir>/points_final.ply. "
            "The selected run directory still provides the scene and renderer configuration."
        ),
    )
    parser.add_argument("--camera-names", type=str, default=None)

    parser.add_argument("--skip_mesh", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--mesh-output-subdir",
        type=Path,
        default=Path("mesh"),
        help=(
            "Mesh output folder. Relative paths are interpreted inside the run directory. "
            "Use this for iteration checkpoints so they do not overwrite mesh/fuse_post.ply."
        ),
    )

    add_tsdf_arguments(parser)
    parser.add_argument("--export-gltf", action=argparse.BooleanOptionalAction, default=True,
                        help="Export reconstruction.glb with a UV albedo texture.")
    parser.add_argument("--export-lights", action=argparse.BooleanOptionalAction, default=True,
                        help="Include beta-surfel area lights in reconstruction.glb.")
    parser.add_argument("--texture-size", default=1024, type=int,
                        help="Width and height of the reconstructed albedo texture in pixels.")
    parser.add_argument("--uv-partitions", default=30, type=int,
                        help="UV unwrap partitions (0: automatic; 1: single partition). More partitions add UV seams.")
    parser.add_argument("--uv-threads", default=8, type=int,
                        help="UV unwrap CPU threads (0: automatic, up to 8).")
    parser.add_argument("--export-cameras", action=argparse.BooleanOptionalAction, default=False,
                        help="Include scene cameras in reconstruction.glb.")
    parser.add_argument("--meters-per-unit", default=1.0, type=float,
                        help="Scale positions and emitter radii into meters for GLB export.")
    parser.add_argument("--reuse-mesh", type=Path, default=None,
                        help="Bake/export an existing mesh instead of rerunning TSDF extraction.")

    parser.add_argument("--depth-key", default="median_depth", choices=MESH_DEPTH_KEYS,
                        help="front_depth uses the 35%% opacity crossing on rays reaching 65%%.")
    parser.add_argument("--learned-normals", action=argparse.BooleanOptionalAction, default=None,
                        help="Transfer fitted surfel orientations to mesh vertices. Defaults to the saved run setting.")
    parser.add_argument('--save-depth-provenance', action='store_true',
                        help='Save the row ID of the surfel selecting each median-depth layer.')
    parser.add_argument("--surface-depth-use-slab-consensus", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the run's surface depth estimator for this extraction.")
    parser.add_argument("--median-depth-retain-last-hit", action=argparse.BooleanOptionalAction, default=True,
                        help="Retain the last valid hit when opacity never reaches the median depth threshold.")
    parser.add_argument(
        "--force-opacity-one",
        "--force_opacity_1",
        action="store_true",
        help="Write a derived point cloud with opacity=1.0 for all surfels before rendering/extracting the mesh.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Write a derived point cloud with this beta value for all surfels before rendering/extracting the mesh.",
    )

    args = parser.parse_args(argv)
    try:
        validate_options(args)
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == "__main__":
    args = parse_args()

    run_dir, points_path = find_run_and_points(args)
    if args.learned_normals is None:
        args.learned_normals = load_run_config(run_dir).get("optimization_config", {}).get(
            "mesh_export_learned_normals", False)

    mesh_dir = args.mesh_output_subdir
    if not mesh_dir.is_absolute():
        mesh_dir = run_dir / mesh_dir
    os.makedirs(mesh_dir, exist_ok=True)

    point_property_overrides: dict[str, float] = {}
    mesh_name_suffix_parts: list[str] = []

    if args.force_opacity_one:
        point_property_overrides["opacity"] = 1.0
        mesh_name_suffix_parts.append("opacity_1")

    if args.beta is not None:
        point_property_overrides["beta"] = args.beta
        mesh_name_suffix_parts.append(f"beta_{format_suffix_value(args.beta)}")

    mesh_name_suffix = f"_{'_'.join(mesh_name_suffix_parts)}" if mesh_name_suffix_parts else ""

    if point_property_overrides:
        points_path = write_points_with_property_overrides(
            points_path=points_path,
            output_path=mesh_dir / f"points{mesh_name_suffix}.ply",
            property_values=point_property_overrides,
        )
        print(f"Using property-overridden point cloud {points_path}")

    validate_quaternion_surfel_ply(points_path)

    if args.reuse_mesh is not None:
        # A saved mesh/point checkpoint needs no renderer initialization or GPU.
        from gltf_export import export_reconstruction_glb, load_surfel_parameters, transfer_surfel_normals

        reuse_path = args.reuse_mesh.expanduser().resolve()
        if not reuse_path.is_file():
            raise FileNotFoundError(reuse_path)
        if args.export_gltf:
            saved_config = load_run_config(run_dir)
            export_cameras = []
            if args.export_cameras:
                available_cameras = load_scene_xml_cameras(infer_cameras_xml(args, saved_config))
                selected = ([name.strip() for name in args.camera_names.split(",") if name.strip()]
                            if args.camera_names else list(available_cameras))
                export_cameras = [available_cameras[name] for name in selected]
            reused = o3d.io.read_triangle_mesh(str(reuse_path))
            parameters = load_surfel_parameters(points_path)
            if args.learned_normals:
                transfer_surfel_normals(reused, parameters, reuse_voxel_size(args, reuse_path))
            export_reconstruction_glb(
                reused, parameters,
                mesh_dir / f"reconstruction{mesh_name_suffix}.glb",
                preserve_vertex_normals=args.learned_normals,
                emitter_response_matrix=saved_config.get("renderer_settings", {}).get("emitter_response_matrix"),
                surfel_bsdf=saved_config.get("renderer_settings", {}).get("surfel_bsdf", "lambertian"),
                cameras=export_cameras, texture_size=args.texture_size,
                uv_partitions=args.uv_partitions, uv_threads=args.uv_threads,
                meters_per_unit=args.meters_per_unit, include_lights=args.export_lights,
            )
        raise SystemExit(0)

    if args.depth_key == "front_depth":
        # Scale the grid with the unrefined median, as in the paired extraction.
        args.median_depth_retain_last_hit = False
        args.surface_depth_use_slab_consensus = False
    renderer, run_config = load_renderer(
        run_dir, points_path, median_depth_retain_last_hit=args.median_depth_retain_last_hit,
        surface_depth_use_slab_consensus=args.surface_depth_use_slab_consensus)

    cameras_path = infer_cameras_xml(args, run_config)
    cameras = load_scene_xml_cameras(cameras_path)
    camera_names = get_camera_names(renderer, args)

    print(f"Using cameras {cameras_path}")

    print(f"Extracting mesh from {run_dir}")
    print(f"Using point cloud {points_path}")
    print(f"Rendering {len(camera_names)} cameras")

    pale_extractor = PaleExtractor(
        renderer=renderer,
        cameras=cameras,
        camera_names=camera_names,
        depth_key=args.depth_key,
        depth_provenance=args.save_depth_provenance,
    )

    if not args.skip_mesh:
        print("export mesh ...")

        pale_extractor.reconstruction()

        grid_depth = "median_depth" if args.depth_key == "front_depth" else args.depth_key
        tsdf = resolve_tsdf_settings(pale_extractor.depth_frames(grid_depth), args)
        print_tsdf_settings(tsdf)

        mesh = pale_extractor.extract_mesh_bounded(
            voxel_size=tsdf['voxel_size'],
            sdf_trunc=tsdf['sdf_trunc'],
            depth_trunc=tsdf['depth_trunc'],
            render_output_dir=mesh_dir,
            render_name_suffix=mesh_name_suffix.lstrip("_"),
        )

        mesh_path = mesh_dir / f"fuse{mesh_name_suffix}.ply"
        if not len(mesh.triangles):
            raise RuntimeError('TSDF produced an empty mesh; inspect rendered depths and extraction settings')
        if not o3d.io.write_triangle_mesh(str(mesh_path), mesh):
            raise RuntimeError(f'Could not save {mesh_path}')
        print(f"mesh saved at {mesh_path}")

        mesh_post = prepare_export_mesh(mesh, args.num_cluster, args.min_cluster_triangles)

        normal_info = {"source": "mesh_faces"}
        if args.learned_normals:
            from gltf_export import load_surfel_parameters, transfer_surfel_normals
            normal_info = transfer_surfel_normals(mesh_post, load_surfel_parameters(points_path), tsdf["voxel_size"])
            print(f"Transferred learned normals to {normal_info['supported_vertices']:,} of "
                  f"{normal_info['vertices']:,} vertices", flush=True)

        mesh_post_path = mesh_dir / f"fuse_post{mesh_name_suffix}.ply"
        if not o3d.io.write_triangle_mesh(str(mesh_post_path), mesh_post):
            raise RuntimeError(f'Could not save {mesh_post_path}')
        print(f"mesh post processed saved at {mesh_post_path}")
        metadata = {'renderer': 'pale', 'points': str(points_path.resolve()), 'depth_key': args.depth_key,
                    'tsdf_grid_depth_key': grid_depth, 'vertex_normals': normal_info,
                    'depth_provenance': args.save_depth_provenance,
                    'surface_depth_use_slab_consensus': resolve_extraction_consensus(
                        run_config, args.surface_depth_use_slab_consensus),
                    'median_depth_retain_last_hit': args.median_depth_retain_last_hit,
                    'tsdf': tsdf, 'num_cluster': args.num_cluster,
                    'min_cluster_triangles': args.min_cluster_triangles,
                    'raw_triangles': len(mesh.triangles), 'post_triangles': len(mesh_post.triangles)}
        if args.depth_key == "front_depth":
            metadata["front_depth"] = {"opacity": 0.35, "minimum_coverage": 0.65,
                                       "valid_pixels": {f.name: int(np.count_nonzero(f.depth > 0))
                                                        for f in pale_extractor.depth_frames()}}
        (mesh_dir / f'extraction{mesh_name_suffix}.json').write_text(json.dumps(metadata, indent=2))
        print(f"Triangles: {len(mesh.triangles):,} raw, {len(mesh_post.triangles):,} after requested cleanup")

    if args.export_gltf and not args.skip_mesh:
        from gltf_export import export_reconstruction_glb

        export_reconstruction_glb(
            mesh_post,
            renderer.get_point_parameters(),
            mesh_dir / f"reconstruction{mesh_name_suffix}.glb",
            preserve_vertex_normals=args.learned_normals,
            emitter_response_matrix=run_config["renderer_settings"].get("emitter_response_matrix"),
            surfel_bsdf=run_config["renderer_settings"].get("surfel_bsdf", "lambertian"),
            cameras=[cameras[name] for name in camera_names if name in cameras] if args.export_cameras else (),
            texture_size=args.texture_size,
            uv_partitions=args.uv_partitions, uv_threads=args.uv_threads,
            meters_per_unit=args.meters_per_unit, include_lights=args.export_lights,
        )
