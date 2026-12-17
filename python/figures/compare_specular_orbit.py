#!/usr/bin/env python3
"""Render a synchronized specular turntable. Requires NumPy, FFmpeg, Blender,
a PALE Python environment and each baseline's native Gaussian rasterizer.
Pass --python-2dgs / --python-pgsr for separate baseline environments.
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
WORKER = HERE / "specular_orbit_worker.py"
SSD_WORKER = HERE.parent / "experiments/ssd_gs/orbit.py"
BASELINE_ITERATIONS = {"2dgs": 7000, "pgsr": 30000}
PANELS = (
    ("blender", "Blender reference"),
    ("pbdr", "PBdR (Ours)"),
    ("pgsr", "PGSR"),
    ("2dgs", "2DGS"),
)
RADIOSITY_PANELS = (*PANELS[:2], ("radiosity_gs", "RadiosityGS"), *PANELS[2:])


def camera_path(cameras, count, size, elevation):
    # Intersect the training cameras' optical axes in least squares.
    positions = np.array([c["position"] for c in cameras])
    axes = np.array([c["rotation"] for c in cameras])[:, :, 2]
    planes = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    center = np.linalg.solve(planes.sum(axis=0), (planes @ positions[..., None]).sum(axis=0)).ravel()
    offsets = positions - center
    radius = np.median(np.linalg.norm(offsets, axis=1))
    azimuth = math.atan2(offsets[0, 1], offsets[0, 0])
    el = math.radians(elevation)
    frames = []
    for i in range(count):
        theta = azimuth + 2 * math.pi * i / count
        direction = np.array([math.cos(el)*math.cos(theta), math.cos(el)*math.sin(theta), math.sin(el)])
        frames.append((center + radius * direction).tolist())
    return dict(center=center.tolist(), positions=frames, size=size,
                focal=cameras[0]["fy"] * size / cameras[0]["height"])


def training_view_count(metrics, cameras):
    """Count cameras actually sampled by PBdR and check the shared training set."""
    with metrics.open(newline="") as stream:
        reader = csv.reader(stream)
        column = next(reader).index("active_camera_name")
        used = {row[column] for row in reader if row and row[column]}
    if not used or used != {Path(camera["img_name"]).stem for camera in cameras}:
        raise ValueError(f"{metrics} and the orbit camera list have different training views")
    return len(used)


def header_height(size):
    return max(32, 2 * round(size * .055))


def encoded_panel_size(size, columns, max_width):
    """Keep the rendered PNGs full size and fit even, square panels in the MP4."""
    if max_width is None:
        return size
    if max_width < 2 * columns:
        raise ValueError("Video width must allow at least two pixels per panel")
    return min(size, 2 * (max_width // (2 * columns)))


def check_rgb_video(video, count, fps, size, panels=PANELS, *, mesh_row=False):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
                            "-of", "json", str(video)], check=True, stdout=subprocess.PIPE, text=True)
    width, height = len(panels) * size, size * (2 if mesh_row else 1) + header_height(size)
    streams = json.loads(probe.stdout)["streams"]
    if streams:
        stream = streams[0]
        rate = stream.get("avg_frame_rate")
        if ((stream["width"], stream["height"]) == (width, height)
                and stream.get("nb_read_frames") == str(count)
                and rate and rate != "0/0" and Fraction(rate) == fps):
            return
    raise ValueError(f"--rgb-video must be {width}x{height} with {count} frames at {fps} fps")


def encode(work, count, fps, size, output, *, mesh_row=False, rgb_video=None, background_gray=0.0,
           panels=PANELS, crf=17, keyint=None, source_size=None, training_views=None):
    header = header_height(size)
    resize = source_size is not None and source_size != size
    scale = f"scale={size}:{size}:flags=lanczos,setsar=1"
    header_color = "0x292929" if background_gray else "black"
    filters = []
    inputs = []
    if rgb_video is None:
        for i, (method, label) in enumerate(panels):
            inputs.extend(["-threads", "2", "-framerate", str(fps), "-i", str(work / method / "%05d.png")])
            prefix = scale + "," if resize else ""
            title = f"[{i}:v]{prefix}pad=iw:ih+{header}:0:{header}:color={header_color},"
            left = 0
            if i == 0 and training_views is not None:
                # Share the first header so the annotation never covers the reference image.
                left = round(size * .40)
                views = "view" if training_views == 1 else "views"
                title += (f"drawtext=text='{training_views} training {views}':fontsize={round(size*.041)}:"
                          f"fontcolor=0x9bd9ff:x=({left}-tw)/2:y=({header}-ascent)/2,"
                          f"drawbox=x={left}:y={round(header*.23)}:w={max(1, round(size*.002))}:"
                          f"h={round(header*.54)}:color=0x505b66:t=fill,")
            filters.append(title + f"drawtext=text='{label}':fontsize={round(header*.54)}:"
                           f"fontcolor=white:x=(w+{left}-tw)/2:y=({header}-th)/2[p{i}]")
        columns = "".join(f"[p{i}]" for i in range(len(panels)))
        filters.append(f"{columns}hstack=inputs={len(panels)}:shortest=1[rgb]")
        rgb = "[rgb]"
        mesh_input = len(panels)
    else:
        inputs.extend(["-i", str(rgb_video)])
        rgb = "[0:v]"
        if resize:
            filters.append(f"[0:v]scale={len(panels)*size}:{size+header}:flags=lanczos,setsar=1[rgb]")
            rgb = "[rgb]"
        mesh_input = 1
    output_stream = rgb
    if mesh_row:
        for method, _ in panels:
            inputs.extend(["-threads", "2", "-framerate", str(fps), "-i", str(work / "mesh" / method / "%05d.png")])
        if resize:
            for i in range(len(panels)):
                filters.append(f"[{mesh_input+i}:v]{scale}[m{i}]")
        columns = "".join(f"[m{i}]" if resize else f"[{mesh_input+i}:v]" for i in range(len(panels)))
        filters.append(f"{columns}hstack=inputs={len(panels)}:shortest=1[mesh]")
        filters.append(f"{rgb}[mesh]vstack=inputs=2:shortest=1[v]")
        output_stream = "[v]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex_threads", "1",
                    "-filter_complex", ";".join(filters), "-map", output_stream, "-frames:v", str(count),
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    *(["-g", str(keyint)] if keyint else []),
                    "-movflags", "+faststart", str(output)], check=True)


def panel_key(settings, *files):
    """Include actual input content, since a run can be replaced without changing its path."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in files:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def valid_frames(folder, count, size):
    for i in range(count):
        try:
            with (folder / f"{i:05d}.png").open("rb") as stream:
                header = stream.read(24)
                if (header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) != 24
                        or struct.unpack(">II", header[16:]) != (size, size)):
                    return False
                stream.seek(-12, 2)
                if stream.read(8) != b"\0\0\0\0IEND":
                    return False
        except OSError:
            return False
    return True


def preset_args(options):
    result = []
    for name, value in options.items():
        if value is not None and value is not False:
            result.append("--" + name.replace("_", "-"))
            if value is not True:
                result.append(os.path.expanduser(str(value)))
    return result


def final_inputs(folder, scene, iteration):
    """Resolve the RGB snapshot paired with a smooth study's exported surface."""
    entry = json.loads((folder / "result.json").read_text())["scenes"][scene]
    run = folder.parent / "runs" / entry["fit"]
    points = run / f"mesh_inputs/iter_{iteration:05d}_before_topology_update.ply"
    mesh = folder / scene / "surface.ply"
    receipt = json.loads((mesh.parent / "normals.json").read_text())
    if receipt["inputs"]["mesh"] != entry["geometry_sha256"]:
        raise ValueError(f"{scene} exported surface does not match the scored geometry")
    for path, digest in [(points, receipt["inputs"]["points"]), (mesh, receipt["mesh"])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} does not match the surface export receipt")
    print(f"{scene}: {entry['fit']} at {iteration}, CD × 100 = {entry['revised']:.5f}, mesh {mesh}", flush=True)
    return run, points, mesh


def checkpoint_inputs(run, iteration):
    """Use the precise point snapshot recorded by an in-training mesh extraction."""
    folder = run / f"mesh_checkpoints/iter_{iteration:05d}"
    receipt = json.loads((folder / "extraction.json").read_text())
    points = run / f"mesh_inputs/iter_{iteration:05d}_before_topology_update.ply"
    if Path(receipt["points"]).resolve() != points.resolve():
        raise ValueError(f"{folder} was extracted from different points: {receipt['points']}")
    return points, folder / "fuse_post.ply"


def completed_radiosity(root, scene):
    """Prefer a complete, scored AAU result to the preset's intermediate checkpoint."""
    model = Path(root).expanduser() / scene
    score = model / "measure/30000/geometry.json"
    mesh = model / "train/ours_30000/fuse_post.ply"
    cloud = model / "point_cloud/iteration_30000"
    rig = model / "input/fixed_point_lights.json"
    if not all(p.is_file() for p in (score, mesh, rig, model / "cfg_args",
                                     cloud / "point_cloud.ply", cloud / "light_sources.pth")):
        return {}
    row = json.loads(score.read_text())
    if (row["iteration"] != 30000 or row["mesh_sha256"] != hashlib.sha256(mesh.read_bytes()).hexdigest()
            or row["rig_sha256"] != hashlib.sha256(rig.read_bytes()).hexdigest()):
        raise ValueError(f"{scene} RadiosityGS model does not match its 30k score")
    return {"radiosity_model": str(model), "iteration_radiosity": 30000}


def ssd_inputs(root, scene):
    """Pair a scored 30k SSD-GS surface with the exact native shading checkpoint."""
    root = root.resolve()
    array = (root / "train-30k.job").read_text().strip()
    if not array.isdecimal():
        raise ValueError("Invalid SSD-GS array ID")
    measure = root / scene / "measure/30000"
    score = json.loads((measure / "geometry.json").read_text())
    run = root / "runs" / array / scene
    mesh = measure / "fuse_post.ply"
    checkpoint = run / "chkpnt30000.pth"
    if (score["scene"], score["iteration"], score["job"]) != (scene, 30000, array):
        raise ValueError(f"{scene} SSD-GS score belongs to another fit")
    for path, key in [(checkpoint, "checkpoint_sha256"), (mesh, "mesh_sha256"),
                      (root / "inputs" / scene / "fixed_point_lights.json", "rig_sha256"),
                      (run / "settings.json", "settings_sha256"),
                      (measure / "extraction.json", "extraction_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != score[key]:
            raise ValueError(f"{path} differs from the scored SSD-GS fit")
    return checkpoint, mesh


def record_video(work, a, panels, output, *, video_size=None, training_views=None):
    """Keep a receipt for each verified video, optionally updating the frame viewer."""
    cache = a.cache_dir.resolve()
    view = dict(scene=a.scene, folder=work.relative_to(cache).as_posix(), size=a.size,
                count=a.frames, fps=a.fps, panels=panels, video=output.as_uri(), video_only=a.video_only)
    if video_size is not None:
        view["video_panel_size"] = video_size
    if training_views is not None:
        view["training_views"] = training_views
    with tempfile.TemporaryDirectory(dir=cache, prefix=".receipt-") as tmp:
        separate = a.video_only and any(name == "ssd_gs" for name, _ in panels)
        variant = f"-{video_size}px" if video_size and video_size != a.size else ""
        info = Path(tmp) / (f"video-ssdgs{variant}.json" if separate else "view.json")
        info.write_text(json.dumps(view, indent=2) + "\n")
        info.replace(work.parent / info.name)
        if a.video_only:
            return
        entries = [json.loads(p.read_text()) for p in sorted(cache.glob("*/view.json"), reverse=True)]
        views = [v for v in entries if not v.get("video_only")]
        template = (HERE / "orbit_inspector.html").read_text()
        html = Path(tmp) / "inspect.html"
        html.write_text(template.replace("/*ORBIT_DATA*/[]", json.dumps(views).replace("<", "\\u003c")))
        html.replace(cache / html.name)
    print(cache / "inspect.html", flush=True)


def main(argv=None):
    # A preset describes one or more scenes. Explicit CLI values override its defaults.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--preset", type=Path)
    selector.add_argument("--scene")
    selected, overrides = selector.parse_known_args(argv)
    if selected.preset:
        config = json.loads(selected.preset.read_text())
        scenes = config["scenes"]
        if selected.scene and selected.scene not in scenes:
            selector.error(f"No {selected.scene} scene in {selected.preset}")
        if not selected.scene and len(scenes) > 1 and any(x.split("=")[0] in
                ("--output", "--run-dir", "--points", "--mesh-pbdr", "--radiosity-model") for x in overrides):
            selector.error("Select a single --scene to override model paths or output")
        for scene in ([selected.scene] if selected.scene else scenes):
            settings = {**config.get("defaults", {}), **scenes[scene]}
            completed = settings.pop("completed_radiosity_root", None)
            if completed and not any(arg.split("=")[0] in ("--radiosity-model", "--iteration-radiosity")
                                     for arg in overrides):
                settings.update(completed_radiosity(completed, scene))
            render_scene(["--scene", scene, *preset_args(settings), *overrides])
    else:
        render_scene(argv)


def render_scene(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--preset", type=Path, help="JSON with defaults and scenes. Optionally select one --scene")
    parser.add_argument("--root", type=Path, default=Path.home() / "ValeDrive/phd/pbdr")
    parser.add_argument("--scene", default="teapot")
    parser.add_argument("--points", type=Path, help="Override results/specular_pbdr/SCENE/points_final.ply")
    parser.add_argument("--run-dir", type=Path, help="PBdR settings, points_final.ply and mesh from one run")
    parser.add_argument("--use-mesh-checkpoint", action="store_true",
                        help="Use the matched points and mesh at --iteration-pbdr in --run-dir")
    parser.add_argument("--pbdr-final", type=Path, help="Study final/ with result.json and per-scene surface receipts")
    parser.add_argument("--cache-dir", type=Path, help="Reuse unchanged RGB and mesh columns by scene and resolution")
    parser.add_argument("--encode-only", action="store_true", help="Require a complete matching cache, with no rendering")
    parser.add_argument("--render-only", action="store_true", help="Cache requested frames and skip encoding")
    parser.add_argument("--inspect-only", action="store_true", help="Verify existing movies and rebuild the PNG viewer")
    parser.add_argument("--video-only", action="store_true", help="Publish just the MP4 without updating the frame viewer")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--crf", type=int, default=17, help="H.264 quality, lower retains more detail")
    parser.add_argument("--keyint", type=int, help="Maximum number of frames between keyframes")
    parser.add_argument("--iteration-pbdr", type=int, help="Step for the PBdR heading when labeling training iterations")
    parser.add_argument("--label-iterations", action="store_true", help="Include training steps in each method heading")
    parser.add_argument("--label-training-views", action="store_true",
                        help="Show the shared training camera count from PBdR metrics in the top left")
    parser.add_argument("--output", type=Path, help="Default: SCENE-specular.mp4, with a -with-meshes suffix for two rows")
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, default=480, help="Even pixel width and height per panel")
    parser.add_argument("--max-video-width", type=int, help="Cap MP4 width without changing the source frames")
    parser.add_argument("--elevation", type=float, default=20)
    parser.add_argument("--ev", type=float, default=0, help="Shared Blender display exposure in stops")
    parser.add_argument("--background-gray", type=float, default=0.0,
                        help="Scene-linear gray for the RGB camera background (black by default)")
    parser.add_argument("--pbdr-spp", type=int, help="Override PBdR path samples per pixel (standalone PLY default: 64)")
    parser.add_argument("--pbdr-denoise", action="store_true", help="Apply OIDN to PBdR's linear RGB before display conversion")
    parser.add_argument("--mesh-row", action="store_true", help="Place a solid-shaded mesh orbit below the RGB orbit")
    parser.add_argument("--rgb-video", type=Path, help="Reuse an RGB orbit with the same cameras, frame count, size and fps, and add the mesh row")
    parser.add_argument("--mesh-pbdr", type=Path, help="Override the PBdR fuse_post.ply next to the points checkpoint")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--cycles-device", choices=("CPU", "CUDA", "OPTIX", "HIP", "METAL", "ONEAPI"))
    parser.add_argument("--python-pbdr", default=sys.executable)
    parser.add_argument("--pale-path", type=Path, help="Directory containing the PALE extension")
    parser.add_argument("--radiosity-model", type=Path, help="Include the RadiosityGS model with its calibrated input rig")
    parser.add_argument("--iteration-radiosity", type=int, default=30000)
    parser.add_argument("--python-radiosity", default=sys.executable)
    parser.add_argument("--repo-radiosity", type=Path, default=Path.home() / "phd/pbdr/RadiosityGS")
    parser.add_argument("--ssd-gs-root", type=Path, help="Include the scored 30k SSD-GS batch")
    parser.add_argument("--python-ssd-gs", default=sys.executable, help="Python for the staged SSD-GS CUDA extensions")
    for method, iteration in BASELINE_ITERATIONS.items():
        parser.add_argument(f"--python-{method}", default=sys.executable)
        parser.add_argument(f"--repo-{method}", type=Path)
        parser.add_argument(f"--iteration-{method}", type=int, default=iteration)
    a = parser.parse_args(argv)
    if a.render_only and (not a.cache_dir or a.encode_only or a.inspect_only):
        parser.error("--render-only requires --cache-dir and cannot be combined with --encode-only or --inspect-only")
    if not 0 <= a.crf <= 51 or (a.keyint is not None and a.keyint <= 0):
        parser.error("Use a CRF between 0 and 51 and a positive keyframe interval")
    if min(a.frames, a.fps, a.size) <= 0 or a.size % 2 or not -89 < a.elevation < 89:
        parser.error("Use positive fps and frame count, a positive even size, and elevation between -89 and 89.")
    if a.pbdr_spp is not None and a.pbdr_spp <= 0:
        parser.error("--pbdr-spp must be positive")
    if not 0 <= a.background_gray <= 1:
        parser.error("--background-gray must be between 0 and 1")
    root = a.root.resolve()
    if a.use_mesh_checkpoint:
        if not a.run_dir or not a.iteration_pbdr or a.iteration_pbdr < 1 or a.points or a.mesh_pbdr:
            parser.error("--use-mesh-checkpoint requires --run-dir and --iteration-pbdr and resolves its own files")
        a.points, a.mesh_pbdr = checkpoint_inputs(a.run_dir, a.iteration_pbdr)
    if a.pbdr_final and not a.run_dir:
        if not a.iteration_pbdr or a.points or a.mesh_pbdr:
            parser.error("--pbdr-final needs --iteration-pbdr and resolves its own points and mesh")
        a.run_dir, a.points, a.mesh_pbdr = final_inputs(a.pbdr_final, a.scene, a.iteration_pbdr)
    radiosity = a.radiosity_model.resolve() if a.radiosity_model else None
    panels = RADIOSITY_PANELS if radiosity else PANELS
    if a.ssd_gs_root:
        ssd_checkpoint, ssd_mesh = ssd_inputs(a.ssd_gs_root, a.scene)
        panels = (*panels[:-2], ("ssd_gs", "SSD-GS"), *panels[-2:])
    base = root / "results/specular_baselines"
    pbdr = (a.run_dir or root / "results/specular_pbdr" / a.scene).resolve()
    blend_dir = root / "datasets/blender/specular" / a.scene
    blend = blend_dir / f"{a.scene}_hidden.blend"
    scene_xml = root / "datasets/synthetic/specular" / a.scene / "hidden/scene.xml"
    points = (a.points or pbdr / "points_final.ply").resolve()
    iterations = {m: getattr(a, f"iteration_{m}") for m in BASELINE_ITERATIONS}
    if min(*iterations.values(), a.iteration_radiosity) <= 0:
        parser.error("Iterations must be positive")
    if a.label_iterations:
        steps = {**iterations, "radiosity_gs": a.iteration_radiosity}
        if a.ssd_gs_root:
            steps["ssd_gs"] = 30000
        if a.iteration_pbdr:
            steps["pbdr"] = a.iteration_pbdr

        def heading(method, label):
            if method == "pbdr":
                label = "PBdR"
            if method not in steps:
                return label
            n = steps[method]
            return f"{label}  {n // 1000}k" if n % 1000 == 0 else f"{label}  {n}"
        panels = tuple((method, heading(method, label)) for method, label in panels)
    rgb_video = a.rgb_video.resolve() if a.rgb_video else None
    mesh_row = a.mesh_row or rgb_video is not None
    if a.inspect_only:
        if not (a.cache_dir and mesh_row and rgb_video is None):
            parser.error("--inspect-only requires --cache-dir, --mesh-row and independent RGB frames")
        a.encode_only = True
    if rgb_video is not None:
        if a.label_training_views:
            parser.error("--label-training-views requires independent RGB frames to lay out the header")
        if a.background_gray:
            parser.error("--background-gray requires a fresh RGB render")
        if not rgb_video.is_file():
            parser.error(f"Missing RGB orbit: {rgb_video}")
        try:
            check_rgb_video(rgb_video, a.frames, a.fps, a.size, panels)
        except (ValueError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
    else:
        cloud = {m: base / m / a.scene / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
                 for m, iteration in iterations.items()}
        extra = []
        if radiosity:
            cloud["radiosity_gs"] = radiosity / f"point_cloud/iteration_{a.iteration_radiosity}/point_cloud.ply"
            extra = [radiosity / "cfg_args", radiosity / "input/fixed_point_lights.json",
                     cloud["radiosity_gs"].with_name("light_sources.pth")]
        for path in [*cloud.values(), points, blend, scene_xml, *extra]:
            if not path.is_file():
                parser.error(f"Missing comparison input: {path}")
        repos = {"2dgs": a.repo_2dgs or Path.home() / "phd/2d-gaussian-splatting",
                 "pgsr": a.repo_pgsr or base / "pgsr" / a.scene}
        if radiosity:
            repos["radiosity_gs"] = a.repo_radiosity
        if a.ssd_gs_root:
            repos["ssd_gs"] = a.ssd_gs_root.resolve() / "SSD-GS"
            cloud["ssd_gs"] = ssd_checkpoint
        for method, repo in repos.items():
            if not (repo / "gaussian_renderer/__init__.py").is_file():
                parser.error(f"Supply --repo-{method} pointing to the {method} renderer checkout")
        if a.run_dir and not any((a.run_dir / name).is_file() for name in ("run_config.yaml", "run_config.json")):
            parser.error(f"Missing PBdR run configuration in {a.run_dir}")

    meshes = {}
    if mesh_row:
        meshes = {m: base / m / a.scene / "measure" / str(iteration) / "fuse_post.ply"
                  for m, iteration in iterations.items()}
        extracted = points.parent / "mesh/fuse_post.ply"
        meshes.update(blender=scene_xml.with_name("gt.ply"),
                      pbdr=a.mesh_pbdr or (extracted if extracted.exists() else points.with_name("fuse_post.ply")))
        if radiosity:
            meshes["radiosity_gs"] = radiosity / f"train/ours_{a.iteration_radiosity}/fuse_post.ply"
        if a.ssd_gs_root:
            meshes["ssd_gs"] = ssd_mesh
        for method, path in meshes.items():
            if not path.is_file():
                parser.error(f"Missing {method} mesh: {path}")
    cameras = json.loads((base / "2dgs" / a.scene / "cameras.json").read_text())
    views = training_view_count(pbdr / "metrics.csv", cameras) if a.label_training_views else None
    path = camera_path(cameras, a.frames, a.size, a.elevation)
    video_size = encoded_panel_size(a.size, len(panels), a.max_video_width)
    suffix = "-with-meshes" if mesh_row else ""
    if a.cache_dir and a.run_dir:
        suffix += f"-{a.run_dir.name}"
        if a.use_mesh_checkpoint:
            suffix += f"-pbdr{a.iteration_pbdr}"
    if a.cache_dir:
        suffix += f"-{video_size}px"
        if radiosity:
            suffix += f"-rgs{a.iteration_radiosity}"
    if a.ssd_gs_root:
        suffix += "-ssdgs30000"
    output = (a.output or a.output_dir / f"{a.scene}-specular{suffix}.mp4").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    job = dict(**path, meshes={m: str(p.resolve()) for m, p in meshes.items()})
    if rgb_video is None:
        job.update(xml=str(scene_xml), points=str(points), run=str(pbdr),
                   capture=json.loads((blend_dir / "capture.json").read_text()), ev=a.ev,
                   spp=a.pbdr_spp, pbdr_denoise=a.pbdr_denoise, background_gray=a.background_gray,
                   cycles_device=a.cycles_device)
    else:
        blend = None
        repos, cloud = {}, {}

    # Cache only the source panels. Encoding and layout remain independent of them.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".specular-orbit-") as tmp:
        work = Path(tmp)
        if a.cache_dir:
            work = a.cache_dir.resolve() / a.scene / f"{a.size}px-{a.frames}"
            work.mkdir(parents=True, exist_ok=True)
        render_panels(a, work, job, blend, repos, cloud)
        if a.render_only:
            return
        movie = output if a.inspect_only else Path(tmp) / "comparison.mp4"
        if not a.inspect_only:
            encode(work, a.frames, a.fps, video_size, movie, source_size=a.size, mesh_row=mesh_row, rgb_video=rgb_video,
                   background_gray=a.background_gray, panels=panels, crf=a.crf, keyint=a.keyint,
                   training_views=views)
        check_rgb_video(movie, a.frames, a.fps, video_size, panels, mesh_row=mesh_row)
        if not a.inspect_only:
            movie.replace(output)
        if a.cache_dir and mesh_row and rgb_video is None:
            record_video(work, a, panels, output, video_size=video_size, training_views=views)
    print(output, flush=True)


def panel_keys(job, blend, repos, cloud):
    view = {k: job[k] for k in ("positions", "center", "size", "focal")}
    keys = {"mesh/" + name: panel_key(view, WORKER, Path(mesh))
            for name, mesh in job["meshes"].items()}
    if not blend:
        return keys
    color = [float(job["ev"]), float(job["background_gray"]), job["capture"]]
    common = [WORKER, HERE / "blender_display.py", blend]
    keys["blender"] = panel_key([view, color, job.get("cycles_device")], *common)
    run = Path(job["run"])
    configs = [run / name for name in ("run_config.yaml", "run_config.json") if (run / name).is_file()]
    xml = Path(job["xml"])
    keys["pbdr"] = panel_key([view, color, job["spp"], job["pbdr_denoise"]],
                             *common, Path(job["points"]), *configs, xml,
                             *sorted((xml.parent / "emitters").glob("*.ply")))
    for name, ply in cloud.items():
        assets = [ply, repos[name] / "gaussian_renderer/__init__.py"]
        if name == "radiosity_gs":
            model = ply.parents[2]
            assets += [model / "cfg_args", model / "input/fixed_point_lights.json",
                       ply.with_name("light_sources.pth")]
        if name == "ssd_gs":
            repo = repos[name]
            assets += [SSD_WORKER, repo / "gaussian_renderer/fixed_rig.py",
                       repo / "scene/gaussian_model.py", repo.parent / "runtime.sha256",
                       repo.parent / "inputs" / ply.parent.name / "fixed_point_lights.json"]
        keys[name] = panel_key([view, color], *common, *assets)
    return keys


def render_panels(a, work, job, blend, repos, cloud):
    keys = panel_keys(job, blend, repos, cloud)
    ledger = work / "panels.json"
    previous = json.loads(ledger.read_text()) if ledger.exists() else {}
    missing = {key for key, value in keys.items()
               if previous.get(key) != value or not valid_frames(work / key, a.frames, a.size)}
    print(f"{a.scene}: {len(keys)-len(missing)} cached, rendering {sorted(missing)}", flush=True)
    if not missing:
        return
    if a.encode_only:
        raise ValueError(f"{a.scene} needs rendering of {sorted(missing)}")
    # Keep linear arrays temporary and the previous comparison intact during a render.
    with tempfile.TemporaryDirectory(dir=work, prefix=".render-") as tmp:
        stage = Path(tmp)
        for name in missing:
            (stage / name).mkdir(parents=True, exist_ok=True)
        render_missing(a, stage, job, blend, repos, cloud, missing)
        ledger.write_text(json.dumps({k: v for k, v in previous.items() if k not in missing}, indent=2))
        for name in missing:
            (work / name).mkdir(parents=True, exist_ok=True)
            for frame in (stage / name).glob("*.png"):
                frame.replace(work / name / frame.name)
    (work / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    ledger.write_text(json.dumps({**previous, **keys}, indent=2) + "\n")


def render_missing(a, work, job, blend, repos, cloud, missing):
    names = [name for name in [*repos, "pbdr"] if name in missing]
    subset = {name: path for name, path in job["meshes"].items() if "mesh/"+name in missing}
    request = dict(job, display_methods=names, meshes=subset)
    (work / "job.json").write_text(json.dumps(request, indent=2))
    for method in names:
        env = os.environ.copy()
        if method == "pbdr":
            if a.pale_path:
                env["PYTHONPATH"] = os.pathsep.join([str(a.pale_path.resolve()), env.get("PYTHONPATH", "")])
                env.setdefault("ACPP_VISIBILITY_MASK", "cuda")
            cmd = [a.python_pbdr, WORKER, method, work]
        elif method == "ssd_gs":
            env.update(OPENCV_IO_ENABLE_OPENEXR="1", PYTHONNOUSERSITE="1")
            cmd = [a.python_ssd_gs, "-B", "-u", SSD_WORKER, work, repos[method], cloud[method]]
        else:
            python = a.python_radiosity if method == "radiosity_gs" else getattr(a, "python_"+method)
            if method == "radiosity_gs":
                env.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
                env.setdefault("KEOPS_CACHE_FOLDER", str(work.parent / ".keops"))
            cmd = [python, WORKER, method, work, repos[method].resolve(), cloud[method]]
        subprocess.run(cmd, check=True, env=env)
    if blend:
        blender = [a.blender, "--factory-startup", "-b", blend, "--python-exit-code", "1",
                   "-P", WORKER, "--"]
        if "blender" in missing:
            subprocess.run([*blender, "blender", work], check=True)
        else:
            for method in names:
                subprocess.run([*blender, "display", work, method], check=True)
    if subset:
        subprocess.run([a.blender, "--factory-startup", "-noaudio", "-b", "--python-exit-code", "1",
                        "-P", WORKER, "--", "mesh", work], check=True)
    for name in missing:
        if not valid_frames(work / name, a.frames, a.size):
            raise RuntimeError(f"Incomplete or invalid frames in {work / name}")


if __name__ == "__main__":
    main()
