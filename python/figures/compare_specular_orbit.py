#!/usr/bin/env python3
"""Render a synchronized specular turntable. Requires NumPy, FFmpeg, Blender,
a PALE Python environment and each baseline's native Gaussian rasterizer.
Pass --python-2dgs / --python-pgsr for separate baseline environments.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
WORKER = HERE / "specular_orbit_worker.py"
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


def header_height(size):
    return max(32, 2 * round(size * .055))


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


def encode(work, count, fps, size, output, *, mesh_row=False, rgb_video=None, background_gray=0.0, panels=PANELS):
    header = header_height(size)
    header_color = "0x292929" if background_gray else "black"
    filters = []
    inputs = []
    if rgb_video is None:
        for i, (method, label) in enumerate(panels):
            inputs.extend(["-framerate", str(fps), "-i", str(work / method / "%05d.png")])
            filters.append(f"[{i}:v]pad=iw:ih+{header}:0:{header}:color={header_color},drawtext=text='{label}':"
                           f"fontsize={round(header*.54)}:fontcolor=white:x=(w-tw)/2:y=({header}-th)/2[p{i}]")
        columns = "".join(f"[p{i}]" for i in range(len(panels)))
        filters.append(f"{columns}hstack=inputs={len(panels)}:shortest=1[rgb]")
        rgb = "[rgb]"
        mesh_input = len(panels)
    else:
        inputs.extend(["-i", str(rgb_video)])
        rgb = "[0:v]"
        mesh_input = 1
    output_stream = rgb
    if mesh_row:
        for method, _ in panels:
            inputs.extend(["-framerate", str(fps), "-i", str(work / "mesh" / method / "%05d.png")])
        columns = "".join(f"[{mesh_input+i}:v]" for i in range(len(panels)))
        filters.append(f"{columns}hstack=inputs={len(panels)}:shortest=1[mesh]")
        filters.append(f"{rgb}[mesh]vstack=inputs=2:shortest=1[v]")
        output_stream = "[v]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex_threads", "1",
                    "-filter_complex", ";".join(filters), "-map", output_stream, "-frames:v", str(count),
                    "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ValeDrive/phd/pbdr")
    parser.add_argument("--scene", default="teapot")
    parser.add_argument("--points", type=Path, help="Override results/specular_pbdr/SCENE/points_final.ply")
    parser.add_argument("--run-dir", type=Path, help="PBdR renderer settings from a matching training run")
    parser.add_argument("--output", type=Path, help="Default: SCENE-specular.mp4, with a -with-meshes suffix for two rows")
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, default=480, help="Even pixel width and height per panel")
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
    parser.add_argument("--python-pbdr", default=sys.executable)
    parser.add_argument("--radiosity-model", type=Path,
                        help="Include the 30k RadiosityGS model directory with its calibrated input rig")
    parser.add_argument("--python-radiosity", default=sys.executable)
    parser.add_argument("--repo-radiosity", type=Path, default=Path.home() / "phd/pbdr/RadiosityGS")
    for method, iteration in BASELINE_ITERATIONS.items():
        parser.add_argument(f"--python-{method}", default=sys.executable)
        parser.add_argument(f"--repo-{method}", type=Path)
        parser.add_argument(f"--iteration-{method}", type=int, default=iteration)
    a = parser.parse_args()
    if min(a.frames, a.fps, a.size) <= 0 or a.size % 2 or not -89 < a.elevation < 89:
        parser.error("Use positive fps and frame count, a positive even size, and elevation between -89 and 89.")
    if a.pbdr_spp is not None and a.pbdr_spp <= 0:
        parser.error("--pbdr-spp must be positive")
    if not 0 <= a.background_gray <= 1:
        parser.error("--background-gray must be between 0 and 1")
    root = a.root.resolve()
    radiosity = a.radiosity_model.resolve() if a.radiosity_model else None
    panels = RADIOSITY_PANELS if radiosity else PANELS
    base = root / "results/specular_baselines"
    pbdr = root / "results/specular_pbdr" / a.scene
    blend_dir = root / "datasets/blender/specular" / a.scene
    blend = blend_dir / f"{a.scene}_hidden.blend"
    scene_xml = root / "datasets/synthetic/specular" / a.scene / "hidden/scene.xml"
    points = (a.points or pbdr / "points_final.ply").resolve()
    iterations = {m: getattr(a, f"iteration_{m}") for m in BASELINE_ITERATIONS}
    rgb_video = a.rgb_video.resolve() if a.rgb_video else None
    mesh_row = a.mesh_row or rgb_video is not None
    if rgb_video is not None:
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
            cloud["radiosity_gs"] = radiosity / "point_cloud/iteration_30000/point_cloud.ply"
            extra = [radiosity / "cfg_args", radiosity / "input/fixed_point_lights.json",
                     cloud["radiosity_gs"].with_name("light_sources.pth")]
        for path in [*cloud.values(), points, blend, scene_xml, *extra]:
            if not path.is_file():
                parser.error(f"Missing comparison input: {path}")
        repos = {"2dgs": a.repo_2dgs or Path.home() / "phd/2d-gaussian-splatting",
                 "pgsr": a.repo_pgsr or base / "pgsr" / a.scene}
        if radiosity:
            repos["radiosity_gs"] = a.repo_radiosity
        for method, repo in repos.items():
            if not (repo / "gaussian_renderer/__init__.py").is_file():
                parser.error(f"Supply --repo-{method} pointing to the {method} renderer checkout")
        if a.run_dir and not any((a.run_dir / name).is_file() for name in ("run_config.yaml", "run_config.json")):
            parser.error(f"Missing PBdR run configuration in {a.run_dir}")

    meshes = {}
    if mesh_row:
        meshes = {m: base / m / a.scene / "measure" / str(iteration) / "fuse_post.ply"
                  for m, iteration in iterations.items()}
        meshes.update(blender=scene_xml.with_name("gt.ply"), pbdr=a.mesh_pbdr or points.with_name("fuse_post.ply"))
        if radiosity:
            meshes["radiosity_gs"] = radiosity / "train/ours_30000/fuse_post.ply"
        for method, path in meshes.items():
            if not path.is_file():
                parser.error(f"Missing {method} mesh: {path}")
    cameras = json.loads((base / "2dgs" / a.scene / "cameras.json").read_text())
    path = camera_path(cameras, a.frames, a.size, a.elevation)
    suffix = "-with-meshes" if mesh_row else ""
    output = (a.output or Path(f"{a.scene}-specular{suffix}.mp4")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".specular-orbit-") as tmp:
        work = Path(tmp)
        job = dict(**path, meshes={m: str(p.resolve()) for m, p in meshes.items()})
        if rgb_video is None:
            for method, _ in panels:
                (work / method).mkdir()
            job.update(display_methods=[m for m, _ in panels if m != "blender"],
                       xml=str(scene_xml), points=str(points), run=str((a.run_dir or pbdr).resolve()),
                       capture=json.loads((blend_dir / "capture.json").read_text()), ev=a.ev,
                       spp=a.pbdr_spp, pbdr_denoise=a.pbdr_denoise, background_gray=a.background_gray)
        (work / "job.json").write_text(json.dumps(job))
        if rgb_video is None:
            for method, repo in repos.items():
                python = a.python_radiosity if method == "radiosity_gs" else getattr(a, "python_"+method)
                subprocess.run([python, str(WORKER), method, str(work),
                                str(repo.resolve()), str(cloud[method])], check=True)
            subprocess.run([a.python_pbdr, str(WORKER), "pbdr", str(work)], check=True)
            subprocess.run([a.blender, "--factory-startup", "-b", str(blend), "--python-exit-code", "1",
                            "-P", str(WORKER), "--", "blender", str(work)], check=True)
        if mesh_row:
            subprocess.run([a.blender, "--factory-startup", "-noaudio", "-b", "--python-exit-code", "1",
                            "-P", str(WORKER), "--", "mesh", str(work)], check=True)
        movie = work / "comparison.mp4"
        encode(work, a.frames, a.fps, a.size, movie, mesh_row=mesh_row, rgb_video=rgb_video,
               background_gray=a.background_gray, panels=panels)
        check_rgb_video(movie, a.frames, a.fps, a.size, panels, mesh_row=mesh_row)
        movie.replace(output)
    print(output)


if __name__ == "__main__":
    main()
