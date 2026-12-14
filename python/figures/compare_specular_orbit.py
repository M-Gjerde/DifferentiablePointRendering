#!/usr/bin/env python3
"""Render a synchronized specular turntable. Requires NumPy, FFmpeg, Blender,
a PALE Python environment and each baseline's native Gaussian rasterizer.
Pass --python-2dgs / --python-pgsr for separate baseline environments.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
WORKER = HERE / "specular_orbit_worker.py"
METHODS = ("2dgs", "pgsr", "pbdr", "blender")
LABELS = ("2DGS", "PGSR", "PBdR (Ours)", "Blender reference")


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


def encode(work, count, fps, size, output):
    header = max(32, 2 * round(size * .055))
    filters = []
    inputs = []
    for i, (method, label) in enumerate(zip(METHODS, LABELS)):
        inputs.extend(["-framerate", str(fps), "-i", str(work / method / "%05d.png")])
        filters.append(f"[{i}:v]pad=iw:ih+{header}:0:{header},drawtext=text='{label}':"
                       f"fontsize={round(header*.54)}:fontcolor=white:x=(w-tw)/2:y=({header}-th)/2[p{i}]")
    filters.append("[p0][p1][p2][p3]hstack=inputs=4[v]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex_threads", "1",
                    "-filter_complex", ";".join(filters), "-map", "[v]", "-frames:v", str(count),
                    "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ValeDrive/phd/pbdr")
    parser.add_argument("--scene", default="teapot")
    parser.add_argument("--points", type=Path, help="Override results/specular_pbdr/SCENE/points_final.ply")
    parser.add_argument("--run-dir", type=Path, help="PBdR renderer settings from a matching training run")
    parser.add_argument("--output", type=Path, help="Default: SCENE-specular.mp4 in current directory")
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, default=480, help="Even pixel width and height per panel")
    parser.add_argument("--elevation", type=float, default=20)
    parser.add_argument("--ev", type=float, default=0, help="Shared Blender display exposure in stops")
    parser.add_argument("--pbdr-spp", type=int, help="Override PBdR path samples per pixel (standalone PLY default: 64)")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--python-pbdr", default=sys.executable)
    for method, iteration in zip(METHODS[:2], (7000, 30000)):
        parser.add_argument(f"--python-{method}", default=sys.executable)
        parser.add_argument(f"--repo-{method}", type=Path)
        parser.add_argument(f"--iteration-{method}", type=int, default=iteration)
    a = parser.parse_args()
    if min(a.frames, a.fps, a.size) <= 0 or a.size % 2 or not -89 < a.elevation < 89:
        parser.error("Use positive fps and frame count, a positive even size, and elevation between -89 and 89.")
    if a.pbdr_spp is not None and a.pbdr_spp <= 0:
        parser.error("--pbdr-spp must be positive")
    root = a.root.resolve()
    base = root / "results/specular_baselines"
    pbdr = root / "results/specular_pbdr" / a.scene
    blend_dir = root / "datasets/blender/specular" / a.scene
    blend = blend_dir / f"{a.scene}_hidden.blend"
    scene_xml = root / "datasets/synthetic/specular" / a.scene / "hidden/scene.xml"
    points = (a.points or pbdr / "points_final.ply").resolve()
    cloud = {m: base / m / a.scene / "point_cloud" / f"iteration_{getattr(a, 'iteration_'+m)}" /
             "point_cloud.ply" for m in METHODS[:2]}
    for path in [*cloud.values(), points, blend, scene_xml]:
        if not path.is_file():
            parser.error(f"Missing comparison input: {path}")
    repos = {"2dgs": a.repo_2dgs or Path.home() / "phd/2d-gaussian-splatting",
             "pgsr": a.repo_pgsr or base / "pgsr" / a.scene}
    for method, repo in repos.items():
        if not (repo / "gaussian_renderer/__init__.py").is_file():
            parser.error(f"Supply --repo-{method} pointing to the {method} renderer checkout")
    cameras = json.loads((base / "2dgs" / a.scene / "cameras.json").read_text())
    path = camera_path(cameras, a.frames, a.size, a.elevation)
    output = (a.output or Path(f"{a.scene}-specular.mp4")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".specular-orbit-") as tmp:
        work = Path(tmp)
        for method in METHODS:
            (work / method).mkdir()
        job = dict(**path, xml=str(scene_xml), points=str(points), run=str((a.run_dir or pbdr).resolve()),
                   capture=json.loads((blend_dir / "capture.json").read_text()), ev=a.ev, spp=a.pbdr_spp)
        if a.run_dir and not any((a.run_dir / name).is_file() for name in ("run_config.yaml", "run_config.json")):
            parser.error(f"Missing PBdR run configuration in {a.run_dir}")
        (work / "job.json").write_text(json.dumps(job))
        for method, repo in repos.items():
            subprocess.run([getattr(a, "python_"+method), str(WORKER), method, str(work),
                            str(repo.resolve()), str(cloud[method])], check=True)
        subprocess.run([a.python_pbdr, str(WORKER), "pbdr", str(work)], check=True)
        subprocess.run([a.blender, "--factory-startup", "-b", str(blend), "--python-exit-code", "1",
                        "-P", str(WORKER), "--", "blender", str(work)], check=True)
        movie = work / "comparison.mp4"
        encode(work, a.frames, a.fps, a.size, movie)
        movie.replace(output)
    print(output)


if __name__ == "__main__":
    main()
