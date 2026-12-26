"""The assigned shuffle1k reconstruction on AMD. Keep the dataset read-only."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TASK = json.loads((HERE / "shuffle1k.json").read_text())
PRESET = HERE / "shuffle1k.yaml"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(file, value):
    with file.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify(data):
    inventory = HERE / "living.sha256"
    assert digest(inventory) == TASK["inputs"] and digest(PRESET) == TASK["preset"]
    assert digest(REPO / "python/metrics/chamfer_ours.py") == TASK["geometry"]["evaluator"]
    files = {path: h for h, path in (line.split("  ", 1) for line in inventory.read_text().splitlines())}
    assert len(files) == 91 and files["points.ply"] == TASK["baseline_2dgs"]["initial"]
    assert files["gt.ply"] == TASK["baseline_2dgs"]["reference"]
    for path, h in files.items():
        if digest(data / path) != h:
            raise ValueError(f"ValeDrive hash mismatch: {path}")
    xml = ET.parse(data / "scene.xml")
    names = [s.get("id") for s in xml.findall("sensor")]
    assert len(set(names)) == len(names) == TASK["views"] == 84 and len(xml.findall("shape")) == 3
    assert {f"images/exposure_0ev/{name}.exr" for name in names} == {f for f in files if f.endswith(".exr")}
    assert len(PlyData.read(data / "points.ply")["vertex"]) == 1989
    print("Verified", TASK["id"], "91 files, 84 views, 3 fixed emitters, 1989 original points")
    return names


def config_for(data, out, preset=PRESET):
    import config
    import io_utils
    import training

    assert Path(training.__file__).resolve() == REPO / "python/training.py"
    cfg = config.parse_args(argv=["--config", str(preset), "-s", str(data),
                                  "--assets-root", str(out / "assets"), "-o", str(out / "fit")])
    io_utils.configure_paths_from_dataset_folder(cfg)
    cfg.validate()
    assert cfg.iterations == 30000 and cfg.pointcloud_ply == str(data / "points.ply")
    assert not cfg.mls_weight and not cfg.mls_diagnostics and not cfg.optimize_emitter_geometry
    assert not training.mls_step_options(cfg, 25000, True) and not cfg.learning_rate_emission
    assert cfg.mesh_extraction_interval == 0 and cfg.save_final_mesh and cfg.ground_truth is None
    assert not cfg.auto_dataset_ground_truth and cfg.mesh_extraction_num_cluster == 0
    return cfg


def monitor(out, stop):
    # Card-level VRAM includes the display. Record the process separately via KFD when available.
    vram = list(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"))
    kfd = Path("/sys/class/kfd/kfd/proc") / str(os.getpid())
    with (out / "memory.csv").open("x", buffering=1) as stream:
        print("unix_s,source,bytes", file=stream)
        while not stop.is_set():
            for f in vram + list(kfd.glob("vram_*")):
                try:
                    print(time.time(), f, int(f.read_text()), sep=",", file=stream)
                except (OSError, ValueError):
                    continue
            stop.wait(0.5)


def train(cfg, out):
    import main
    import training

    # Queue the same pre-topology PLY as the regular final export. Free the
    # renderer before the depth pass and skip the optional UV/GLB packaging.
    pending = []
    orig = training.extract_final_mesh
    training.extract_final_mesh = lambda c, p, *, cancel_wait=None: pending.append((c, p))
    try:
        main.main(cfg)
    finally:
        training.extract_final_mesh = orig
    (settings, points), = pending
    assert points.name == "iter_30000_before_topology_update.ply"
    gc.collect()
    if not training.extract_mesh_from_point_cloud(config=settings, points_path=points,
            mesh_output_subdir=Path("mesh"), log_prefix="[Final]", export_gltf=False, cancel_wait=None):
        raise RuntimeError("Missing final PLY")


def receipt(data, out, names):
    from iteration_profile import summarize_training

    fit = out / "fit"
    for path in ["scene.xml", *(f.relative_to(data) for f in (data / "emitters").glob("*.ply"))]:
        assert digest(fit / path) == digest(data / path)
    start = PlyData.read(data / "points.ply")["vertex"].data
    observed = PlyData.read(fit / "initial_points.ply")["vertex"].data
    for field in ("x", "y", "z", "albedo_r", "albedo_g", "albedo_b"):
        np.testing.assert_array_equal(observed[field], start[field])
    final = PlyData.read(fit / "points_final.ply")["vertex"].data
    assert len(final) and all(np.isfinite(final[k]).all() for k in final.dtype.names)
    with (fit / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30000 and "mls_rebuilt" not in rows[0] and not (fit / "mls.jsonl").exists()
    assert set(r["active_camera_name"] for r in rows) == set(names)
    assert np.isfinite([float(r["loss_total_mean"]) for r in rows]).all()
    meta = json.loads((fit / "mesh/extraction.json").read_text())
    assert meta["raw_triangles"] == meta["post_triangles"] > 0
    assert set(meta["front_depth"]["valid_pixels"]) == set(names)
    files = ["run_config.yaml", "initial_points.ply", "points_final.ply", "metrics.csv",
             "mesh/fuse_post.ply", "mesh/extraction.json"]
    return dict(points=len(final), iterations=len(rows), hashes={f: digest(fit / f) for f in files},
                steady=summarize_training(rows, 20), all_steps=summarize_training(rows),
                last_3k=summarize_training(rows, 27000))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "preflight", "train", "geometry", "rgb"])
    parser.add_argument("--data", type=Path, default=Path.home() / "ValeDrive/phd/pbdr/datasets" / TASK["dataset"])
    parser.add_argument("--root", type=Path, default=REPO / "python/OptimizationOutput/MLS/dual")
    parser.add_argument("--module", type=Path, help="Absolute path of the new HIP pale.so")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    names = verify(data)
    if args.action == "verify":
        return
    out = args.root.resolve() / "amd-hip" / TASK["id"]
    assert not out.is_relative_to(data.parents[1])
    if args.action == "geometry":
        from evaluate import geometry
        save(out / "cd.json", geometry(data, out))
        return
    if os.environ.get("ACPP_VISIBILITY_MASK") != "hip" or not args.module:
        raise RuntimeError("Select HIP and specify --module")
    import pale
    assert Path(pale.__file__).resolve() == args.module.resolve(strict=True)
    assert pale.SUPPORTS_OIDN_TRAINING and pale.UNIFIED_SAMPLING
    cfg = config_for(data, out)
    binary = digest(args.module)
    if args.action == "preflight":
        sample = np.full((128, 128, 3), 0.25, dtype=np.float32)
        assert np.isfinite(pale.denoise_training_rgb(sample)).all()
        print("HIP preflight, OIDN and configuration OK", binary)
        return
    if args.action == "rgb":
        from evaluate import rgb
        assert json.loads((out / "complete.json").read_text())["binary"] == binary
        save(out / "train-64.json", rgb(data, out, names))
        return
    out.mkdir(parents=True, exist_ok=False)
    fit_hip(data, out, names, cfg, binary, TASK)


def fit_hip(data, out, names, cfg, binary, task):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "python", "Pale", "cmake", "CMakeLists.txt"],
                   cwd=REPO, check=True)
    (out / "assets").mkdir()
    os.chdir(out / "assets")
    info = dict(assignment=task["id"], commit=commit, pid=os.getpid(), binary=binary, backend="hip",
                inputs=task["inputs"], settings=task["preset"], start=time.time())
    save(out / "start.json", info)
    stop = threading.Event()
    sampler = threading.Thread(target=monitor, args=(out, stop), daemon=True)
    sampler.start()
    try:
        train(cfg, out)
    finally:
        stop.set()
        sampler.join()
    info.update(seconds=time.time() - info["start"])
    info.update(receipt(data, out, names))
    save(out / "complete.json", info)
    print("Verified", out, info["points"], info["steady"]["iterations_per_second"])


if __name__ == "__main__":
    main()
