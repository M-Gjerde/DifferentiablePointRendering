"""One fixed-emitter, fixed-topology lamp assignment. All derived files stay outside ValeDrive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from plyfile import PlyData

from evaluate import geometry, rgb
from run import HERE, REPO, config_for, digest, fit_hip, save


def verify(root, task, preset):
    src = root / task["dataset"]
    inventory = HERE / (task["scene"] + ".sha256")
    assert digest(inventory) == task["inputs"] and digest(preset) == task["preset"]
    assert digest(REPO / "python/metrics/chamfer_ours.py") == task["geometry"]["evaluator"]
    files = {f: h for h, f in (line.split("  ", 1) for line in inventory.read_text().splitlines())}
    assert len(files) == 66 and files[task["seed"]] == task["seed_sha256"]
    assert files[task["reference"]] == task["reference_sha256"]
    for path, h in files.items():
        if digest(root / path) != h:
            raise ValueError(f"ValeDrive hash mismatch: {path}")
    names = [s.get("id") for s in ET.parse(src / "scene.xml").findall("sensor")]
    split = task["split"]
    assert len(names) == len(set(names)) == 30
    assert split["test"] == names[2::5] and split["validation"] == names[4::10]
    assert split["train"] == [n for n in names if n not in split["test"] + split["validation"]]
    frames = json.loads((src / "exposures.json").read_text())["frames"]
    rows = {r["camera_name"]: {e["role"]: e for e in r["exposures"]} for r in frames}
    assert set(rows) == set(names)
    for name, items in rows.items():
        for role, gain in (("geometry", 16.), ("strength", 1. / 256.)):
            e = items[role]
            path = Path(task["dataset"]) / e["file_path"]
            assert path.stem == name and files[str(path)] == e["sha256"] and e["multiplier"] == gain
    assert len(PlyData.read(root / task["seed"])["vertex"]) == task["initial_points"]
    print("Verified", task["id"], "66 inputs, 21 training / 3 validation / 6 held out")
    return rows


def read_image(src, row):
    image = cv2.imread(str(src / row["file_path"]), cv2.IMREAD_UNCHANGED)
    assert image.dtype == np.uint16 and image.shape == (768, 768, 3)
    return image[..., ::-1]


def prepare(root, task, rows, data):
    import io_utils

    src = root / task["dataset"]
    tree = ET.parse(src / "scene.xml")
    light = PlyData.read(src / "gt.ply")
    assert any("Emitter ground truth only" in c for c in light.comments)
    radiance = np.column_stack([light["vertex"]["emission_" + k] for k in "rgb"])
    assert (radiance == task["fixed_rgb"]).all()
    shape, = tree.findall("shape")
    assert shape.find("emitter/boolean[@name='two_sided']").get("value") == "true"
    shape.set("id", "fixed_bulb")
    shape.find("string[@name='filename']").set("value", "emitters/fixed.ply")
    shape.find("emitter/rgb[@name='radiance']").set("value", ", ".join(f"{x:.9g}" for x in radiance[0]))
    names = task["split"]["train"]
    for sensor in tree.findall("sensor"):
        if sensor.get("id") not in names:
            tree.getroot().remove(sensor)
    (data / "emitters").mkdir(parents=True)
    tree.write(data / "scene.xml", encoding="utf-8")
    assert digest(data / "scene.xml") == task["fixed_xml"]
    shutil.copyfile(src / "gt.ply", data / "emitters/fixed.ply")
    shutil.copyfile(root / task["seed"], data / "points.ply")
    assert digest(data / "points.ply") == task["seed_sha256"]
    images = data / "images/exposure_0ev"
    images.mkdir(parents=True)
    frames = []
    for name in names:
        items = rows[name]
        long, short = [read_image(src, items[r]) for r in ("geometry", "strength")]
        clipped = long == 65535
        assert not ((short[clipped] == 65535) | (short[clipped] < 16)).any()
        assert np.abs(long[~clipped].astype(np.float32) / 4096. - short[~clipped]).max() <= .501
        merged = np.where(clipped, short.astype(np.float32) * 256., long.astype(np.float32) / 16.) / 65535.
        file = images / (name + ".exr")
        io_utils.save_linear_raw_exr(file, merged)
        pixels = io_utils.load_target_image(file, "linear", False)
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == task["train_rgb_f32le"][name]
        frames.append(dict(camera_name=name, clipped_channels=int(clipped.sum()),
                           clipped_pixels=int(clipped.any(axis=-1).sum()), sha256=digest(file),
                           input_sha256={k: v["sha256"] for k, v in items.items()}))
    save(data / "exposures.json", dict(encoding="linear_float_exr", frames=frames))
    assert io_utils.dataset_image_directory(data) == images


def evaluate_views(src, out, task, rows, group):
    names = task["split"][group]
    xml = ET.parse(src / "scene.xml")
    for child in list(xml.getroot()):
        if child.tag != "sensor" or child.get("id") not in names:
            xml.getroot().remove(child)
    assert [s.get("id") for s in xml.findall("sensor")] == names
    fit = out / "fit"
    assert digest(fit / "scene.xml") == task["fixed_xml"]
    assert digest(fit / "emitters/fixed.ply") == digest(src / "gt.ply")
    for child in ET.parse(fit / "scene.xml").getroot():
        if child.tag != "sensor":
            xml.getroot().append(child)

    def target(name):
        return read_image(src, rows[name]["geometry"]).astype(np.float32) / (65535. * 16.)

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        xml.write(folder / "scene.xml", encoding="utf-8")
        shutil.copytree(fit / "emitters", folder / "emitters")
        return rgb(folder, out, names, gain=16., group=group, target=target)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "preflight", "train", "geometry", "validation", "test"])
    parser.add_argument("--assignment", required=True, choices=["desk21", "roof11"])
    parser.add_argument("--data", type=Path, default=Path.home() / "ValeDrive/phd/pbdr/datasets")
    parser.add_argument("--root", type=Path, default=REPO / "python/OptimizationOutput/MLS/dual")
    parser.add_argument("--module", type=Path)
    args = parser.parse_args()
    task = json.loads((HERE / (args.assignment + ".json")).read_text())
    preset = HERE / (args.assignment + ".yaml")
    root = args.data.resolve(strict=True)
    out = args.root.resolve() / "amd-hip" / task["id"]
    assert not out.is_relative_to(root)
    rows = verify(root, task, preset)
    if args.action == "verify":
        return
    if args.action == "geometry":
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            shutil.copyfile(root / task["reference"], Path(tmp) / "gt.ply")
            save(out / "cd.json", geometry(Path(tmp), out))
        return
    if os.environ.get("ACPP_VISIBILITY_MASK") != "hip" or not args.module:
        raise RuntimeError("Select HIP and specify --module")
    import pale
    assert Path(pale.__file__).resolve() == args.module.resolve(strict=True)
    assert pale.SUPPORTS_OIDN_TRAINING and pale.UNIFIED_SAMPLING
    binary = digest(args.module)
    if args.action == "preflight":
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            prepare(root, task, rows, data)
            cfg = config_for(data, out, preset)
            assert cfg.densification_interval == cfg.prune_interval == 0
            assert np.isfinite(pale.denoise_training_rgb(np.full((128, 128, 3), .25, dtype=np.float32))).all()
        print("HIP preflight, fixed light, training pixels, OIDN and configuration OK", binary)
        return
    if args.action in ("validation", "test"):
        info = json.loads((out / "complete.json").read_text())
        assert info["binary"] == binary and info["points"] == task["initial_points"]
        save(out / (args.action + "-64.json"), evaluate_views(root / task["dataset"], out, task, rows, args.action))
        return
    out.mkdir(parents=True, exist_ok=False)
    data = out / "data"
    prepare(root, task, rows, data)
    cfg = config_for(data, out, preset)
    assert cfg.densification_interval == cfg.prune_interval == 0
    fit_hip(data, out, task["split"]["train"], cfg, binary, task)


if __name__ == "__main__":
    main()
