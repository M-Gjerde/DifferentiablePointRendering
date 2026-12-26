"""Score a preselected completed model on held-out views. Never invoke training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from evaluate import rgb
from run import HERE, digest, save


def novel_inputs(root, proof):
    src = root / "assets/known_rooms_20261226/living2-novel"
    base = root / "blender/living_room_pbdr_2"
    assert digest(src / "scene.xml") == proof["xml"]
    xml = ET.parse(src / "scene.xml")
    known = ET.parse(base / "scene.xml")
    poses = [s.find("transform/lookat").attrib for s in known.findall("sensor")]
    names = [s.get("id") for s in xml.findall("sensor")]
    assert len(poses) == 84 and names == sorted(proof["images"]) and len(names) == 9
    for sensor in xml.findall("sensor"):
        assert sensor.find("transform/lookat").attrib not in poses
    for name in names:
        assert digest(src / "images" / (name + ".exr")) == proof["images"][name]
    for a, b, sha in zip(xml.findall("shape"), known.findall("shape"), proof["light_geometry"], strict=True):
        assert ET.tostring(a).strip() == ET.tostring(b).strip()
        assert digest(base / a.find("string[@name='filename']").get("value")) == sha
    return src, base, names


def novel(root, trial, proof):
    import io_utils

    src, base, names = novel_inputs(root, proof)
    assert digest(trial / "fit/scene.xml") == digest(base / "scene.xml")
    with tempfile.TemporaryDirectory(dir=trial) as tmp:
        tmp = Path(tmp)
        shutil.copyfile(src / "scene.xml", tmp / "scene.xml")
        shutil.copytree(trial / "fit/emitters", tmp / "emitters")
        for sha in proof["light_geometry"]:
            assert digest(tmp / "emitters" / (sha + ".ply")) == sha

        def target(name):
            return io_utils.load_target_image(src / "images" / (name + ".exr"), "linear", False)

        return rgb(tmp, trial, names, group="novel", target=target)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "ValeDrive/phd/pbdr/datasets")
    parser.add_argument("--trial", type=Path, required=True, help="Absolute path of the original AMD output")
    parser.add_argument("--module", type=Path, required=True)
    args = parser.parse_args()
    root = args.data.resolve(strict=True)
    trial = args.trial.resolve(strict=True)
    assert not trial.is_relative_to(root)
    plan = json.loads((HERE / "heldout.json").read_text())
    target = plan["selections"][trial.name]
    assert digest(trial / "complete.json") == target["complete"]
    receipt = json.loads((trial / "complete.json").read_text())
    assert receipt["assignment"] == trial.name and receipt["commit"] == target["commit"]
    assert receipt["iterations"] == 30000 and receipt["backend"] == "hip"
    assert digest(trial / "fit/points_final.ply") == target["points"] == receipt["hashes"]["points_final.ply"]
    assert digest(args.module) == receipt["binary"] == target["binary"]
    assert os.environ.get("ACPP_VISIBILITY_MASK") == "hip"
    import pale
    assert Path(pale.__file__).resolve() == args.module.resolve(strict=True)
    assert pale.SUPPORTS_OIDN_TRAINING and pale.UNIFIED_SAMPLING
    group = target["group"]
    output = trial / (group + "-64.json")
    if output.exists():
        raise FileExistsError(output)
    if group == "novel":
        scores = novel(root, trial, plan["novel"])
    else:
        import lamp
        assert group == "test"
        task = json.loads((HERE / (target["version"] + ".json")).read_text())
        rows = lamp.verify(root, task, HERE / (target["version"] + ".yaml"))
        assert task["id"] == trial.name and len(task["split"][group]) == 6
        scores = lamp.evaluate_views(root / task["dataset"], trial, task, rows, group)
    assert all(np.isfinite(scores[key + "_srgb_db"]) for key in ("raw", "denoised"))
    scores.update(assignment=trial.name, source=target, plan=digest(HERE / "heldout.json"))
    save(output, scores)
    print("Verified", output, digest(output), len(scores["views"]))


if __name__ == "__main__":
    main()
