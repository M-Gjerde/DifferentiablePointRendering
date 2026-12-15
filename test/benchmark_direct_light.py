"""Compare rebuilt modules on a frozen scene, with counters and logging disabled.

Run separately for each build using PYTHONPATH. The optional reference archive
checks images, gradients, and per-camera statistics against the original build.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import pale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--spp", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    scene = args.scene.resolve()
    points = args.points.resolve()
    output = args.output.resolve()
    reference = args.reference.resolve() if args.reference else None
    settings = json.loads(args.run_config.read_text())["renderer_settings"]
    settings.update(logging=5, seed=42, adjoint_passes=args.spp,
                    share_local_layer_direct_lighting=False)
    original_directory = Path.cwd()
    arrays = {}
    timings = {}
    with tempfile.TemporaryDirectory(prefix="pale-direct-benchmark-") as folder:
        root = Path(folder)
        tree = ET.parse(scene)
        sensors = tree.getroot().findall("sensor")
        selected = {0, len(sensors) // 2, len(sensors) - 1}
        for index, sensor in enumerate(sensors):
            if index not in selected:
                tree.getroot().remove(sensor)
        scene_copy = root / "scene.xml"
        tree.write(scene_copy)
        renderer = pale.Renderer(str(root), str(scene_copy), str(points), settings)
        cameras = list(renderer.get_camera_names())
        targets = {}
        for camera in cameras:
            image = np.asarray(renderer.render_forward(camera)[camera]["raw"], dtype=np.float32)[..., :3]
            arrays[f"{camera}/rgb"] = image.copy()
            targets[camera] = np.ascontiguousarray(0.7 * image + 0.01, dtype=np.float32)
        renderer.upload_training_targets(targets)
        options = {"densification_relative_error": True, "densification_full_position": True}
        # Warm every camera before timing; this also compiles the exact kernels.
        for camera in cameras:
            for _ in range(3):
                renderer.render_rgb_loss_backward([camera], options)
        for camera in cameras:
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                gradients, result = renderer.render_rgb_loss_backward([camera], options)
                samples.append(1000 * (time.perf_counter() - start))
            for key, value in gradients.items():
                arrays[f"{camera}/gradient/{key}"] = np.asarray(value).copy()
            for key, value in result["gradient_stats"].items():
                arrays[f"{camera}/stats/{key}"] = np.asarray(value).copy()
            timings[camera] = {"median_ms": float(np.median(samples)),
                               "p95_ms": float(np.percentile(samples, 95)),
                               "samples_ms": samples}
        del renderer
        os.chdir(original_directory)
    if reference:
        with np.load(reference) as expected:
            assert set(expected.files) == set(arrays)
            for key, actual in arrays.items():
                if actual.dtype.kind in "iu" or key.endswith("/rgb"):
                    np.testing.assert_array_equal(actual, expected[key], err_msg=key)
                else:
                    np.testing.assert_allclose(actual, expected[key], rtol=1e-3,
                                               atol=1e-7, err_msg=key)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output.with_suffix(".npz"), **arrays)
    report = {"scene": str(scene), "points": str(points), "spp": args.spp,
              "settings": settings, "timings": timings,
              "reference_passed": str(reference) if reference else None}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
