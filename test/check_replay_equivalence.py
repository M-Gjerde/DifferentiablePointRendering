"""Compare saved GGX checkpoints across two builds without updating any surfels.

Put each build directory and python/ on PYTHONPATH for its capture, e.g.
  python test/check_replay_equivalence.py capture RUN 16000 /tmp/before --cameras 0 7
  python test/check_replay_equivalence.py capture RUN 16000 /tmp/after --cameras 0 7
  python test/check_replay_equivalence.py compare /tmp/before /tmp/after

Omit --cameras for all training cameras. Comparison requires only NumPy.
"""
import argparse
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


GRADIENTS = ("position", "rotation", "scale", "opacity", "beta", "albedo",
             "roughness", "metalness", "emission")


def capture(args):
    import pale
    from config_checkpoint import saved_renderer_settings
    from losses import camera_loss_targets
    from run_config import load_run_config
    from training_helpers import load_target_images

    run, output = args.run.resolve(), args.output.resolve()
    cfg = load_run_config(run)
    opt = cfg["optimization_config"]
    if opt["rgb_objective"] != "relative_huber":
        raise ValueError("Expected relative Huber")
    settings = dict(saved_renderer_settings(cfg), single_camera_buffers=True)
    dataset = Path(cfg["dataset_path"]).resolve()
    points = run / "points" / f"iter_{args.iteration:05d}_points.ply"
    weights = json.loads((run / "radiance_scaling.json").read_text())["effective"]
    options = {k: weights[k] for k in ("rgb_relative_anchor", "rgb_relative_floor",
                                        "rgb_huber_delta", "alpha_loss_weight")}
    options.update({k: opt[k] for k in ("alpha_loss_absolute", "alpha_loss_opacity_only",
                                         "alpha_loss_beta_gradients")})
    options["rgb_relative_huber_tail"] = opt.get("rgb_relative_huber_tail", "linear")
    for k in ("denoise_forward", "denoise_adjoint_source"):
        options[k] = cfg["renderer_config"][k]

    with TemporaryDirectory() as tmp, chdir(tmp):
        renderer = pale.Renderer(tmp, str(run / "scene.xml"), str(points), settings)
        try:
            targets, cameras, _ = load_target_images(renderer, dataset, opt["target_color_space"])
            selected = {f"DatasetCam_{i:03d}" for i in args.cameras} if args.cameras else set(cameras)
            if not selected or selected.difference(cameras):
                raise ValueError(f"Unknown or empty camera selection: {selected.difference(cameras)}")
            renderer.upload_training_targets(camera_loss_targets(
                targets, black_background=opt["alpha_loss_black_background"],
                opacity_mask_dir=dataset / "opacity_masks" if opt["use_opacity_masks"] else None))
            print(pale.__file__, renderer.get_profiling_stats()["scene"])
            output.mkdir(parents=True)
            offsets = {}
            for i, camera in enumerate(cameras):
                if camera not in selected:
                    continue
                offset = (args.iteration + i) * cfg["training_path_sample_stride"]
                offsets[camera] = offset
                renderer.set_forward_path_sampling(settings["path_bounces"], settings["path_samples"], offset)
                raw = renderer.render_forward(camera)[camera]["raw"]
                # This second forward supplies the primary cache to replay, just as in training.
                grads, info = renderer.render_rgb_loss_backward([camera], options)
                np.savez(output / f"view_{i}.npz", rgb=raw[..., :3], alpha=raw[..., 3],
                         rgb_loss=info["rgb_loss_values"][camera], alpha_loss=info["alpha_loss_values"][camera],
                         **{key: grads[key] for key in GRADIENTS})
                print(camera, offset, flush=True)
            manifest = dict(points=str(points), settings=settings, options=options,
                            cameras={i: cam for i, cam in enumerate(cameras) if cam in selected}, offsets=offsets)
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        finally:
            del renderer


def compare(before, after):
    manifest = json.loads((before / "manifest.json").read_text())
    if not manifest["cameras"] or manifest != json.loads((after / "manifest.json").read_text()):
        raise ValueError("Expected matching checkpoints, settings, cameras and sample offsets")
    metrics = {}
    failed = False
    for index, camera in manifest["cameras"].items():
        file = f"view_{index}.npz"
        with np.load(before / file) as reference, np.load(after / file) as candidate:
            for key in ("rgb", "alpha", "rgb_loss", "alpha_loss", *GRADIENTS):
                a, b = reference[key].astype(np.float64), candidate[key].astype(np.float64)
                if a.shape != b.shape or not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise ValueError(f"{camera} {key}: shape mismatch, empty or non-finite data")
                delta = np.abs(a - b)
                # GPU atomics change the sum order. Check each element as in the
                # slab replay tests and guard small gradients with a per-view norm.
                image = key in ("rgb", "alpha")
                outside = np.count_nonzero(delta if image else delta > 2e-6 + 3e-4 * np.abs(a))
                relative = float(np.sqrt(np.sum(delta * delta) / max(np.sum(a * a), 1e-60)))
                failed |= bool(outside or relative > 3e-4)
                metric = metrics.setdefault(key, dict(worst_camera=camera, worst_rel_l2=0.,
                                                      max_abs=0., outside_tolerance=0, count=0))
                if relative > metric["worst_rel_l2"]:
                    metric.update(worst_camera=camera, worst_rel_l2=relative)
                metric["max_abs"] = max(metric["max_abs"], float(delta.max()))
                metric["outside_tolerance"] += int(outside)
                metric["count"] += a.size
    print(json.dumps(dict(camera_count=len(manifest["cameras"]), passed=not failed, metrics=metrics), indent=2))
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture")
    record.add_argument("run", type=Path)
    record.add_argument("iteration", type=int)
    record.add_argument("output", type=Path)
    record.add_argument("--cameras", nargs="+", type=int, help="DatasetCam numbers, default all")
    check = commands.add_parser("compare")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
    else:
        raise SystemExit(compare(args.before, args.after))
