"""Full final mesh CD and raw/OIDN training PSNR for the assigned HIP build."""
import hashlib
import json
from pathlib import Path

import numpy as np


def verified(out, file):
    receipt = json.loads((out / "complete.json").read_text())
    path = out / "fit" / file
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["hashes"][file]
    return path


def geometry(data, out):
    from metrics import chamfer_ours as metric

    def surface(path):
        metric.set_random_seed(0)
        mesh, pts, _ = metric.load_triangle_mesh_with_query_points(path, 5_000_000, use_vertices=False)
        assert len(pts) == 5_000_000
        return mesh, pts

    target, target_pts = surface(data / "gt.ply")
    pred, pred_pts = surface(verified(out, "mesh/fuse_post.ply"))
    result = metric.compute_paper_ready_point_to_triangle_distance(
        pred_pts, pred, target_pts, target, 100., return_directional_distances=True)
    for name in ("accuracy", "completion"):
        values = result.pop(name + "_distances")
        result[name + "_fraction_within_0.01"] = float(np.mean(values <= 1.))
    result.update(samples_per_direction=5_000_000, scale=100., seed=0,
                  metric_sha256=hashlib.sha256(Path(metric.__file__).read_bytes()).hexdigest())
    print("CD x100", result["cd"], result["accuracy"], result["completion"])
    return result


def rgb(data, out, names):
    import io_utils
    import pale
    from config_checkpoint import saved_renderer_settings
    from run_config import load_run_config

    def display(a):
        x = np.clip(a, 0., 1.)
        return np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)

    def psnr(pred, truth):
        mse = np.mean(np.square(pred - truth), dtype=np.float64)
        return float(-10 * np.log10(max(mse, 1.e-16)))

    verified(out, "run_config.yaml")
    final = verified(out, "points_final.ply")
    settings = saved_renderer_settings(load_run_config(out / "fit"))
    settings.update(logging=4, renderer_seed=8517, single_camera_buffers=True, path_samples=64,
                    path_sample_offset=123456, path_bounces=3, path_roulette_start=3,
                    enable_primal_activity_tracking=False)
    renderer = pale.Renderer(str(out / "assets"), str(data / "scene.xml"), str(final), settings)
    rows = []
    for name in names:
        ref = io_utils.load_target_image(data / "images/exposure_0ev" / (name + ".exr"), "linear", False)
        raw = np.ascontiguousarray(renderer.render_forward(name)[name]["raw"][..., :3])
        den = pale.denoise_training_rgb(raw)
        assert raw.shape == den.shape == ref.shape == (500, 500, 3)
        row = dict(name=name)
        for label, image in (("raw", raw), ("denoised", den)):
            assert np.isfinite(image).all()
            row[label + "_srgb_db"] = psnr(display(image), display(ref))
            row[label + "_linear_db"] = psnr(np.clip(image, 0., 1.), np.clip(ref, 0., 1.))
        rows.append(row)
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"}
    print("Mean training PSNR", result)
    return dict(backend="hip", group="train", gain=1., samples=64, views=rows, settings=settings, **result)
