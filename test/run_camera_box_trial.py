"""Compare native RGB replay with and without camera pixel-boundary motion.

Use the pale module built with test/camera_box_trial.patch on PYTHONPATH.
Example: python test/run_camera_box_trial.py output/camera_box_trial
"""

import argparse
import csv
import os
import tempfile
from math import pi
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pale


RADIUS = 0.4
BOUNDARY = 0.5


def write_scene(root, grid):
    # One world unit projects to one original pixel. PALE samples integer
    # raster coordinates, so shift the principal point to center the subcells.
    principal = (grid - 1) / 2
    (root / "camera.xml").write_text(f"""<scene version="3.0.0">
  <sensor type="perspective" id="camera">
    <string name="camera_model" value="pinhole_intrinsics"/>
    <float name="fx" value="{2 * grid}"/><float name="fy" value="{2 * grid}"/>
    <float name="cx" value="{principal}"/><float name="cy" value="{principal}"/>
    <transform name="to_world"><lookat origin="0,0,2" target="0,0,0" up="0,1,0"/></transform>
    <film type="hdrfilm"><integer name="width" value="{2 * grid}"/>
      <integer name="height" value="{grid}"/><rfilter type="box"/></film>
  </sensor></scene>""")
    fields = ("x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b "
              "opacity beta emission_r emission_g emission_b").split()
    (root / "emitter.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n" +
        "".join(f"property float {name}\n" for name in fields) +
        f"end_header\n0 0 0 1 0 0 0 {RADIUS} {RADIUS} 0 0 0 1 0 1 1 1\n"
    )


def render(renderer, grid, x):
    renderer.set_point_translation(float(x), 0, 0)
    raw = renderer.render_forward()["camera"]["raw"]
    return raw[..., 0].reshape(grid, 2, grid).mean(axis=(0, 2), dtype=np.float64)


def backward(renderer, grid, weights, area):
    source = np.zeros((grid, 2, grid, 3), dtype=np.float32)
    source[..., 0] = np.asarray(weights)[None, :, None] / grid**2
    with patch.dict(os.environ, {"PBDR_TRIAL_AREA_CAMERA": "1" if area else "0"}):
        grads, _ = renderer.render_backward({"camera": source.reshape(grid, 2 * grid, 3)})
    return float(grads["position"][0, 0]), float(grads["emission"][0, 0])


def boundary_flux(x):
    # Integral of the beta profile across the shared vertical edge.
    base = max(0.0, 1 - ((BOUNDARY - x) / RADIUS) ** 2)
    return RADIUS * (256 / 315) * base**4.5


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(renderer, grid, output):
    rows = []
    for x in (0.05, 0.30, 0.40, 0.50, 0.60, 0.70, 0.95):
        h = 0.001
        fd = (render(renderer, grid, x + h) - render(renderer, grid, x - h)) / (2 * h)
        rgb = render(renderer, grid, x)
        np.testing.assert_allclose(rgb.sum(), pi * RADIUS**2 / 5, atol=2e-6)
        for pixel, name in enumerate(("left", "right")):
            weights = np.eye(2)[pixel]
            ray, ray_emission = backward(renderer, grid, weights, area=False)
            area, area_emission = backward(renderer, grid, weights, area=True)
            exact = (-1 if pixel == 0 else 1) * boundary_flux(x)
            rows.append(dict(x=x, pixel=name, linear_red=rgb[pixel], forward_fd=fd[pixel],
                             fixed_ray=ray, area_without_filter=area, boundary=exact,
                             area_plus_boundary=area + exact, ray_emission=ray_emission,
                             area_emission=area_emission))
        print(f"x={x:.2f}  FD={fd}  right ray={ray:.6f}  area={area:.7f}", flush=True)
    write_csv(output / "gradients.csv", rows)
    for row in rows:
        # FD has grid and finite-step error. Replay samples the hit/null event.
        np.testing.assert_allclose(row["forward_fd"], row["boundary"], atol=8e-4)
        np.testing.assert_allclose(row["area_without_filter"], 0, atol=1e-5)
        np.testing.assert_allclose(row["fixed_ray"], row["forward_fd"], atol=0.018)
        np.testing.assert_allclose(row["area_emission"], row["linear_red"], atol=0.003)
        np.testing.assert_allclose(row["area_emission"], row["ray_emission"], atol=1e-6)

    target_x = 0.60
    target = render(renderer, grid, target_x)
    history = []
    for mode in ("fixed_ray", "area_without_filter", "area_plus_boundary"):
        x = 0.40
        for step in range(13):
            residual = render(renderer, grid, x) - target
            loss = 0.5 * float(residual @ residual)
            grad, _ = backward(renderer, grid, residual, area=mode != "fixed_ray")
            if mode == "area_plus_boundary":
                grad += (residual[1] - residual[0]) * boundary_flux(x)
            history.append(dict(mode=mode, step=step, x=x, loss=loss, dx=grad))
            if step < 12:
                x -= 4 * grad
        expected = 0.40 if mode == "area_without_filter" else target_x
        np.testing.assert_allclose(x, expected, atol=1e-5 if mode == "area_without_filter" else 0.002)
        print(f"fit {mode}  x={x:.6f}  loss={loss:.8g}", flush=True)
    write_csv(output / "fit.csv", history)
    plot_trial(output, rows, history)


def plot_trial(output, rows, history):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 3.9), layout="constrained")
    gradient, fit = fig.subplots(1, 2)
    right = [row for row in rows if row["pixel"] == "right"]
    x = [row["x"] for row in right]
    sweep = np.linspace(0, 1, 301)
    gradient.plot(sweep, [boundary_flux(v) for v in sweep], color="#283747", label="Exact edge integral")
    gradient.scatter(x, [row["forward_fd"] for row in right], s=54, facecolors="none",
                     edgecolors="#283747", label="Forward finite difference", zorder=3)
    gradient.scatter(x, [row["fixed_ray"] for row in right], s=17, color="#007b73",
                     label="Fixed-ray replay", zorder=4)
    gradient.plot(x, [row["area_without_filter"] for row in right], "x--", color="#a54823",
                  label="Three-point, edge term omitted")
    gradient.set(xlabel="Surfel center (pixels)", ylabel="Right-pixel derivative per pixel of motion",
                 title="Gradient across the shared edge", ylim=(-0.075, 0.57))
    fit.axhline(0.60, color="#86939f", linestyle=":", label="Target position")
    for mode, style, color, label in [
        ("fixed_ray", "o-", "#007b73", "Fixed-ray replay"),
        ("area_without_filter", "x--", "#a54823", "Three-point, edge term omitted"),
        ("area_plus_boundary", "+:", "#283747", "Three-point + analytic edge term"),
    ]:
        samples = [row for row in history if row["mode"] == mode]
        fit.plot([row["step"] for row in samples], [row["x"] for row in samples],
                 style, ms=4.5, color=color, label=label)
    fit.set(xlabel="Gradient updates", ylabel="Surfel center (pixels)",
            title="Fitting the two pixel values", ylim=(0.375, 0.735))
    for axis in (gradient, fit):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.16)
        axis.legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(output / "camera_box_trial.png", dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=int, default=48)
    parser.add_argument("--adjoint-spp", type=int, default=32)
    args = parser.parse_args()
    if args.grid <= 0 or args.adjoint_spp <= 0:
        parser.error("grid and adjoint-spp must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    origin = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="pbdr-camera-box-") as tmp:
        try:
            write_scene(Path(tmp), args.grid)
            renderer = pale.Renderer(tmp, "camera.xml", "emitter.ply", dict(
                integrator="direct", emitter_samples=0, adjoint_spp=args.adjoint_spp,
                renderer_seed=137, adjoint_shadow_footprint_samples=0, logging=5,
                emitter_response_matrix=np.eye(3).tolist()))
            print(f"pale={pale.__file__}  grid={args.grid}  adjoint_spp={args.adjoint_spp}", flush=True)
            run(renderer, args.grid, output)
            del renderer
        finally:
            os.chdir(origin)


if __name__ == "__main__":
    main()
