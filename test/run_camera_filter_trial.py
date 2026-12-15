"""Compare ordinary native camera-filter derivatives for box, tent, and Gaussian.

Put the pale module built with test/camera_box_trial.patch on PYTHONPATH.
Example: python test/run_camera_filter_trial.py output/camera_filter_interior
"""

import argparse
import os
import tempfile
from math import pi, sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pale

from run_camera_box_trial import RADIUS, write_csv, write_scene


SIGMA = 1 / sqrt(6)  # Match the variance of the unit-radius tent along each axis.
FILTERS = ("box", "tent", "gaussian")
MODES = ("fixed_ray", "area_without_filter", "area_with_filter")
PROBE_CENTERS = (0.05, 0.30, 0.40, 0.50, 0.60, 0.70, 0.95)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def kernel(name, delta):
    """Normalized 1D response and its derivative w.r.t. projected position."""
    if name == "box":
        return ((delta >= -0.5) & (delta < 0.5)).astype(float), np.zeros_like(delta)
    if name == "tent":
        return np.maximum(1 - abs(delta), 0), np.where(abs(delta) < 1, -np.sign(delta), 0)
    if name == "gaussian":
        response = np.exp(-0.5 * (delta / SIGMA)**2) / (sqrt(2 * pi) * SIGMA)
        return response, -delta * response / SIGMA**2
    raise ValueError(f"Unknown filter {name}")


def raster_weights(name, grid):
    # Midpoints on [-0.5, 1.5] x [-0.5, 0.5], as produced by write_scene.
    # The entire emitting disc lies inside this rectangle throughout the trial.
    # The rest of the infinite film is black. Use the full filter normalization.
    sx = (np.arange(2 * grid) + 0.5) / grid - 0.5
    sy = (np.arange(grid) + 0.5) / grid - 0.5
    wx, dx = kernel(name, sx[None, :] - np.array([[0.0], [1.0]]))
    wy, _ = kernel(name, sy)
    factor = wy[None, :, None] / grid**2
    return factor * wx[:, None, :], factor * dx[:, None, :]


def material_reference(name, center, pixel):
    """Integrate intensity and its ordinary interior derivative on the material disc."""
    # Split at filter knots to integrate each smooth piece accurately. The
    # symmetric y integral covers the upper half of the disc twice.
    cuts = [-1.0, 1.0]
    knots = {"box": (-0.5, 0.5), "tent": (-1, 0, 1), "gaussian": ()}
    for knot in knots[name]:
        u = (pixel + knot - center) / RADIUS
        if -1 < u < 1:
            cuts.append(u)
    cuts.sort()
    value = derivative = 0.0
    s = (NODES + 1) / 2
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        u = lo + (NODES + 1) * (hi - lo) / 2
        half_height = np.sqrt(1 - u**2)
        wy, _ = kernel(name, RADIUS * half_height[:, None] * s[None, :])
        # v = s*sqrt(1-u²); alpha = ((1-u²)*(1-s²))^4.
        strip = wy @ ((1 - s**2)**4 * WEIGHTS)
        strip *= RADIUS**2 * half_height * (1 - u**2)**4 * WEIGHTS * (hi - lo) / 2
        wx, dx = kernel(name, center + RADIUS * u - pixel)
        value += strip @ wx
        derivative += strip @ dx
    return value, derivative


def native_red(renderer, center):
    renderer.set_point_translation(float(center), 0, 0)
    return renderer.render_forward()["camera"]["raw"][..., 0].astype(np.float64)


def apply_filter(weights, red):
    return np.einsum("jhw,hw->j", weights, red)


def native_backward(renderer, name, weights, pixel_cotangent, mode):
    _, height, width = weights.shape
    grid = height  # The trial sensor is 2 x 1 coarse pixels.
    source = np.zeros((height, width, 3), dtype=np.float32)
    if mode == "area_without_filter":
        # Independent frozen-weight control, using the original fine-raster API.
        source[..., 0] = np.einsum("j,jhw->hw", pixel_cotangent, weights)
        film_filter = ""
    else:
        # Native replay gathers the values and slopes from the coarse pixels.
        source[::grid, ::grid, 0] = pixel_cotangent
        film_filter = name
    with patch.dict(os.environ, {"PBDR_TRIAL_AREA_CAMERA": "0" if mode == "fixed_ray" else "1",
                                 "PBDR_TRIAL_FILM_FILTER": film_filter,
                                 "PBDR_TRIAL_FILM_GRID": str(grid)}):
        grads, _ = renderer.render_backward({"camera": source})
    return grads["position"][0].copy(), float(grads["emission"][0, 0])


def measure(renderer, name, weights, dx_weights, grid):
    rows = []
    h = 0.001
    for x in PROBE_CENTERS:
        delta = (native_red(renderer, x + h) - native_red(renderer, x - h)) / (2 * h)
        fd = apply_filter(weights, delta)
        red = native_red(renderer, x)
        np.testing.assert_allclose(red.sum() / grid**2, pi * RADIUS**2 / 5, atol=2e-6)
        rgb = apply_filter(weights, red)
        # Lateral translation gives unit horizontal projected velocity at all hits.
        correction = apply_filter(dx_weights, red)
        for j, pixel in enumerate(("left", "right")):
            unit = np.eye(2)[j]
            ray, ray_emission = native_backward(renderer, name, weights, unit, "fixed_ray")
            frozen, _ = native_backward(renderer, name, weights, unit, "area_without_filter")
            interior, area_emission = native_backward(renderer, name, weights, unit, "area_with_filter")
            reference, reference_dx = material_reference(name, x, j)
            rows.append(dict(filter=name, x=x, pixel=pixel, linear_red=rgb[j],
                             reference_red=reference, forward_fd=fd[j], fixed_ray=float(ray[0]),
                             area_without_filter=float(frozen[0]), raster_filter_dx=correction[j],
                             area_with_filter=float(interior[0]), reference_interior_dx=reference_dx,
                             ray_emission=ray_emission, area_emission=area_emission))
    return rows


def fit(renderer, name, weights):
    rows = []
    target_x = 0.60
    target = apply_filter(weights, native_red(renderer, target_x))
    for mode in MODES:
        x = 0.40
        for step in range(129):
            red = native_red(renderer, x)
            residual = apply_filter(weights, red) - target
            position, _ = native_backward(renderer, name, weights, residual, mode)
            grad = float(position[0])
            rows.append(dict(filter=name, mode=mode, step=step, x=x,
                             loss=float(residual @ residual) / 2, dx=grad))
            if step in (12, 128):
                print(f"{name} {mode}: step={step} x={x:.7f}", flush=True)
            if step < 128:
                x -= 4 * grad  # Same learning rate as the box trial.
    return rows


def check_projection(renderer, name, weights):
    """Check all three world-space components at an off-axis, noncentral hit."""
    center = np.array([0.38, 0.06, 0.10])
    h = 0.001

    def right_pixel(xyz):
        for axis, coord in enumerate(xyz):
            renderer.set_point_translation(float(coord), axis, 0)
        red = renderer.render_forward()["camera"]["raw"][..., 0]
        return apply_filter(weights, red)[1]

    fd = np.array([(right_pixel(center + h * axis) - right_pixel(center - h * axis)) / (2 * h)
                   for axis in np.eye(3)])
    right_pixel(center)
    interior, _ = native_backward(renderer, name, weights, [0, 1], "area_with_filter")
    for axis in (1, 2):
        renderer.set_point_translation(0.0, axis, 0)
    return [dict(filter=name, axis=axis, forward_fd=value, native_interior=float(grad))
            for axis, value, grad in zip("xyz", fd, interior)]


def plot(output, rows, history):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.8, 5.2))
    axes = fig.subplots(2, 3, sharex="row", sharey="row")
    for col, name in enumerate(FILTERS):
        gradient, position = axes[:, col]
        right = [row for row in rows if row["pixel"] == "right" and row["filter"] == name]
        xs = [row["x"] for row in right]
        gradient.plot(xs, [r["forward_fd"] for r in right], "o:", color="#394957", mfc="white",
                      ms=5, lw=1.2, label="Forward finite difference", zorder=2)
        gradient.plot(xs, [r["fixed_ray"] for r in right], "x", color="#007b70",
                      ms=6, label="Fixed-ray replay", zorder=3)
        gradient.plot(xs, [r["area_with_filter"] for r in right], "+-", color="#b14e20",
                      ms=7, lw=1.1, label="Three-point, interior derivative", zorder=4)
        position.axhline(.60, color="#394957", ls=":", lw=1)
        for mode, color, style in [("fixed_ray", "#007b70", "--"), ("area_with_filter", "#b14e20", "-")]:
            run = [r for r in history if r["mode"] == mode and r["filter"] == name]
            position.plot([r["step"] for r in run], [r["x"] for r in run], style, color=color, lw=1.5)
        gradient.set(title=name.title(), xlabel="Surfel center (px)")
        position.set(xlabel="Gradient updates", ylim=(.386, .622))
    axes[0, 0].set_ylabel("Right-pixel derivative / px")
    axes[1, 0].set_ylabel("Fitted center (px)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, fontsize=9)
    fig.subplots_adjust(left=.085, right=.985, bottom=.185, top=.93, hspace=.58, wspace=.17)
    fig.savefig(output / "camera_filter_trial.png", dpi=150)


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
    gradients, history, projection = [], [], []
    with tempfile.TemporaryDirectory(prefix="pbdr-camera-filters-") as tmp:
        try:
            write_scene(Path(tmp), args.grid)
            renderer = pale.Renderer(tmp, "camera.xml", "emitter.ply", dict(
                integrator="direct", emitter_samples=0, adjoint_spp=args.adjoint_spp,
                renderer_seed=137, adjoint_shadow_footprint_samples=0, logging=5,
                emitter_response_matrix=np.eye(3).tolist()))
            print(f"pale={pale.__file__}  grid={args.grid}  adjoint_spp={args.adjoint_spp}", flush=True)
            for name in FILTERS:
                weights, dx_weights = raster_weights(name, args.grid)
                gradients.extend(measure(renderer, name, weights, dx_weights, args.grid))
                history.extend(fit(renderer, name, weights))
                projection.extend(check_projection(renderer, name, weights))
            del renderer
        finally:
            os.chdir(origin)
    write_csv(output / "gradients.csv", gradients)
    write_csv(output / "fit.csv", history)
    write_csv(output / "projection.csv", projection)
    for row in gradients:
        np.testing.assert_allclose(row["linear_red"], row["reference_red"], atol=8e-5)
        np.testing.assert_allclose(row["area_without_filter"], 0, atol=1e-5)
        if row["filter"] == "box":
            np.testing.assert_allclose(row["area_with_filter"], 0, atol=1e-5)
        else:
            np.testing.assert_allclose(row["forward_fd"], row["reference_interior_dx"], atol=2e-4)
            np.testing.assert_allclose(row["area_with_filter"], row["forward_fd"], atol=0.003)
        np.testing.assert_allclose(row["fixed_ray"], row["forward_fd"], atol=0.012)
        np.testing.assert_allclose(row["area_emission"], row["linear_red"], atol=0.003)
        np.testing.assert_allclose(row["ray_emission"], row["area_emission"], atol=1e-6)
    for row in projection:
        if row["filter"] != "box":
            np.testing.assert_allclose(row["native_interior"], row["forward_fd"], atol=0.004)
    for row in history:
        if row["step"] == 128:
            frozen = (row["mode"] == "area_without_filter" or
                      (row["filter"] == "box" and row["mode"] == "area_with_filter"))
            expected = 0.40 if frozen else 0.60
            np.testing.assert_allclose(row["x"], expected, atol=5e-4)
    plot(output, gradients, history)


if __name__ == "__main__":
    main()
