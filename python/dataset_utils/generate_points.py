#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, Any


def normalize3(x: float, y: float, z: float) -> tuple[float, float, float]:
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 0.0:
        return 1.0, 0.0, 0.0
    inv = 1.0 / length
    return x * inv, y * inv, z * inv


def noisy_quaternion(tangent_noise_deg):
    if tangent_noise_deg <= 0:
        return (1., 0., 0., 0.)
    angle = random.gauss(0., math.radians(tangent_noise_deg))
    axis = normalize3(*(random.gauss(0., 1.) for _ in range(3)))
    sine = math.sin(angle / 2)
    return (math.cos(angle / 2), *(sine * component for component in axis))


def orthonormalize_tangents(
    tu: tuple[float, float, float],
    tv: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    tu_x, tu_y, tu_z = normalize3(*tu)
    dot = tv[0] * tu_x + tv[1] * tu_y + tv[2] * tu_z
    tv_x = tv[0] - dot * tu_x
    tv_y = tv[1] - dot * tu_y
    tv_z = tv[2] - dot * tu_z
    tv_x, tv_y, tv_z = normalize3(tv_x, tv_y, tv_z)
    return (tu_x, tu_y, tu_z), (tv_x, tv_y, tv_z)


def rotate_tangent_frame_with_noise(
    tangentNoiseStd: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    w, x, y, z = noisy_quaternion(tangentNoiseStd)
    tu = (1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y))
    tv = (2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x))
    return tu, tv


def normalize_vector(vector):
    x, y, z = vector
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-8:
        return None
    return [x / length, y / length, z / length]


def cross_product(a, b):
    ax, ay, az = a
    bx, by, bz = b
    return [
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    ]


def compute_tangent_basis_from_normal(nx, ny, nz,
                                      tu_fallback=(1.0, 0.0, 0.0),
                                      tv_fallback=(0.0, 1.0, 0.0)):
    """
    Given a normal (nx, ny, nz), compute an orthonormal tangent basis (tu, tv).
    Returns (tu_x, tu_y, tu_z, tv_x, tv_y, tv_z).
    If the normal is degenerate, fall back to defaults.
    """
    normal = normalize_vector([nx, ny, nz])
    if normal is None:
        return (*tu_fallback, *tv_fallback)

    nx, ny, nz = normal

    # Choose helper vector that is not parallel to normal
    if abs(nz) < 0.999:
        helper = [0.0, 0.0, 1.0]
    else:
        helper = [0.0, 1.0, 0.0]

    # tu = normalize(n × helper)
    tu = cross_product(normal, helper)
    tu = normalize_vector(tu)
    if tu is None:
        # Fallback if cross-product degenerates
        return (*tu_fallback, *tv_fallback)

    # tv = n × tu
    tv = cross_product(normal, tu)
    tv = normalize_vector(tv)
    if tv is None:
        return (*tu_fallback, *tv_fallback)

    return tu[0], tu[1], tu[2], tv[0], tv[1], tv[2]



def compute_grid_dimensions_for_volume(
    targetPointCount: int,
    extentX: float,
    extentY: float,
    extentZ: float,
) -> tuple[int, int, int]:
    targetPointCount = max(1, int(targetPointCount))
    extentX = max(1e-12, extentX)
    extentY = max(1e-12, extentY)
    extentZ = max(1e-12, extentZ)

    volume = extentX * extentY * extentZ
    idealCellVolume = volume / float(targetPointCount)
    idealSpacing = idealCellVolume ** (1.0 / 3.0)

    nx = max(1, int(round(extentX / idealSpacing)))
    ny = max(1, int(round(extentY / idealSpacing)))
    nz = max(1, int(round(extentZ / idealSpacing)))

    best = (nx, ny, nz)
    bestError = abs(nx * ny * nz - targetPointCount)

    for dx in range(-2, 3):
        for dy in range(-2, 3):
            for dz in range(-2, 3):
                cx = max(1, nx + dx)
                cy = max(1, ny + dy)
                cz = max(1, nz + dz)
                err = abs(cx * cy * cz - targetPointCount)
                if err < bestError:
                    bestError = err
                    best = (cx, cy, cz)

    return best

def generate_volume_ply(
    outputPath: Path,
    minX: float,
    maxX: float,
    minY: float,
    maxY: float,
    minZ: float,
    maxZ: float,
    pointCount: int,
    scaleValue: float,
    positionNoiseStd: float,
    tangentNoiseStd: float,
    opacity: float,
    seed: int | None,
    emitter_radius: float = .25,
) -> None:
    if not math.isfinite(emitter_radius) or emitter_radius <= 0:
        raise ValueError("Emitter radius must be positive and finite")
    if seed is not None:
        random.seed(seed)

    minX, maxX = sorted((minX, maxX))
    minY, maxY = sorted((minY, maxY))
    minZ, maxZ = sorted((minZ, maxZ))

    extentX = maxX - minX
    extentY = maxY - minY
    extentZ = maxZ - minZ

    gridX, gridY, gridZ = compute_grid_dimensions_for_volume(
        pointCount, extentX, extentY, extentZ
    )
    generatedPointCount = gridX * gridY * gridZ
    lamps = [(3., -.8, 2.2, 400.), (-3., .8, 2.2, 300.)]
    totalPointCount = generatedPointCount + len(lamps)

    stepX = extentX / (gridX - 1) if gridX > 1 else 0.0
    stepY = extentY / (gridY - 1) if gridY > 1 else 0.0
    stepZ = extentZ / (gridZ - 1) if gridZ > 1 else 0.0

    defaultOpacity = opacity
    defaultBeta = -0.0
    defaultShape = 0.0
    defaultRGB = [0.5, 0.5, 0.5]
    color_noise = 0.05

    lines: list[str] = []
    lines.extend(
        [
            "ply",
            "format ascii 1.0",
            "comment Volume-initialized Gaussian surfels",
            "comment Includes downward-facing beta area emitters",
            f"element vertex {totalPointCount}",
            "property float x",
            "property float y",
            "property float z",
            "property float rot_w",
            "property float rot_x",
            "property float rot_y",
            "property float rot_z",
            "property float su",
            "property float sv",
            "property float albedo_r",
            "property float albedo_g",
            "property float albedo_b",
            "property float opacity",
            "property float beta",
            "property float shape",
            "property float power",
            "property float emission_r",
            "property float emission_g",
            "property float emission_b",
            "end_header",
        ]
    )

    for kz in range(gridZ):
        z0 = minZ + kz * stepZ if gridZ > 1 else 0.5 * (minZ + maxZ)
        for jy in range(gridY):
            y0 = minY + jy * stepY if gridY > 1 else 0.5 * (minY + maxY)
            for ix in range(gridX):
                x0 = minX + ix * stepX if gridX > 1 else 0.5 * (minX + maxX)

                x = x0 + random.gauss(0.0, positionNoiseStd)
                y = y0 + random.gauss(0.0, positionNoiseStd)
                z = z0 + random.gauss(0.0, positionNoiseStd)

                qw, qx, qy, qz = noisy_quaternion(tangentNoiseStd)

                r = defaultRGB[0] + random.gauss(0.0, color_noise)
                g = defaultRGB[1] + random.gauss(0.0, color_noise)
                b = defaultRGB[2] + random.gauss(0.0, color_noise)

                defaultPower = 0.0

                lines.append(
                    f"{x:.6f} {y:.6f} {z:.6f} "
                    f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} "
                    f"{scaleValue:.6f} {scaleValue:.6f} "
                    f"{r:.6f} {g:.6f} {b:.6f} "
                    f"{defaultOpacity:.6f} {defaultBeta:.6f} {defaultShape:.6f} "
                    f"{defaultPower:.6f} 0 0 0"
                )


    # beta=0 gives k=4. Divide total flux equally between the three bands.
    for x, y, z, flux in lamps:
        amplitude = flux * 5 / (3 * math.pi**2 * emitter_radius**2)
        row = (x, y, z, 0, 1, 0, 0, emitter_radius, emitter_radius, 0, 0, 0,
               1, 0, 0, 1, amplitude, amplitude, amplitude)
        lines.append(" ".join(f"{value:.9g}" for value in row))

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"Written {totalPointCount} points "
        f"({generatedPointCount} grid points + {len(lamps)} area emitters, requested {pointCount} grid points)\n"
        f"Grid: {gridX} x {gridY} x {gridZ}\n"
        f"AABB: x[{minX}, {maxX}] y[{minY}, {maxY}] z[{minZ}, {maxZ}]\n"
    )



PRESETS: Dict[str, Dict[str, Any]] = {
    "teapot": {
        "min_x": -0.7,
        "max_x": 0.55,
        "min_y": -0.5,
        "max_y": 0.5,
        "min_z": -0.01,
        "max_z": 0.55,
        "scale": 0.025,
        "position_noise_std": 0.05,
        "tangent_noise_std": 45.0,
    },
    "plant": {
        "min_x": -0.45,
        "max_x": 0.45,
        "min_y": -0.45,
        "max_y": 0.45,
        "min_z": -0.01,
        "max_z": 0.6,
        "scale": 0.025,
        "position_noise_std": 0.05,
        "tangent_noise_std": 45.0,
    },
    "teapot_plane": {
        "min_x": -1.7,
        "max_x": 1.55,
        "min_y": -1.5,
        "max_y": 1.5,
        "min_z": -0.01,
        "max_z": 0.55,
        "scale": 0.025,
        "position_noise_std": 0.05,
        "tangent_noise_std": 5.0,
    },
    "bunny": {
        "min_x": -1,
        "max_x": 1,
        "min_y": -1,
        "max_y": 1,
        "min_z": 0.0,
        "max_z": 0.6,
        "scale": 0.02,
        "position_noise_std": 0.02,
        "tangent_noise_std": 5.0,
    },
    "plane": {
        "min_x": -0.1,
        "max_x": 0.1,
        "min_y": -0.1,
        "max_y": 0.1,
        "min_z": -0.01,
        "max_z": 0.01,
        "scale": 0.05,
        "position_noise_std": 0.01,
        "tangent_noise_std": 00.0,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fill an axis-aligned volume with default-initialized Gaussian surfel points."
    )

    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)

    parser.add_argument(
        "--preset",
        type=str,
        choices=PRESETS.keys(),
        default="teapot",
        help="Preset that defines default volume and noise parameters",
    )

    parser.add_argument("--min-x", type=float)
    parser.add_argument("--max-x", type=float)
    parser.add_argument("--min-y", type=float)
    parser.add_argument("--max-y", type=float)
    parser.add_argument("--min-z", type=float)
    parser.add_argument("--max-z", type=float)

    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--emitter-radius", type=float, default=.25, help="Radius of each area lamp in scene units")
    parser.add_argument("--opacity", type=float, default=1.0)
    parser.add_argument("--position-noise-std", type=float)
    parser.add_argument("--tangent-noise-std", type=float)
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()
    apply_preset_defaults(args)
    return args


def apply_preset_defaults(args: argparse.Namespace) -> None:
    preset_values = PRESETS[args.preset]

    for key, value in preset_values.items():
        if getattr(args, key) is None:
            setattr(args, key, value)


def main() -> None:
    args = parse_args()

    generate_volume_ply(
        outputPath=args.out,
        minX=args.min_x,
        maxX=args.max_x,
        minY=args.min_y,
        maxY=args.max_y,
        minZ=args.min_z,
        maxZ=args.max_z,
        pointCount=args.count,
        scaleValue=args.scale,
        positionNoiseStd=args.position_noise_std,
        tangentNoiseStd=args.tangent_noise_std,
        opacity=args.opacity,
        seed=args.seed,
        emitter_radius=args.emitter_radius,
    )


if __name__ == "__main__":
    main()
