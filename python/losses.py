from __future__ import annotations

from zipfile import BadZipFile
from pathlib import Path

import numpy as np


def _read_opacity_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    try:
        with np.load(path, allow_pickle=False) as archive:
            coverage = archive["coverage"]
    except (OSError, EOFError, KeyError, ValueError, TypeError, BadZipFile) as exc:
        raise ValueError(f"Cannot load opacity mask {path}: {exc}") from exc
    if coverage.shape != shape:
        raise ValueError(f"Opacity mask {path} has shape {coverage.shape}, expected {shape}")
    if coverage.dtype.kind not in "buif" or not (coverage.min() >= 0 and coverage.max() <= 1):
        raise ValueError(f"Opacity mask {path} must have finite coverage in [0, 1]")
    return coverage


def camera_loss_targets(
    targets: dict[str, np.ndarray], *, black_background: bool, opacity_mask_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Prepare native loss targets without changing RGB previews or residuals.

    Explicit training masks supply fractional coverage independent of RGB.
    Otherwise preserve existing alpha or infer it for a known black backdrop.
    """
    if opacity_mask_dir is None and not black_background:
        return targets
    result = {}
    for camera, image in targets.items():
        if image.ndim != 3 or image.shape[-1] not in (3, 4):
            raise ValueError(f"Expected HxWx3 or HxWx4 targets for '{camera}'")
        if opacity_mask_dir is None and image.shape[-1] == 4:
            result[camera] = image
            continue
        rgba = np.empty((*image.shape[:2], 4), dtype=np.float32)
        rgba[..., :3] = image[..., :3]
        if opacity_mask_dir is not None:
            rgba[..., 3] = _read_opacity_mask(opacity_mask_dir / f"{camera}.alpha.npz", image.shape[:2])
        else:
            rgba[..., 3] = np.any(image > 0, axis=-1)
        result[camera] = rgba
    return result


def _read_emitter_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    try:
        with Image.open(path, formats=("PNG",)) as mask:
            if mask.mode not in ("1", "L"):
                raise ValueError(f"Expected a grayscale emitter mask at {path}, got {mask.mode}")
            if mask.size != shape[::-1]:
                raise ValueError(f"Emitter mask {path} has size {mask.size}, expected {shape[::-1]}")
            return np.asarray(mask.convert("L"))
    except OSError as exc:
        raise ValueError(f"Cannot load emitter mask {path}: {exc}") from exc


def hdr_emitter_masks(targets: dict[str, np.ndarray], mask_dir: Path) -> dict[str, np.ndarray]:
    """Keep every training camera. Nonzero emitter coverage excludes the whole pixel."""
    try:
        return {
            name: np.ascontiguousarray(_read_emitter_mask(mask_dir / f"{name}.png", image.shape[:2]) > 0,
                                       dtype=np.float32)
            for name, image in targets.items()
        }
    except ValueError as exc:
        raise ValueError(f"{exc}. Set multiscale_hdr_exclude_emitters: false to include emitters.") from exc


def emitter_loss_targets(targets: dict[str, np.ndarray], mask_dir: Path) -> dict[str, np.ndarray]:
    """Keep linear emitter RGB and full-frame coverage in views with a visible emitter."""
    result = {}
    for camera, image in targets.items():
        if image.ndim != 3 or image.shape[-1] not in (3, 4):
            raise ValueError(f"Expected HxWx3 or HxWx4 targets for '{camera}'")
        coverage = _read_emitter_mask(mask_dir / f"{camera}.png", image.shape[:2])

        # The camera-only scene omits occluders such as a lampshade. Empty
        # silhouettes cannot constrain the shape of the hidden emitter.
        foreground = coverage > 0
        if not foreground.any():
            continue
        # HDR pixels already include partial coverage at the silhouette.
        rgba = np.zeros((*coverage.shape, 4), dtype=np.float32)
        np.copyto(rgba[..., :3], image[..., :3], where=foreground[..., None])
        rgba[..., 3] = coverage
        rgba[..., 3] /= 255
        result[camera] = rgba
    if not result:
        raise ValueError(f"All training emitter masks in {mask_dir} are empty. Check the emitter threshold.")
    return result


def _rgb_residual(rendered: np.ndarray, target: np.ndarray) -> np.ndarray:
    if rendered.shape != target.shape:
        raise RuntimeError(f"Shape mismatch: rendered {rendered.shape}, target {target.shape}")
    return rendered - target


def _target_weight(target: np.ndarray, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("Fixed-target scale must be finite and nonnegative")
    return scale / np.hypot(np.asarray(target, dtype=np.float64), scale)


def _prediction(rendered: np.ndarray, denoise: bool) -> np.ndarray:
    if denoise:
        from pale import denoise_training_rgb
        rendered = denoise_training_rgb(rendered)
    return np.asarray(rendered, dtype=np.float64)


def _validate_huber_delta(delta: float, target_scale: float) -> None:
    if not np.isfinite(delta) or delta <= 0 or target_scale:
        raise ValueError("Huber delta must be finite, positive and exclusive with rgb_target_scale")


def relative_rgb_options(config: dict, weights: dict | None = None) -> dict:
    """Resolve the same RGB options for training and replay of saved relative objectives."""
    objective = config["rgb_objective"]
    if objective not in ("relative_l2", "relative_huber"):
        raise ValueError(f"Expected a relative RGB objective, got {objective!r}")
    values = config if weights is None else weights
    l2 = objective == "relative_l2"
    return {
        "rgb_relative_anchor": values["rgb_relative_anchor"],
        "rgb_relative_floor": values["rgb_relative_floor"],
        "rgb_huber_delta": 0.0 if l2 else values["rgb_huber_delta"],
        "rgb_relative_huber_tail": "linear" if l2 else config.get("rgb_relative_huber_tail", "linear"),
        "rgb_relative_normalization": "detached_max" if l2 else config.get("rgb_relative_normalization", "reference"),
    }


def _relative_rgb_weight(prediction, target, delta, anchor, floor, tail, normalization, target_scale):
    """One detached scale per RGB pixel. Density-only replay requests detached_max separately."""
    if tail not in ("linear", "sqrt"):
        raise ValueError("rgb_relative_huber_tail must be 'linear' or 'sqrt'")
    if normalization not in ("reference", "detached_max", "densification_only"):
        raise ValueError("rgb_relative_normalization must be 'reference', 'detached_max' or 'densification_only'")
    if tail == "sqrt" and (anchor == 0 or delta == 0):
        raise ValueError("The sqrt tail requires relative Huber")
    if anchor == 0 and floor == 0:
        if normalization != "reference":
            raise ValueError("Prediction normalization requires relative Huber or relative L2")
        return 1.0
    if target_scale or not (np.isfinite(anchor) and anchor > 0 and np.isfinite(floor) and floor > 0):
        raise ValueError("Relative RGB requires positive finite anchor and floor and no target weighting")
    if delta == 0 and normalization != "detached_max":
        raise ValueError("Relative L2 requires detached_max normalization")
    rms = np.sqrt(np.mean(target ** 2, axis=-1, keepdims=True))
    if normalization == "detached_max":
        rms = np.maximum(rms, np.sqrt(np.mean(prediction ** 2, axis=-1, keepdims=True)))
    return anchor / np.hypot(rms, floor)


def _multiscale_hdr(
    prediction: np.ndarray, target: np.ndarray, weight: float, scales: list[int] | tuple[int, ...],
    rgb_weights: np.ndarray | None, exclude_emitters: bool, emitter_mask: np.ndarray | None,
    gradient: np.ndarray | None = None,
) -> float:
    """Weighted patch loss with one denominator per view. Optionally add its image adjoint."""
    height, width, _ = target.shape
    valid = np.ones((height, width)) if rgb_weights is None else np.asarray(rgb_weights, dtype=np.float64)
    if exclude_emitters:
        if emitter_mask is None or emitter_mask.shape != (height, width):
            raise ValueError("HDR emitter exclusion requires an HxW emitter_mask matching the target")
        valid = np.where(emitter_mask > 0, 0.0, valid)
    valid = valid[..., None]
    denominator = np.sum(valid * np.abs(target)) + 1e-8
    residual = valid * (prediction - target)
    factor = weight / (len(scales) * denominator)
    total = 0.0
    for side in scales:
        # reduceat includes the last partial row and column, even for side > image size.
        rows = np.add.reduceat(residual, np.arange(0, height, side), axis=0)
        sums = np.add.reduceat(rows, np.arange(0, width, side), axis=1)
        total += np.abs(sums).sum()
        if gradient is not None:
            slopes = np.sign(sums)[np.arange(height)[:, None] // side, np.arange(width) // side]
            gradient += factor * valid * slopes
    return float(total * factor)


def compute_l2_grad(
    rendered: np.ndarray, target: np.ndarray, *,
    denoise_adjoint_source: bool | None = None, rgb_target_scale: float = 0.0, denoise_forward: bool = False,
    rgb_huber_delta: float = 0.0, rgb_weights: np.ndarray | None = None,
    rgb_relative_anchor: float = 0.0, rgb_relative_floor: float = 0.0,
    rgb_relative_huber_tail: str = "linear", rgb_relative_normalization: str = "reference",
    multiscale_hdr_weight: float = 0.0, multiscale_hdr_scales: list[int] | tuple[int, ...] = (4, 8, 16),
    multiscale_hdr_exclude_emitters: bool = True, emitter_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Camera source for independent replay. Evaluate the loss derivative at
    the estimated linear RGB with the per-pixel weight held fixed. Neither
    the denoiser nor the predicted RMS contributes a derivative.
    """
    # Older callers passed only denoise_forward. Training supplies the source switch explicitly.
    prediction = _prediction(rendered, denoise_forward if denoise_adjoint_source is None else denoise_adjoint_source)
    target = np.asarray(target, dtype=np.float64)
    diff = _rgb_residual(prediction, target)
    weight = _relative_rgb_weight(prediction, target, rgb_huber_delta, rgb_relative_anchor, rgb_relative_floor,
                                  rgb_relative_huber_tail, rgb_relative_normalization, rgb_target_scale)
    if rgb_huber_delta:
        _validate_huber_delta(rgb_huber_delta, rgb_target_scale)
        diff *= weight
        slope = np.clip(diff, -rgb_huber_delta, rgb_huber_delta)
        if rgb_relative_huber_tail == "sqrt":
            slope *= np.sqrt(rgb_huber_delta / np.maximum(np.abs(diff), rgb_huber_delta))
        diff = weight * slope
    elif rgb_relative_anchor:
        # Half-MSE of the scaled residual, with the scale held fixed.
        diff *= weight ** 2
    elif rgb_target_scale:
        diff *= _target_weight(target, rgb_target_scale) ** 2
    if rgb_weights is not None:
        diff *= rgb_weights[..., None]
    diff /= diff.size
    if multiscale_hdr_weight:
        _multiscale_hdr(prediction, target, multiscale_hdr_weight, multiscale_hdr_scales, rgb_weights,
                        multiscale_hdr_exclude_emitters, emitter_mask, gradient=diff)
    return diff.astype(np.float32)


def compute_l2_loss(
    rendered: np.ndarray, target: np.ndarray, *,
    denoise_forward: bool = False, rgb_target_scale: float = 0.0, denoise_adjoint_source: bool | None = None,
    rgb_huber_delta: float = 0.0, rgb_weights: np.ndarray | None = None,
    rgb_relative_anchor: float = 0.0, rgb_relative_floor: float = 0.0,
    rgb_relative_huber_tail: str = "linear", rgb_relative_normalization: str = "reference",
    multiscale_hdr_weight: float = 0.0, multiscale_hdr_scales: list[int] | tuple[int, ...] = (4, 8, 16),
    multiscale_hdr_exclude_emitters: bool = True, emitter_mask: np.ndarray | None = None,
) -> float:
    """Mean forward RGB objective. Only denoise_forward affects the reported prediction."""
    prediction = _prediction(rendered, denoise_forward)
    target = np.asarray(target, dtype=np.float64)
    diff = _rgb_residual(prediction, target)
    weight = _relative_rgb_weight(prediction, target, rgb_huber_delta, rgb_relative_anchor, rgb_relative_floor,
                                  rgb_relative_huber_tail, rgb_relative_normalization, rgb_target_scale)
    if rgb_huber_delta:
        _validate_huber_delta(rgb_huber_delta, rgb_target_scale)
        magnitude = np.abs(weight * diff)
        quadratic = np.minimum(magnitude, rgb_huber_delta)
        contributions = quadratic * (magnitude - 0.5 * quadratic)
        if rgb_relative_huber_tail == "sqrt":
            # Integrate the decaying slope, matching half-squared error at delta.
            above = magnitude > rgb_huber_delta
            contributions[above] = rgb_huber_delta * (
                2 * np.sqrt(rgb_huber_delta * magnitude[above]) - 1.5 * rgb_huber_delta)
    else:
        if rgb_relative_anchor:
            diff *= weight
        elif rgb_target_scale:
            diff *= _target_weight(target, rgb_target_scale)
        contributions = 0.5 * diff ** 2
    if rgb_weights is not None:
        contributions *= rgb_weights[..., None]
    result = float(np.mean(contributions))
    if multiscale_hdr_weight:
        result += _multiscale_hdr(prediction, target, multiscale_hdr_weight, multiscale_hdr_scales, rgb_weights,
                                  multiscale_hdr_exclude_emitters, emitter_mask)
    return result
