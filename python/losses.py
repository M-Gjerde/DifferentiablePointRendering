from __future__ import annotations

import json
from zipfile import BadZipFile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

_REC709_LUMINANCE = (0.2126, 0.7152, 0.0722)


def highlight_receiver_bounds(dataset_path: Path) -> list[list[float]]:
    """Read the fixed world-space receiver volume, independent of the current surfels."""
    path = dataset_path / "initialization.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))["settings"]
        bounds = np.array([settings["bounds_min"], settings["bounds_max"]], dtype=np.float64)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            raise ValueError("Invalid bounds")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"--rgb-highlight-use-initialization-bounds requires finite settings.bounds_min "
                         f"and settings.bounds_max (three increasing coordinate pairs) in {path}") from exc
    return bounds.tolist()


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


def emitter_loss_targets(targets: dict[str, np.ndarray], mask_dir: Path) -> dict[str, np.ndarray]:
    """Keep linear emitter RGB and full-frame coverage in views with a visible emitter."""
    from PIL import Image

    result = {}
    for camera, image in targets.items():
        if image.ndim != 3 or image.shape[-1] not in (3, 4):
            raise ValueError(f"Expected HxWx3 or HxWx4 targets for '{camera}'")
        path = mask_dir / f"{camera}.png"
        size = (image.shape[1], image.shape[0])
        try:
            with Image.open(path, formats=("PNG",)) as mask:
                if mask.mode not in ("1", "L"):
                    raise ValueError(f"Expected a grayscale emitter mask at {path}, got {mask.mode}")
                if mask.size != size:
                    raise ValueError(f"Emitter mask {path} has size {mask.size}, expected {size}")
                coverage = np.asarray(mask.convert("L"))
        except OSError as exc:
            raise ValueError(f"Cannot load emitter mask {path}: {exc}") from exc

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


def compute_rgb_highlight_weights(
    targets: dict[str, np.ndarray], references: dict[str, np.ndarray], floor: float, *, offset: float = 0.01,
) -> dict[str, np.ndarray]:
    """Weight HDR target luminance above the fixed brightness reference for each ray."""
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("RGB highlight offset must be finite and positive")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("RGB highlight floor must be in [0, 1]")
    if not references:
        return {}  # No positive initialized light. Keep the ordinary RGB objective.
    weights = {}
    for camera, target in targets.items():
        if camera not in references:
            raise ValueError(f"Missing highlight reference for training camera '{camera}'")
        reference = np.asarray(references[camera], dtype=np.float64)
        if reference.shape != target.shape[:2]:
            raise ValueError(f"Highlight reference {reference.shape} differs from target {target.shape[:2]} for '{camera}'")
        luminance = target[..., :3] @ _REC709_LUMINANCE
        if not np.isfinite(luminance).all() or not np.isfinite(reference).all() or (reference < 0.0).any():
            raise ValueError(f"Expected finite target luminance and finite nonnegative highlight references for '{camera}'")
        ratio = np.maximum(1.0, (luminance + offset) / (reference + offset))
        weights[camera] = (floor + (1.0 - floor) / (1.0 + (ratio / 2.0) ** 4)).astype(np.float32)
    return weights


def resolve_rgb_asinh_scale(
    images: Iterable[np.ndarray], objective: str, explicit_scale: float | None = None,
) -> float:
    """Resolve the scale for asinh and target weighting. Zero leaves radiances untransformed."""
    if objective in ("linear", "huber", "relative_huber"):
        return 0.0
    if objective not in ("asinh", "target"):
        raise ValueError(f"Unsupported RGB objective {objective!r}")
    if explicit_scale is not None:
        if not np.isfinite(explicit_scale) or explicit_scale <= 0.0:
            raise ValueError("The RGB asinh scale must be finite and positive")
        return float(explicit_scale)
    weights = np.array(_REC709_LUMINANCE, dtype=np.float32)
    positive = []
    for image in images:
        luminance = image[..., :3] @ weights
        values = luminance[np.isfinite(luminance) & (luminance > 0)]
        if values.size:
            positive.append(values)
    # An all-black capture supplies no positive radiance from which to estimate a scale.
    return float(np.quantile(np.concatenate(positive), 0.75, overwrite_input=True)) if positive else 0.0


def _rgb_residual(rendered: np.ndarray, target: np.ndarray, scale: float) -> np.ndarray:
    if rendered.shape != target.shape:
        raise RuntimeError(f"Shape mismatch: rendered {rendered.shape}, target {target.shape}")
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("The RGB asinh scale must be finite and nonnegative")
    if scale == 0.0:
        return rendered - target
    return scale * (np.arcsinh(rendered / scale) - np.arcsinh(target / scale))


def _target_weight(target: np.ndarray, scale: float, asinh: float) -> np.ndarray:
    if not np.isfinite(scale) or scale < 0.0 or asinh:
        raise ValueError("Fixed-target scale must be finite, nonnegative and exclusive with asinh")
    return scale / np.hypot(np.asarray(target, dtype=np.float64), scale)


def _prediction(rendered: np.ndarray, denoise: bool) -> np.ndarray:
    if denoise:
        from pale import denoise_training_rgb
        rendered = denoise_training_rgb(rendered)
    return np.asarray(rendered, dtype=np.float64)


def _validate_huber_delta(delta: float, asinh_scale: float, target_scale: float) -> None:
    if not np.isfinite(delta) or delta <= 0 or asinh_scale or target_scale:
        raise ValueError("Huber delta must be finite, positive and exclusive with other RGB scales")


def _relative_huber_weight(target, delta, anchor, floor, tail):
    """Fixed per-pixel multiplier shared by the RGB channels."""
    if tail not in ("linear", "sqrt"):
        raise ValueError("rgb_relative_huber_tail must be 'linear' or 'sqrt'")
    if anchor == 0 and floor == 0:
        if tail == "sqrt":
            raise ValueError("The sqrt tail requires relative Huber")
        return 1.0
    if not (delta > 0 and np.isfinite(anchor) and anchor > 0 and np.isfinite(floor) and floor > 0):
        raise ValueError("Relative Huber requires positive finite delta, anchor and floor")
    rgb = np.asarray(target, dtype=np.float64)
    return anchor / np.hypot(np.sqrt(np.mean(rgb ** 2, axis=-1, keepdims=True)), floor)


def compute_l2_grad(
    rendered: np.ndarray, target: np.ndarray, rgb_asinh_scale: float = 0.0, *,
    denoise_adjoint_source: bool | None = None, rgb_target_scale: float = 0.0, denoise_forward: bool = False,
    rgb_huber_delta: float = 0.0, rgb_weights: np.ndarray | None = None,
    rgb_relative_anchor: float = 0.0, rgb_relative_floor: float = 0.0,
    rgb_relative_huber_tail: str = "linear",
) -> np.ndarray:
    """Camera source for independent replay. Evaluate the loss derivative at
    the estimated linear RGB, treating OIDN as a radiance estimate only.
    """
    # Older callers passed only denoise_forward. Training supplies the source switch explicitly.
    prediction = _prediction(rendered, denoise_forward if denoise_adjoint_source is None else denoise_adjoint_source)
    diff = _rgb_residual(prediction, np.asarray(target, dtype=np.float64), rgb_asinh_scale)
    weight = _relative_huber_weight(target, rgb_huber_delta, rgb_relative_anchor, rgb_relative_floor,
                                    rgb_relative_huber_tail)
    if rgb_huber_delta:
        _validate_huber_delta(rgb_huber_delta, rgb_asinh_scale, rgb_target_scale)
        diff *= weight
        slope = np.clip(diff, -rgb_huber_delta, rgb_huber_delta)
        if rgb_relative_huber_tail == "sqrt":
            slope *= np.sqrt(rgb_huber_delta / np.maximum(np.abs(diff), rgb_huber_delta))
        diff = weight * slope
    if rgb_asinh_scale:
        diff *= rgb_asinh_scale / np.hypot(prediction, rgb_asinh_scale)
    if rgb_target_scale:
        diff *= _target_weight(target, rgb_target_scale, rgb_asinh_scale) ** 2
    if rgb_weights is not None:
        diff *= rgb_weights[..., None]
    return (diff / diff.size).astype(np.float32)


def compute_l2_loss(
    rendered: np.ndarray, target: np.ndarray, rgb_asinh_scale: float = 0.0, *,
    denoise_forward: bool = False, rgb_target_scale: float = 0.0, denoise_adjoint_source: bool | None = None,
    rgb_huber_delta: float = 0.0, rgb_weights: np.ndarray | None = None,
    rgb_relative_anchor: float = 0.0, rgb_relative_floor: float = 0.0,
    rgb_relative_huber_tail: str = "linear",
) -> float:
    """Mean forward RGB objective. Only denoise_forward affects the reported prediction."""
    prediction = _prediction(rendered, denoise_forward)
    diff = _rgb_residual(prediction, np.asarray(target, dtype=np.float64), rgb_asinh_scale)
    weight = _relative_huber_weight(target, rgb_huber_delta, rgb_relative_anchor, rgb_relative_floor,
                                    rgb_relative_huber_tail)
    if rgb_huber_delta:
        _validate_huber_delta(rgb_huber_delta, rgb_asinh_scale, rgb_target_scale)
        magnitude = np.abs(weight * diff)
        quadratic = np.minimum(magnitude, rgb_huber_delta)
        contributions = quadratic * (magnitude - 0.5 * quadratic)
        if rgb_relative_huber_tail == "sqrt":
            # Integrate the decaying slope, matching half-squared error at delta.
            above = magnitude > rgb_huber_delta
            contributions[above] = rgb_huber_delta * (
                2 * np.sqrt(rgb_huber_delta * magnitude[above]) - 1.5 * rgb_huber_delta)
    else:
        if rgb_target_scale:
            diff *= _target_weight(target, rgb_target_scale, rgb_asinh_scale)
        contributions = 0.5 * diff ** 2
    if rgb_weights is not None:
        contributions *= rgb_weights[..., None]
    return float(np.mean(contributions))
