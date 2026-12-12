from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def resolve_rgb_asinh_scale(
    images: Iterable[np.ndarray], objective: str, explicit_scale: float | None = None,
) -> float:
    """Resolve the scale for asinh and target weighting. Zero leaves radiances untransformed."""
    if objective in ("linear", "huber"):
        return 0.0
    if objective not in ("asinh", "target"):
        raise ValueError(f"Unsupported RGB objective {objective!r}")
    if explicit_scale is not None:
        if not np.isfinite(explicit_scale) or explicit_scale <= 0.0:
            raise ValueError("The RGB asinh scale must be finite and positive")
        return float(explicit_scale)
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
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


def compute_l2_grad(
    rendered: np.ndarray, target: np.ndarray, rgb_asinh_scale: float = 0.0, *,
    denoise_adjoint_source: bool | None = None, rgb_target_scale: float = 0.0, denoise_forward: bool = False,
    rgb_huber_delta: float = 0.0,
) -> np.ndarray:
    """Camera source for independent replay. Evaluate the loss derivative at
    the estimated linear RGB, treating OIDN as a radiance estimate only.
    """
    # Older callers passed only denoise_forward. Training supplies the source switch explicitly.
    prediction = _prediction(rendered, denoise_forward if denoise_adjoint_source is None else denoise_adjoint_source)
    diff = _rgb_residual(prediction, np.asarray(target, dtype=np.float64), rgb_asinh_scale)
    if rgb_huber_delta:
        _validate_huber_delta(rgb_huber_delta, rgb_asinh_scale, rgb_target_scale)
        np.clip(diff, -rgb_huber_delta, rgb_huber_delta, out=diff)
    if rgb_asinh_scale:
        diff *= rgb_asinh_scale / np.hypot(prediction, rgb_asinh_scale)
    if rgb_target_scale:
        diff *= _target_weight(target, rgb_target_scale, rgb_asinh_scale) ** 2
    return (diff / diff.size).astype(np.float32)


def compute_l2_loss(
    rendered: np.ndarray, target: np.ndarray, rgb_asinh_scale: float = 0.0, *,
    denoise_forward: bool = False, rgb_target_scale: float = 0.0, denoise_adjoint_source: bool | None = None,
    rgb_huber_delta: float = 0.0,
) -> float:
    """Mean forward RGB objective. Only denoise_forward affects the reported prediction."""
    prediction = _prediction(rendered, denoise_forward)
    diff = _rgb_residual(prediction, np.asarray(target, dtype=np.float64), rgb_asinh_scale)
    if rgb_huber_delta:
        _validate_huber_delta(rgb_huber_delta, rgb_asinh_scale, rgb_target_scale)
        magnitude = np.abs(diff)
        quadratic = np.minimum(magnitude, rgb_huber_delta)
        return float(np.mean(quadratic * (magnitude - 0.5 * quadratic)))
    if rgb_target_scale:
        diff *= _target_weight(target, rgb_target_scale, rgb_asinh_scale)
    return float(0.5 * np.mean(diff ** 2))
