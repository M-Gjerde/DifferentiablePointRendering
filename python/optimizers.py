from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
import torch

from config import OptimizationConfig


class _LogScaleStepMixin:
    """Optimize log radii while exposing physical radii between optimizer steps.

    Rendering, manual adjoints, splitting and PLY files all use physical scales.
    Only the group named ``scale`` is transformed; its optimizer state therefore
    contains moments of dL/d(log s), including across topology rebuilds.
    """

    @torch.no_grad()
    def step(self, closure=None):
        # Closures must see the same physical parameters as the renderer.
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        transformed = []
        gradients = []
        try:
            for group in self.param_groups:
                if group.get("name") != "scale":
                    continue
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    if param.grad.is_sparse:
                        raise RuntimeError("Log-scale optimization requires dense gradients.")
                    physical_gradient = param.grad
                    gradients.append((param, physical_gradient))
                    if group["lr"] == 0.0:
                        param.grad = None
                        continue
                    # Keep these physical bounds aligned with the device optimizer
                    # and render_hooks.verify_scales_inplace.
                    physical = torch.nan_to_num(
                        param, nan=1e-6, posinf=5.0, neginf=1e-6,
                    ).clamp(1e-6, 5.0)
                    original = param.detach().clone()
                    log_scale = physical.log()
                    param.grad = physical_gradient * physical
                    param.copy_(log_scale)
                    transformed.append((param, original, log_scale))

            result = super().step()
        finally:
            for param, original, log_scale in transformed:
                # Bound before exp to avoid overflow, then bound again to remove
                # roundoff at the physical endpoints.
                unchanged = param == log_scale
                param.clamp_(math.log(1e-6), math.log(5.0)).exp_().clamp_(1e-6, 5.0)
                # Avoid log/exp roundoff for unchanged radii, including point lights.
                param.copy_(torch.where(unchanged, original, param))
            for param, physical_gradient in gradients:
                param.grad = physical_gradient

        return loss if closure is not None else result


class LogScaleAdam(_LogScaleStepMixin, torch.optim.Adam):
    pass


class LogScaleSGD(_LogScaleStepMixin, torch.optim.SGD):
    pass


def create_optimizer(
    config: OptimizationConfig,
    positions: torch.nn.Parameter,
    rotation: torch.nn.Parameter,
    scales: torch.nn.Parameter,
    albedos: torch.nn.Parameter,
    opacities: torch.nn.Parameter,
    betas: torch.nn.Parameter,
    powers: torch.nn.Parameter,
    *,
    roughness: torch.nn.Parameter | None = None,
    metalness: torch.nn.Parameter | None = None,
) -> torch.optim.Optimizer:
    """Optimize log radii using physical radii and their gradients from the renderer."""
    opt_type = config.optimizer_type.lower()

    param_groups = [
        {"params": [positions], "lr": config.learning_rate_position, "name": "position"},
        {"params": [rotation], "lr": config.learning_rate_rotation, "name": "rotation"},
        {"params": [scales], "lr": config.learning_rate_scale, "name": "scale"},
        {"params": [albedos], "lr": config.learning_rate_albedo, "name": "albedo"},
        {"params": [opacities], "lr": config.learning_rate_opacity, "name": "opacity"},
        {"params": [betas], "lr": config.learning_rate_beta, "name": "beta"},
        {"params": [powers], "lr": 0.0, "name": "power"},
    ]
    for name, parameter in (("roughness", roughness), ("metalness", metalness)):
        if parameter is not None:
            param_groups.append({
                "params": [parameter], "lr": get_required_learning_rate(config, f"learning_rate_{name}"), "name": name,
            })

    if opt_type == "sgd":
        return LogScaleSGD(param_groups, momentum=0.8)
    if opt_type == "adam":
        return LogScaleAdam(param_groups)
    raise ValueError(f"Unknown optimizer_type: {config.optimizer_type}")


def make_constant_scale_func() -> Callable[[int], float]:
    def schedule(_: int) -> float:
        return 1.0

    return schedule


def make_exponential_scale_func(
        scale_init: float,
        scale_final: float,
        max_steps: int,
        start_iteration: int = 0,
) -> Callable[[int], float]:
    if scale_init <= 0.0:
        raise ValueError(f"scale_init must be positive, got {scale_init}")
    if scale_final <= 0.0:
        raise ValueError(f"scale_final must be positive, got {scale_final}")
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")

    if max_steps == 0:
        def immediate_schedule(iteration: int) -> float:
            return scale_init if iteration < start_iteration else scale_final

        return immediate_schedule

    def schedule(iteration: int) -> float:
        t = np.clip(float(iteration - start_iteration) / float(max_steps), 0.0, 1.0)
        return float(
            np.exp(
                np.log(scale_init) * (1.0 - t)
                + np.log(scale_final) * t
            )
        )

    return schedule


def make_linear_scale_func(
        scale_init: float,
        scale_final: float,
        max_steps: int,
        start_iteration: int = 0,
) -> Callable[[int], float]:
    if scale_init <= 0.0:
        raise ValueError(f"scale_init must be positive, got {scale_init}")
    if scale_final <= 0.0:
        raise ValueError(f"scale_final must be positive, got {scale_final}")
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")

    def schedule(iteration: int) -> float:
        if max_steps == 0:
            return scale_init if iteration < start_iteration else scale_final
        t = np.clip(float(iteration - start_iteration) / float(max_steps), 0.0, 1.0)
        return float(scale_init * (1.0 - t) + scale_final * t)

    return schedule


def get_required_learning_rate(config: OptimizationConfig, attribute_name: str) -> float:
    learning_rate = getattr(config, attribute_name)
    if learning_rate is None:
        raise ValueError(f"config.{attribute_name} must be resolved before creating LR schedules.")
    return float(learning_rate)


def camera_extent_lr_scale(camera_positions) -> float:
    """2DGS scene extent: 1.1 times the maximum distance from the camera mean."""
    centers = np.asarray(camera_positions, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) == 0 or not np.isfinite(centers).all():
        raise ValueError("Expected a nonempty, finite Nx3 array of training-camera positions")
    extent = float(1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())
    if extent <= 0:
        raise ValueError("Scene-scaled position LR requires non-coincident training cameras")
    return extent


def create_learning_rate_schedules(config: OptimizationConfig, position_scene_scale: float = 1.0) -> dict[str, object]:
    if not math.isfinite(position_scene_scale) or position_scene_scale <= 0:
        raise ValueError("position_scene_scale must be finite and positive")
    base_learning_rates = {
        "position": get_required_learning_rate(config, "learning_rate_position"),
        "rotation": get_required_learning_rate(config, "learning_rate_rotation"),
        "scale": get_required_learning_rate(config, "learning_rate_scale"),
        "albedo": get_required_learning_rate(config, "learning_rate_albedo"),
        "emission": float(getattr(config, "learning_rate_emission", 0.0)),
        "opacity": get_required_learning_rate(config, "learning_rate_opacity"),
        "beta": get_required_learning_rate(config, "learning_rate_beta"),
        "power": 0.0,
        "roughness": get_required_learning_rate(config, "learning_rate_roughness"),
        "metalness": get_required_learning_rate(config, "learning_rate_metalness"),
    }

    if getattr(config, "use_position_lr_scene_scale", False):
        base_learning_rates["position"] *= position_scene_scale

    if bool(getattr(config, "use_position_lr_decay", False)):
        position_schedule_factory = (
            make_exponential_scale_func
            if bool(getattr(config, "position_lr_decay_exponential", True))
            else make_linear_scale_func
        )
        position_lr_scale_func = position_schedule_factory(
            scale_init=float(getattr(config, "position_lr_scale_init", 1.0)),
            scale_final=float(getattr(config, "position_lr_scale_final", 1.0)),
            start_iteration=config.lr_decay_start_iteration,
            max_steps=config.lr_decay_max_steps,
        )
    else:
        position_lr_scale_func = make_constant_scale_func()

    return {
        "base_learning_rates": base_learning_rates,
        "parameter_lr_scale_funcs": {
            "position": position_lr_scale_func,
        },
    }


def update_optimizer_learning_rates(
        optimizer: torch.optim.Optimizer,
        learning_rate_schedules: dict[str, object],
        iteration: int,
) -> dict[str, float]:
    base_learning_rates = learning_rate_schedules.get("base_learning_rates", {})
    parameter_lr_scale_funcs = learning_rate_schedules.get("parameter_lr_scale_funcs", {})

    active_learning_rates: dict[str, float] = {"emission": base_learning_rates.get("emission", 0.0)}

    for parameter_group in optimizer.param_groups:
        group_name = parameter_group.get("name", None)
        if group_name is None:
            raise RuntimeError(
                "Optimizer parameter group is missing a 'name'. "
                "Add names such as 'position', 'rotation', 'scale', 'albedo', 'opacity', 'beta', or 'power'."
            )

        group_name = str(group_name)

        if group_name not in base_learning_rates:
            raise RuntimeError(f"No base learning rate registered for parameter group '{group_name}'.")

        base_learning_rate = float(base_learning_rates[group_name])
        parameter_lr_scale_func = parameter_lr_scale_funcs.get(group_name)
        parameter_lr_scale = float(parameter_lr_scale_func(iteration)) if parameter_lr_scale_func else 1.0
        learning_rate = base_learning_rate * parameter_lr_scale

        parameter_group["lr"] = learning_rate
        active_learning_rates[group_name] = learning_rate
        active_learning_rates[f"{group_name}_lr_scale"] = parameter_lr_scale

    return active_learning_rates
