from __future__ import annotations

from collections.abc import Callable, Iterable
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
                # Preserve masked/frozen entries exactly (including zero radii
                # on point lights), rather than introducing log/exp roundoff.
                param.copy_(torch.where(unchanged, original, param))
            for param, physical_gradient in gradients:
                param.grad = physical_gradient

        return loss if closure is not None else result


class LogScaleAdam(_LogScaleStepMixin, torch.optim.Adam):
    pass


class LogScaleSGD(_LogScaleStepMixin, torch.optim.SGD):
    pass


class MaskedAdam(torch.optim.Optimizer):
    """
    Adam that supports per-surfel masked updates.

    Expected attributes on each Parameter before step():
      - param.updateMask: bool tensor broadcastable to param.grad shape
      - param.surfelMask: bool tensor of shape (N,) (one bool per surfel/row)

    Behavior:
      - Only rows with surfelMask=True have their Adam moments updated.
      - Only entries with updateMask=True are updated in the parameter tensor.
      - Per-surfel bias correction uses a per-surfel step counter (shape (N,)).
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid betas: {betas}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("MaskedAdam expects dense gradients (got sparse).")

                update_mask = getattr(param, "updateMask", None)
                surfel_mask = getattr(param, "surfelMask", None)

                # If no mask provided, behave like standard Adam (single global step)
                if update_mask is None or surfel_mask is None:
                    state = self.state[param]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    step = state["step"]

                    if weight_decay != 0.0:
                        grad = grad.add(param, alpha=weight_decay)

                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bias_correction1 = 1.0 - (beta1 ** step)
                    bias_correction2 = 1.0 - (beta2 ** step)

                    denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                    step_size = lr / bias_correction1
                    param.addcdiv_(exp_avg, denom, value=-step_size)
                    continue

                # Masked mode (per-surfel steps)
                state = self.state[param]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                    # One step counter per surfel (row)
                    state["surfel_step"] = torch.zeros(
                        (surfel_mask.shape[0],),
                        device=param.device,
                        dtype=torch.int64,
                    )

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                surfel_step = state["surfel_step"]  # (N,)

                # Weight decay only where we update
                if weight_decay != 0.0:
                    grad = torch.where(update_mask, grad + weight_decay * param, grad)

                # Update moments only where masked-in
                exp_avg.copy_(torch.where(update_mask, exp_avg * beta1 + (1.0 - beta1) * grad, exp_avg))
                exp_avg_sq.copy_(torch.where(update_mask, exp_avg_sq * beta2 + (1.0 - beta2) * (grad * grad), exp_avg_sq))

                # Increment per-surfel step only for surfels being updated
                surfel_step.add_(surfel_mask.to(torch.int64))

                # Bias correction per surfel, then broadcast to parameter shape
                # (N,) -> (N,1) or (N,1,1,...) to match param dims
                if grad.ndim == 1:
                    t = surfel_step.to(torch.float32)  # (N,)
                    bias_correction1 = 1.0 - torch.pow(torch.tensor(beta1, device=param.device), t)
                    bias_correction2 = 1.0 - torch.pow(torch.tensor(beta2, device=param.device), t)

                    denom = (exp_avg_sq.sqrt() / bias_correction2.sqrt()).add_(eps)
                    step_size = lr / bias_correction1.clamp_min(1e-12)

                    update = step_size * (exp_avg / denom)
                    param.copy_(torch.where(update_mask, param - update, param))
                else:
                    expand_shape = (surfel_step.shape[0],) + (1,) * (grad.ndim - 1)
                    t = surfel_step.view(expand_shape).to(torch.float32)

                    beta1_t = torch.pow(torch.tensor(beta1, device=param.device), t)
                    beta2_t = torch.pow(torch.tensor(beta2, device=param.device), t)
                    bias_correction1 = 1.0 - beta1_t
                    bias_correction2 = 1.0 - beta2_t

                    denom = (exp_avg_sq.sqrt() / bias_correction2.sqrt()).add_(eps)
                    step_size = lr / bias_correction1.clamp_min(1e-12)

                    update = step_size * (exp_avg / denom)
                    param.copy_(torch.where(update_mask, param - update, param))

        return loss


class LogScaleMaskedAdam(_LogScaleStepMixin, MaskedAdam):
    pass


def create_masked_optimizer(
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
    """Build an optimizer whose scale learning rate acts on log radii.

    Callers supply physical radii and physical-radius gradients as before.
    """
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
    if opt_type in ("masked_adam", "nullgrad_adam", "sparse_adam"):
        return LogScaleMaskedAdam(param_groups)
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

    decay_start_iteration = int(getattr(config, "lr_decay_start_iteration", 0))
    if getattr(config, "use_position_lr_scene_scale", False):
        base_learning_rates["position"] *= position_scene_scale
    decay_max_steps = int(getattr(config, "lr_decay_max_steps", 0))

    if bool(getattr(config, "use_global_lr_decay", False)):
        global_lr_scale_func = make_exponential_scale_func(
            scale_init=float(getattr(config, "global_lr_scale_init", 1.0)),
            scale_final=float(getattr(config, "global_lr_scale_final", 1.0)),
            start_iteration=decay_start_iteration,
            max_steps=decay_max_steps,
        )
    else:
        global_lr_scale_func = make_constant_scale_func()

    if bool(getattr(config, "use_position_lr_decay", False)):
        position_schedule_factory = (
            make_exponential_scale_func
            if bool(getattr(config, "position_lr_decay_exponential", True))
            else make_linear_scale_func
        )
        position_lr_scale_func = position_schedule_factory(
            scale_init=float(getattr(config, "position_lr_scale_init", 1.0)),
            scale_final=float(getattr(config, "position_lr_scale_final", 1.0)),
            start_iteration=decay_start_iteration,
            max_steps=decay_max_steps,
        )
    else:
        position_lr_scale_func = make_constant_scale_func()

    return {
        "base_learning_rates": base_learning_rates,
        "global_lr_scale_func": global_lr_scale_func,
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
    global_lr_scale_func = learning_rate_schedules.get("global_lr_scale_func", make_constant_scale_func())
    parameter_lr_scale_funcs = learning_rate_schedules.get("parameter_lr_scale_funcs", {})

    if not callable(global_lr_scale_func):
        raise RuntimeError("global_lr_scale_func must be callable.")

    global_lr_scale = float(global_lr_scale_func(iteration))
    active_learning_rates: dict[str, float] = {
        "global_lr_scale": global_lr_scale,
        "emission": base_learning_rates.get("emission", 0.0) * global_lr_scale,
    }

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
        parameter_lr_scale_func = parameter_lr_scale_funcs.get(group_name, make_constant_scale_func())

        if not callable(parameter_lr_scale_func):
            raise RuntimeError(f"LR scale function for parameter group '{group_name}' must be callable.")

        parameter_lr_scale = float(parameter_lr_scale_func(iteration))
        learning_rate = base_learning_rate * global_lr_scale * parameter_lr_scale

        parameter_group["lr"] = learning_rate
        active_learning_rates[group_name] = learning_rate
        active_learning_rates[f"{group_name}_lr_scale"] = parameter_lr_scale

    return active_learning_rates
