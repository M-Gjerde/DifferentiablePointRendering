"""Object level reconstruction defaults; parsing and validation live in config."""

from dataclasses import dataclass, field

from config import (
    OptimizationConfig as BaseOptimizationConfig,
    RendererSettingsConfig as BaseRendererSettingsConfig,
    parse_args as parse_config_args,
)


@dataclass(kw_only=True)
class RendererSettingsConfig(BaseRendererSettingsConfig):
    adjoint_spp: int = 16


@dataclass
class OptimizationConfig(BaseOptimizationConfig):
    renderer_settings: BaseRendererSettingsConfig = field(default_factory=RendererSettingsConfig, kw_only=True)
    iterations: int = 20000
    learning_rate_position: float = 0.0005
    learning_rate_scale: float = 0.0035
    position_lr_scale_init: float = 1.5
    position_lr_scale_final: float = 0.5
    lr_decay_max_steps: int = 18000
    densification_stats_skip_interval_start: bool = True
    densification_diagnostics: bool = True
    densification_split_scale_factor: float = 1.2
    save_snapshot_rgb: bool = True


def parse_args() -> OptimizationConfig:
    return parse_config_args(OptimizationConfig)
