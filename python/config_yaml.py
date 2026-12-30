"""Load optimization and renderer dataclass fields from a preset or saved run."""

from dataclasses import fields
import os
from pathlib import Path
import re
from typing import get_args, get_origin, get_type_hints

import yaml

from config import OptimizationConfig, RENDERER_FIELDS
from run_config import saved_near_frustum_threshold, saved_transport_settings


def _saved_run_preset(document, config_type=OptimizationConfig):
    settings = document["optimization_config"]
    renderer = document["renderer_config"]
    if not isinstance(settings, dict) or not isinstance(renderer, dict):
        raise ValueError("optimization_config and renderer_config must be mappings")
    settings = saved_transport_settings(document)
    renderer = renderer.copy()
    # Saved runs from before quadratic MLS used no patch regularizer.
    settings.setdefault("mls_weight", 0.0)

    # Older snapshots also store the resolved min_surfel_area. Reuse that area for fixed runs.
    if "min_surfel_scale_fraction" in settings:
        settings.pop("min_surfel_scale_fraction")
        settings.setdefault("densification_delayed_refinement", False)

    # Preserve explicit input overrides while letting a new dataset supply its own defaults.
    for field in ("scene_xml", "pointcloud_ply"):
        if not settings.pop(f"{field}_is_explicit", False):
            settings.pop(field, None)
    for field in ("output_dir", "output_dir_is_explicit", "checkpoint", "viewer_workspace",
                  "viewer_session", "viewer_live_interval"):
        settings.pop(field, None)

    # Run snapshots store the resolved rates. The CLI applies the multiplier again.
    multiplier = _typed_value(settings.get("learning_rate", 1.0), float) or 1.0
    for field, value in settings.items():
        if field.startswith("learning_rate_"):
            settings[field] = _typed_value(value, float) / multiplier

    # Direct lighting uses one bounce even for runs saved with the inactive defaults.
    if renderer.get("integrator") == "direct":
        renderer.update(path_bounces=1, adjoint_bounces=None)
    # A converted preset can be saved as plain YAML, which rejects retired options.
    names = {field.name for field in fields(config_type)} | {"densification_absgrad"}
    return {key: value for key, value in settings.items() if key in names} | {
        "renderer_settings": {key: value for key, value in renderer.items() if key in RENDERER_FIELDS}
    }


def _typed_value(value, annotation):
    types = get_args(annotation)
    if type(None) in types:
        if value is None:
            return None
        annotation, = (t for t in types if t is not type(None))
    if annotation is Path and isinstance(value, str):
        # A shared preset can use one scene variable for its input and output.
        def expand_variable(match):
            name = match.group(1)
            if not os.environ.get(name):
                raise ValueError(f"set {name} to use this preset")
            return os.environ[name]

        return Path(re.sub(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}", expand_variable, value))
    if annotation is float and type(value) in (int, float, str):
        return float(value)
    if get_origin(annotation) is list and isinstance(value, list):
        item_type, = get_args(annotation)
        return [_typed_value(item, item_type) for item in value]
    if type(value) is annotation:
        return value
    raise ValueError(f"expected {annotation}, got {value!r}")


def load_yaml_overrides(path, config, parser):
    try:
        with path.open(encoding="utf-8") as source:
            document = yaml.safe_load(source)
        if not isinstance(document, dict):
            raise ValueError("expected a mapping of optimization settings")
        saved = "optimization_config" in document and "renderer_config" in document
        if saved:
            document = _saved_run_preset(document, type(config))
        if "densification_absgrad" in document:
            if "densification_abs_gradient" in document:
                raise ValueError("specify only one of densification_absgrad and densification_abs_gradient")
            document["densification_abs_gradient"] = document.pop("densification_absgrad")
        if saved or "prune_near_frustum" in document:
            document["prune_near_frustum"] = saved_near_frustum_threshold(document)
        renderer = document.pop("renderer_settings", {})
        if not isinstance(renderer, dict):
            raise ValueError("renderer_settings must be a mapping")

        choices = {action.dest: action.choices for action in parser._actions if action.choices}
        overrides = {}
        for settings, values, prefix in ((config, document, ""), (config.renderer_settings, renderer, "renderer_settings.")):
            annotations = get_type_hints(type(settings))
            names = {field.name for field in fields(settings)}
            for name, value in values.items():
                if name not in names:
                    raise ValueError(f"unknown setting {prefix}{name}")
                try:
                    converted = _typed_value(value, annotations[name])
                    if name in choices and converted not in choices[name]:
                        raise ValueError(f"expected one of {list(choices[name])}")
                except ValueError as error:
                    raise ValueError(f"{prefix}{name}: {error}") from error
                overrides[name] = converted
        return overrides
    except (OSError, UnicodeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"{path}: {error}")
