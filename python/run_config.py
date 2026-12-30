"""Write run settings as YAML and read current or archived runs."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


RUN_CONFIG_FILENAME = "run_config.yaml"


def saved_transport_settings(run: dict) -> dict:
    """Convert legacy snapshot cutoffs using the 16-view Horse calibration."""
    settings = dict(run.get("optimization_config") or {})
    if run.get("transport_score_unit") is None:
        for name in ("inactive_transport_min_score", "inactive_transport_min_score_start",
                     "inactive_transport_min_score_end"):
            if settings.get(name) is not None:
                settings[name] = float(settings[name]) / 16
    return settings


def saved_near_frustum_threshold(settings: dict) -> float | None:
    """Keep pruning disabled for runs that predate the switch. New runs store an explicit null or depth."""
    value = settings.get("prune_near_frustum", 0.0)
    if isinstance(value, bool):
        return None if value else 0.0
    return value


def write_run_config(run_dir: Path, config: dict) -> Path:
    path = run_dir / RUN_CONFIG_FILENAME
    temp_path = None
    try:
        # A partial YAML file can parse as a valid mapping while the viewer polls.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir,
                                prefix=".run_config.", suffix=".tmp", delete=False) as target:
            temp_path = Path(target.name)
            yaml.safe_dump(config, target, sort_keys=False, allow_unicode=True)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return path


def find_run_config(run_dir: Path) -> Path | None:
    for name in (RUN_CONFIG_FILENAME, "run_config.json"):
        path = run_dir / name
        if path.is_file():
            return path
    return None


def read_run_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        config = json.load(source) if path.suffix == ".json" else yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a mapping of run settings")
    return config


def load_run_config(run_dir: Path) -> dict:
    path = find_run_config(run_dir)
    if path is None:
        raise FileNotFoundError(f"No {RUN_CONFIG_FILENAME} or run_config.json in {run_dir}")
    return read_run_config(path)
