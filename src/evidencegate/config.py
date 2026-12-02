"""Load and sanity-check experiment YAML configs."""

from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS: tuple[str, ...] = (
    "seed",
    "data.url",
    "data.raw_path",
    "output.results_dir",
)


def get_nested(config: dict[str, Any], dotted_key: str) -> Any:
    """Return config value for a dotted key like 'data.url'.

    Raises KeyError if any part of the path is missing.
    """
    value: Any = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(dotted_key)
        value = value[part]
    return value


def check_required_keys(config: dict[str, Any], required: tuple[str, ...] = REQUIRED_KEYS) -> None:
    """Raise ValueError listing every required key missing from the config."""
    missing = []
    for key in required:
        try:
            get_nested(config, key)
        except KeyError:
            missing.append(key)
    if missing:
        raise ValueError(f"Config is missing required keys: {', '.join(missing)}")


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file and verify that the required keys are present."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must be a YAML mapping at the top level.")
    check_required_keys(config)
    return config
