"""YAML configuration with path resolution; no paths live in code."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DATA_ENV = "GLASSBOX_ROAR_DATA"
DATA_KEYS = ("cohort", "features", "target", "extra_features", "distance")


def load_config(path: str | Path, data_root: str | Path | None = None) -> dict[str, Any]:
    """Load a config and resolve every `data` path to an absolute Path.

    Precedence for the data root: explicit argument, then $GLASSBOX_ROAR_DATA, then the
    config's `data_root` (relative to the config file).

    A resolved config written by an older run may hold absolute data paths under its own `data_root`;
    those are rebased onto the effective root, so `$GLASSBOX_ROAR_DATA` / `--data-root` still apply.
    """
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    stored = (path.parent / config.get("data_root", ".")).resolve()
    root = data_root or os.environ.get(DATA_ENV) or config.get("data_root", ".")
    root = (path.parent / root).resolve()
    config["data_root"] = str(root)
    for key in DATA_KEYS:
        if config["data"].get(key):
            value = Path(config["data"][key])
            if value.is_absolute() and value.is_relative_to(stored):
                value = value.relative_to(stored)
            config["data"][key] = str((root / value).resolve())
    return config


def portable(config: dict[str, Any]) -> dict[str, Any]:
    """Copy of a loaded config with data paths relative to `data_root`, for writing config.resolved.yaml."""
    root = Path(config["data_root"])
    data = dict(config["data"])
    for key in DATA_KEYS:
        if data.get(key) and Path(data[key]).is_relative_to(root):
            data[key] = str(Path(data[key]).relative_to(root))
    return config | {"data": data}
