"""YAML configuration with path resolution; no paths live in code."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DATA_ENV = "GLASSBOX_ROAR_DATA"


def load_config(path: str | Path, data_root: str | Path | None = None) -> dict[str, Any]:
    """Load a config and resolve every `data` path to an absolute Path.

    Precedence for the data root: explicit argument, then $GLASSBOX_ROAR_DATA, then the
    config's `data_root` (relative to the config file).
    """
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    root = data_root or os.environ.get(DATA_ENV) or config.get("data_root", ".")
    root = (path.parent / root).resolve()
    config["data_root"] = str(root)
    for key in ("cohort", "features", "target", "extra_features"):
        if config["data"].get(key):
            config["data"][key] = str((root / config["data"][key]).resolve())
    return config
