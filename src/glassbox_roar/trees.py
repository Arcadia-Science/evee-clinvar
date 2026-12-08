"""LightGBM model of EVEE's score, used only to rank heads by TreeSHAP."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data import Dataset, training_rows


def train_lightgbm(data: Dataset, fold: int, config: dict, directory: Path) -> Path:
    import lightgbm as lgb

    model_path = directory / "model.txt"
    if (directory / "complete.json").exists():
        return model_path
    directory.mkdir(parents=True, exist_ok=True)
    spec = config["lightgbm"]
    train, val = training_rows(data, fold, config["data"]["validation_buckets"])
    val = val[data.missense[val]]
    params = dict(spec["params"], seed=spec["seed"] + (fold - 1), verbosity=-1, deterministic=True,
                  force_col_wise=True)
    started = time.monotonic()
    booster = lgb.train(
        params, lgb.Dataset(np.asarray(data.features[train], np.float32), label=data.target[train]),
        num_boost_round=spec["rounds"],
        valid_sets=[lgb.Dataset(np.asarray(data.features[val], np.float32), label=data.target[val])],
        callbacks=[lgb.early_stopping(spec["early_stopping"], verbose=False)])
    booster.save_model(str(model_path), num_iteration=booster.best_iteration)
    (directory / "complete.json").write_text(json.dumps(
        {"fold": fold, "best_iteration": booster.best_iteration, "runtime_seconds": time.monotonic() - started}))
    return model_path


def treeshap_scorer(model_path: Path, config: dict):
    """Per-unit TreeSHAP (delta + reference contributions) on raw features; checks additivity."""
    import lightgbm as lgb

    from .attribution import units

    booster = lgb.Booster(model_file=str(model_path))
    n_units, threads = config["data"]["n_units"], config["lightgbm"]["params"]["num_threads"]

    def score(rows: np.ndarray, raw: np.ndarray) -> np.ndarray:
        contrib = booster.predict(raw, pred_contrib=True, num_threads=threads)
        if np.max(np.abs(contrib.sum(1) - booster.predict(raw, raw_score=True, num_threads=threads))) > 1e-4:
            raise AssertionError("TreeSHAP additivity failed")
        return units(contrib[:, :-1], n_units)
    return score
