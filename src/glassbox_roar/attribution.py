"""Per-unit selector scores and the packed masks of every `{selector}_{budget}` arm."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .data import Dataset
from .model import GlassBox, exact_attribution
from .normalize import Normalizer
from .selection import BUDGETS, budget_mask, config_display_mask, mask_path, pack

Scorer = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (rows, raw) -> (n, n_units) scores


def units(contributions: np.ndarray, n_units: int) -> np.ndarray:
    """Per-unit score: delta term + reference term (any trailing intercept column is dropped)."""
    return contributions[:, :n_units] + contributions[:, n_units:2 * n_units]


def glassbox_scorer(model: GlassBox, normalizer: Normalizer, config: dict, device: torch.device) -> Scorer:
    """Exact grad * x on the centred input, i.e. contributions relative to the masking baseline."""
    from .train import model_inputs  # local import avoids a cycle

    n_units = config["data"]["n_units"]

    def score(rows: np.ndarray, raw: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(model_inputs(raw, normalizer, None, config)).to(device)
        return units(exact_attribution(model, x)[0].cpu().numpy(), n_units)
    return score


def heuristic_scorer(name: str, normalizer: Normalizer, config: dict, fold: int) -> Scorer:
    n_units = config["data"]["n_units"]
    if name == "delta":
        return lambda rows, raw: raw[:, :n_units]
    if name == "zscore":
        return lambda rows, raw: ((raw - normalizer.mean) / normalizer.scale)[:, :n_units]
    if name == "random":
        seed = config["selection"]["random_seed"]
        return lambda rows, raw: np.stack(
            [np.random.default_rng(seed + fold * 10_000_000 + int(r)).random(n_units) for r in rows])
    raise ValueError(f"Unknown heuristic selector {name!r}")


def write_masks(scorers: dict[str, Scorer], data: Dataset, config: dict, fold_dir: Path,
                batch: int = 8192) -> list[Path]:
    """Score every cohort row with each selector and write packed masks for every budget."""
    n_units, n_regional = config["data"]["n_units"], config["data"]["n_regional"]
    top_k = config["selection"]["top_k"]
    n_rows = len(data.features)
    out = {f"{name}_{b}": np.zeros((n_rows, (n_units + 7) // 8), np.uint8) for name in scorers for b in BUDGETS}
    for start in range(0, n_rows, batch):
        rows = np.arange(start, min(start + batch, n_rows))
        raw = np.asarray(data.features[rows], dtype=np.float32)
        display = config_display_mask(raw, config)
        for name, scorer in scorers.items():
            scores = scorer(rows, raw)
            for b in BUDGETS:
                out[f"{name}_{b}"][rows] = pack(budget_mask(b, scores, display, n_regional, top_k))
    paths = []
    for arm, packed in out.items():
        path = mask_path(fold_dir, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, packed)
        tmp.replace(path)
        paths.append(path)
    return paths
