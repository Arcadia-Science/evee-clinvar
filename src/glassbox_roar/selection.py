"""Per-variant head-unit selection and keep-and-retrain student inputs.

Unit u (0 <= u < n_units) owns input column u (its delta) and column u + n_units (its reference).
Units [0, n_regional) are regional heads; the rest are site heads.

An arm is `full`, `evee` (EVEE's display rule), `{selector}_{budget}`, or `maskonly_<arm>`:
  selectors  glassbox  exact grad*x of the full EVEE-score surrogate
             clinvar   exact grad*x of a glass box trained on ClinVar P/LP vs B/LB
             missense  exact grad*x of a glass box trained on missense vs other consequence
             treeshap  TreeSHAP of a LightGBM model of EVEE's score
             delta     |delta| (EVEE's ranking without thresholds)
             zscore    |delta - mean| / scale
             random    per-row seeded uniform scores
             intersect units both glassbox and treeshap selected at that budget (pilot)
             union     units either selected (pilot; exceeds the budget)
             chance    glassbox AND the treeshap mask of a random other variant (frequency-matched null)
  budgets    matched   EVEE's displayed count in each view, per variant
             fixed     top_k regional + top_k site
             pooled    top 2 * top_k across both views
Scores rank by magnitude; a unit's score is its delta term plus its reference term.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_SELECTORS = ("glassbox", "clinvar", "missense", "treeshap")
LABEL_SELECTORS = ("clinvar", "missense")
HEURISTIC_SELECTORS = ("delta", "zscore", "random")
SET_SELECTORS = ("intersect", "union", "chance", "merge")  # merge: rank-merged union held to the budget (pilot)
SELECTORS = MODEL_SELECTORS + HEURISTIC_SELECTORS + SET_SELECTORS
BUDGETS = ("matched", "fixed", "pooled")
SELECTED_ARMS = tuple(f"{s}_{b}" for s in SELECTORS for b in BUDGETS)
VALUE_ARMS = ("full", "evee") + SELECTED_ARMS
MASK_ONLY_PREFIX = "maskonly_"
ARMS = VALUE_ARMS + tuple(MASK_ONLY_PREFIX + arm for arm in VALUE_ARMS[1:])


def is_mask_only(arm: str) -> bool:
    return arm.startswith(MASK_ONLY_PREFIX)


def top_k_by_magnitude(values: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest |values| per row, ties broken by lower column index."""
    return np.argsort(-np.abs(values), axis=1, kind="stable")[:, :k]


def _views(n_units: int, n_regional: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (0, n_regional), (n_regional, n_units)


def display_mask(raw: np.ndarray, n_units: int, n_regional: int, top_k: int,
                 regional_threshold: float, site_threshold: float) -> np.ndarray:
    """EVEE's display rule: top-k regional heads with |delta| >= regional_threshold plus top-k
    site heads with |delta| >= site_threshold. Deltas are rounded to the four decimals EVEE releases.
    """
    deltas = raw[:, :n_units]
    mask = np.zeros(deltas.shape, dtype=bool)
    rows = np.arange(len(raw))[:, None]
    for (lo, hi), threshold in zip(_views(n_units, n_regional), (regional_threshold, site_threshold)):
        top = top_k_by_magnitude(deltas[:, lo:hi], top_k)
        keep = np.round(np.abs(np.take_along_axis(deltas[:, lo:hi], top, 1)), 4) >= threshold
        mask[np.broadcast_to(rows, top.shape)[keep], (top + lo)[keep]] = True
    return mask


def config_display_mask(raw: np.ndarray, config: dict) -> np.ndarray:
    sel, data = config["selection"], config["data"]
    return display_mask(raw, data["n_units"], data["n_regional"], sel["top_k"],
                        sel["regional_threshold"], sel["site_threshold"])


def ranked_mask(scores: np.ndarray, counts: np.ndarray, n_regional: int) -> np.ndarray:
    """Keep the top counts[:, v] units by |score| within each view v (regional, site)."""
    n_units = scores.shape[1]
    mask = np.zeros(scores.shape, dtype=bool)
    rows = np.arange(len(scores))[:, None]
    for view, (lo, hi) in enumerate(_views(n_units, n_regional)):
        k = int(counts[:, view].max(initial=0))
        if k == 0:
            continue
        top = top_k_by_magnitude(scores[:, lo:hi], k)
        keep = np.arange(k)[None, :] < counts[:, view:view + 1]
        mask[np.broadcast_to(rows, top.shape)[keep], (top + lo)[keep]] = True
    return mask


def budget_mask(budget: str, scores: np.ndarray, display: np.ndarray, n_regional: int, top_k: int) -> np.ndarray:
    if budget == "matched":
        counts = np.stack([display[:, :n_regional].sum(1), display[:, n_regional:].sum(1)], axis=1)
        return ranked_mask(scores, counts, n_regional)
    if budget == "fixed":
        return ranked_mask(scores, np.full((len(scores), 2), top_k), n_regional)
    if budget == "pooled":
        mask = np.zeros(scores.shape, dtype=bool)
        np.put_along_axis(mask, top_k_by_magnitude(scores, 2 * top_k), True, axis=1)
        return mask
    raise ValueError(f"Unknown budget {budget!r}")


def mask_path(fold_dir: Path, arm: str) -> Path:
    return fold_dir / "masks" / f"{arm}.npy"


def pack(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask, axis=1)


def unpack(packed: np.ndarray, n_units: int) -> np.ndarray:
    return np.unpackbits(packed, axis=1, count=n_units).astype(bool)


class Selector:
    """Unit mask for a batch of cohort rows under one arm (None means keep everything)."""

    def __init__(self, arm: str, config: dict, fold_dir: Path) -> None:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}")
        self.arm, self.config = arm, config
        self.mask_only = is_mask_only(arm)
        self.source = arm.removeprefix(MASK_ONLY_PREFIX)
        self.packed = None
        if self.source in SELECTED_ARMS:
            path = mask_path(fold_dir, self.source)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; run `glassbox-roar masks` first")
            self.packed = np.load(path, mmap_mode="r")

    def __call__(self, rows: np.ndarray, raw: np.ndarray) -> np.ndarray | None:
        data = self.config["data"]
        if self.source == "full":
            return None
        if self.packed is not None:
            return unpack(np.asarray(self.packed[rows]), data["n_units"])
        return config_display_mask(raw, self.config)


def keep_selected(normalized: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Zero every unselected unit's delta and reference; in centred space zero is the baseline."""
    if mask is None:
        return normalized
    return normalized * np.concatenate([mask, mask], axis=1)
