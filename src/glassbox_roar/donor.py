"""Donor-fill control: unselected units take another variant's values instead of the zero baseline.

Zero-filling unselected units lets a student see which units were selected. Here every unselected unit's
(delta, reference) pair is copied from a donor row drawn from the fold's training rows with the same
consequence class, so every input looks like a real value and the selection pattern is mostly hidden.

Training batches draw fresh donors from a seeded generator. Under inference mode (validation and test
prediction) donors are a deterministic function of (row, draw), so repeated predictions agree and
`draw` can be varied to average over several donor sets.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import Dataset, training_rows
from .normalize import Normalizer
from .selection import Selector

DONOR_PREFIX = "donor_"


def donor_fill(normalized: np.ndarray, mask: np.ndarray, donor_normalized: np.ndarray) -> np.ndarray:
    """Keep selected units' own (delta, reference) values; take the donor's for every other unit."""
    keep = np.concatenate([mask, mask], axis=1)
    return np.where(keep, normalized, donor_normalized).astype(np.float32)


class DonorSelector:
    """Wraps a selected arm's Selector; `fill` builds donor-filled inputs for `batch_inputs`."""

    def __init__(self, source_arm: str, config: dict, fold_dir: Path, data: Dataset, fold: int, seed: int) -> None:
        self.base = Selector(source_arm, config, fold_dir)
        if self.base.packed is None and source_arm != "evee":  # evee: display rule computed on the fly
            raise ValueError(f"{source_arm!r} has no per-variant mask to donor-fill")
        self.arm = DONOR_PREFIX + source_arm
        self.mask_only = False
        self.data = data
        self.draw = 0
        self.rng = np.random.default_rng(seed + 7919)
        self.salt = np.uint64(seed)
        train, _ = training_rows(data, fold, config["data"]["validation_buckets"])
        codes, self.classes = data.cohort["consequence_class"].factorize()
        self.codes = np.asarray(codes)
        self.pools = [np.sort(train[self.codes[train] == c]) for c in range(len(self.classes))]
        if any(len(p) == 0 for p in self.pools):
            raise ValueError("a consequence class has no training rows to donate")

    def __call__(self, rows: np.ndarray, raw: np.ndarray) -> np.ndarray:
        return self.base(rows, raw)

    def donors(self, rows: np.ndarray) -> np.ndarray:
        out = np.empty(len(rows), dtype=np.int64)
        codes = self.codes[rows]
        deterministic = torch.is_inference_mode_enabled()
        for c in np.unique(codes):
            where = np.flatnonzero(codes == c)
            pool = self.pools[c]
            if deterministic:
                h = rows[where].astype(np.uint64) * np.uint64(2654435761) + np.uint64(self.draw + 1) * np.uint64(40503) + self.salt
                h ^= h >> np.uint64(15)
                h *= np.uint64(2246822519)
                h ^= h >> np.uint64(13)
                idx = (h % np.uint64(len(pool))).astype(np.int64)
            else:
                idx = self.rng.integers(len(pool), size=len(where))
            out[where] = pool[idx]
        return out

    def fill(self, raw: np.ndarray, rows: np.ndarray, mask: np.ndarray, normalizer: Normalizer) -> np.ndarray:
        donor_rows = self.donors(rows)
        order = np.argsort(donor_rows, kind="stable")  # sorted reads are faster on the memmap
        donor_raw = np.empty_like(raw)
        donor_raw[order] = np.asarray(self.data.features[donor_rows[order]], np.float32)
        return donor_fill(normalizer(raw), mask, normalizer(donor_raw))
