"""Zero-mean input normalization centred on the ROAR masking baseline.

The baseline is a delta of 0 with each reference value at its training-fold missense mean.
Inputs are (raw - base) / scale, so a masked head is exactly zero and the bias-free glass box's
exact decomposition sum(grad * x) is measured from that baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHUNK = 65_536


@dataclass
class Normalizer:
    base: np.ndarray
    scale: np.ndarray
    mean: np.ndarray  # training-row column mean (used only by the z-score selector)

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray((raw - self.base) / self.scale, dtype=np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, base=self.base, scale=self.scale, mean=self.mean)

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        with np.load(path) as payload:
            return cls(*(payload[k].astype(np.float32) for k in ("base", "scale", "mean")))


def fit_normalizer(features: np.ndarray, train: np.ndarray, missense: np.ndarray, n_units: int) -> Normalizer:
    """Scale is the per-column standard deviation over all training rows; base as described above."""
    n = np.zeros(1)
    total = np.zeros(features.shape[1])
    total_sq = np.zeros(features.shape[1])
    missense_total = np.zeros(features.shape[1])
    n_missense = 0
    for start in range(0, len(train), CHUNK):
        rows = train[start:start + CHUNK]
        block = np.asarray(features[rows], dtype=np.float64)
        n += len(rows)
        total += block.sum(0)
        total_sq += (block ** 2).sum(0)
        is_missense = missense[rows]
        missense_total += block[is_missense].sum(0)
        n_missense += int(is_missense.sum())
    variance = np.maximum(total_sq / n - (total / n) ** 2, 0.0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1.0
    base = missense_total / n_missense
    base[:n_units] = 0.0
    return Normalizer(base.astype(np.float32), scale.astype(np.float32), (total / n).astype(np.float32))
