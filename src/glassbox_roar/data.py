"""Cohort, feature matrix, target and gene-disjoint fold partitions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COHORT_COLUMNS = ["gene_group", "consequence_class", "label_binary", "outer_fold", "inner_bucket"]


class FeatureView:
    """Row-indexable view of the feature matrix: unit deltas, optionally their reference values, and
    optional extra columns taken from a second matrix. Indexing returns float32 arrays."""

    def __init__(self, units: np.ndarray, n_units: int, reference: bool, extra: np.ndarray | None,
                 extra_columns: list[int]) -> None:
        self.units, self.n_units, self.reference = units, n_units, reference
        self.extra, self.extra_columns = extra, np.asarray(extra_columns, dtype=np.int64)
        self.shape = (len(units), n_units * (2 if reference else 1) + len(self.extra_columns))

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows) -> np.ndarray:
        block = np.asarray(self.units[rows], dtype=np.float32)
        if not self.reference:
            block = block[..., :self.n_units]
        if len(self.extra_columns):
            block = np.concatenate([block, np.asarray(self.extra[rows], np.float32)[..., self.extra_columns]], -1)
        return block


DISTANCE_PER_HEAD = 7  # one-hot |distance| bin (0, 1-10, 11-100, 101-1k, 1k-10k, >10k bp) + sign


@dataclass
class Dataset:
    cohort: pd.DataFrame
    features: FeatureView  # (n_rows, n_units [+ n_units refs] [+ extra columns]) float32
    target: np.ndarray    # EVEE pathogenicity probability per row
    distance: np.ndarray | None = None  # (n_rows, n_regional * DISTANCE_PER_HEAD) int8, when data.distance is set

    @property
    def missense(self) -> np.ndarray:
        return self.cohort["consequence_class"].to_numpy() == "Missense"


def load_dataset(config: dict) -> Dataset:
    paths = config["data"]
    cohort = pd.read_parquet(paths["cohort"], columns=COHORT_COLUMNS)
    units = np.load(paths["features"], mmap_mode="r")
    target = np.asarray(np.load(paths["target"]), dtype=np.float32)
    extra = np.load(paths["extra_features"], mmap_mode="r") if paths.get("extra_features") else None
    if units.shape[1] != 2 * paths["n_units"]:
        raise ValueError(f"Expected {2 * paths['n_units']} feature columns, got {units.shape[1]}")
    if not len(cohort) == len(units) == len(target) == (len(extra) if extra is not None else len(units)):
        raise ValueError("Cohort, features and target have different row counts")
    features = FeatureView(units, paths["n_units"], paths.get("reference", True), extra,
                           paths.get("extra_columns", []))
    distance = None
    if paths.get("distance"):
        distance = np.load(paths["distance"], mmap_mode="r")
        if distance.shape != (len(cohort), paths["n_regional"] * DISTANCE_PER_HEAD):
            raise ValueError(f"distance matrix shape {distance.shape} does not match "
                             f"({len(cohort)}, {paths['n_regional']} regional heads x {DISTANCE_PER_HEAD})")
    return Dataset(cohort, features, target, distance)


def training_rows(data: Dataset, fold: int, validation_buckets: int) -> tuple[np.ndarray, np.ndarray]:
    """Train/validation rows from the non-test folds, split by a per-gene hash bucket.

    `fold` is 1-based, matching the cohort's 0-based `outer_fold` + 1.
    """
    outer = data.cohort["outer_fold"].to_numpy()
    inner = data.cohort["inner_bucket"].to_numpy()
    keep = outer != fold - 1
    train = np.flatnonzero(keep & (inner >= validation_buckets))
    validation = np.flatnonzero(keep & (inner < validation_buckets))
    return train, validation


def test_rows(data: Dataset, fold: int) -> np.ndarray:
    """Held-out missense rows of the outer fold."""
    return np.flatnonzero((data.cohort["outer_fold"].to_numpy() == fold - 1) & data.missense)
