#!/usr/bin/env python3
"""Rebuild the cohort and its gene-disjoint fold assignment from the public EVEE Zenodo shards (doi:10.5281/zenodo.19701997).

    python scripts/build_cohort.py --shards <dir with clean_shard_{0..4}.parquet> --out cohort.parquet
    python scripts/build_cohort.py ... --check $DATA/consequence/outputs/regional_delta_oof/prepared/cohort.parquet

Rows are variants with a P/LP or B/LB label or a recorded consequence (5,000 unlabeled rows without one are dropped),
sorted by variant_id; the result is identical, column for column, to the shipped cohort.parquet (4,247,870 rows).
  gene_group    the variant's gene_name; a variant without one forms its own group (__variant__<variant_id>)
  outer_fold    StratifiedGroupKFold(5, shuffle, seed 42) over gene_group, stratified by consequence class x label
  inner_bucket  sha256("<seed + 991>:<gene_group>") mod 100; training uses buckets < validation_buckets (15) as validation
Ported from consequence_resemblance.data.collect_cohort, which wrote the cohort.parquet shipped in our Zenodo record.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CONSEQUENCE_CLASSES = ("Nonsense", "Frameshift", "Splice", "Missense", "In-frame", "Synonymous", "UTR", "Intronic",
                       "Other")
PATHOGENIC_LABELS = {"pathogenic", "likely_pathogenic"}
BENIGN_LABELS = {"benign", "likely_benign"}
CONSEQUENCES = {"nonsense": "Nonsense", "stop_gained": "Nonsense", "frameshift_variant": "Frameshift",
                "splice_acceptor_variant": "Splice", "splice_donor_variant": "Splice", "splice_region_variant": "Splice",
                "missense_variant": "Missense", "inframe_insertion": "In-frame", "inframe_deletion": "In-frame",
                "inframe_indel": "In-frame", "synonymous_variant": "Synonymous", "5_prime_UTR_variant": "UTR",
                "3_prime_UTR_variant": "UTR", "intron_variant": "Intronic"}
COLUMNS = ["variant_id", "gene_name", "label", "consequence", "stars", "consequence_class", "label_binary",
           "consequence_index", "gene_group", "outer_fold", "inner_bucket"]


def stable_bucket(value: str, seed: int, modulo: int = 100) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulo


def build(shards: list[Path], n_folds: int = 5, split_seed: int = 42) -> pd.DataFrame:
    frame = pd.concat([pd.read_parquet(s, columns=["variant_id", "gene_name", "label", "consequence", "stars"])
                       for s in shards], ignore_index=True)
    frame["consequence_class"] = frame["consequence"].map(lambda v: None if pd.isna(v) else CONSEQUENCES.get(v, "Other"))
    frame["label_binary"] = np.where(frame["label"].isin(PATHOGENIC_LABELS), 1,
                                     np.where(frame["label"].isin(BENIGN_LABELS), 0, -1)).astype(np.int8)
    frame["consequence_index"] = frame["consequence_class"].map(
        {c: i for i, c in enumerate(CONSEQUENCE_CLASSES)}).fillna(-1).astype(np.int8)
    named = frame["gene_name"].notna() & (frame["gene_name"] != "")
    frame["gene_group"] = frame["gene_name"].where(named, "__variant__" + frame["variant_id"].astype(str))
    frame = frame[(frame["label_binary"] >= 0) | (frame["consequence_index"] >= 0)]
    if frame["variant_id"].duplicated().any():
        raise ValueError(f"Eligible cohort has {frame['variant_id'].duplicated().sum()} duplicate variant IDs")
    frame = frame.sort_values("variant_id", kind="stable").reset_index(drop=True)

    stratum = (frame["consequence_index"].to_numpy(np.int16) + 1) * 3 + (frame["label_binary"].to_numpy(np.int16) + 1)
    groups = frame["gene_group"].to_numpy()
    outer = np.full(len(frame), -1, np.int8)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    for fold, (_, test) in enumerate(splitter.split(np.zeros(len(frame)), stratum, groups)):
        outer[test] = fold
    if (outer < 0).any():
        raise AssertionError("Some cohort rows were not assigned to an outer fold")
    frame["outer_fold"] = outer
    if frame.groupby("gene_group")["outer_fold"].nunique().max() != 1:
        raise AssertionError("Outer fold assignment leaks genes")
    buckets = {g: stable_bucket(str(g), split_seed + 991) for g in frame["gene_group"].unique()}
    frame["inner_bucket"] = frame["gene_group"].map(buckets).astype(np.int16)
    return frame[COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path, help="reference cohort.parquet to compare the rebuilt assignment with")
    args = parser.parse_args()
    shards = sorted(args.shards.glob("clean_shard_*.parquet"))
    if len(shards) != 5:
        raise FileNotFoundError(f"Expected five clean shards under {args.shards}, found {len(shards)}")
    cohort = build(shards)
    print(f"{len(cohort):,} rows, {cohort['gene_group'].nunique():,} gene groups")
    if args.out:
        cohort.to_parquet(args.out, index=False)
    if args.check:
        reference = pd.read_parquet(args.check)
        for column in COLUMNS:
            same = len(reference) == len(cohort) and reference[column].reset_index(drop=True).equals(cohort[column])
            print(f"{column:18s} {'identical' if same else 'DIFFERS'}")


if __name__ == "__main__":
    main()
