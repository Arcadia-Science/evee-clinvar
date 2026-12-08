#!/usr/bin/env python3
"""Per-variant agreement of Glass Box head selections between training-seed replicates 1 and 2.

The Glass Box selector is the `full` EVEE-score surrogate; replicate 2 is `fold_XX/replicate_2/full`.
Each held-out missense variant is scored by its own fold's selector in both replicates.
Rows: every labeled held-out missense variant plus a random --unlabeled per fold.
Writes an npz with rows, fold, evee_score, label, jaccard_{fixed,matched}.
"""
import argparse
from pathlib import Path

import numpy as np

from glassbox_roar.attribution import glassbox_scorer
from glassbox_roar.cli import load_model, device
from glassbox_roar.config import load_config
from glassbox_roar.data import load_dataset, test_rows
from glassbox_roar.normalize import Normalizer
from glassbox_roar.selection import budget_mask, config_display_mask, mask_path, unpack


def jaccard(a, b):
    i, u = (a & b).sum(1), (a | b).sum(1)
    return np.where(u > 0, i / np.maximum(u, 1), np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--unlabeled", type=int, default=60_000)
    a = p.parse_args()
    config = load_config(a.run / "config.resolved.yaml")
    data = load_dataset(config)
    nu, nr, k = config["data"]["n_units"], config["data"]["n_regional"], config["selection"]["top_k"]
    labels = data.cohort["label_binary"].to_numpy()
    rng = np.random.default_rng(0)
    res = {x: [] for x in ("rows", "fold", "jaccard_fixed", "jaccard_matched", "rep1_matches_saved")}
    for fold in range(1, 6):
        fd = a.run / f"fold_{fold:02d}"
        test = test_rows(data, fold)
        lab = test[labels[test] >= 0]
        rows = np.unique(np.concatenate([lab, rng.choice(test[labels[test] < 0], a.unlabeled, replace=False)]))
        norm = Normalizer.load(fd / "normalizer.npz")
        scorers = [glassbox_scorer(load_model(config, d / "full/calibrated.pt"), norm, config, device())
                   for d in (fd, fd / "replicate_2")]
        saved = np.load(mask_path(fd, "glassbox_fixed"), mmap_mode="r")
        for s in range(0, len(rows), 8192):
            r = rows[s:s + 8192]
            raw = np.asarray(data.features[r], np.float32)
            disp = config_display_mask(raw, config)
            sel = [{b: budget_mask(b, sc(r, raw), disp, nr, k) for b in ("fixed", "matched")} for sc in scorers]
            res["rows"].append(r); res["fold"].append(np.full(len(r), fold))
            for b in ("fixed", "matched"):
                res[f"jaccard_{b}"].append(jaccard(sel[0][b], sel[1][b]))
            res["rep1_matches_saved"].append((unpack(np.asarray(saved[r]), nu) == sel[0]["fixed"]).all(1))
        print(f"fold {fold}: {len(rows):,} rows", flush=True)
    out = {x: np.concatenate(v) for x, v in res.items()}
    out["evee_score"] = data.target[out["rows"]]
    out["label"] = labels[out["rows"]]
    print("replicate-1 recompute matches saved glassbox_fixed masks:", out["rep1_matches_saved"].mean())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
