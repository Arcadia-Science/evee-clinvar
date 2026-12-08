"""Why are most display-student misses not recovered by TreeSHAP selection?

    PYTHONPATH=src .venv/bin/python scripts/unrecovered_misses.py --run ../evee-faithfulness-s3test/s3_bundle/runs/main \
        --vocab ../evee-faithfulness-s3test/s3_bundle/runs/vocabulary --out runs/main/summary/unrecovered_misses.json

Cohort (same as misses.py / the miss figure): held-out ClinVar P/LP missense variants with EVEE >= 0.7 that the
display student scores < 0.3. Recovered = TreeSHAP display-matched student >= 0.5.
For every miss we ask, in order, whether the information exists at all at each level:
  full184   student given all 184 heads (368 inputs)                -> >= 0.5 means selection/budget is the limit
  lgbm184   the LightGBM selector model itself on all inputs         (teacher whose TreeSHAP ranks heads)
  fixed20   TreeSHAP / glass-box students at 10 regional + 10 site
  ref650 / con672   vocabulary-expansion surrogates (325 regional heads, + constraint-like scores)
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from glassbox_roar.config import load_config

from glassbox_roar.misses import family

EVEE_MIN, MISS, REC = 0.7, 0.3, 0.5
p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--vocab", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

config = load_config(a.run / "config.resolved.yaml")
d = config["data"]
NU, NR = d["n_units"], d["n_regional"]
cohort = pd.read_parquet(d["cohort"], columns=["gene_name", "label_binary", "consequence_class", "outer_fold"])
features = np.load(d["features"], mmap_mode="r")
target = np.load(d["target"])
labels = cohort["label_binary"].to_numpy()
missense = cohort["consequence_class"].to_numpy() == "Missense"
outer = cohort["outer_fold"].to_numpy()
genes = cohort["gene_name"].to_numpy().astype(str)

ARMS = ["evee", "treeshap_matched", "glassbox_matched", "clinvar_matched", "missense_matched",
        "treeshap_fixed", "glassbox_fixed", "delta_fixed", "full"]
VOCAB = ["ref650", "con672"]
recs = []
for fold_dir in sorted(a.run.glob("fold_*")):
    fold = int(fold_dir.name.split("_")[1])
    rows = np.flatnonzero((outer == fold - 1) & missense)
    P = {arm: np.load(fold_dir / "predictions" / f"{arm}.npy") for arm in ARMS}
    for v in VOCAB:
        f = a.vocab / v / fold_dir.name / "predictions" / "full.npy"
        P[v] = np.load(f) if f.exists() else np.full(len(rows), np.nan)
        assert len(P[v]) == len(rows), (v, fold)
    keep = (labels[rows] == 1) & (target[rows] >= EVEE_MIN) & (P["evee"] < MISS)
    r = rows[keep]
    tree = lgb.Booster(model_file=str(fold_dir / "selectors" / "lightgbm" / "model.txt"))
    raw = np.asarray(features[r], np.float32)
    lgbm = tree.predict(raw)
    df = pd.DataFrame({k: v[keep] for k, v in P.items()})
    df["lgbm184"], df["evee_score"], df["gene"], df["fold"] = lgbm, target[r], genes[r], fold
    df["family"] = [family(g) for g in genes[r]]
    df["absdelta_sum"] = np.abs(raw[:, :NU]).sum(1)
    df["absdelta_max"] = np.abs(raw[:, :NU]).max(1)
    recs.append(df)
    print("fold", fold, len(df), flush=True)

df = pd.concat(recs, ignore_index=True)
df["recovered"] = df["treeshap_matched"] >= REC
u = df[~df["recovered"]]


def cat(x):
    if x["full"] >= REC:
        if max(x["treeshap_fixed"], x["glassbox_fixed"], x["glassbox_matched"]) >= REC:
            return "B1 recoverable with other selection/larger budget"
        return "B2 in 184-head vocabulary, not recovered by any selection tested"
    if x["lgbm184"] >= REC:
        return "C in 184 heads for LightGBM only"
    if np.nanmax([x["ref650"], x["con672"]]) >= REC:
        return "D only in larger released vocabulary (325 regional / constraint)"
    return "E not reconstructable from any annotation set"


u = u.assign(category=u.apply(cat, axis=1))
out = {"n_miss": int(len(df)), "n_recovered": int(df["recovered"].sum()), "n_unrecovered": int(len(u)),
       "categories": u["category"].value_counts().to_dict(),
       "categories_by_family": pd.crosstab(u["family"], u["category"]).to_dict(),
       "median_scores_unrecovered": u[ARMS + VOCAB + ["lgbm184", "evee_score"]].median().round(3).to_dict(),
       "median_scores_recovered": df[df["recovered"]][ARMS + VOCAB + ["lgbm184", "evee_score"]].median().round(3).to_dict(),
       "treeshap_near_miss_0.4_0.5": int(((u["treeshap_matched"] >= 0.4)).sum()),
       "absdelta_sum_median": {"recovered": float(df[df.recovered]["absdelta_sum"].median()),
                               "unrecovered": float(u["absdelta_sum"].median())},
       "top_genes_unrecovered": u["gene"].value_counts().head(10).to_dict(),
       "family_rates": df.groupby("family")["recovered"].agg(["size", "mean"]).round(3).to_dict()}
a.out.write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
