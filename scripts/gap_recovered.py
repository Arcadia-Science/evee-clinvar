"""Gap recovered: how much of the R² / AUROC gap between Random and all 184 heads each selection keeps.

    PYTHONPATH=src .venv/bin/python scripts/gap_recovered.py --run ../glassbox-roar/runs/main \
        --out runs/main/summary/gap_recovered.json

gap recovered = (arm - random) / (all heads - random), per budget, for the glass box students (or the LightGBM
students with `--preds lgbm_students`). The 95% CIs
use the run's gene bootstrap; every arm is scored on the same draws, so the ratio is paired within a draw.
Tests: paired bootstrap difference in gap recovered for every pair of arms within a budget (normal-approximation
p, as in the main summary), Holm-corrected within each budget and metric.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from glassbox_roar.config import load_config
from glassbox_roar.data import load_dataset, test_rows
from glassbox_roar.evaluate import GeneBootstrap, auroc_draws, ci, p_value, r2_draws

SELECTORS = ("treeshap", "glassbox", "clinvar", "missense")
BUDGETS = {"matched": "evee", "fixed": "delta_fixed"}

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--preds", default="predictions", help="prediction folder per fold; lgbm_students for LightGBM")
args = parser.parse_args()

config = load_config(args.run / "config.resolved.yaml")
data = load_dataset(config)
folds = config["experiment"]["folds"]
rows = np.concatenate([test_rows(data, f) for f in folds])
y = data.target[rows]
labels = data.cohort["label_binary"].to_numpy()[rows]
genes = data.cohort["gene_group"].to_numpy()[rows]
labeled = labels >= 0
boot = config["evaluate"]
boot_r2 = GeneBootstrap(genes, boot["bootstrap"], boot["bootstrap_seed"])
boot_auc = GeneBootstrap(genes[labeled], boot["bootstrap"], boot["bootstrap_seed"])


def load(arm: str) -> np.ndarray:
    return np.concatenate([np.load(args.run / f"fold_{f:02d}/{args.preds}/{arm}.npy") for f in folds])


arms = ["full"] + [a for b, ref in BUDGETS.items() for a in (f"random_{b}", ref, *(f"{s}_{b}" for s in SELECTORS))]
preds = {arm: load(arm) for arm in arms}
point = {arm: {"r2": float(1 - np.mean((y - p) ** 2) / np.var(y))} for arm, p in preds.items()}
draws = {arm: {"r2": r2_draws(y, p, boot_r2), "auroc": auroc_draws(labels[labeled], p[labeled], boot_auc)}
         for arm, p in preds.items()}
for arm, p in preds.items():
    point[arm]["auroc"] = float(roc_auc_score(labels[labeled], p[labeled]))

result = {}
for budget, ref in BUDGETS.items():
    rand = f"random_{budget}"
    for arm in (ref, *(f"{s}_{budget}" for s in SELECTORS)):
        entry = {}
        for m in ("r2", "auroc"):
            gap = (point[arm][m] - point[rand][m]) / (point["full"][m] - point[rand][m])
            d = (draws[arm][m] - draws[rand][m]) / (draws["full"][m] - draws[rand][m])
            entry[m] = {"gap_recovered": gap, "ci95": ci(d)}
        result.setdefault(budget, {})[arm] = entry
        print(f"{budget:8s} {arm:18s} R² {100 * entry['r2']['gap_recovered']:5.1f}% "
              f"[{100 * entry['r2']['ci95'][0]:.1f}, {100 * entry['r2']['ci95'][1]:.1f}]   "
              f"AUROC {100 * entry['auroc']['gap_recovered']:5.1f}% "
              f"[{100 * entry['auroc']['ci95'][0]:.1f}, {100 * entry['auroc']['ci95'][1]:.1f}]", flush=True)


def holm(ps: list[float]) -> list[float]:
    order, adjusted, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


tests = {}
for budget, ref in BUDGETS.items():
    rand, names = f"random_{budget}", [ref, *(f"{s}_{budget}" for s in SELECTORS)]
    for m in ("r2", "auroc"):
        g = {a: (draws[a][m] - draws[rand][m]) / (draws["full"][m] - draws[rand][m]) for a in names}
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        rows_ = []
        for a, b in pairs:
            diff = result[budget][a][m]["gap_recovered"] - result[budget][b][m]["gap_recovered"]
            rows_.append({"a": a, "b": b, "diff": diff, "ci95": ci(g[a] - g[b]), "p": p_value(g[a] - g[b], diff)})
        for row, adj in zip(rows_, holm([r["p"] for r in rows_])):
            row["p_holm"] = adj
            print(f"{budget:8s} {m:5s} {row['a']:18s} - {row['b']:18s} {100 * row['diff']:+6.1f} pts "
                  f"[{100 * row['ci95'][0]:+.1f}, {100 * row['ci95'][1]:+.1f}]  p_holm={adj:.2g}")
        tests.setdefault(budget, {})[m] = rows_
result["tests"] = tests
args.out.write_text(json.dumps(result, indent=1))
print("wrote", args.out)
