"""Held-out metrics for the ClinVar- and missense-label selector MLPs (all 184 heads, 368 inputs).

    PYTHONPATH=src .venv/bin/python scripts/selector_metrics.py --run ../evee-faithfulness-s3test/s3_bundle/runs/main \
        --out runs/main/summary/selector_metrics.json

Per fold, on that fold's held-out genes:
  clinvar  AUROC for P/LP vs B/LB (all labeled consequences, and labeled missense only); R² of its probability vs EVEE
  missense AUROC for missense vs other consequence (all held-out rows); R² of its probability vs EVEE (missense rows)
Pooled = all folds' held-out predictions concatenated.
"""
import argparse, json
from pathlib import Path

import numpy as np, torch
from sklearn.metrics import r2_score, roc_auc_score

from glassbox_roar.cli import load_model, normalizer_for, device
from glassbox_roar.config import load_config
from glassbox_roar.data import load_dataset, test_rows
from glassbox_roar.selection import Selector
from glassbox_roar.train import predict_logits

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
config = load_config("configs/default.yaml")
data = load_dataset(config)
labels = data.cohort["label_binary"].to_numpy()
mis = data.missense
evee = data.target.astype(np.float64)

pool = {k: [] for k in ("rows", "clinvar", "missense")}
out = {"per_fold": {}}
for fold in range(1, 6):
    rows = np.flatnonzero(data.cohort["outer_fold"].to_numpy() == fold - 1)  # all held-out rows
    norm = normalizer_for(data, fold, config, a.run)
    sel = Selector("full", config, a.run / f"fold_{fold:02d}")
    pool["rows"].append(rows)
    for kind in ("clinvar", "missense"):
        model = load_model(config, a.run / f"fold_{fold:02d}" / "selectors" / kind / "calibrated.pt")
        prob = 1 / (1 + np.exp(-predict_logits(model, data, rows, norm, sel, config, device()).astype(np.float64)))
        pool[kind].append(prob)
    print("fold", fold, flush=True)


def metrics(rows, pc, pm):
    lab, m = labels[rows], mis[rows]
    L = lab >= 0
    return {
        "clinvar_auroc_all_labeled": roc_auc_score(lab[L], pc[L]),
        "clinvar_auroc_labeled_missense": roc_auc_score(lab[L & m], pc[L & m]),
        "clinvar_r2_vs_evee_missense": r2_score(evee[rows][m], pc[m]),
        "missense_auroc_missense_vs_other": roc_auc_score(m, pm),
        "missense_auroc_within_labeled_clinvar": roc_auc_score(lab[L], pm[L]),
        "n_labeled": int(L.sum()), "n_labeled_missense": int((L & m).sum()), "n_rows": int(len(rows)),
    }


for f in range(5):
    out["per_fold"][f + 1] = metrics(pool["rows"][f], pool["clinvar"][f], pool["missense"][f])
out["pooled"] = metrics(*(np.concatenate(pool[k]) for k in ("rows", "clinvar", "missense")))
a.out.write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out["pooled"], indent=1, default=float))
for f, r in out["per_fold"].items():
    print(f, {k: round(v, 4) for k, v in r.items() if not k.startswith("n_")})
