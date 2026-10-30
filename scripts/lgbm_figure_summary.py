"""Summarize the LightGBM keep-and-retrain students in the format figures.py reads.

    PYTHONPATH=src .venv/bin/python scripts/lgbm_figure_summary.py --run ../glassbox-roar/runs/main \
        --out runs/main/summary/lgbm_figure_summary.json

Runs the glass box summarizer (`summary.summarize`) on `fold_XX/lgbm_students/<arm>.npy`. This gives pooled
values, gene-bootstrap CIs, paired differences, leakage-adjusted gains (the `maskonly_*` students) and
value-swap drops (`<arm>__valueswap.npy`). "All 184 heads" is the LightGBM student trained on every head (arm
`full`). Per-fold R² and AUROC are recomputed on each fold's held-out missense rows. There is no seed replicate
for LightGBM, so the noise band is empty.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from glassbox_roar import cli
from glassbox_roar.config import load_config
from glassbox_roar.data import load_dataset, test_rows
from glassbox_roar.summary import summarize

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()


def lgbm_path(out: Path, fold: int, arm: str, replicate: int = 1) -> Path:
    # Always reads from --run. No LightGBM replicate: replicate 2 points at a missing file so it is skipped.
    return args.run / f"fold_{fold:02d}/lgbm_students/{arm}{'' if replicate == 1 else '__none'}.npy"


cli.prediction_path = lgbm_path
config = load_config(args.run / "config.resolved.yaml")
data = load_dataset(config)
with tempfile.TemporaryDirectory() as tmp:  # summarize writes summary/ under its out dir; keep it off the run
    summary = summarize(Path(tmp), config, data)

labels_all = data.cohort["label_binary"].to_numpy()
summary["per_fold"] = {}
for fold in summary["folds"]:
    rows = test_rows(data, fold)
    y, labels = data.target[rows], labels_all[rows]
    labeled = labels >= 0
    summary["per_fold"][str(fold)] = {}
    for arm in summary["arms"]:
        if arm == "evee_score":
            continue
        p = np.load(lgbm_path(args.run, fold, arm))
        summary["per_fold"][str(fold)][arm] = {"r2": float(1 - np.mean((y - p) ** 2) / np.var(y)),
                                               "auroc": float(roc_auc_score(labels[labeled], p[labeled]))}
summary["replicate_2"] = {"none": {"r2": 0.0, "r2_replicate_1": 0.0}}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(summary, indent=1))
print("wrote", args.out)
