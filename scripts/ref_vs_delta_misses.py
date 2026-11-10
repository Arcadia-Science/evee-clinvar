"""Is the information the display misses carried by heads' reference values or by their changes?

    PYTHONPATH=src .venv/bin/python scripts/ref_vs_delta_misses.py --run ../glassbox-roar/runs/main \
        --out runs/main/summary/ref_vs_delta_misses.json

Rerun of evee-features-184-ref-roar/ref_vs_delta_misses.py on the current run, with the same cohort as
`misses.py` (cohort clinvar_evee_hi at cutoff 0.3) and the same protein families as the miss figure.
Cohort: held-out ClinVar pathogenic / likely pathogenic missense variants with EVEE score >= 0.7.
Groups: miss = display student < 0.3; hit = display student >= 0.5. All rows are used (no subsampling).

For each variant, the fold's LightGBM teacher (the TreeSHAP selector's model, trained on EVEE's score) is
split by TreeSHAP into a Δ part and a reference part per head; the "top head" is the head with the largest
positive contribution (Δ + reference). Per family and group we report:
  top_head_mostly_ref   fraction of variants whose top head's positive contribution is > 50% reference
  top_head_ref_share    median reference share of the top head's positive contribution
  top_head_shown        fraction of variants where EVEE's display shows the top head
  top_head_median_absdelta, top_head_median_delta_rank (1 = largest |Δ| within its view)
  unshown_share_of_positive  median share of all positive contribution carried by heads the display omits
  common_top_heads      the three most frequent top heads
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from glassbox_roar.misses import FAMILIES, FEATURE_NAMES, HEAD_INFO, family
from glassbox_roar.selection import config_display_mask

EVEE_MIN, MISS, HIT = 0.7, 0.3, 0.5

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

config = yaml.safe_load((args.run / "config.resolved.yaml").read_text())
data = config["data"]
NU, NR = data["n_units"], data["n_regional"]
root = Path(config["data_root"])
cohort = pd.read_parquet(data["cohort"], columns=["gene_name", "label_binary", "consequence_class", "outer_fold"])
features = np.load(data["features"], mmap_mode="r")
target = np.load(data["target"])
names = json.loads((root / FEATURE_NAMES).read_text())
heads = json.loads((root / HEAD_INFO).read_text())["heads"]
label = lambda u: (heads.get(names[u % NR].removeprefix("delta_"), {}).get("display", names[u % NR])  # noqa: E731
                   + (" (site)" if u >= NR else " (regional)"))
labels = cohort["label_binary"].to_numpy()
fam = np.array([family(g) for g in cohort["gene_name"].to_numpy().astype(str)])
missense = cohort["consequence_class"].to_numpy() == "Missense"
outer = cohort["outer_fold"].to_numpy()


def analyse(rows: np.ndarray, tree) -> dict:
    raw = np.asarray(features[rows], np.float32)
    c = tree.predict(raw, pred_contrib=True)
    dpart, rpart = c[:, :NU], c[:, NU:2 * NU]
    unit = dpart + rpart
    shown = config_display_mask(raw, config)
    top = np.argmax(unit, axis=1)
    i = np.arange(len(rows))
    absd = np.abs(raw[:, :NU])
    lo = np.where(top < NR, 0, NR); hi = np.where(top < NR, NR, NU)
    rank = np.array([1 + np.sum(absd[k, a:b] > absd[k, t]) for k, (t, a, b) in enumerate(zip(top, lo, hi))])
    pos = np.clip(unit, 0, None)
    tr, td = np.clip(rpart[i, top], 0, None), np.clip(dpart[i, top], 0, None)
    return {"top_ref_share": tr / (tr + td + 1e-12), "top_shown": shown[i, top], "top_absdelta": absd[i, top],
            "top_rank": rank, "unshown_pos_share": (pos * ~shown).sum(1) / (pos.sum(1) + 1e-12), "top_head": top}


acc: dict = {}
for fold_dir in sorted(args.run.glob("fold_*")):
    fold = int(fold_dir.name.split("_")[1])
    rows = np.flatnonzero((outer == fold - 1) & missense)
    display = np.load(fold_dir / "predictions" / "evee.npy")
    assert len(display) == len(rows)
    tree = lgb.Booster(model_file=str(fold_dir / "selectors" / "lightgbm" / "model.txt"))
    keep = (labels[rows] == 1) & (target[rows] >= EVEE_MIN)
    for group, sel in (("miss", display < MISS), ("hit", display >= HIT)):
        r = rows[keep & sel]
        res = analyse(r, tree)
        for f in np.unique(fam[r]):
            m = fam[r] == f
            a = acc.setdefault((f, group), {k: [] for k in res})
            for k, v in res.items():
                a[k].append(v[m])
    print("fold", fold, "done", flush=True)

out = []
order = [f for f, _ in FAMILIES] + ["Other"]
for (f, group), a in sorted(acc.items(), key=lambda t: (order.index(t[0][0]), t[0][1])):
    a = {k: np.concatenate(v) for k, v in a.items()}
    uniq, cnt = np.unique(a["top_head"], return_counts=True)
    out.append({"family": f, "group": group, "n": int(len(a["top_head"])),
                "top_head_mostly_ref": float(np.mean(a["top_ref_share"] > 0.5)),
                "top_head_ref_share": float(np.median(a["top_ref_share"])),
                "top_head_shown": float(np.mean(a["top_shown"])),
                "top_head_median_absdelta": float(np.median(a["top_absdelta"])),
                "top_head_median_delta_rank": float(np.median(a["top_rank"])),
                "unshown_share_of_positive": float(np.median(a["unshown_pos_share"])),
                "common_top_heads": [(label(int(u)), int(c)) for u, c in
                                     sorted(zip(uniq, cnt), key=lambda t: -t[1])[:3]]})
args.out.write_text(json.dumps(out, indent=1))
print(f"\n{'family':26s} {'group':5s} {'n':>6s} {'mostly ref':>10s} {'shown':>6s} {'|Δ| med':>8s} {'Δ rank':>6s} {'unshown':>8s}  top head")
for r in out:
    print(f"{r['family']:26s} {r['group']:5s} {r['n']:6d} {r['top_head_mostly_ref']:10.2f} {r['top_head_shown']:6.2f} "
          f"{r['top_head_median_absdelta']:8.3f} {r['top_head_median_delta_rank']:6.0f} {r['unshown_share_of_positive']:8.2f}  "
          f"{r['common_top_heads'][0][0]} ({r['common_top_heads'][0][1]})")
print(args.out)
