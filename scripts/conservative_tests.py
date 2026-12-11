"""More conservative significance tests for the display-budget selector comparisons.

    PYTHONPATH=src .venv/bin/python scripts/conservative_tests.py runs/main/summary/conservative_tests.json
    PYTHONPATH=src .venv/bin/python scripts/conservative_tests.py runs/main/summary/conservative_tests_lgbm.json \
        --summary runs/main/summary/lgbm_figure_summary.json --preds lgbm_students
    PYTHONPATH=src .venv/bin/python scripts/conservative_tests.py runs/main/summary/seed2_tests.json \
        --seed2 runs/selector_seed2_masks

Reads the summary JSON and the fold predictions under --run (default runs/main). Writes the JSON and prints a markdown table.
Tests, per selector vs EVEE's displayed heads (and vs |delta| at the fixed budget):
  A. percentile bootstrap p from the 1000 shared gene draws (floor 2/1000), Holm-corrected
  B. fold-level paired t-test over the 5 gene-disjoint folds, and the sign count (Wilcoxon n=5 min p = .0625)
  C. (R² only) gene-cluster-robust t-test on per-row squared-error difference (MSE_sel - MSE_ref), clusters = gene groups
Holm correction is applied per test across the non-random selectors within each budget.
--seed2 RUN (from scripts/selector_seed2.sh) instead runs only test B for the students trained on the replicate-2
selector's glass-box masks vs the primary run's reference at each budget (2 budgets x 2 metrics, Holm across the 4).
"""
import json, sys, numpy as np, yaml
from pathlib import Path
from scipy import stats
from glassbox_roar.data import load_dataset, test_rows
from glassbox_roar.evaluate import GeneBootstrap, r2_draws, auroc_draws
from glassbox_roar.summary import reference

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--run", type=Path, default=Path("runs/main"), help="run directory holding fold_XX/<preds>/")
parser.add_argument("--summary", default="runs/main/summary/summary.json")
parser.add_argument("--preds", default="predictions", help="prediction folder per fold; lgbm_students for LightGBM")
parser.add_argument("--seed2", type=Path, help="selector-seed run (scripts/selector_seed2.sh) to test instead")
args = parser.parse_args()
PRED = args.run
summary = json.load(open(args.summary))

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); m = len(ps); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(run, 1)
    return adj

if args.seed2:
    per_fold = summary["per_fold"]
    results = []
    for arm in ("glassbox_matched", "glassbox_fixed"):
        ref = reference(arm)
        seed2 = {f: json.load(open(args.seed2 / f"fold_{f:02d}" / "metrics.json"))["arms"][arm] for f in summary["folds"]}
        for metric in ("r2", "auroc"):
            fd = np.array([seed2[f][metric] - per_fold[str(f)][ref][metric] for f in summary["folds"]])
            results.append(dict(arm=arm, ref=ref, metric=metric, fold_diffs=fd.tolist(), fold_mean=fd.mean(),
                                signs=f"{(np.sign(fd)==np.sign(fd.mean())).sum()}/{len(fd)}",
                                p_fold_t=stats.ttest_1samp(fd, 0).pvalue))
    for r, a in zip(results, holm([r["p_fold_t"] for r in results])): r["p_fold_t_holm"] = a
    json.dump(results, open(args.out, "w"), indent=1, default=float)
    print("| arm | ref | metric | fold mean | folds (sign) | p fold-t | p fold-t Holm |")
    for r in results:
        print(f"| {r['arm']} | {r['ref']} | {r['metric']} | {r['fold_mean']:+.4f} | {r['signs']} | "
              f"{r['p_fold_t']:.2g} | {r['p_fold_t_holm']:.2g} |")
    sys.exit()

from glassbox_roar.config import load_config
config = load_config("configs/default.yaml")
folds = summary["folds"]
ARMS = ["glassbox_matched", "treeshap_matched", "clinvar_matched", "missense_matched", "zscore_matched", "random_matched",
        "glassbox_fixed", "treeshap_fixed", "clinvar_fixed", "missense_fixed", "random_fixed"]
ARMS = [a for a in ARMS if a in summary["arms"]]  # the LightGBM run has no z-score arm
REFS = {"evee", "delta_fixed"}

data = load_dataset(config)
rows = np.concatenate([test_rows(data, f) for f in folds])
fold_of = np.concatenate([[f] * len(test_rows(data, f)) for f in folds])
y = data.target[rows].astype(np.float64)
labels = data.cohort["label_binary"].to_numpy()[rows]
genes = data.cohort["gene_group"].to_numpy()[rows]
_, gidx = np.unique(genes, return_inverse=True); G = gidx.max() + 1
print(f"rows {len(y):,}  labeled {(labels>=0).sum():,}  gene groups {G:,}", flush=True)
preds = {a: np.concatenate([np.load(PRED / f"fold_{f:02d}" / args.preds / f"{a}.npy") for f in folds]).astype(np.float64)
         for a in ARMS + sorted(REFS)}

boot = config["evaluate"]
labeled = labels >= 0
br2 = GeneBootstrap(genes, boot["bootstrap"], boot["bootstrap_seed"])
bauc = GeneBootstrap(genes[labeled], boot["bootstrap"], boot["bootstrap_seed"])
draws = {a: (r2_draws(y, p, br2), auroc_draws(labels[labeled], p[labeled], bauc)) for a, p in preds.items()}

def pct_p(d):  # two-sided percentile bootstrap p, floored
    n = len(d); return max(2 * min((d <= 0).mean(), (d >= 0).mean()), 2 / n)

def cluster_t(diff_rows, cl):
    """Cluster-robust mean test: per-cluster sums, t over clusters (Liang-Zeger style)."""
    Gn = cl.max() + 1; s = np.bincount(cl, diff_rows, Gn); n = np.bincount(cl, minlength=Gn)
    mean = diff_rows.mean(); resid = s - mean * n
    se = np.sqrt((resid ** 2).sum()) / len(diff_rows) * np.sqrt(Gn / (Gn - 1))
    t = mean / se; return mean, t, 2 * stats.t.sf(abs(t), Gn - 1)

per_fold = summary["per_fold"]
results = []
for arm in ARMS:
    ref = reference(arm); gap = summary["arms"][arm]
    for mi, metric in enumerate(("r2", "auroc")):
        d = draws[arm][mi] - draws[ref][mi]
        orig = gap[f"{metric}_minus_{ref}"]
        fd = np.array([per_fold[str(f)][arm][metric] - per_fold[str(f)][ref][metric] for f in folds])
        t_fold = stats.ttest_1samp(fd, 0)
        res = dict(arm=arm, ref=ref, metric=metric, mean=orig["mean"], ci=orig["ci95"], p_normal=orig["p"],
                   p_pct=pct_p(d), fold_mean=fd.mean(), fold_sd=fd.std(ddof=1), p_fold_t=t_fold.pvalue,
                   signs=f"{(np.sign(fd)==np.sign(fd.mean())).sum()}/5", fold_min=fd.min(), fold_max=fd.max())
        if metric == "r2":
            diff = (y - preds[arm]) ** 2 - (y - preds[ref]) ** 2  # positive = selector worse
            m, t, p = cluster_t(-diff, gidx)
            res.update(p_cluster_t=p, t_cluster=t)
        results.append(res); print(arm, metric, "done", flush=True)

# Holm correction within the display budget (10 comparisons: 5 selectors x 2 metrics, random excluded) per test
for budget in ("matched", "fixed"):
    sub = [r for r in results if r["arm"].endswith(budget) and not r["arm"].startswith("random")]
    for key in ("p_pct", "p_fold_t", "p_cluster_t"):
        if not all(key in r for r in sub): sub_k = [r for r in sub if key in r]
        else: sub_k = sub
        for r, a in zip(sub_k, holm([r[key] for r in sub_k])): r[key + "_holm"] = a
json.dump(results, open(args.out, "w"), indent=1, default=float)

def f(p): return "<0.001" if p < 1e-3 else f"{p:.3f}"
print("\n| arm | metric | gap (95% CI) | p normal | p pct | p pct Holm | folds (sign) | p fold-t | p fold-t Holm | p gene-cluster (R²) | Holm |")
for r in results:
    g = lambda k: f(r[k]) if k in r else "–"
    print(f"| {r['arm']} | {r['metric']} | {r['mean']:+.4f} ({r['ci'][0]:+.4f},{r['ci'][1]:+.4f}) | {f(r['p_normal'])} | {f(r['p_pct'])} | {g('p_pct_holm')} | "
          f"{r['signs']} [{r['fold_min']:+.3f},{r['fold_max']:+.3f}] | {f(r['p_fold_t'])} | {g('p_fold_t_holm')} | {g('p_cluster_t')} | {g('p_cluster_t_holm')} |")
