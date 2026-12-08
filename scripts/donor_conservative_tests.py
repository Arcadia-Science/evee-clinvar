"""Conservative significance tests for the donor-fill students (same tests as conservative_tests.py).

    PYTHONPATH=src .venv/bin/python scripts/donor_conservative_tests.py runs/donor_fill/conservative_tests.json

Per donor selector vs the budget's donor reference (donor_evee at the display count, donor_delta_fixed at 10 + 10):
gene-cluster bootstrap gap and 95% CI (1,000 shared draws), normal and percentile bootstrap p, fold-level paired
t-test (n = 5) with sign count, and (R² only) gene-cluster-robust t-test. Holm per test across the 4 non-random
comparisons within each budget.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from glassbox_roar.config import load_config
from glassbox_roar.data import load_dataset, test_rows
from glassbox_roar.evaluate import GeneBootstrap, r2_draws, auroc_draws

p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--run", type=Path, default=Path("runs/donor_fill")); p.add_argument("--draws", type=int)
args = p.parse_args()
config = load_config("configs/default.yaml"); data = load_dataset(config)
folds = [1, 2, 3, 4, 5]
COMPARE = {"display": ("evee", ["glassbox_matched", "treeshap_matched"]),
           "fixed": ("delta_fixed", ["glassbox_fixed", "treeshap_fixed", "random_fixed"])}
arms = sorted({a for ref, sel in COMPARE.values() for a in [ref, *sel]})
rows_f = [test_rows(data, f) for f in folds]
rows = np.concatenate(rows_f); fold_of = np.concatenate([[f] * len(r) for f, r in zip(folds, rows_f)])
y = data.target[rows].astype(np.float64); labels = data.cohort["label_binary"].to_numpy()[rows]
genes = data.cohort["gene_group"].to_numpy()[rows]; _, gidx = np.unique(genes, return_inverse=True)
labeled = labels >= 0
preds = {a: np.concatenate([np.load(args.run / f"fold_{f:02d}/predictions/donor_{a}.npy") for f in folds]).astype(np.float64) for a in arms}
b = dict(config["evaluate"]); b["bootstrap"] = args.draws or b["bootstrap"]
br2 = GeneBootstrap(genes, b["bootstrap"], b["bootstrap_seed"]); bauc = GeneBootstrap(genes[labeled], b["bootstrap"], b["bootstrap_seed"])
draws = {a: (r2_draws(y, q, br2), auroc_draws(labels[labeled], q[labeled], bauc)) for a, q in preds.items()}

def r2(t, q): return 1 - np.mean((t - q) ** 2) / np.var(t)
def metric(a, m, sel):
    q = preds[a][sel]
    if m == "r2": return r2(y[sel], q)
    k = labeled[sel]; return roc_auc_score(labels[sel][k], q[k])
def pct_p(d): return max(2 * min((d <= 0).mean(), (d >= 0).mean()), 2 / len(d))
def cluster_t(diff, cl):
    G = cl.max() + 1; s = np.bincount(cl, diff, G); n = np.bincount(cl, minlength=G); m = diff.mean()
    se = np.sqrt(((s - m * n) ** 2).sum()) / len(diff) * np.sqrt(G / (G - 1)); t = m / se
    return 2 * stats.t.sf(abs(t), G - 1)
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(run, 1)
    return adj

results = []
for budget, (ref, sels) in COMPARE.items():
    for arm in sels:
        for mi, m in enumerate(("r2", "auroc")):
            d = draws[arm][mi] - draws[ref][mi]
            gap = metric(arm, m, slice(None)) - metric(ref, m, slice(None))
            fd = np.array([metric(arm, m, fold_of == f) - metric(ref, m, fold_of == f) for f in folds])
            r = dict(budget=budget, arm=arm, ref=ref, metric=m, gap=gap, ci=list(np.percentile(d, [2.5, 97.5])),
                     p_normal=2 * stats.norm.sf(abs(gap) / d.std(ddof=1)), p_pct=pct_p(d),
                     p_fold_t=stats.ttest_1samp(fd, 0).pvalue, signs=f"{(np.sign(fd) == np.sign(fd.mean())).sum()}/5",
                     fold_min=fd.min(), fold_max=fd.max())
            if m == "r2": r["p_cluster_t"] = cluster_t((y - preds[ref]) ** 2 - (y - preds[arm]) ** 2, gidx)
            results.append(r)
for budget in COMPARE:
    sub = [r for r in results if r["budget"] == budget and not r["arm"].startswith("random")]
    for key in ("p_pct", "p_fold_t", "p_cluster_t"):
        s = [r for r in sub if key in r]
        for r, a in zip(s, holm([r[key] for r in s])): r[key + "_holm"] = a
json.dump(results, open(args.out, "w"), indent=1, default=float)
f = lambda v: "< 0.001" if v < 1e-3 else f"{v:.3f}"
print("| Budget | Selector | Metric | Gap (95% CI) | p normal | p pct | p pct Holm | Folds | Fold range | p fold t | p fold t Holm | p gene cluster | Holm |")
for r in results:
    g = lambda k: f(r[k]) if k in r else "—"
    print(f"| {r['budget']} | {r['arm']} | {r['metric']} | {r['gap']:+.4f} ({r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}) | {f(r['p_normal'])} | {f(r['p_pct'])} | {g('p_pct_holm')} | "
          f"{r['signs']} | {r['fold_min']:+.3f} to {r['fold_max']:+.3f} | {f(r['p_fold_t'])} | {g('p_fold_t_holm')} | {g('p_cluster_t')} | {g('p_cluster_t_holm')} |")
