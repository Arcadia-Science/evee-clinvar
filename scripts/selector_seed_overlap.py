#!/usr/bin/env python3
"""Top-10 head overlap beyond chance between the replicate-1 and replicate-2 `full` glass-box selectors,
per fold, following glassbox_roar.agreement (explanation_consensus_gb_lgbm):
  20,000 random held-out missense per fold; top 10 of 184 units by |exact grad*x|;
  null = each replicate-1 list paired with the replicate-2 list of a random other variant in the same
  stratum (20 permutations); 95% CI from 200 gene bootstraps.
Reference: replicate-1 glass box vs the fold's TreeSHAP on the same variants (the published comparison).

    python scripts/selector_seed_overlap.py data RUN --out runs/main/selector_seed_agreement/seed_overlap.json
    python scripts/selector_seed_overlap.py plot RUN --out runs/main/selector_seed_agreement/seed_overlap.json
"""
import argparse, json
from pathlib import Path
import numpy as np
from glassbox_roar.agreement import EVEE_BINS, GROUPS, K

PAIRS = {"seed": "glass box seed 1 vs seed 2", "treeshap": "glass box vs TreeSHAP (seed 1)"}


def top(s):
    t = np.zeros(s.shape, bool); np.put_along_axis(t, np.argsort(-np.abs(s), axis=1)[:, :K], True, 1); return t


def compute(run, fold, n, seed, budget="top10"):
    import pandas as pd
    from glassbox_roar.config import load_config
    from glassbox_roar.attribution import glassbox_scorer
    from glassbox_roar.cli import device, load_model
    from glassbox_roar.normalize import Normalizer
    from glassbox_roar.trees import treeshap_scorer
    rng = np.random.default_rng(seed)
    config = load_config(run / "config.resolved.yaml"); paths = config["data"]
    cohort = pd.read_parquet(paths["cohort"], columns=["gene_name", "label_binary", "consequence_class", "outer_fold"])
    features = np.load(paths["features"], mmap_mode="r"); target = np.load(paths["target"])
    held = np.flatnonzero((cohort["outer_fold"].to_numpy() == fold - 1) & (cohort["consequence_class"].to_numpy() == "Missense"))
    rows = np.sort(rng.choice(held, min(n, len(held)), replace=False))
    d = run / f"fold_{fold:02d}"; norm = Normalizer.load(d / "normalizer.npz"); dev = device()
    sc = {"r1": glassbox_scorer(load_model(config, d / "full/calibrated.pt"), norm, config, dev),
          "r2": glassbox_scorer(load_model(config, d / "replicate_2/full/calibrated.pt"), norm, config, dev),
          "tree": treeshap_scorer(d / "selectors/lightgbm/model.txt", config)}
    S = {k: [] for k in sc}
    for s in range(0, len(rows), 4096):
        b = rows[s:s + 4096]; raw = np.asarray(features[b], np.float32)
        for k, f in sc.items(): S[k].append(f(b, raw))
    S = {k: np.concatenate(v) for k, v in S.items()}
    if budget == "matched":  # EVEE's display count per view, per variant
        from glassbox_roar.selection import config_display_mask, display_mask
        nr = config["data"]["n_regional"]
        disp = np.concatenate([config_display_mask(np.asarray(features[rows[s:s + 4096]], np.float32), config)
                               for s in range(0, len(rows), 4096)])
        counts = np.stack([disp[:, :nr].sum(1), disp[:, nr:].sum(1)], 1)
        from glassbox_roar.selection import ranked_mask
        sel = lambda sc_, c: ranked_mask(sc_, c, nr)
    else:
        counts = None; sel = lambda sc_, c: top(sc_)
    L = {k: sel(v, counts) for k, v in S.items()}
    labels = cohort["label_binary"].to_numpy()[rows]; genes = cohort["gene_name"].to_numpy()[rows].astype(str)
    strata = {"evee": np.clip((target[rows] * 5).astype(int), 0, 4),
              "group": np.where(labels == 1, 2, np.where(labels == 0, 0, 1))}
    _, gi = np.unique(genes, return_inverse=True)
    members = [np.flatnonzero(gi == g) for g in range(gi.max() + 1)]
    boots = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(200)]
    out = {"fold": fold, "n": int(len(rows))}
    for pair, other in (("seed", "r2"), ("treeshap", "tree")):
        ov = (L["r1"] & L[other]).sum(1); res = {}
        for stratum, levels in (("evee", EVEE_BINS), ("group", GROUPS)):
            ent = []
            for v, name in enumerate(levels):
                idx = np.flatnonzero(strata[stratum] == v)
                def shuffled(perm):  # partner's scores, this variant's own budget
                    return sel(S[other][perm], None if counts is None else counts[idx])
                null = np.mean([(L["r1"][idx] & shuffled(rng.permutation(idx))).sum(1).mean() for _ in range(20)])
                ci = [ov[t[strata[stratum][t] == v]].mean() - null for t in boots if (strata[stratum][t] == v).any()]
                ent.append({"level": name, "n": int(len(idx)), "budget": float(L["r1"][idx].sum(1).mean()), "overlap": float(ov[idx].mean()), "null": float(null),
                            "excess": float(ov[idx].mean() - null), "excess_ci": np.percentile(ci, [2.5, 97.5]).tolist(),
                            "fold_change": float(ov[idx].mean() / null)})
            res[stratum] = ent
        out[pair] = res
    return out


def plot(results, out):
    import arcadia_pycolor as apc, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    apc.mpl.setup()
    fold_colors = apc.palettes.blue_shades if len(apc.palettes.blue_shades) >= 5 else apc.palettes.primary
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                             layout="constrained", gridspec_kw={"width_ratios": [5, 3]})
    w = 0.15
    for ax, stratum, xlabel in ((axes[0], "evee", "EVEE score"), (axes[1], "group", "ClinVar classification")):
        levels = [e["level"] for e in results[0]["seed"][stratum]]; x = np.arange(len(levels))
        for i, r in enumerate(results):
            e = r["seed"][stratum]; v = np.array([q["excess"] for q in e]); lo, hi = np.array([q["excess_ci"] for q in e]).T
            xi = x + (i - 2) * w
            ax.bar(xi, v, w * 0.92, color=fold_colors[i % len(fold_colors)], label=f"fold {r['fold']}" if stratum == "evee" else None)
            ax.errorbar(xi, v, yerr=[v - lo, hi - v], fmt="none", ecolor=apc.charcoal, capsize=1.5, lw=0.8)
            t = np.array([q["excess"] for q in r["treeshap"][stratum]])
            ax.scatter(xi, t, marker="_", s=60, color=apc.rose, zorder=3,
                       label="glass box vs TreeSHAP" if (stratum == "evee" and i == 0) else None)
        for j in range(len(levels)):
            ov = np.mean([r["seed"][stratum][j]["overlap"] for r in results]); nl = np.mean([r["seed"][stratum][j]["null"] for r in results])
            top_ = max(r["seed"][stratum][j]["excess_ci"][1] for r in results)
            ax.annotate(f"{ov:.1f} vs {nl:.1f}\nheads", (j, top_), xytext=(0, 4), textcoords="offset points",
                        ha="center", color=apc.charcoal, fontsize=8, linespacing=1.1)
        ax.set_xticks(x, levels); ax.set_xlabel(xlabel); ax.axhline(0, color=apc.charcoal, lw=1)
        if stratum == "evee":
            ax.set_ylabel("top-10 overlap beyond chance (heads)")
            ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
        apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
    axes[0].set_ylim(0, None); lim = axes[0].get_ylim()[1]; axes[0].set_ylim(0, lim * 1.15)
    apc.mpl.save_figure(str(out.with_suffix("")), size="full_wide", filetypes=["png", "pdf"], facecolor="white", transparent=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("data", "plot")); p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--variants", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--budget", choices=("top10", "matched"), default="top10")
    a = p.parse_args()
    if a.step == "data":
        res = [compute(a.run, f, a.variants, a.seed, a.budget) for f in range(1, 6)]
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(res, indent=1))
    res = json.loads(a.out.read_text())
    for r in res:
        for pair in PAIRS:
            for stratum in ("evee", "group"):
                print(f"fold {r['fold']} {pair:8s} " + "  ".join(
                    f"{e['level']}: {e['overlap']:.2f}/{e['null']:.2f} ({e['excess']:+.2f}, x{e['fold_change']:.1f})" for e in r[pair][stratum]))
    if a.step == "plot":
        plot(res, a.out.parent / "seed_overlap_beyond_chance")


if __name__ == "__main__":
    main()
