"""Figure Z: what the annotation vocabulary can explain. Full glass box students by input set.

    python -m glassbox_roar.vocabulary summarize runs   # needs pandas (reads the cohort)
    python -m glassbox_roar.vocabulary plot runs        # needs matplotlib and arcadia-pycolor

Inputs: `runs/main` (184 heads, Δ + reference) and each `runs/vocabulary/<set>` (325 heads plus extra
annotation heads), `full` arm, pooled over folds 1-5. R² against EVEE's score on labeled held-out
missense (the original figure's metric) and on all held-out missense; ClinVar AUROC on labeled rows.
95% CIs come from the run's gene bootstrap, shared across input sets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SETS = [  # (label, run directory relative to runs/, input width)
    ("92 display heads, Δ + reference", "main", 368),
    ("325 heads, Δ only", "vocabulary/delta325", 325),
    ("325 heads, Δ + reference", "vocabulary/ref650", 650),
    ("+ substitution-property heads", "vocabulary/sub656", 656),
    ("+ unsupervised constraint heads", "vocabulary/conunsup661", 661),
    ("+ all constraint-like heads", "vocabulary/con672", 672),
]


def summarize(runs: Path) -> dict:
    from .config import load_config
    from .data import load_dataset, test_rows
    from .evaluate import ci, score_arms

    config = load_config(Path(__file__).resolve().parents[2] / "configs/default.yaml")
    data = load_dataset(config)
    folds = range(1, 6)
    rows = np.concatenate([test_rows(data, f) for f in folds])
    preds = {run: np.concatenate([np.load(runs / run / f"fold_{f:02d}/predictions/full.npy") for f in folds])
             for _, run, _ in SETS}
    y, labels = data.target[rows], data.cohort["label_binary"].to_numpy()[rows]
    genes = data.cohort["gene_group"].to_numpy()[rows]
    labeled = labels >= 0
    boot = config["evaluate"]
    point_all, r2_all, _ = score_arms(y, labels, genes, preds, boot["bootstrap"], boot["bootstrap_seed"])
    point_lab, r2_lab, auc = score_arms(y[labeled], labels[labeled], genes[labeled],
                                        {k: v[labeled] for k, v in preds.items()}, boot["bootstrap"],
                                        boot["bootstrap_seed"])
    per_fold = {}
    for f in folds:
        r = test_rows(data, f)
        m = data.cohort["label_binary"].to_numpy()[r] >= 0
        yf = data.target[r]
        for _, run, _ in SETS:
            p = np.load(runs / run / f"fold_{f:02d}/predictions/full.npy")
            per_fold.setdefault(run, []).append(
                {"r2_labeled": float(1 - np.mean((yf[m] - p[m]) ** 2) / np.var(yf[m])),
                 "r2_all": float(1 - np.mean((yf - p) ** 2) / np.var(yf))})
    result = {"n_missense": int(len(y)), "n_labeled": int(labeled.sum()), "sets": []}
    for label, run, width in SETS:
        result["sets"].append({
            "label": label, "run": run, "inputs": width,
            "r2_labeled": point_lab[run]["r2"], "r2_labeled_ci95": ci(r2_lab[run]),
            "r2_all": point_all[run]["r2"], "r2_all_ci95": ci(r2_all[run]),
            "auroc": point_lab[run]["auroc"], "auroc_ci95": ci(auc[run]), "per_fold": per_fold[run]})
    (runs / "vocabulary" / "summary.json").write_text(json.dumps(result, indent=1))
    for s in result["sets"]:
        print(f"{s['label']:34s} ({s['inputs']:3d})  R² labeled {s['r2_labeled']:.4f}  R² all {s['r2_all']:.4f}  "
              f"AUROC {s['auroc']:.4f}")
    return result


def plot(runs: Path) -> None:
    import arcadia_pycolor as apc
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.loads((runs / "vocabulary" / "summary.json").read_text())
    apc.mpl.setup()
    sets = d["sets"]
    # Constraint-like heads approximate predictors that may have seen pathogenicity labels.
    colors = [apc.amber if "constraint" in s["label"] else apc.aegean for s in sets]
    labels = [f"{s['label']} ({s['inputs']})" for s in sets]
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                             layout="constrained")
    for ax, key, folds_key, xlabel in ((axes[0], "r2_labeled", "r2_labeled", "R² vs EVEE score (labeled variants)"),
                                       (axes[1], "auroc", None, "ClinVar AUROC")):
        for i, (s, color) in enumerate(zip(sets, colors)):
            mean, (lo, hi) = s[key], s[f"{key}_ci95"]
            if folds_key:
                folds = [f[folds_key] for f in s["per_fold"]]
                ax.scatter(folds, [i] * len(folds), color=color, alpha=0.45, s=20, zorder=2)
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="D", color=color, markersize=7,
                        capsize=3, zorder=3)
            ax.annotate(f"{mean:.3f}", (mean, i), xytext=(0, 8), textcoords="offset points", ha="center",
                        color=apc.charcoal)
        ax.set_yticks(range(len(sets)), labels)
        ax.set_ylim(-0.5, len(sets) - 0.3)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelleft=True)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.suptitle("Full students by annotation input set (number of inputs)")
    apc.mpl.save_figure(str(runs / "main" / "figures" / "figure_vocabulary"), size="full_wide",
                        filetypes=["png", "svg", "pdf"], facecolor="white", transparent=False)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("summarize", "plot"))
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    summarize(args.runs) if args.step == "summarize" else plot(args.runs)


if __name__ == "__main__":
    main()
