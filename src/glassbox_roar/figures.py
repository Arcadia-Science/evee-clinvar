"""Figures for the keep-and-retrain budgets, the leakage control and the value-swap test, from `summarize` output.

    python -m glassbox_roar.figures runs/main/summary/summary.json --out runs/main/figures

Needs only matplotlib and arcadia-pycolor (no torch), so it can run in a light environment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELS = {"evee": "EVEE display", "delta": "EVEE |Δ| ranking", "zscore": "z-scored |Δ|",
          "random": "random", "missense": "missense selector", "clinvar": "ClinVar selector",
          "glassbox": "Glass Box", "treeshap": "LightGBM TreeSHAP"}
SELECTORS = ("missense", "clinvar", "glassbox", "treeshap")
BUDGETS = {"matched": ("EVEE's display count (6.5 heads)", "evee", "EVEE display"),
           "fixed": ("10 regional + 10 site heads", "delta_fixed", "EVEE |Δ| ranking")}


def _interval(entry: dict) -> tuple[float, np.ndarray]:
    lo, hi = entry["ci95"]
    return entry["mean"], np.array([[entry["mean"] - lo], [hi - entry["mean"]]])


def budget_figure(summary: dict, out: Path, apc, budget: str) -> None:
    """R² and ClinVar AUROC per selector at one head budget: fold dots, pooled value and 95% CI."""
    arms, per_fold = summary["arms"], summary["per_fold"]
    title, ref, _ = BUDGETS[budget]
    names = list(reversed(SELECTORS)) + [ref.split("_")[0], "random"]
    arm_names = [f"{s}_{budget}" for s in reversed(SELECTORS)] + [ref, f"random_{budget}"]
    colors = [apc.aegean, apc.amber, apc.rose, apc.lime, apc.dragon, apc.slate]
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                             layout="constrained")
    for ax, metric, xlabel in zip(axes, ("r2", "auroc"),
                                  ("R² vs EVEE score (retrained on selected heads)", "ClinVar AUROC")):
        for i, (arm, color) in enumerate(zip(arm_names, colors)):
            entry = arms[arm]
            mean, (lo, hi) = entry[metric], entry[f"{metric}_ci95"]
            folds = [per_fold[f][arm][metric] for f in per_fold if arm in per_fold[f]]
            ax.scatter(folds, [i] * len(folds), color=color, alpha=0.4, s=20, zorder=2)
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="D", color=color, markersize=7,
                        capsize=3, zorder=3)
            ax.annotate(f"{mean:.3f}", (mean, i), xytext=(0, 8), textcoords="offset points", ha="center")
        ax.axvline(arms["full"][metric], color=apc.charcoal, linestyle="--", linewidth=1)
        ax.text(arms["full"][metric], -0.6, "all 184 heads ", ha="right", va="bottom")
        if metric == "auroc":
            ax.axvline(arms["evee_score"]["auroc"], color=apc.charcoal, linestyle="--", linewidth=1)
            ax.text(arms["evee_score"]["auroc"], -0.6, " EVEE score", ha="left", va="bottom")
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        ax.set_ylim(len(names) - 0.5, -0.9)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelleft=True)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.suptitle(f"Keep-and-retrain at {title}")
    apc.mpl.save_figure(str(out / f"figure_budget_{'display' if budget == 'matched' else 'twenty'}"),
                        size="full_wide", filetypes=["pdf", "svg", "png"], facecolor="white", transparent=False)
    plt.close(fig)


def paired_figure(summary: dict, out: Path, apc, budget: str) -> None:
    """Paired differences from the budget's EVEE reference arm: per-fold dots, pooled diamond, 95% CI.
    Random is left out (its large negative difference would compress the scale); it is in budget_figure.
    The shaded band is the largest seed-to-seed R² change across the replicated arms."""
    arms, per_fold = summary["arms"], summary["per_fold"]
    title, ref, ref_label = BUDGETS[budget]
    names = list(reversed(SELECTORS))
    arm_names = [f"{s}_{budget}" for s in names]
    colors = [apc.aegean, apc.amber, apc.rose, apc.lime]
    noise = max(abs(r["r2"] - r["r2_replicate_1"]) for r in summary["replicate_2"].values())
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                             layout="constrained")
    for ax, metric, xlabel in zip(axes, ("r2", "auroc"), ("Change in R² vs EVEE score", "Change in ClinVar AUROC")):
        for i, (arm, color) in enumerate(zip(arm_names, colors)):
            entry = arms[arm][f"{metric}_minus_{ref}"]
            mean, (lo, hi) = entry["mean"], entry["ci95"]
            folds = [per_fold[f][arm][metric] - per_fold[f][ref][metric] for f in per_fold]
            ax.scatter(folds, [i] * len(folds), color=color, alpha=0.45, s=20, zorder=2)
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="D", color=color, markersize=7,
                        capsize=3, zorder=3)
            label = f"{mean:+.3f}" + (" n.s." if entry["p"] >= 0.05 else "")
            ax.annotate(label, (mean, i), xytext=(0, 8), textcoords="offset points", ha="center",
                        color=apc.charcoal)
        ax.axvline(0, color=apc.charcoal, linewidth=1)
        if metric == "r2":
            ax.axvspan(-noise, noise, color=apc.gray, alpha=0.5, linewidth=0, zorder=0)
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        ax.set_ylim(len(names) - 0.5, -0.7)
        ax.set_xlabel(f"{xlabel} (minus {ref_label})")
        ax.tick_params(axis="y", labelleft=True)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.suptitle(f"Differences from {ref_label} at {title}")
    apc.mpl.save_figure(str(out / f"figure_budget_{'display' if budget == 'matched' else 'twenty'}_paired"),
                        size="full_wide", filetypes=["pdf", "svg", "png"], facecolor="white", transparent=False)
    plt.close(fig)


def leakage_figure(summary: dict, out: Path, apc) -> None:
    """Raw and leakage-adjusted gains over EVEE's ranking, per selector and budget."""
    arms = summary["arms"]
    fig, axes = plt.subplots(2, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                             layout="constrained")
    for col, (budget, (title, ref, ref_label)) in enumerate(BUDGETS.items()):
        for row, metric in enumerate(("r2", "auroc")):
            ax = axes[row, col]
            for i, name in enumerate(SELECTORS):
                entry = arms[f"{name}_{budget}"]
                for offset, key, color, label in ((0.15, f"{metric}_minus_{ref}", apc.aegean, "raw gain"),
                                                  (-0.15, f"{metric}_leakage_adjusted", apc.amber,
                                                   "leakage-adjusted gain")):
                    mean, err = _interval(entry[key])
                    ax.errorbar(mean, i + offset, xerr=err, fmt="o", color=color, markersize=6, capsize=3,
                                label=label if i == 0 else None)
            ax.axvline(0, color=apc.charcoal, linewidth=1)
            ax.set_yticks(range(len(SELECTORS)), [LABELS[s] for s in SELECTORS])
            metric_label = "R² vs EVEE score" if metric == "r2" else "ClinVar AUROC"
            ax.set_xlabel(f"change in {metric_label} vs {ref_label}")
            if row == 0:
                ax.set_title(title)
            ax.tick_params(axis="y", labelleft=True)
            apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    apc.mpl.save_figure(str(out / "leakage_control"), size="full_wide", filetypes=["pdf", "svg", "png"], facecolor="white", transparent=False)
    plt.close(fig)


def valueswap_figure(summary: dict, out: Path, apc) -> None:
    """Per selector: R² with true values, with values swapped between variants, and mask-only."""
    arms, swap = summary["arms"], summary["valueswap"]
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharex=True,
                             layout="constrained")
    for ax, (budget, (title, ref, _)) in zip(axes, BUDGETS.items()):
        names = [ref.split("_")[0]] + list(SELECTORS)
        arm_names = [ref] + [f"{s}_{budget}" for s in SELECTORS]
        for i, arm in enumerate(arm_names):
            true, swapped = arms[arm]["r2"], swap[arm]["r2"]
            mask_only = arms.get(f"maskonly_{arm}", {}).get("r2")
            ax.plot([swapped, true], [i, i], color=apc.gray, linewidth=2, zorder=1)
            ax.scatter(true, i, color=apc.aegean, s=50, zorder=3, label="true values" if i == 0 else None)
            ax.scatter(swapped, i, color=apc.amber, s=50, zorder=3, label="values swapped" if i == 0 else None)
            if mask_only is not None:
                ax.scatter(mask_only, i, color=apc.seaweed, marker="D", s=40, zorder=3,
                           label="mask-only (no values)" if i == 0 else None)
        ax.axvline(0, color=apc.charcoal, linewidth=1)
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        ax.set_xlabel("R² vs EVEE score")
        ax.set_title(title)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    apc.mpl.save_figure(str(out / "value_swap"), size="full_wide", filetypes=["pdf", "svg", "png"], facecolor="white", transparent=False)
    plt.close(fig)


def main() -> None:
    import arcadia_pycolor as apc

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    apc.mpl.setup()
    for budget in BUDGETS:
        budget_figure(summary, args.out, apc, budget)
        paired_figure(summary, args.out, apc, budget)
    leakage_figure(summary, args.out, apc)
    valueswap_figure(summary, args.out, apc)
    print("wrote", *sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
