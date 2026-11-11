"""Figure Z: what the annotation vocabulary can explain. Full glass box students by input set.

    python -m glassbox_roar.vocabulary summarize runs   # needs pandas (reads the cohort)
    python -m glassbox_roar.vocabulary plot runs        # needs matplotlib and arcadia-pycolor
    python -m glassbox_roar.vocabulary summarize_low <runs with main/ predictions> --out runs/vocabulary
    python -m glassbox_roar.vocabulary plot_scaled_selectors[_paired] runs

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


# Keep-and-retrain students from runs/main at small head budgets: (label, arm, input width). Input width
# counts Δ + reference per kept head; the EVEE display budget varies per variant (mean 6.5 heads -> ~13).
SELECTOR_NAMES = {"glassbox": "Glass Box", "treeshap": "TreeSHAP", "clinvar": "ClinVar selector",
                  "missense": "missense selector", "zscore": "z-scored |Δ|", "random": "random"}
LOW_BUDGET = [("EVEE display heads (mean 6.5), Δ + reference", "evee", 13),
              ("10 regional + 10 site heads, Δ + reference", "delta_fixed", 40)]
LOW_BUDGET += [(f"{name}, {budget}", f"{sel}_{budget}", width) for sel, name in SELECTOR_NAMES.items()
               for budget, width in (("matched", 13), ("fixed", 40))]
BASELINE = "main/evee"  # EVEE's display rule, the reference for the fold-paired differences


def summarize_low(runs: Path, out: Path | None = None) -> list:
    """Score the small-budget students and pair every input set against EVEE's display student.

    Writes `summary_low_budget.json` (small-budget students, same fields as `summary.json`) and
    `summary_paired.json` (every set minus EVEE display: per-fold differences and gene-bootstrap 95% CIs
    of the paired difference, labeled held-out missense).
    """
    from sklearn.metrics import roc_auc_score

    from .config import load_config
    from .data import load_dataset, test_rows
    from .evaluate import ci, score_arms

    config = load_config(Path(__file__).resolve().parents[2] / "configs/default.yaml")
    data = load_dataset(config)
    folds = range(1, 6)
    entries = [(label, f"main/{arm}", width, f"main/fold_{{f:02d}}/predictions/{arm}.npy")
               for label, arm, width in LOW_BUDGET
               if (runs / f"main/fold_01/predictions/{arm}.npy").exists()]
    entries += [(label, run, width, f"{run}/fold_{{f:02d}}/predictions/full.npy") for label, run, width in SETS]
    load = lambda pattern, f: np.load(runs / pattern.format(f=f))
    labels_all = data.cohort["label_binary"].to_numpy()
    rows = np.concatenate([test_rows(data, f) for f in folds])
    labeled = labels_all[rows] >= 0
    y, labels, genes = data.target[rows][labeled], labels_all[rows][labeled], data.cohort["gene_group"].to_numpy()[rows][labeled]
    preds = {run: np.concatenate([load(pat, f) for f in folds])[labeled] for _, run, _, pat in entries}
    boot = config["evaluate"]
    point, r2, auc = score_arms(y, labels, genes, preds, boot["bootstrap"], boot["bootstrap_seed"])
    per_fold = {}
    for f in folds:
        r = test_rows(data, f)
        m = labels_all[r] >= 0
        yf, lf = data.target[r][m], labels_all[r][m]
        for _, run, _, pat in entries:
            p = load(pat, f)[m]
            per_fold.setdefault(run, []).append({"r2_labeled": float(1 - np.mean((yf - p) ** 2) / np.var(yf)),
                                                 "auroc": float(roc_auc_score(lf, p))})
    low, paired = [], []
    for label, run, width, _ in entries:
        entry = {"label": label, "run": run, "inputs": width}
        if run.startswith("main/"):
            low.append({**entry, "r2_labeled": point[run]["r2"], "r2_labeled_ci95": ci(r2[run]),
                        "auroc": point[run]["auroc"], "auroc_ci95": ci(auc[run]), "per_fold": per_fold[run]})
        if run == BASELINE:
            continue
        diff_folds = [{k: a[k] - b[k] for k in a} for a, b in zip(per_fold[run], per_fold[BASELINE])]
        paired.append({**entry,
                       "r2_labeled": point[run]["r2"] - point[BASELINE]["r2"],
                       "r2_labeled_ci95": ci(r2[run] - r2[BASELINE]),
                       "auroc": point[run]["auroc"] - point[BASELINE]["auroc"],
                       "auroc_ci95": ci(auc[run] - auc[BASELINE]), "per_fold": diff_folds})
        print(f"{label:48s} ΔR² {paired[-1]['r2_labeled']:+.4f}  ΔAUROC {paired[-1]['auroc']:+.4f}")
    out = out or runs / "vocabulary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary_low_budget.json").write_text(json.dumps(low, indent=1))
    (out / "summary_paired.json").write_text(json.dumps(paired, indent=1))
    return paired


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


def _edge_marker(ax, y, value, color, side):
    """Off-scale value as an arrow at the axis edge with its value, as in the budget figures."""
    from matplotlib.transforms import blended_transform_factory

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    x, marker, dx, ha = (0.012, "<", 9, "left") if side == "left" else (0.988, ">", -9, "right")
    ax.plot(x, y, marker=marker, markersize=9, color=color, transform=trans, clip_on=False, zorder=3)
    ax.annotate(f"{value:.3f}", (x, y), xycoords=trans, xytext=(dx, 0), textcoords="offset points",
                ha=ha, va="center", color=color)


def plot(runs: Path, out: Path | None = None, refs: bool = False, r2_key: str = "r2_labeled") -> None:
    """With `refs`: EVEE's display student (mean 6.5 heads) as a row below the full students, the random
    selector at the same budget as an off-scale arrow at the bottom, and the teacher (EVEE's covariance
    probe) as an off-scale arrow at the top."""
    import arcadia_pycolor as apc
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.loads((runs / "vocabulary" / "summary.json").read_text())
    apc.mpl.setup()
    sets = d["sets"]
    random_set = teacher = None
    if refs:
        low = json.loads((runs / "vocabulary" / "summary_low_budget.json").read_text())
        display = next(s for s in low if s["run"] == BASELINE)
        random_set = next(s for s in low if s["run"] == "main/random_matched")
        if r2_key == "r2_all":  # low-budget summary is labeled-only; all-missense values are in the main summary
            main = json.loads((runs / "main" / "summary" / "summary.json").read_text())
            for entry, arm in ((display, "evee"), (random_set, "random_matched")):
                entry["r2_all"], entry["r2_all_ci95"] = main["arms"][arm]["r2"], main["arms"][arm]["r2_ci95"]
                for f, pf in zip(main["per_fold"], entry["per_fold"]):
                    pf["r2_all"] = main["per_fold"][f][arm]["r2"]
        sets = [display] + sets
        teacher_auc = json.loads((runs / "main" / "summary" / "summary.json").read_text())["arms"]["evee_score"]["auroc"]
        teacher = {r2_key: 1.0, "auroc": teacher_auc}
    # Constraint-like heads approximate predictors that may have seen pathogenicity labels.
    colors = [apc.amber if "constraint" in s["label"] else apc.aegean for s in sets]
    wrapped = {  # short lines so the text labels leave room for the plot area
        "92 display heads, Δ + reference": "184 heads (92 annotations),\nΔ + reference",
        "325 heads, Δ only": "325 heads,\nΔ only",
        "325 heads, Δ + reference": "325 heads,\nΔ + reference",
        "+ substitution-property heads": "+ substitution\nheads",
        "+ unsupervised constraint heads": "+ unsupervised\nheads",
        "+ all constraint-like heads": "+ all constraint-\nlike heads",
        "EVEE display heads (mean 6.5), Δ + reference": "EVEE displayed heads,\nΔ + reference",
    }
    labels = [f"{wrapped.get(s['label'], s['label'])} ({s['inputs']})" for s in sets]
    ticks = list(range(len(sets)))
    if refs:  # extra rows: random (off-scale left) below, the teacher (off-scale right) above
        ticks = [-1] + ticks + [len(sets)]
        labels = [f"random heads,\nΔ + reference ({random_set['inputs']})"] + labels + ["EVEE covariance\nprobe (teacher)"]
    width, height = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(1, 2, figsize=(width, height * 1.6), sharey=True,
                             layout="constrained")
    r2_label = "R² vs EVEE score (labeled variants)" if r2_key == "r2_labeled" else "R² vs EVEE score (all missense variants)"
    for ax, key, folds_key, xlabel in ((axes[0], r2_key, r2_key, r2_label),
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
        if refs:  # pad x so the off-scale arrows' values sit clear of the data
            ax.margins(x=0.12)
            _edge_marker(ax, -1, random_set[key], apc.charcoal, "left")
            _edge_marker(ax, len(sets), teacher[key], apc.charcoal, "right")
        ax.set_yticks(ticks, labels)
        ax.set_ylim(ticks[0] - 0.5, ticks[-1] + 0.5 if refs else len(sets) - 0.3)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelleft=True)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
        if refs:  # row labels on the left panel only (hidden after style_plot, which reads the visible labels)
            ax.tick_params(axis="y", labelleft=ax is axes[0])
    fig.suptitle("Full students by annotation input set")
    out = out or runs / "main" / "figures" / ("figure_vocabulary_refs" if refs else "figure_vocabulary")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white", transparent=False)
    plt.close(fig)


def plot_scaled(runs: Path, out: Path | None = None, low_budget: bool = False) -> None:
    """Same comparison with the y axis placed at each set's number of inputs."""
    import arcadia_pycolor as apc
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.loads((runs / "vocabulary" / "summary.json").read_text())
    apc.mpl.setup()
    sets = d["sets"]
    short = {
        "92 display heads, Δ + reference": "92 display heads, Δ + ref",
        "325 heads, Δ only": "325 heads, Δ only",
        "325 heads, Δ + reference": "325 heads, Δ + ref",
        "+ substitution-property heads": "+ substitution heads",
        "+ unsupervised constraint heads": "+ unsupervised heads",
        "+ all constraint-like heads": "+ all constraint-like heads",
        "EVEE display heads (mean 6.5), Δ + reference": "EVEE display, mean 6.5 heads, Δ + ref",
        "10 regional + 10 site heads, Δ + reference": "EVEE |Δ| top 10 + 10 heads, Δ + ref",
    }
    if low_budget:  # the two EVEE-ranked small-budget students from runs/main (summarize_low also lists the
        # other selectors, which plot_scaled_selectors draws)
        sets = sets + [s for s in json.loads((runs / "vocabulary" / "summary_low_budget.json").read_text())
                       if s["label"] in short]
    sets = sorted(sets, key=lambda s: s["inputs"])
    colors = [apc.amber if "constraint" in s["label"] else apc.aegean for s in sets]
    ys = [s["inputs"] for s in sets]
    # Spread label anchors so labels for crowded sets (650-672) do not overlap.
    lo, hi = (0, 760) if low_budget else (300, 760)
    gap = 34
    anchors = []
    for y in ys:
        anchors.append(max(y, anchors[-1] + gap) if anchors else y)
    shift = max(0, anchors[-1] - (hi - 10))
    anchors = [a - shift for a in anchors]
    for i in range(len(anchors) - 2, -1, -1):
        anchors[i] = min(anchors[i], anchors[i + 1] - gap)

    width, height = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(1, 2, figsize=(width, height * 1.6), sharey=True, layout="constrained")
    for ax, key, folds_key, xlabel in ((axes[0], "r2_labeled", "r2_labeled", "R² vs EVEE score (labeled variants)"),
                                       (axes[1], "auroc", None, "ClinVar AUROC")):
        for s, color in zip(sets, colors):
            y, mean, (l, h) = s["inputs"], s[key], s[f"{key}_ci95"]
            if folds_key:
                folds = [f[folds_key] for f in s["per_fold"]]
                ax.scatter(folds, [y] * len(folds), color=color, alpha=0.45, s=20, zorder=2)
            ax.errorbar(mean, y, xerr=[[mean - l], [h - mean]], fmt="D", color=color, markersize=7,
                        capsize=3, zorder=3)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel)
        apc.mpl.style_plot(ax, monospaced_axes="both")
    axes[0].set_ylabel("Number of inputs")
    # Labels to the right of the AUROC panel, joined to their rows by leader lines.
    ax = axes[1]
    for s, color, y, a in zip(sets, colors, ys, anchors):
        ax.annotate(f"{short[s['label']]} ({s['inputs']})",
                    xy=(1.0, y), xycoords=("axes fraction", "data"),
                    xytext=(1.08, a), textcoords=("axes fraction", "data"), va="center", ha="left",
                    color=color, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=2, shrinkB=2,
                                    relpos=(0, 0.5)))
    fig.suptitle("Full students by annotation input set, placed by number of inputs")
    fig.get_layout_engine().set(w_pad=0.1)
    out = out or runs / "main" / "figures" / ("figure_vocabulary_scaled" + ("_low" if low_budget else ""))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white", transparent=False, bbox_inches="tight")
    plt.close(fig)


def plot_scaled_selectors(runs: Path, out: Path | None = None, paired: bool = False) -> None:
    """Scaled plot plus every keep-and-retrain selector at the small budgets, on a broken y axis.

    With `paired`, x is each set's score minus EVEE's display student (fold-paired; CIs from the paired
    gene bootstrap), and the EVEE display student itself is the zero line.
    """
    import arcadia_pycolor as apc
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apc.mpl.setup()
    if paired:
        everything = json.loads((runs / "vocabulary" / "summary_paired.json").read_text())
        big = [s for s in everything if not s["run"].startswith("main/")]
        small = [s for s in everything if s["run"].startswith("main/")]
    else:
        big = json.loads((runs / "vocabulary" / "summary.json").read_text())["sets"]
        small = json.loads((runs / "vocabulary" / "summary_low_budget.json").read_text())
    big = sorted(big, key=lambda s: s["inputs"])
    # EVEE's covariance probe itself (the teacher): R² = 1 by definition; ClinVar AUROC from the main summary.
    teacher_auc = json.loads((runs / "main" / "summary" / "summary.json").read_text())["arms"]["evee_score"]["auroc"]
    teacher = {"r2_labeled": 1.0, "auroc": teacher_auc}
    if paired:
        display = next(s for s in json.loads((runs / "vocabulary" / "summary_low_budget.json").read_text())
                       if s["run"] == BASELINE)
        teacher = {k: v - display[k] for k, v in teacher.items()}
    selector = {"EVEE display heads (mean 6.5), Δ + reference": "EVEE display / |Δ| ranking",
                "10 regional + 10 site heads, Δ + reference": "EVEE display / |Δ| ranking"}
    sel_of = lambda s: selector.get(s["label"], s["label"].rsplit(",", 1)[0])
    offscale_sel = "random"  # far below the selectors: drawn as a left-pointing marker at the axis edge
    order = ["random", "EVEE display / |Δ| ranking", "z-scored |Δ|", "missense selector", "ClinVar selector", "Glass Box",
             "TreeSHAP"]  # bottom to top within each budget, roughly increasing score
    small = sorted(small, key=lambda s: order.index(sel_of(s)))
    sel_names = [n for n in order if any(sel_of(s) == n for s in small)]
    # Same selector colors and names as the keep-and-retrain budget figures (figures.py).
    sel_colors = {"EVEE display / |Δ| ranking": apc.dragon, "Glass Box": apc.amber, "TreeSHAP": apc.aegean,
                  "ClinVar selector": apc.rose, "missense selector": apc.lime, "z-scored |Δ|": apc.wish,
                  "random": apc.charcoal}
    display_names = {"EVEE display / |Δ| ranking": "EVEE's displayed heads\n(|Δ| ranking at 10 + 10)",
                     "Glass Box": "Gradient * input\n(EVEE score)", "TreeSHAP": "TreeSHAP\n(EVEE score)",
                     "ClinVar selector": "Gradient * input\n(ClinVar)",
                     "missense selector": "Gradient * input\n(missense)", "z-scored |Δ|": "z-scored |Δ|", "random": "Random"}
    # Full students in neutral tones so they don't read as selectors; constraint-like sets in tangerine.
    big_colors = [apc.tangerine if "constraint" in s["label"] else apc.charcoal for s in big]
    short = {"92 display heads, Δ + reference": "92 display heads, Δ + ref",
             "325 heads, Δ only": "325 heads, Δ only", "325 heads, Δ + reference": "325 heads, Δ + ref",
             "+ substitution-property heads": "+ substitution heads",
             "+ unsupervised constraint heads": "+ unsupervised heads",
             "+ all constraint-like heads": "+ all constraint-like heads"}

    width, height = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(2, 2, figsize=(width, height * 2.0), sharex="col", layout="constrained",
                             gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.02})
    from matplotlib.transforms import blended_transform_factory

    fmt = (lambda v: f"{v:+.3f}") if paired else (lambda v: f"{v:.3f}")

    def edge_marker(ax, y, value, color, side, text=None):
        """Off-scale value as an arrow at the axis edge, as in the budget figures."""
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        x, marker, dx, ha = (0.012, "<", 9, "left") if side == "left" else (0.988, ">", -9, "right")
        ax.plot(x, y, marker=marker, markersize=9, color=color, transform=trans, clip_on=False, zorder=3)
        ax.annotate(text or fmt(value), (x, y), xycoords=trans, xytext=(dx, 0), textcoords="offset points",
                    ha=ha, va="center")

    if paired:
        metrics = (("r2_labeled", True, "ΔR² vs EVEE display student\n(labeled variants)"),
                   ("auroc", True, "ΔClinVar AUROC vs EVEE display student"))
    else:
        metrics = (("r2_labeled", True, "R² vs EVEE score (labeled variants)"), ("auroc", False, "ClinVar AUROC"))
    for col, (key, show_folds, xlabel) in enumerate(metrics):
        top, bottom = axes[0, col], axes[1, col]

        def draw(ax, s, y, color):
            mean, (l, h) = s[key], s[f"{key}_ci95"]
            if show_folds:
                folds = [f[key] for f in s["per_fold"]]
                ax.scatter(folds, [y] * len(folds), color=color, alpha=0.4, s=14, zorder=2)
            ax.errorbar(mean, y, xerr=[[mean - l], [h - mean]], fmt="D", color=color, markersize=6,
                        capsize=2, zorder=3)

        for s, color in zip(big, big_colors):
            draw(top, s, s["inputs"], color)
        # Small budgets: points share 13 or 40 inputs, so offset them vertically within each budget.
        for budget_inputs in (13, 40):
            group = [s for s in small if s["inputs"] == budget_inputs
                     and not (sel_of(s) == offscale_sel and budget_inputs != 13)]  # random only at 13
            offsets = np.linspace(-1, 1, len(group)) * 5 if len(group) > 1 else [0]
            for s, off in zip(group, offsets):
                if sel_of(s) == offscale_sel:
                    edge_marker(bottom, budget_inputs + off - 3, s[key], sel_colors[offscale_sel], "left",
                                f"Random {fmt(s[key])}")
                else:
                    draw(bottom, s, budget_inputs + off, sel_colors[sel_of(s)])
        edge_marker(top, 715, teacher[key], apc.charcoal, "right",
                    f"EVEE covariance probe {fmt(teacher[key])}")
        if paired:
            for ax in (top, bottom):
                ax.axvline(0, color=apc.charcoal, linestyle="--", linewidth=1, zorder=1)
            bottom.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        top.set_ylim(300, 730)
        bottom.set_ylim(0, 52)
        bottom.set_yticks([13, 40], ["13\n(display,\nmean 6.5 heads)", "40\n(10 + 10 heads)"])
        top.spines["bottom"].set_visible(False)
        top.tick_params(axis="x", bottom=False)
        bottom.set_xlabel(xlabel)
        for ax in (top, bottom):
            apc.mpl.style_plot(ax, monospaced_axes="x")
        if col == 1:
            top.tick_params(axis="y", labelleft=False)
            bottom.tick_params(axis="y", labelleft=False)
        # Break marks on the y axis.
        kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=10, linestyle="none", color="k", mec="k", mew=1,
                  clip_on=False)
        top.plot([0], [0], transform=top.transAxes, **kw)
        bottom.plot([0], [1], transform=bottom.transAxes, **kw)
    axes[0, 0].set_ylabel("Number of inputs")
    axes[1, 0].set_ylabel("Number of inputs\n(broken axis, zoomed)")

    # Leader-line labels for the large input sets, right of the AUROC panel.
    ys = [s["inputs"] for s in big]
    gap = 26
    anchors = []
    for y in ys:
        anchors.append(max(y, anchors[-1] + gap) if anchors else y)
    shift = max(0, anchors[-1] - 695)
    anchors = [a - shift for a in anchors]
    for i in range(len(anchors) - 2, -1, -1):
        anchors[i] = min(anchors[i], anchors[i + 1] - gap)
    for s, color, y, a in zip(big, big_colors, ys, anchors):
        axes[0, 1].annotate(f"{short[s['label']]} ({s['inputs']})", xy=(1.0, y),
                            xycoords=("axes fraction", "data"), xytext=(1.08, a),
                            textcoords=("axes fraction", "data"), va="center", ha="left", color=color,
                            annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=2, shrinkB=2,
                                            relpos=(0, 0.5)))
    legend_names = sel_names[::-1]  # top-down, matching the points
    handles = [plt.Line2D([], [], marker="D", color=sel_colors[n], linestyle="none", markersize=6)
               for n in legend_names]
    axes[1, 1].legend(handles, [display_names[n] for n in legend_names], title="Heads selected by",
                      loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, alignment="left")
    fig.suptitle("Gain over EVEE's display student (mean 6.5 heads), placed by number of inputs" if paired
                 else "Full students and keep-and-retrain students, placed by number of inputs")
    out = out or runs / "main" / "figures" / ("figure_vocabulary_scaled_selectors" + ("_paired" if paired else ""))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white", transparent=False, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("summarize", "summarize_low", "plot", "plot_refs", "plot_refs_all", "plot_scaled", "plot_scaled_low",
                                           "plot_scaled_selectors", "plot_scaled_selectors_paired"))
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path,
                        help="output path stem for plot steps; output directory for summarize_low")
    args = parser.parse_args()
    if args.step == "summarize":
        summarize(args.runs)
    elif args.step == "summarize_low":
        summarize_low(args.runs, args.out)
    else:
        if args.step in ("plot", "plot_refs"):
            plot(args.runs, args.out, refs=args.step == "plot_refs")
        elif args.step == "plot_refs_all":  # all-missense R², as in the keep-and-retrain figures
            plot(args.runs, args.out, refs=True, r2_key="r2_all")
        elif args.step.startswith("plot_scaled_selectors"):
            plot_scaled_selectors(args.runs, args.out, paired=args.step.endswith("_paired"))
        else:
            plot_scaled(args.runs, args.out, low_budget=args.step == "plot_scaled_low")


if __name__ == "__main__":
    main()
