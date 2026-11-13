"""Re-render the Oct 28 keep-and-retrain figures with relabelled rows and restyled markers.
Random is drawn as an off-scale marker at the left edge so it does not stretch the x-axis.

    PYTHONPATH=src .venv/bin/python scripts/oct28_figs.py
    PYTHONPATH=src .venv/bin/python scripts/oct28_figs.py --summary runs/main/summary/lgbm_figure_summary.json \\
        --out runs/main/figures_pub/figures_pub_lgbm --student LightGBM \
        --tests runs/main/summary/conservative_tests_lgbm.json   # combined figures only

"n.s." labels use the fold-level paired t-test, Holm-corrected (p_fold_t_holm from scripts/conservative_tests.py);
random, which is outside the Holm family, keeps the fold-level t-test p. Error bars stay the gene-bootstrap 95% CI.

Reads runs/main/summary/summary.json and writes runs/main/figures_pub/ (display count, with and
without random, and paired differences). Patches figures.py in memory; figures.py itself is unchanged.
"""
import inspect, json, re
from pathlib import Path
import matplotlib.pyplot as plt
import arcadia_pycolor as apc
import glassbox_roar.figures as F

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--summary", type=Path, default=Path("runs/main/summary/summary.json"))
parser.add_argument("--out", type=Path, default=Path("runs/main/figures_pub"))
parser.add_argument("--student", help="name of the retrained model, added to titles; also skips the single figures")
parser.add_argument("--tests", type=Path, default=Path("runs/main/summary/conservative_tests.json"))
parser.add_argument("--scale", type=float, default=1.3,
                    help="width of the 2-panel figures as a multiple of the Arcadia full_wide panel (1.0 = 1000 px)")
parser.add_argument("--diffs-height", type=float, default=1.55, help="height of the diffs figures as a multiple of the full_wide panel height (at --scale 1.3)")
parser.add_argument("--no-titles", action="store_true", help="drop the figure titles (suptitles); panel titles stay")
args = parser.parse_args()
if args.no_titles:
    import matplotlib.figure
    matplotlib.figure.FigureBase.suptitle = lambda self, *a, **k: None
OUT = args.out; OUT.mkdir(parents=True, exist_ok=True)
summary = json.load(open(args.summary))
for t in json.load(open(args.tests)):  # significance labels: fold-level t-test, Holm-corrected
    entry = summary["arms"][t["arm"]][f"{t['metric']}_minus_{t['ref']}"]
    entry["p_normal"], entry["p"] = entry["p"], t.get("p_fold_t_holm", t["p_fold_t"])

def restyle(fn, drop_random=False, plt_override=None, ref_arrows=False):
    src = inspect.getsource(fn)
    if ref_arrows:  # budget figure: the reference values as off-scale arrows at the right edge, not dashed lines
        block = ('        ax.axvline(arms["full"][metric], color=apc.charcoal, linestyle="--", linewidth=1)\n'
                 '        ax.text(arms["full"][metric], -0.6, "all 184 heads ", ha="right", va="bottom")\n'
                 '        if metric == "auroc":\n'
                 '            ax.axvline(arms["evee_score"]["auroc"], color=apc.charcoal, linestyle="--", linewidth=1)\n'
                 '            ax.text(arms["evee_score"]["auroc"], -0.6, " EVEE score", ha="left", va="bottom")\n')
        assert block in src
        src = src.replace(block,
            '        refs = [("all 184 heads", arms["full"][metric])]\n'
            '        if metric == "auroc": refs.append(("EVEE score", arms["evee_score"]["auroc"]))\n'
            '        for j, (label, value) in enumerate(refs): offscale_right(ax, -0.95 - 0.45 * j, value, label, apc.charcoal)\n'
            '        ax.margins(x=0.1)\n')
        assert src.count("ax.set_ylim(len(names) - 0.5, -0.9)") == 1
        src = src.replace("ax.set_ylim(len(names) - 0.5, -0.9)", "ax.set_ylim(len(names) - 0.5, -1.7)")
    else:  # budget figure: the EVEE score reference line is near the right edge, so label it on the left of the line
        old_label = '            ax.text(arms["evee_score"]["auroc"], -0.6, " EVEE score", ha="left", va="bottom")\n'
        src = src.replace(old_label, '            ax.text(arms["evee_score"]["auroc"], -0.6, "EVEE score ", ha="right", va="bottom")\n')
    src, n = re.subn(r'ax\.scatter\(folds, \[i\] \* len\(folds\), color=color, alpha=[\d.]+, s=20, zorder=2\)',
                     'ax.scatter(folds, [i + 0.22] * len(folds), color=color, alpha=0.7, s=18, linewidths=0, zorder=4)', src)
    assert n == 1
    src, n = re.subn(r'markersize=7,\s*capsize=3, zorder=3\)', 'markersize=8, elinewidth=3, capsize=0, zorder=3)', src)
    assert n == 1
    src = src.replace('xytext=(0, 8)', 'xytext=(0, 9)')
    # y tick labels only on the left panel; hide them after style_plot, whose capitalization step
    # rewrites the (shared) tick formatter from the visible labels and would blank the left panel too
    assert src.count('apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")\n') == 1
    src = src.replace('apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")\n',
                      'apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")\n'
                      '        ax.tick_params(axis="y", labelleft=ax is axes[0])\n')
    if "_minus_{ref}" in src:  # paired figure: the zero line is the reference arm, so draw it in its color
        assert src.count("ax.axvline(0, color=apc.charcoal, linewidth=1)") == 1
        src = src.replace("ax.axvline(0, color=apc.charcoal, linewidth=1)",
            "zero_line(ax, f'{ref_label}\\n{arms[ref][metric]:.3f}', len(names) - 0.5, -0.4)")
        assert src.count("ax.axvspan(-noise, noise, color=apc.gray, alpha=0.5, linewidth=0, zorder=0)") == 1
        src = src.replace("ax.axvspan(-noise, noise, color=apc.gray, alpha=0.5, linewidth=0, zorder=0)",
                          "ax.fill_betweenx([len(names) - 0.5, -0.4], -noise, noise, color=apc.gray, alpha=0.5, linewidth=0, zorder=0)")
        assert src.count("ax.set_ylim(len(names) - 0.5, -0.7)") == 1
        src = src.replace("ax.set_ylim(len(names) - 0.5, -0.7)", "ax.set_ylim(len(names) - 0.5, -1.4)")
    if "arms[arm]\n" in src:  # budget figure: no CIs (rows are paired; compare in the paired figure)
        assert src.count("xerr=[[mean - lo], [hi - mean]], ") == 1
        src = src.replace("xerr=[[mean - lo], [hi - mean]], ", "")
        # draw Random as an off-scale marker at the left edge
        src = src.replace("            entry = arms[arm]\n",
            "            entry = arms[arm]\n"
            "            if arm.startswith('random'):\n"
            "                off = (i, entry[metric], entry[f'{metric}_ci95'], color)\n"
            "                continue\n", 1)
        src = src.replace("        ax.set_yticks(range(len(names))",
            "        if 'random' in names: offscale(ax, *off)\n"
            "        ax.set_yticks(range(len(names))", 1)
    if drop_random:
        for old, new in [('[ref.split("_")[0], "random"]', '[ref.split("_")[0]]'), ('[ref, f"random_{budget}"]', '[ref]')]:
            assert old in src; src = src.replace(old, new)
    ns = dict(F.__dict__, offscale=offscale, offscale_right=offscale_right, zero_line=zero_line)
    if plt_override is not None: ns["plt"] = plt_override
    exec(src, ns); return ns[fn.__name__]

def tidy(axes):
    axes[0].set_ylabel("Heads selected by")
    for ax in axes:
        ax.set_xlabel(ax.get_xlabel().replace(" (minus", "\n(minus"))
        for t in ax.get_yticklabels(): t.set_linespacing(1.0)

def offscale(ax, i, mean, ci, color):
    """Random is far below the selectors; show it as a left-pointing marker so it does not set the x scale."""
    from matplotlib.transforms import blended_transform_factory
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot(0.012, i, marker="<", markersize=9, color=color, transform=trans, clip_on=False, zorder=3)
    ax.annotate(f"{mean:.3f}", (0.012, i), xycoords=trans, xytext=(9, 0),
                textcoords="offset points", ha="left", va="center")

def offscale_right(ax, y, value, label, color):
    """A reference value beyond the right edge: label and value, then a right-pointing marker on the edge."""
    from matplotlib.transforms import blended_transform_factory
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot(0.988, y, marker=">", markersize=9, color=color or apc.charcoal, transform=trans, clip_on=False, zorder=3)
    ax.annotate(label if color is None else f"{label} {value:.3f}", (0.988, y), xycoords=trans, xytext=(-9, 0),
                textcoords="offset points", ha="right", va="center")

def zero_line(ax, text, y_bottom, y_top):
    """The reference arm as a short red line at zero, from the bottom of the rows to just above the top row,
    with its name and absolute value centered above it; the x-axis is widened if the label needs the room."""
    ax.plot([0, 0], [y_bottom, y_top], color=apc.dragon, linewidth=1.5, zorder=1, clip_on=False)
    t = ax.annotate(text, (0, y_top), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    color=apc.dragon, linespacing=1.1)
    ax.figure.canvas.draw()
    bbox = t.get_window_extent().transformed(ax.transData.inverted())
    lo, hi = ax.get_xlim()
    if bbox.x0 < lo: ax.set_xlim(bbox.x0 - 0.08 * (hi - lo), hi)

def clear_right(ax, pad_px=8):
    """Extend the x-axis to the right until the zero-line label (in dragon) no longer overlaps the
    right-edge reference labels (in charcoal/black), which stay anchored to the axis edge."""
    for _ in range(20):
        ax.figure.canvas.draw()
        red = [t for t in ax.texts if t.get_color() == apc.dragon]
        refs = [t for t in ax.texts if t.get_ha() == "right" and t.get_text() and t not in red]
        boxes = [t.get_window_extent() for t in red]
        hit = any(b.x1 + pad_px > r.get_window_extent().x0 and b.y1 > r.get_window_extent().y0
                  and b.y0 < r.get_window_extent().y1 for b in boxes for r in refs)
        if not hit: return
        lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + 0.05 * (hi - lo))

def hook(path, size, filetypes, **k):
    fig = plt.gcf(); tidy(fig.axes)
    w, h = fig.get_size_inches(); fig.set_size_inches(w * args.scale, h * 1.4 * args.scale / 1.3)
    if str(path).endswith("leakage_control"):  # 2x2: taller, y title on both rows, labels as in the budget figures
        from matplotlib.ticker import MaxNLocator
        fig.set_size_inches(w * args.scale, h * 2.6 * args.scale / 1.3)
        for i, ax in enumerate(fig.axes):
            ax.set_ylabel("Heads selected by" if i % 2 == 0 else "")
            metric, ref = ax.get_xlabel().removeprefix("change in ").split(" vs ", 1)[1:] and \
                ax.get_xlabel().removeprefix("change in ").rsplit(" vs ", 1)
            ax.set_xlabel(f"Change in {metric}\n(minus {ref})")
            ax.xaxis.set_major_locator(MaxNLocator(6))
    for ext in filetypes: fig.savefig(f"{path}.{ext}", dpi=300 if ext == "png" else None, **k)

F.LABELS.update(treeshap="TreeSHAP\n(EVEE score)", glassbox="Gradient * input\n(EVEE score)",
                clinvar="Gradient * input\n(ClinVar)", missense="Gradient * input\n(missense)",
                evee="EVEE's\ndisplayed heads", random="Random")
t, r, _ = F.BUDGETS["matched"]; F.BUDGETS["matched"] = (t, r, "EVEE's displayed heads")
F.LABELS["delta"] = "EVEE's\n|Δ| ranking"
t, r, _ = F.BUDGETS["fixed"]; F.BUDGETS["fixed"] = (t, r, "EVEE's |Δ| ranking")
apc.mpl.save_figure = hook
apc.mpl.setup()

# Selector colors as in the budget figures; the condition is shown by marker fill and shape instead.
SEL_COLORS = {"treeshap": apc.aegean, "glassbox": apc.amber, "clinvar": apc.rose, "missense": apc.lime,
              "evee": apc.dragon, "delta": apc.dragon, "random": apc.charcoal}

def _key(condition_markers):
    from matplotlib.lines import Line2D
    return [Line2D([], [], linestyle="none", color=apc.charcoal, label=label, **kw)
            for label, kw in condition_markers]

def leakage_figure(summary, out, apc):
    """Raw (filled) and leakage-adjusted (open) gains over EVEE's ranking, colored by selector."""
    arms = summary["arms"]
    order = list(reversed(F.SELECTORS))  # TreeSHAP on top, as in the budget figures
    fig, axes = plt.subplots(2, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                             layout="constrained")
    for col, (budget, (title, ref, ref_label)) in enumerate(F.BUDGETS.items()):
        for row, metric in enumerate(("r2", "auroc")):
            ax = axes[row, col]
            for i, name in enumerate(order):
                entry, color = arms[f"{name}_{budget}"], SEL_COLORS[name]
                for offset, key, face in ((-0.15, f"{metric}_minus_{ref}", color),
                                          (0.15, f"{metric}_leakage_adjusted", "white")):
                    mean, err = F._interval(entry[key])
                    ax.errorbar(mean, i + offset, xerr=err, fmt="o", color=color, markerfacecolor=face,
                                markeredgewidth=1.6, markersize=7, elinewidth=2, capsize=0, zorder=3)
            ax.axvline(0, color=apc.charcoal, linewidth=1)
            ax.set_yticks(range(len(order)), [F.LABELS[s] for s in order])
            ax.set_ylim(len(order) - 0.5, -0.5)
            metric_label = "R² vs EVEE score" if metric == "r2" else "ClinVar AUROC"
            ax.set_xlabel(f"change in {metric_label} vs {ref_label}")
            if row == 0:
                ax.set_title(title)
            ax.tick_params(axis="y", labelleft=True)
            apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.legend(handles=_key([("raw gain", dict(marker="o", markersize=7)),
                             ("leakage-adjusted gain", dict(marker="o", markersize=7, markerfacecolor="white",
                                                            markeredgewidth=1.6))]),
               loc="outside upper center", ncol=2)
    apc.mpl.save_figure(str(out / "leakage_control"), size="full_wide", filetypes=["pdf", "svg", "png"],
                        facecolor="white", transparent=False)
    plt.close(fig)

def valueswap_figure(summary, out, apc):
    """Per selector: true values (filled), values swapped (open), mask-only (diamond); colored by selector."""
    arms, swap = summary["arms"], summary["valueswap"]
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharex=True,
                             layout="constrained")
    for ax, (budget, (title, ref, _)) in zip(axes, F.BUDGETS.items()):
        names = list(reversed(F.SELECTORS)) + [ref.split("_")[0]]
        arm_names = [f"{s}_{budget}" for s in reversed(F.SELECTORS)] + [ref]
        for i, (name, arm) in enumerate(zip(names, arm_names)):
            color = SEL_COLORS[name]
            true, swapped = arms[arm]["r2"], swap[arm]["r2"]
            mask_only = arms.get(f"maskonly_{arm}", {}).get("r2")
            ax.plot([swapped, true], [i, i], color=color, alpha=0.35, linewidth=2, zorder=1)
            ax.scatter(true, i, color=color, s=55, zorder=3)
            ax.scatter(swapped, i, facecolor="white", edgecolor=color, linewidth=1.6, s=55, zorder=3)
            if mask_only is not None:
                ax.scatter(mask_only, i, color=color, marker="D", s=40, zorder=3)
        ax.axvline(0, color=apc.charcoal, linewidth=1)
        ax.set_yticks(range(len(names)), [F.LABELS[n] for n in names])
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlabel("R² vs EVEE score")
        ax.set_title(title)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    fig.legend(handles=_key([("true values", dict(marker="o", markersize=8)),
                             ("values swapped", dict(marker="o", markersize=8, markerfacecolor="white",
                                                     markeredgewidth=1.6)),
                             ("mask-only (no values)", dict(marker="D", markersize=6))]),
               loc="outside upper center", ncol=3)
    apc.mpl.save_figure(str(out / "value_swap"), size="full_wide", filetypes=["pdf", "svg", "png"],
                        facecolor="white", transparent=False)
    plt.close(fig)

leakage_figure(summary, OUT, apc)
valueswap_figure(summary, OUT, apc)
if not args.student:
    restyle(F.budget_figure)(summary, OUT, apc, "matched")
    for e in ("pdf", "png", "svg"):
        (OUT / f"figure_budget_display.{e}").rename(OUT / f"figure_budget_display_random.{e}")
    restyle(F.budget_figure, drop_random=True)(summary, OUT, apc, "matched")
    restyle(F.paired_figure)(summary, OUT, apc, "matched")

# 2x2 per budget: budget figure with random (top) over the paired differences (bottom), panels A-D
from matplotlib.ticker import MaxNLocator

class Panel:
    """Stands in for pyplot inside a figure function so it draws into one subfigure."""
    def __init__(self, sub): self.sub = sub
    def subplots(self, *a, **k): return self.sub, self.sub.subplots(1, 2, sharey=True)
    def close(self, *a): pass

def equalize(fig, axes):
    """Let constrained layout place the panels, then give every panel the same width and height
    (the common box per column and per row), so the four axes are the same size."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    boxes = [ax.get_position() for ax in axes]
    width = min(b.width for b in boxes); height = min(b.height for b in boxes)
    lefts = {0: max(boxes[0].x0, boxes[2].x0), 1: max(boxes[1].x0, boxes[3].x0)}
    for k, (ax, b) in enumerate(zip(axes, boxes)):
        ax.set_position([lefts[k % 2], b.y1 - height, width, height])

def combined(budget, name):
    w, h = apc.mpl.get_figure_dimensions("full_wide")
    fig = plt.figure(figsize=(w * 1.3, h * 1.4 * 2), layout="constrained")
    subfigs = fig.subfigures(2, 1, height_ratios=[1, 1], hspace=0.04)
    for sub, fn in zip(subfigs, (F.budget_figure, F.paired_figure)):
        restyle(fn, plt_override=Panel(sub), ref_arrows=fn is F.budget_figure)(summary, OUT, apc, budget)
        tidy(sub.axes)
    for ax in subfigs[1].axes: ax.xaxis.set_major_locator(MaxNLocator(5))
    for ax in subfigs[0].axes: ax.xaxis.set_major_locator(MaxNLocator(7))
    for ax, letter in zip([a for sub in subfigs for a in sub.axes], "ABCD"):
        ax.set_title(letter, loc="left", fontweight="bold", x=-0.02)
    equalize(fig, [a for sub in subfigs for a in sub.axes])
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, facecolor="white", transparent=False)
    plt.close(fig)

apc.mpl.save_figure = lambda *a, **k: None
if args.student:
    for b, (t, r, l) in F.BUDGETS.items(): F.BUDGETS[b] = (f"{t}, {args.student} students", r, l)
combined("matched", "figure_budget_display_combined")
combined("fixed", "figure_budget_twenty_combined")

# Differences-only version of the combined figure: the paired row alone, each mean labelled with its absolute value
# above the difference; Random as a row (off-scale left), all heads and (AUROC) the EVEE score as off-scale right arrows.
def diffs_figure(budget, out_name):
    arms, per_fold = summary["arms"], summary["per_fold"]
    title, ref, ref_label = F.BUDGETS[budget]
    names = list(reversed(F.SELECTORS)) + ["random"]
    arm_names = [f"{s}_{budget}" for s in names]
    noise = max(abs(r["r2"] - r["r2_replicate_1"]) for r in summary["replicate_2"].values())
    w, h = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(1, 2, figsize=(w * args.scale, h * args.diffs_height * args.scale / 1.3), sharey=True,
                             layout="constrained")
    for ax, metric, xlabel in zip(axes, ("r2", "auroc"), ("Change in R² vs EVEE score", "Change in ClinVar AUROC")):
        for i, (name, arm) in enumerate(zip(names, arm_names)):
            color, entry = SEL_COLORS[name], arms[arm][f"{metric}_minus_{ref}"]
            mean, (lo, hi) = entry["mean"], entry["ci95"]
            label = f"{mean:+.3f}" + (" n.s." if entry["p"] >= 0.05 else "")
            if name == "random":  # far below the scale: left-pointing marker with absolute value and difference
                offscale(ax, i, arms[arm][metric], None, color)
                ax.annotate(f"({label})", (0.012, i), xycoords=ax.get_yaxis_transform(), xytext=(9, -11),
                            textcoords="offset points", ha="left", va="center", color=apc.charcoal)
                for t in ax.texts:
                    if t.get_text() == f"{arms[arm][metric]:.3f}": t.set_position((9, 2))
                continue
            folds = [per_fold[f][arm][metric] - per_fold[f][ref][metric] for f in per_fold]
            ax.scatter(folds, [i + 0.22] * len(folds), color=color, alpha=0.7, s=18, linewidths=0, zorder=4)
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="D", color=color, markersize=8,
                        elinewidth=3, capsize=0, zorder=3)
            ax.annotate(label, (mean, i), xytext=(0, 9), textcoords="offset points", ha="center", color=apc.charcoal)
            ax.annotate(f"{arms[arm][metric]:.3f}", (mean, i), xytext=(0, 22), textcoords="offset points", ha="center")
        refs = [("all 184 heads", "full")]
        if metric == "auroc": refs.append(("EVEE score", "evee_score"))
        for j, (label, arm) in enumerate(refs):
            value = arms[arm][metric]
            offscale_right(ax, -0.95 - 0.45 * j, value, f"{label} {value:.3f} ({value - arms[ref][metric]:+.3f})", None)
        if metric == "r2":
            ax.fill_betweenx([len(names) - 0.5, -0.5], -noise, noise, color=apc.gray, alpha=0.5, linewidth=0, zorder=0)
        ax.set_yticks(range(len(names)), [F.LABELS[n] for n in names])
        ax.set_ylim(len(names) - 0.5, -1.7)
        ax.margins(x=0.1)
        lo_x, hi_x = ax.get_xlim(); ax.set_xlim(lo_x - 0.12 * (hi_x - lo_x), hi_x)  # room for the Random label
        zero_line(ax, f"{ref_label}\n{arms[ref][metric]:.3f}", len(names) - 0.5, -0.5)
        clear_right(ax)
        ax.set_xlabel(f"{xlabel}\n(minus {ref_label})")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="y", labelleft=True)  # style_plot capitalizes from the visible labels (shared formatter)
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
        ax.tick_params(axis="y", labelleft=ax is axes[0])
    tidy(axes)
    fig.suptitle(f"Differences from {ref_label} at {title}")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{out_name}.{ext}", dpi=300 if ext == "png" else None, facecolor="white", transparent=False)
    plt.close(fig)

diffs_figure("matched", "figure_budget_display_diffs")
diffs_figure("fixed", "figure_budget_twenty_diffs")
