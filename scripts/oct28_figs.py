"""Re-render the Oct 28 keep-and-retrain figures with relabelled rows and restyled markers.
Random is drawn as an off-scale marker at the left edge so it does not stretch the x-axis.

    PYTHONPATH=src .venv/bin/python scripts/oct28_figs.py
    PYTHONPATH=src .venv/bin/python scripts/oct28_figs.py --summary runs/main/summary/lgbm_figure_summary.json \\
        --out runs/main/figures_oct28_lgbm --student LightGBM   # combined figures only

Reads runs/main/summary/summary.json and writes runs/main/figures_oct28/ (display count, with and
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
parser.add_argument("--out", type=Path, default=Path("runs/main/figures_oct28"))
parser.add_argument("--student", help="name of the retrained model, added to titles; also skips the single figures")
args = parser.parse_args()
OUT = args.out; OUT.mkdir(parents=True, exist_ok=True)
summary = json.load(open(args.summary))

def restyle(fn, drop_random=False, plt_override=None):
    src = inspect.getsource(fn)
    src, n = re.subn(r'ax\.scatter\(folds, \[i\] \* len\(folds\), color=color, alpha=[\d.]+, s=20, zorder=2\)',
                     'ax.scatter(folds, [i + 0.22] * len(folds), color=color, alpha=0.7, s=18, linewidths=0, zorder=4)', src)
    assert n == 1
    src, n = re.subn(r'markersize=7,\s*capsize=3, zorder=3\)', 'markersize=8, elinewidth=3, capsize=0, zorder=3)', src)
    assert n == 1
    src = src.replace('xytext=(0, 8)', 'xytext=(0, 9)')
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
    ns = dict(F.__dict__, offscale=offscale)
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

def hook(path, size, filetypes, **k):
    fig = plt.gcf(); tidy(fig.axes)
    w, h = fig.get_size_inches(); fig.set_size_inches(w * 1.3, h * 1.4)
    if str(path).endswith("leakage_control"):  # 2x2: taller, y title on both rows, labels as in the budget figures
        from matplotlib.ticker import MaxNLocator
        fig.set_size_inches(w * 1.3, h * 2.6)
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

F.leakage_figure(summary, OUT, apc)
F.valueswap_figure(summary, OUT, apc)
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

def combined(budget, name):
    w, h = apc.mpl.get_figure_dimensions("full_wide")
    fig = plt.figure(figsize=(w * 1.3, h * 1.4 * 2), layout="constrained")
    subfigs = fig.subfigures(2, 1, height_ratios=[1, 1], hspace=0.04)
    for sub, fn in zip(subfigs, (F.budget_figure, F.paired_figure)):
        restyle(fn, plt_override=Panel(sub))(summary, OUT, apc, budget)
        tidy(sub.axes)
    for ax in subfigs[1].axes: ax.xaxis.set_major_locator(MaxNLocator(5))
    for ax in subfigs[0].axes: ax.xaxis.set_major_locator(MaxNLocator(7))
    for ax, letter in zip([a for sub in subfigs for a in sub.axes], "ABCD"):
        ax.set_title(letter, loc="left", fontweight="bold", x=-0.02)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, facecolor="white", transparent=False)
    plt.close(fig)

apc.mpl.save_figure = lambda *a, **k: None
if args.student:
    for b, (t, r, l) in F.BUDGETS.items(): F.BUDGETS[b] = (f"{t}, {args.student} students", r, l)
combined("matched", "figure_budget_display_combined")
combined("fixed", "figure_budget_twenty_combined")
