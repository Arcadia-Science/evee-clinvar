"""Two minimal fold-1 figures: occlusion agreement and the set-operation (intersection / union) pilot.

    PYTHONPATH=src .venv/bin/python scripts/pilot_figures.py --run runs/pilot_setops --out runs/pilot_setops/figures

figure_occlusion:  A. overlap beyond chance between occlusion and each ranking (of 20 heads);
                   B. the TreeSHAP excess by EVEE score bin.
figure_setops:     R² vs EVEE of fixed-budget students trained on each head list, mean heads per variant under the
                   label, with the all-heads and display students as reference lines.
"""
import argparse
import json
from pathlib import Path

import arcadia_pycolor as apc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, default=Path("runs/pilot_setops"))
parser.add_argument("--out", type=Path, default=None)
parser.add_argument("--no-titles", action="store_true", help="panel letters only, no titles or footnote")
parser.add_argument("--recolor", action="store_true",
                    help="occlusion figure: glass box amber, EVEE dragon, TreeSHAP aegean; EVEE-score bars all aegean")
parser.add_argument("--occlusion-only", action="store_true",
                    help="only figure_occlusion, which needs just <run>/summary/occlusion_fold01.json (e.g. the main run)")
args = parser.parse_args()
out = args.out or args.run / "figures"
out.mkdir(parents=True, exist_ok=True)
apc.mpl.setup()
mono = dict(fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE, family=apc.style_defaults.MONOSPACE_FONT, color=apc.charcoal)


def bars(ax, labels, values, los, his, colors, ylabel):
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, width=0.62)
    ax.errorbar(x, values, yerr=[values - los, his - values], fmt="none", ecolor=apc.charcoal, capsize=3, lw=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")


# ---- occlusion -------------------------------------------------------------------------------------
occ = json.loads((args.run / "summary" / "occlusion_fold01.json").read_text())
pairs = occ["pairs"]
colors = (apc.amber, apc.dragon, apc.aegean) if args.recolor else (apc.aegean, apc.seaweed, apc.rose)
series = [("glassbox_fixed", "Glass box\ngradient × input", colors[0]), ("delta_fixed", "EVEE\n|Δ| ranking", colors[1]),
          ("treeshap_fixed", "LightGBM\nTreeSHAP", colors[2])]
w, h = apc.mpl.get_figure_dimensions("full_wide")
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(w, h * 0.95), layout="constrained", gridspec_kw={"width_ratios": [3, 4]})
vals = np.array([pairs[k]["all"][0]["excess"] for k, _, _ in series])
ci = np.array([pairs[k]["all"][0]["excess_ci"] for k, _, _ in series])
bars(ax_a, [l for _, l, _ in series], vals, ci[:, 0], ci[:, 1], [c for _, _, c in series], "heads shared with occlusion\nbeyond chance (of 20)")
ax_a.set_title("A" if args.no_titles else "A. Occlusion vs each ranking", loc="left", fontweight="bold" if args.no_titles else None)
ax_a.axhline(0, color=apc.charcoal, lw=0.8)
for i, (k, _, _) in enumerate(series):
    ax_a.text(i, ci[i, 1] + 0.15, f'{pairs[k]["all"][0]["overlap"]:.1f} shared', ha="center", va="bottom", **mono)
ax_a.set_ylim(0, ci[:, 1].max() + 1.2)
ts = pairs["treeshap_fixed"]["evee"]
vals = np.array([e["excess"] for e in ts]); ci = np.array([e["excess_ci"] for e in ts])
bars(ax_b, [e["level"] for e in ts], vals, ci[:, 0], ci[:, 1], apc.aegean if args.recolor else apc.rose, "TreeSHAP heads shared with occlusion\nbeyond chance (of 20)")
ax_b.set_xlabel("EVEE score")
ax_b.set_title("B" if args.no_titles else "B. Cross-model agreement rises with EVEE score", loc="left",
               fontweight="bold" if args.no_titles else None)
ax_b.set_ylim(0, ci[:, 1].max() + 0.3)
if not args.no_titles: fig.supxlabel(f'fold 1, {occ["n"]:,} held-out missense variants; chance pairs each variant with a random other variant '
         "in the same stratum; 95% gene-bootstrap CIs", x=0.0, ha="left", fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE, color=apc.charcoal)
apc.mpl.save_figure(str(out / "figure_occlusion"), size="full_wide", filetypes=["png", "svg", "pdf"], facecolor="white", bbox_inches="tight")
plt.close(fig)
if args.occlusion_only:
    print("wrote", out / "figure_occlusion")
    raise SystemExit(0)

# ---- set operations --------------------------------------------------------------------------------
m = json.loads((args.run / "fold_01" / "metrics.json").read_text())["arms"]
units = json.loads((args.run / "summary" / "units_fixed.json").read_text())
arms = [("glassbox_fixed", "Glass box", apc.aegean), ("treeshap_fixed", "TreeSHAP", apc.rose),
        ("merge_fixed", "Merged,\nsame budget", apc.amber), ("union_fixed", "Union", apc.amber),
        ("intersect_fixed", "Intersection", apc.seaweed), ("chance_fixed", "Chance\nintersection", "#a8a8a8")]
w, h = apc.mpl.get_figure_dimensions("float")
fig, ax = plt.subplots(figsize=(w, h * 1.1), layout="constrained")
vals = np.array([m[a]["r2"] for a, _, _ in arms]); ci = np.array([m[a]["r2_ci95"] for a, _, _ in arms])
labels = [f'{l}\n{units[a]:.0f} heads' for a, l, _ in arms]
bars(ax, labels, vals, ci[:, 0], ci[:, 1], [c for _, _, c in arms], "R² vs EVEE score, held-out missense")
for name, label in (("full", "all 184 heads"), ("evee", "EVEE display")):
    ax.axhline(m[name]["r2"], color=apc.charcoal, lw=0.8, ls=(0, (3, 3)))
    ax.text(len(arms) - 0.5, m[name]["r2"] + 0.004, label, ha="right", va="bottom", **mono)
ax.set_ylim(0.5, m["full"]["r2"] + 0.03)
ax.set_title("Students retrained on each head list, 10 + 10 budget", loc="left")
fig.supxlabel("fold 1; heads = mean selected per missense variant; 95% gene-bootstrap CIs\nchance intersection pairs each variant's glass box list with a random variant's TreeSHAP list", x=0.0, ha="left", fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE, color=apc.charcoal)
apc.mpl.save_figure(str(out / "figure_setops"), size="float", filetypes=["png", "svg", "pdf"], facecolor="white", bbox_inches="tight")
print("wrote", out)
