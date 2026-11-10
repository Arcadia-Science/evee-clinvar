"""Occlusion agreement figure: how well each per-variant head ranking matches occlusion on the glass box.

    PYTHONPATH=src .venv/bin/python scripts/occlusion_figure.py \
        ../evee-features-184-ref-roar/outputs/summary/occlusion_glassbox_all.json runs/main/figures_nov9

Reads the output of evee-features-184-ref-roar/occlusion_glassbox.py --all (every held-out missense variant,
all five folds): each head is reset to the masking baseline on the full glass box and heads are ranked by
|change in logit|, 10 regional + 10 site. Bars are the overlap with each other ranking (out of 20) beyond
chance (each variant paired with a random other variant in the same stratum), with 95% gene-bootstrap CIs.
Same layout as explanation_consensus_gb_lgbm (glassbox_roar.agreement.plot).
"""
import json
import sys
from pathlib import Path

import arcadia_pycolor as apc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
pairs = json.loads(src.read_text())["pairs"]
# glassbox_roar.occlusion output (centred model: exact gradient × input is measured from the masking baseline)
SERIES = [("glassbox_fixed", "Glass box exact gradient × input", apc.aegean),
          ("delta_fixed", "EVEE |Δ| ranking", apc.seaweed),
          ("treeshap_fixed", "LightGBM TreeSHAP", apc.rose)]
if "grad_x_baseline" in pairs:  # legacy evee-features-184-ref-roar output (uncentred model, two baselines)
    SERIES = [("grad_x_baseline", "Glass box gradient × (input − baseline)", apc.aegean),
              ("exact", "Glass box exact gradient × input", apc.amber),
              ("evee_delta", "EVEE |Δ| ranking", apc.seaweed),
              ("treeshap", "LightGBM TreeSHAP", apc.rose)]

apc.mpl.setup()
w, h = apc.mpl.get_figure_dimensions("full_wide")
fig, axes = plt.subplots(1, 2, figsize=(w, h * 1.15), sharey=True, layout="constrained",
                         gridspec_kw={"width_ratios": [5, 3]})
width = 0.2
for ax, stratum, xlabel in ((axes[0], "evee", "EVEE score"), (axes[1], "group", "ClinVar classification")):
    levels = [e["level"] for e in pairs[SERIES[0][0]][stratum]]
    x = np.arange(len(levels))
    for j, (key, label, color) in enumerate(SERIES):
        entries = pairs[key][stratum]
        v = np.array([e["excess"] for e in entries])
        lo, hi = np.array([e["excess_ci"] for e in entries]).T
        pos = x + (j - 1.5) * width
        ax.bar(pos, v, width=width * 0.95, color=color, label=label if stratum == "evee" else None)
        ax.errorbar(pos, v, yerr=[v - lo, hi - v], fmt="none", ecolor=apc.charcoal, capsize=2, linewidth=1)
    ns = [e["n"] for e in pairs[SERIES[0][0]][stratum]]
    ax.set_xticks(x, [f"{lv}\nn = {n:,}" for lv, n in zip(levels, ns)])
    ax.set_xlabel(xlabel)
    ax.axhline(0, color=apc.charcoal, linewidth=1)
    if stratum == "evee":
        ax.set_ylabel("Top-20 overlap with occlusion\nbeyond chance (heads)")
    apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
fig.legend(loc="outside upper center", ncols=2, frameon=False)
apc.mpl.save_figure(str(out / "occlusion_consensus"), size="full_wide", filetypes=["png", "svg", "pdf"],
                    facecolor="white", transparent=False)
plt.close(fig)
print(out / "occlusion_consensus.png")
