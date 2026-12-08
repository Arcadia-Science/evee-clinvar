#!/usr/bin/env python3
"""Plot seed-1 vs seed-2 V209 selector agreement against EVEE score, split by ClinVar label."""
import sys
import numpy as np, matplotlib.pyplot as plt
import arcadia_pycolor as apc
apc.mpl.setup()
d = np.load(sys.argv[1]); outstem = sys.argv[2]
budget = sys.argv[3] if len(sys.argv) > 3 else "fixed"
J, s, y = d[f"jaccard_{budget}"], d["evee_score"], d["label"]
keep = ~np.isnan(J)  # matched budget: EVEE displays no heads, nothing to compare
bins = np.linspace(0, 1, 11); mid = (bins[:-1] + bins[1:]) / 2
groups = [("benign / likely benign", y == 0, apc.aegean), ("pathogenic / likely pathogenic", y == 1, apc.rose),
          ("unlabeled", y == -1, apc.charcoal)]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [2.2, 1]})
rng = np.random.default_rng(0)
for name, m, c in groups:
    ok = m & ~np.isnan(J); k = np.digitize(s[ok], bins[1:-1]); jj = J[ok]
    mu, lo, hi, xs = [], [], [], []
    for i in range(10):
        v = jj[k == i]
        if len(v) < 50: continue
        bs = [rng.choice(v, len(v)).mean() for _ in range(200)]
        xs.append(mid[i]); mu.append(v.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
    a.plot(xs, mu, "-o", color=c, label=f"{name} (n = {ok.sum():,})", ms=4)
    a.fill_between(xs, lo, hi, color=c, alpha=0.2, lw=0)
a.set_xlabel("EVEE pathogenicity score"); a.set_ylabel("selected-head agreement (Jaccard)")
a.axhline(10/174, color=apc.gray, ls="--", lw=1); a.text(0.99, 10/174 + 0.02, "chance (10 of 92 per view)", ha="right", fontsize=8, color=apc.charcoal)
a.set_xlim(0, 1); a.legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0, 0.12))
b.boxplot([J[m & ~np.isnan(J)] for _, m, _ in groups], showfliers=False, widths=0.5,
          patch_artist=True, boxprops=dict(facecolor="none"), medianprops=dict(color=apc.black))
b.set_xticks([1, 2, 3], ["B/LB", "P/LP", "unlabeled"]); b.set_ylabel("Jaccard")
for ax in (a, b): ax.set_ylim(0, 1)
apc.mpl.style_plot(a, monospaced_axes="both"); apc.mpl.style_plot(b, monospaced_axes="y")
title = "10 + 10 heads" if budget == "fixed" else "EVEE-matched budget"
fig.suptitle(f"Glass Box selector, training seed 1 vs 2 (same variant, same held-out fold) ({title})", fontsize=11)
fig.tight_layout(); fig.savefig(outstem + ".png", dpi=200); fig.savefig(outstem + ".pdf")
for name, m, _ in groups:
    print(f"{name}: mean J = {np.nanmean(J[m]):.3f}, median = {np.nanmedian(J[m]):.3f}")
