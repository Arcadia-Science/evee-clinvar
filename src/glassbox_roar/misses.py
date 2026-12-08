"""Missed-mechanism analysis: variants the EVEE-display student misses, by protein family and gene.

    python -m glassbox_roar.misses data runs/main --cutoff 0.1   # needs pandas (reads the cohort)
    python -m glassbox_roar.misses plot runs/main --cutoff 0.1   # needs matplotlib and arcadia-pycolor

Cohorts (held-out missense, pooled over folds):
  clinvar : ClinVar pathogenic / likely pathogenic
  evee_vus: no pathogenic/benign label and EVEE score >= 1 - cutoff
  clinvar_evee_hi: ClinVar pathogenic / likely pathogenic that EVEE scores >= 1 - cutoff
  benign_false_alarm: ClinVar benign / likely benign that EVEE scores <= cutoff
  evee_miss: ClinVar pathogenic / likely pathogenic; miss = EVEE's own score < cutoff (no recovery)
Miss = display student < cutoff; recovered = miss and the TreeSHAP-selected student (same budget) >= 0.5.
For benign_false_alarm the error is a false alarm: display student >= 1 - cutoff, recovered if TreeSHAP < 0.5.
The two EVEE-filtered ClinVar cohorts count only errors the display heads add on top of EVEE's own.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

OTHER = "treeshap_matched"
FAMILIES = [  # (family, regex on gene symbol); first match wins, unmatched -> "Other"
    ("Collagen", r"^COL\d"),
    ("Actin", r"^ACT[ABCG]\d?$|^ACTA\d"),
    ("Tubulin", r"^TUB[AB]"),
    ("Keratin", r"^KRT\d"),
    ("Histone", r"^H[1234]C\d|^H2[AB]C\d|^H3-|^H1-"),
    ("Cadherin / protocadherin", r"^PCDH|^CDH\d"),
]
FEATURE_NAMES = "evee-features-184/outputs/prepared/feature_names.json"
HEAD_INFO = "evee-features-184-ref-roar/outputs/rescue/heads.json"


def _data_file(config: dict, key: str, default: str) -> Path:
    """`data.<key>` from the config if set (absolute or relative to data_root), else the legacy default."""
    path = Path(config["data"].get(key, default))
    return path if path.is_absolute() else Path(config["data_root"]) / path


def family(gene: str) -> str:
    for name, pattern in FAMILIES:
        if re.match(pattern, gene):
            return name
    return "Other"


def data_path(run: Path, cut: float) -> Path:
    return run / "summary" / f"miss_data_c{cut:g}.json"


def compute(run: Path, cut: float) -> dict:
    import pandas as pd
    from .config import load_config

    from .selection import config_display_mask, unpack

    config = load_config(run / "config.resolved.yaml")
    paths, n_units, n_regional = config["data"], config["data"]["n_units"], config["data"]["n_regional"]
    root = Path(config["data_root"])
    cohort = pd.read_parquet(paths["cohort"], columns=["gene_name", "label_binary", "consequence_class",
                                                        "outer_fold"])
    features = np.load(paths["features"], mmap_mode="r")
    target = np.load(paths["target"])
    names = json.loads(_data_file(config, "feature_names", FEATURE_NAMES).read_text())
    heads = json.loads(_data_file(config, "head_info", HEAD_INFO).read_text())["heads"]
    labels = cohort["label_binary"].to_numpy()
    genes = cohort["gene_name"].to_numpy().astype(str)
    missense = cohort["consequence_class"].to_numpy() == "Missense"
    outer = cohort["outer_fold"].to_numpy()
    missed = (lambda p, r: p < cut, lambda p, r: p >= 0.5)
    alarmed = (lambda p, r: p >= 1 - cut, lambda p, r: p < 0.5)
    rules = {"clinvar": (lambda r: labels[r] == 1, *missed),  # (cohort, error, fixed by TreeSHAP student)
             "evee_vus": (lambda r: (labels[r] < 0) & (target[r] >= 1 - cut), *missed),
             "clinvar_evee_hi": (lambda r: (labels[r] == 1) & (target[r] >= 1 - cut), *missed),
             "benign_false_alarm": (lambda r: (labels[r] == 0) & (target[r] <= cut), *alarmed),
             "evee_miss": (lambda r: labels[r] == 1, lambda p, r: target[r] < cut, lambda p, r: np.zeros(len(r), bool))}
    result = {"other": OTHER, "cutoff": cut, "families": [f for f, _ in FAMILIES] + ["Other"]}
    pooled = {k: {"base": [], "miss": [], "rec": [], "added": collections.Counter(), "below": 0, "n_added": 0}
              for k in rules}
    for fold_dir in sorted(run.glob("fold_*")):
        fold = int(fold_dir.name.split("_")[1])
        rows = np.flatnonzero((outer == fold - 1) & missense)
        display = np.load(fold_dir / "predictions" / "evee.npy")
        other = np.load(fold_dir / "predictions" / f"{OTHER}.npy")
        if not len(rows) == len(display) == len(other):
            raise ValueError(f"{fold_dir}: predictions do not match held-out missense rows")
        packed = np.load(fold_dir / "masks" / f"{OTHER}.npy", mmap_mode="r")
        for key, (rule, error, fixed) in rules.items():
            acc = pooled[key]
            keep = rule(rows)
            miss = keep & error(display, rows)
            rec = miss & fixed(other, rows)
            acc["base"].append(rows[keep]); acc["miss"].append(rows[miss]); acc["rec"].append(rows[rec])
            r = rows[rec]
            if not len(r):
                continue
            raw = np.asarray(features[r])
            kept = unpack(np.asarray(packed[r]), n_units) & ~config_display_mask(raw, config)
            delta = np.abs(raw[:, :n_units])
            for i, u in zip(*np.nonzero(kept)):
                site = u >= n_regional
                acc["added"][(names[u].removeprefix("delta_").removeprefix("site_"),
                              "site" if site else "regional")] += 1
                acc["n_added"] += 1
                acc["below"] += bool(delta[i, u] < (0.1 if site else 0.2))
    for key, acc in pooled.items():
        base_rows, miss_rows, rec_rows = (np.concatenate(acc[x]) for x in ("base", "miss", "rec"))
        base_g, miss_g, rec_g = (collections.Counter(genes[x]) for x in (base_rows, miss_rows, rec_rows))
        counts = np.array(sorted(miss_g.values(), reverse=True))
        result[key] = {
            "n_base": int(len(base_rows)), "n_miss": int(len(miss_rows)), "n_recovered": int(len(rec_rows)),
            "n_genes_miss": len(miss_g), "top10_gene_share": float(counts[:10].sum() / counts.sum()),
            "family_miss": dict(collections.Counter(family(g) for g in genes[miss_rows])),
            "family_recovered": dict(collections.Counter(family(g) for g in genes[rec_rows])),
            "family_base": dict(collections.Counter(family(g) for g in genes[base_rows])),
            "top_genes": [{"gene": g, "family": family(g), "miss": c, "recovered": rec_g[g],
                           "rate": c / base_g[g], "base": base_g[g]} for g, c in miss_g.most_common(15)],
            "added_below_threshold": acc["below"] / max(acc["n_added"], 1), "n_added": acc["n_added"],
            "top_added": [{"head": h, "view": view, "count": c, "display": heads.get(h, {}).get("display", h),
                           "group": heads.get(h, {}).get("group", "?")}
                          for (h, view), c in acc["added"].most_common(12)],
        }
    return result


def cohorts(cut: float) -> dict:
    hi = f"EVEE ≥ {1 - cut:g}"
    return {"clinvar": ("ClinVar pathogenic variants the EVEE-display student misses",
                        "of the family's pathogenic variants", "pathogenic"),
            "evee_vus": ("Unclassified variants EVEE calls pathogenic, missed by the display student",
                         f"of the family's variants with {hi}", hi),
            "clinvar_evee_hi": (f"ClinVar pathogenic variants EVEE catches (≥ {1 - cut:g}) but the display student misses",
                                "of the family's pathogenic variants EVEE catches", "pathogenic"),
            "benign_false_alarm": (f"ClinVar benign variants EVEE clears (≤ {cut:g}) but the display student flags",
                                   "of the family's benign variants EVEE clears", "benign"),
            "evee_miss": ("ClinVar pathogenic variants EVEE itself misses", "of the family's pathogenic variants",
                          "pathogenic")}


def plot(d: dict, key: str, out: Path, apc) -> None:
    """Two figures per cohort. `figure_misses_<cohort>`: A miss rate by protein family (recovered share
    solid), B genes with the most misses. `figure_misses_<cohort>_heads`: C heads the TreeSHAP selection
    kept and the display dropped, in recovered variants."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"Collagen": apc.amber, "Keratin": apc.aster, "Tubulin": apc.aegean, "Actin": apc.seaweed,
              "Histone": apc.lime, "Cadherin / protocadherin": apc.rose, "Other": apc.bark}
    r, cut = d[key], d["cutoff"]
    title, rate_label, _ = cohorts(cut)[key]
    stem = out / f"figure_misses_{key}{'' if cut == 0.1 else f'_c{cut:g}'.replace('.', 'p')}"

    def rate(f: str, of: str = "family_miss") -> float:
        return r[of].get(f, 0) / max(r["family_base"].get(f, 0), 1)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"),
                                     layout="constrained", gridspec_kw={"width_ratios": [1.2, 1.0]})
    fams = sorted(d["families"], key=rate)
    for i, f in enumerate(fams):
        ax_a.barh(i, 100 * rate(f), color=colors[f], alpha=.35, height=.65)
        ax_a.barh(i, 100 * rate(f, "family_recovered"), color=colors[f], height=.65)
        ax_a.annotate(f"{r['family_miss'].get(f, 0):,}/{r['family_base'].get(f, 0):,}",
                      (100 * rate(f), i), textcoords="offset points", xytext=(4, 0), va="center",
                      fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE, family=apc.style_defaults.MONOSPACE_FONT,
                      color=apc.charcoal)
    ax_a.set_yticks(range(len(fams)), fams)
    ax_a.set_xlim(0, 100 * max(rate(f) for f in fams) * 1.7)
    ax_a.set_xlabel("% of the family's variants missed")
    ax_a.set_title("A. Miss rate by protein family", loc="left")

    genes = r["top_genes"][:10][::-1]
    for i, g in enumerate(genes):
        ax_b.barh(i, g["miss"], color=colors[g["family"]], alpha=.35, height=.65)
        ax_b.barh(i, g["recovered"], color=colors[g["family"]], height=.65)
        ax_b.annotate(f"({100 * g['rate']:.0f}%)", (g["miss"], i), textcoords="offset points", xytext=(4, 0),
                      va="center", fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE,
                      family=apc.style_defaults.MONOSPACE_FONT, color=apc.charcoal)
    ax_b.set_xlim(0, max(g["miss"] for g in genes) * 1.2)
    ax_b.set_xlabel("missed variants (label: % of gene)")
    ax_b.set_title(f"B. Top 10 of {r['n_genes_miss']:,} genes", loc="left")
    for ax in (ax_a, ax_b):
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    ax_b.set_yticks(range(len(genes)), [g["gene"] for g in genes], fontstyle="italic")
    fig.legend(handles=[Patch(color=apc.charcoal, alpha=.35, label="missed"),
                         Patch(color=apc.charcoal, label="recovered by TreeSHAP heads")],
                loc="outside upper center", ncol=2, frameon=False)
    fig.suptitle(f"{title} (cutoff {cut:g}" + (f"; EVEE ≥ {1 - cut:g})" if key == "evee_vus" else ")"))
    if key == "evee_miss":
        fig.legends[0].remove()
        ax_b.set_xlabel("variants EVEE misses (label: % of gene)")
    if key == "benign_false_alarm":
        ax_a.set_xlabel("% of the family's variants flagged")
        ax_a.set_title("A. False-alarm rate by protein family", loc="left")
        ax_b.set_xlabel("flagged variants (label: % of gene)")
        fig.legends[0].remove()
        fig.legend(handles=[Patch(color=apc.charcoal, alpha=.35, label="false alarm"),
                             Patch(color=apc.charcoal, label="cleared by TreeSHAP heads")],
                    loc="outside upper center", ncol=2, frameon=False)
    apc.mpl.save_figure(str(stem), size="full_wide", filetypes=["png", "svg", "pdf"], facecolor="white", transparent=False)
    plt.close(fig)

    if not r["n_recovered"]:
        return
    fig, ax = plt.subplots(figsize=apc.mpl.get_figure_dimensions("float"), layout="constrained")
    added = r["top_added"][::-1]
    view_colors = {"regional": apc.marine, "site": apc.dragon}
    ax.barh(range(len(added)), [a["count"] for a in added], height=.65,
            color=[view_colors[a["view"]] for a in added])
    ax.set_yticks(range(len(added)), [a["display"] for a in added])
    ax.set_xlabel(f"recovered variants with the feature added (of {r['n_recovered']:,})")
    ax.set_title(f"C. Features the display omitted ({100 * r['added_below_threshold']:.0f}% below its thresholds)",
                 loc="left")
    apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")
    ax.legend(handles=[Patch(color=c, label=f"{v} feature") for v, c in view_colors.items()], loc="lower right",
              frameon=False)
    apc.mpl.save_figure(f"{stem}_heads", size="float", filetypes=["png", "svg", "pdf"], facecolor="white", transparent=False)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("data", "plot"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--cutoff", type=float, default=0.1)
    parser.add_argument("--out", type=Path, help="figure directory for `plot` (default <run>/figures/misses)")
    args = parser.parse_args()
    path = data_path(args.run, args.cutoff)
    if args.step == "data":
        result = compute(args.run, args.cutoff)
        path.write_text(json.dumps(result, indent=1))
        for key in cohorts(args.cutoff):
            r = result[key]
            print(key, {x: r[x] for x in ("n_base", "n_miss", "n_recovered", "n_genes_miss", "top10_gene_share",
                                          "added_below_threshold")}, r["family_miss"], r["family_recovered"])
        return
    import arcadia_pycolor as apc
    import matplotlib

    matplotlib.use("Agg")
    apc.mpl.setup()
    out = args.out or args.run / "figures" / "misses"
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(path.read_text())
    for key in cohorts(args.cutoff):
        plot(d, key, out, apc)
    print("wrote", out)


if __name__ == "__main__":
    main()
