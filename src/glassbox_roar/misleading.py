"""Misleading-feature analysis: which displayed features push the display student the wrong way.

    python -m glassbox_roar.misleading data runs/main --cutoff 0.3   # needs torch + pandas
    python -m glassbox_roar.misleading plot runs/main --cutoff 0.3   # needs matplotlib + arcadia-pycolor

The display student is a bias-free glass box, so its logit is exactly head_bias + sum_u c_u with
c_u = grad * x for unit u (delta and reference terms pooled). Only displayed units have nonzero input,
so only displayed units contribute. For every held-out missense variant in a cohort we record each
displayed unit's signed contribution and tally, per unit:
  shown        number of cohort variants on which the unit was displayed
  wrong        number of those where its contribution had the wrong sign (toward benign for pathogenic
               variants, toward pathogenic for benign variants)
  wrong_mass   total logit pushed the wrong way (sum of wrong-signed contributions)
separately for errors (display student misses / false alarms at the cutoff) and non-errors.

Cohorts mirror misses.py: clinvar_evee_hi (ClinVar pathogenic, EVEE >= 1 - cutoff; error = display < cutoff)
and benign_false_alarm (ClinVar benign, EVEE <= cutoff; error = display >= 1 - cutoff).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from .misses import FEATURE_NAMES, HEAD_INFO, _data_file

ARM = "evee"


def data_path(run: Path, cut: float) -> Path:
    return run / "summary" / f"misleading_c{cut:g}.json"


def compute(run: Path, cut: float, batch: int = 4096) -> dict:
    import pandas as pd
    import torch
    from .config import load_config

    from .attribution import units
    from .model import build_model, exact_attribution
    from .normalize import Normalizer
    from .selection import config_display_mask
    from .train import model_inputs

    config = load_config(run / "config.resolved.yaml")
    paths, n_units, n_regional = config["data"], config["data"]["n_units"], config["data"]["n_regional"]
    root = Path(config["data_root"])
    cohort = pd.read_parquet(paths["cohort"], columns=["gene_name", "label_binary", "consequence_class",
                                                        "outer_fold"])
    features = np.load(paths["features"], mmap_mode="r")
    target = np.load(paths["target"])
    names = [n.removeprefix("delta_").removeprefix("site_")
             for n in json.loads(_data_file(config, "feature_names", FEATURE_NAMES).read_text())]
    heads = json.loads(_data_file(config, "head_info", HEAD_INFO).read_text())["heads"]
    labels = cohort["label_binary"].to_numpy()
    missense = cohort["consequence_class"].to_numpy() == "Missense"
    outer = cohort["outer_fold"].to_numpy()
    device = torch.device("cpu")

    # cohort -> (membership rule, error rule on display probability, sign that counts as wrong)
    cohorts = {"clinvar_evee_hi": (lambda r: (labels[r] == 1) & (target[r] >= 1 - cut), lambda p: p < cut, -1),
               "benign_false_alarm": (lambda r: (labels[r] == 0) & (target[r] <= cut), lambda p: p >= 1 - cut, +1)}
    tally = {k: {"error": np.zeros((3, n_units)), "ok": np.zeros((3, n_units)), "n": {"error": 0, "ok": 0},
                 "logit": {"error": [], "ok": []}, "displayed": {"error": [], "ok": []}, "bias": []} for k in cohorts}
    max_mismatch = 0.0
    for fold_dir in sorted(run.glob("fold_*")):
        fold = int(fold_dir.name.split("_")[1])
        rows = np.flatnonzero((outer == fold - 1) & missense)
        display_p = np.load(fold_dir / "predictions" / f"{ARM}.npy")
        if len(rows) != len(display_p):
            raise ValueError(f"{fold_dir}: predictions do not match held-out missense rows")
        normalizer = Normalizer.load(fold_dir / "normalizer.npz")
        model = build_model(config).to(device)
        model.load_state_dict(torch.load(fold_dir / ARM / "calibrated.pt", map_location=device, weights_only=True))
        model.eval()
        bias = float(model.head.bias.item()) if model.head.bias is not None else 0.0
        for key, (rule, error, wrong_sign) in cohorts.items():
            idx = np.flatnonzero(rule(rows))
            tally[key]["bias"].append(bias)
            for start in range(0, len(idx), batch):
                sel = idx[start:start + batch]
                raw = np.asarray(features[rows[sel]], dtype=np.float32)
                mask = config_display_mask(raw, config)
                x = torch.from_numpy(model_inputs(raw, normalizer, mask, config)).to(device)
                contrib, logits = exact_attribution(model, x)
                c = units(contrib.numpy(), n_units) * mask  # displayed units only
                p = 1 / (1 + np.exp(-logits.numpy()))
                max_mismatch = max(max_mismatch, float(np.abs(p - display_p[sel]).max()))
                err = error(display_p[sel])
                for name, pick in (("error", err), ("ok", ~err)):
                    cc, mm = c[pick], mask[pick]
                    wrong = (np.sign(cc) == wrong_sign) & mm
                    t = tally[key][name]
                    t[0] += mm.sum(0)
                    t[1] += wrong.sum(0)
                    t[2] += np.where(wrong, cc, 0).sum(0)
                    tally[key]["n"][name] += int(pick.sum())
                    tally[key]["logit"][name].append(logits.numpy()[pick])
                    # Displayed total per variant, against its own fold's bias: sum of displayed contributions
                    # (= logit - that fold's head bias; excludes an input intercept column).
                    tally[key]["displayed"][name].append(c[pick].sum(1))
    result = {"cutoff": cut, "arm": ARM, "max_prob_mismatch": max_mismatch, "n_units": n_units}
    for key, t in tally.items():
        per_unit = []
        for u in range(n_units):
            view = "site" if u >= n_regional else "regional"
            row = {"head": names[u], "view": view, "display": heads.get(names[u], {}).get("display", names[u]),
                   "group": heads.get(names[u], {}).get("group", "?")}
            for name in ("error", "ok"):
                shown, wrong, mass = (float(v) for v in t[name][:, u])
                row[name] = {"shown": int(shown), "wrong": int(wrong), "wrong_mass": mass,
                             "wrong_share": wrong / shown if shown else None}
            per_unit.append(row)
        logit = {name: np.concatenate(t["logit"][name]) if t["logit"][name] else np.zeros(0) for name in ("error", "ok")}
        shown = {name: np.concatenate(t["displayed"][name]) if t["displayed"][name] else np.zeros(0)
                 for name in ("error", "ok")}
        result[key] = {"n": t["n"], "head_bias": float(np.mean(t["bias"])),
                       "mean_logit": {name: float(v.mean()) if len(v) else None for name, v in logit.items()},
                       "mean_displayed": {name: float(v.mean()) if len(v) else None for name, v in shown.items()},
                       "total_wrong_mass": {name: float(t[name][2].sum()) for name in ("error", "ok")},
                       "units": per_unit}
    return result


SHORT = {"P Loop Containing Nucleoside Triphosphate Hydrolase": "P-loop NTPase"}


def decomposition(r: dict) -> dict:
    """Mean displayed logit per variant split into right-way and wrong-way push, for errors and non-errors."""
    out = {}
    for name in ("error", "ok"):
        n = max(r["n"][name], 1)
        wrong = r["total_wrong_mass"][name] / n
        total = r["mean_displayed"][name]
        out[name] = {"right": total - wrong, "wrong": wrong, "total": total}
    return out


def plot(d: dict, out: Path, apc) -> None:
    """Three panels. A: displayed features that pushed missed pathogenic variants toward benign, ranked by
    wrong-way logit summed over misses; label is the share of the feature's appearances that pushed the
    wrong way on misses vs on non-misses. B: the same for benign false alarms, labelled with the mean
    wrong-way push per appearance (sign shares do not discriminate there). C: mean displayed logit per
    variant split into right-way and wrong-way push, errors vs non-errors, for both cohorts."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cut = d["cutoff"]
    view_colors = {"regional": apc.marine, "site": apc.dragon}
    mono = dict(fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE, family=apc.style_defaults.MONOSPACE_FONT,
                color=apc.charcoal)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=apc.mpl.get_figure_dimensions("full_wide"),
                                           layout="constrained", gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})

    def bars(ax, key, title, xlabel, label):
        r = d[key]
        top = sorted(r["units"], key=lambda u: abs(u["error"]["wrong_mass"]), reverse=True)[:12][::-1]
        y = np.arange(len(top))
        ax.barh(y, [abs(u["error"]["wrong_mass"]) for u in top], height=.65,
                color=[view_colors[u["view"]] for u in top])
        for i, u in enumerate(top):
            ax.annotate(label(u), (abs(u["error"]["wrong_mass"]), i), textcoords="offset points", xytext=(4, 0),
                        va="center", **mono)
        ax.set_yticks(y, [SHORT.get(u["display"], u["display"]) for u in top])
        ax.set_xlim(0, max(abs(u["error"]["wrong_mass"]) for u in top) * 1.9)
        ax.set_xlabel(f"{xlabel} (n = {r['n']['error']:,})")
        ax.set_title(title, loc="left")
        apc.mpl.style_plot(ax, monospaced_axes="x", categorical_axes="y")

    bars(ax_a, "clinvar_evee_hi", "A. Misses: pushed toward benign",
         "wrong-way logit over misses",
         lambda u: f"{100 * u['error']['wrong_share']:.0f}% (vs {100 * (u['ok']['wrong_share'] or 0):.0f}%)")

    def mean_push(g):
        return abs(g["wrong_mass"]) / g["wrong"] if g["wrong"] else 0.0

    bars(ax_b, "benign_false_alarm", "B. False alarms: pushed toward pathogenic",
         "wrong-way logit over false alarms",
         lambda u: f"{mean_push(u['error']):.2f} (vs {mean_push(u['ok']):.2f})")

    groups = [("clinvar_evee_hi", "error", "pathogenic\nmissed"), ("clinvar_evee_hi", "ok", "pathogenic\ncaught"),
              ("benign_false_alarm", "error", "benign\nfalse alarm"), ("benign_false_alarm", "ok", "benign\ncleared")]
    xmax = 0.0
    for i, (key, name, label) in enumerate(groups[::-1]):
        dec = decomposition(d[key])[name]
        right, wrong = abs(dec["right"]), abs(dec["wrong"])
        xmax = max(xmax, right, wrong)
        ax_c.barh(i + .18, right, height=.33, color=apc.charcoal, label="right-way" if i == 0 else None)
        ax_c.barh(i - .18, wrong, height=.33, color=apc.amber, label="wrong-way" if i == 0 else None)
        ax_c.annotate(f"{right:.1f}", (right, i + .18), textcoords="offset points", xytext=(3, 0), va="center", **mono)
        ax_c.annotate(f"{wrong:.1f}", (wrong, i - .18), textcoords="offset points", xytext=(3, 0), va="center", **mono)
    ax_c.set_yticks(range(len(groups)), [g[2] for g in groups[::-1]])
    ax_c.set_xlabel("mean |logit| per variant\nfrom displayed features")
    ax_c.set_title("C. Push per variant", loc="left")
    ax_c.set_xlim(0, xmax * 1.35)
    apc.mpl.style_plot(ax_c, monospaced_axes="x", categorical_axes="y")

    fig.legend(handles=[Patch(color=c, label=f"{v} feature") for v, c in view_colors.items()]
               + [Patch(color=apc.charcoal, label="right-way push (C)"), Patch(color=apc.amber, label="wrong-way push (C)")],
               loc="outside upper center", ncol=4, frameon=False)
    stem = out / f"figure_misleading_c{cut:g}".replace(".", "p")
    apc.mpl.save_figure(str(stem), size="full_wide", filetypes=["png", "svg", "pdf"], facecolor="white",
                        transparent=False)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("data", "plot"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--cutoff", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    path = data_path(args.run, args.cutoff)
    if args.step == "data":
        result = compute(args.run, args.cutoff)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        print("max |p - saved p|:", result["max_prob_mismatch"])
        for key in ("clinvar_evee_hi", "benign_false_alarm"):
            r = result[key]
            print(key, r["n"], "bias", round(r["head_bias"], 3), "mean logit", r["mean_logit"],
                  "wrong mass", r["total_wrong_mass"])
            top = sorted(r["units"], key=lambda u: abs(u["error"]["wrong_mass"]), reverse=True)[:12]
            for u in top:
                e, o = u["error"], u["ok"]
                print(f"  {u['display']:<32} {u['view']:<8} shown={e['shown']:>5} wrong={e['wrong']:>5} "
                      f"share={e['wrong_share']:.2f} vs ok={o['wrong_share'] if o['wrong_share'] is None else round(o['wrong_share'], 2)} "
                      f"mass={e['wrong_mass']:.1f}")
        return
    import arcadia_pycolor as apc
    import matplotlib

    matplotlib.use("Agg")
    apc.mpl.setup()
    out = args.out or (args.run / "figures" / "misses")
    out.mkdir(parents=True, exist_ok=True)
    plot(json.loads(path.read_text()), out, apc)
    print("wrote", out)


if __name__ == "__main__":
    main()
