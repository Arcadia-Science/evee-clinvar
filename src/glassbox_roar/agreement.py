"""Per-variant agreement among attribution methods for EVEE's score (one fold, held-out missense).

    python -m glassbox_roar.agreement data runs/main --fold 1    # needs torch, lightgbm, pandas
    python -m glassbox_roar.agreement plot runs/main             # needs matplotlib and arcadia-pycolor

Methods, as per-unit scores over the 184 head units (delta + reference terms):
  glass box     exact grad * x of the `full` glass box, relative to the masking baseline
  EG global     expected gradients on the same network, references drawn from all training rows
  EG missense   expected gradients on the same network, references drawn from training missense rows
  TreeSHAP      the fold's LightGBM model of EVEE's score
Each method's top 10 units by |score| form its list. A variant has a stable explanation when at least
5 units appear in the lists of at least 3 of the 4 methods. The glass box vs TreeSHAP comparison
reports overlap beyond chance: observed overlap minus the overlap when each glass-box list is paired
with the TreeSHAP list of a random other variant in the same stratum. 95% CIs resample gene groups (the fold unit).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

K = 10
METHODS = ["glass box", "EG global", "EG missense", "TreeSHAP"]
EVEE_BINS = ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
GROUPS = ["B/LB", "VUS", "P/LP"]


def data_path(run: Path) -> Path:
    return run / "summary" / "attribution_agreement.json"


def expected_gradients(model, x, references, n_samples: int, rng: np.random.Generator):
    """(x - x') * grad f(x' + a (x - x')), averaged over sampled references x' and a ~ U(0, 1)."""
    import torch

    total = torch.zeros_like(x)
    for _ in range(n_samples):
        ref = references[torch.from_numpy(rng.integers(0, len(references), len(x))).to(x.device)]
        alpha = torch.from_numpy(rng.random((len(x), 1), dtype=np.float32)).to(x.device)
        probe = (ref + alpha * (x - ref)).requires_grad_(True)
        grad = torch.autograd.grad(model(probe)[:, 0].sum(), probe)[0]
        total += (x - ref) * grad
    return (total / n_samples).detach()


def compute(run: Path, fold: int, n_variants: int, n_references: int, n_samples: int, seed: int) -> dict:
    import pandas as pd
    import torch
    from .config import load_config

    from .attribution import glassbox_scorer, units
    from .cli import device, load_model
    from .data import training_rows
    from .normalize import Normalizer
    from .train import model_inputs
    from .trees import treeshap_scorer

    rng = np.random.default_rng(seed)
    config = load_config(run / "config.resolved.yaml")
    paths, n_units = config["data"], config["data"]["n_units"]
    cohort = pd.read_parquet(paths["cohort"], columns=["gene_group", "label_binary", "consequence_class",
                                                        "outer_fold", "inner_bucket"])
    features = np.load(paths["features"], mmap_mode="r")
    target = np.load(paths["target"])
    missense = cohort["consequence_class"].to_numpy() == "Missense"
    outer = cohort["outer_fold"].to_numpy()
    held_out = np.flatnonzero((outer == fold - 1) & missense)
    rows = np.sort(rng.choice(held_out, min(n_variants, len(held_out)), replace=False))

    directory = run / f"fold_{fold:02d}"
    normalizer = Normalizer.load(directory / "normalizer.npz")
    model = load_model(config, directory / "full" / "calibrated.pt")
    dev = device()
    train, _ = training_rows(type("D", (), {"cohort": cohort})(), fold, paths["validation_buckets"])
    references = {}
    for name, pool in (("EG global", train), ("EG missense", train[missense[train]])):
        ref_rows = np.sort(rng.choice(pool, n_references, replace=False))
        references[name] = torch.from_numpy(
            model_inputs(np.asarray(features[ref_rows], np.float32), normalizer, None, config)).to(dev)

    exact, tree = glassbox_scorer(model, normalizer, config, dev), treeshap_scorer(
        directory / "selectors" / "lightgbm" / "model.txt", config)
    scores = {m: [] for m in METHODS}
    for start in range(0, len(rows), 1024):
        batch = rows[start:start + 1024]
        raw = np.asarray(features[batch], np.float32)
        scores["glass box"].append(exact(batch, raw))
        scores["TreeSHAP"].append(tree(batch, raw))
        x = torch.from_numpy(model_inputs(raw, normalizer, None, config)).to(dev)
        for name, ref in references.items():
            scores[name].append(units(expected_gradients(model, x, ref, n_samples, rng).cpu().numpy(), n_units))
    lists = []
    for m in METHODS:
        s = np.abs(np.concatenate(scores[m]))
        top = np.zeros(s.shape, bool)
        np.put_along_axis(top, np.argsort(-s, axis=1)[:, :K], True, 1)
        lists.append(top)

    consensus = (np.sum(lists, axis=0) >= 3).sum(1)
    stable = consensus >= 5
    pairwise = np.mean([(a & b).sum(1) for a, b in itertools.combinations(lists, 2)], axis=0)
    overlap = (lists[0] & lists[3]).sum(1)
    labels = cohort["label_binary"].to_numpy()[rows]
    genes = cohort["gene_group"].to_numpy()[rows].astype(str)  # same unit as the folds
    strata = {"evee": np.clip((target[rows] * 5).astype(int), 0, 4),
              "group": np.where(labels == 1, 2, np.where(labels == 0, 0, 1))}
    levels = {"evee": EVEE_BINS, "group": GROUPS}
    _, gene_index = np.unique(genes, return_inverse=True)
    members = [np.flatnonzero(gene_index == g) for g in range(gene_index.max() + 1)]
    boots = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(200)]

    out = {"fold": fold, "n": int(len(rows)), "k": K, "methods": METHODS, "n_units": n_units,
           "n_references": n_references, "n_samples": n_samples,
           "stable_share": float(stable.mean()), "pairwise_overlap": float(pairwise.mean()),
           "gb_treeshap_overlap": float(overlap.mean()),
           "pair_overlap": {f"{METHODS[i]} / {METHODS[j]}": float((lists[i] & lists[j]).sum(1).mean())
                            for i, j in itertools.combinations(range(len(METHODS)), 2)}}
    for stratum, level in strata.items():
        entries = []
        for v, name in enumerate(levels[stratum]):
            idx = np.flatnonzero(level == v)
            null = np.mean([(lists[0][idx] & lists[3][rng.permutation(idx)]).sum(1).mean() for _ in range(20)])
            stable_ci, excess_ci = [], []
            for take in boots:
                t = take[level[take] == v]
                if len(t):
                    stable_ci.append(stable[t].mean())
                    excess_ci.append(overlap[t].mean() - null)
            entries.append({"level": name, "n": int(len(idx)), "stable": float(stable[idx].mean()),
                            "stable_ci": np.percentile(stable_ci, [2.5, 97.5]).tolist(),
                            "pairwise_overlap": float(pairwise[idx].mean()), "overlap": float(overlap[idx].mean()),
                            "null": float(null), "excess": float(overlap[idx].mean() - null),
                            "excess_ci": np.percentile(excess_ci, [2.5, 97.5]).tolist()})
        out[stratum] = entries
    return out


def plot(d: dict, out: Path, overlap_labels: bool = False) -> None:
    """`overlap_labels`: label each excess bar with the mean top-10 overlap itself (heads in common) over the excess."""
    import arcadia_pycolor as apc
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apc.mpl.setup()
    group_colors = [apc.aegean] * 3 if overlap_labels else [apc.seaweed, apc.aegean, apc.rose]
    figures = (("explanation_consensus", "stable", "stable_ci", "variants with a stable explanation", True),
               ("explanation_consensus_gb_lgbm", "excess", "excess_ci",
                "top-10 overlap beyond chance (heads)", False))
    for name, key, ci_key, ylabel, percent in figures:
        fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True,
                                 layout="constrained", gridspec_kw={"width_ratios": [5, 3]})
        for ax, stratum, xlabel, colors in ((axes[0], "evee", "EVEE score", [apc.aegean] * 5),
                                            (axes[1], "group", "ClinVar classification", group_colors)):
            entries = d[stratum]
            values = np.array([e[key] for e in entries])
            lo, hi = np.array([e[ci_key] for e in entries]).T
            x = np.arange(len(entries))
            ax.bar(x, values, color=colors, width=0.7)
            ax.errorbar(x, values, yerr=[values - lo, hi - values], fmt="none", ecolor=apc.charcoal, capsize=3)
            for i, e in enumerate(entries):
                label = f"{e[key]:.0%}" if percent else f"{e[key]:+.2f}"
                if overlap_labels and not percent:
                    label = f"{e['overlap']:.1f} heads\n({label})"
                ax.annotate(label, (i, hi[i]), xytext=(0, 4), textcoords="offset points", ha="center",
                            color=apc.charcoal, linespacing=1.1)
                ax.annotate(f"n =\n{e['n']:,}", (i, 0), xytext=(0, 4), textcoords="offset points", ha="center",
                            va="bottom", color=apc.white, fontsize=apc.style_defaults.MONOSPACE_FONT_SIZE,
                            family=apc.style_defaults.MONOSPACE_FONT, linespacing=1.0)
            ax.set_xticks(x, [e["level"] for e in entries])
            ax.set_xlabel(xlabel)
            if percent:
                ax.set_ylim(0, 1.08)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            elif overlap_labels:
                ax.set_ylim(0, 1.75)
            ax.axhline(0, color=apc.charcoal, linewidth=1)
            if stratum == "evee":
                ax.set_ylabel(ylabel)
            apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
        apc.mpl.save_figure(str(out / name), size="full_wide", filetypes=["png", "svg", "pdf"], facecolor="white", transparent=False)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("data", "plot"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--variants", type=int, default=20_000)
    parser.add_argument("--references", type=int, default=2_000)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="figure directory (default <run>/figures)")
    parser.add_argument("--overlap-labels", action="store_true",
                        help="label the overlap-beyond-chance bars with the mean number of heads in common")
    args = parser.parse_args()
    path = data_path(args.run)
    if args.step == "data":
        result = compute(args.run, args.fold, args.variants, args.references, args.samples, args.seed)
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps({k: v for k, v in result.items() if k not in ("evee", "group")}))
        for stratum in ("evee", "group"):
            for e in result[stratum]:
                print(f"{stratum:5s} {e['level']:8s} n {e['n']:6,d} stable {e['stable']:.2f} "
                      f"overlap {e['overlap']:.2f} null {e['null']:.2f} excess {e['excess']:+.2f} "
                      f"[{e['excess_ci'][0]:+.2f}, {e['excess_ci'][1]:+.2f}]")
        return
    out = args.out or args.run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot(json.loads(path.read_text()), out, args.overlap_labels)
    print("wrote", out)


if __name__ == "__main__":
    main()
