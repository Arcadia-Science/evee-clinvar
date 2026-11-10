"""Per-variant head occlusion on the centred glass box, compared with the saved per-variant rankings.

    python -m glassbox_roar.occlusion runs/main --fold 1            # writes runs/main/summary/occlusion_fold01.json

For a sample of held-out missense variants, each unit (its delta and reference column) is reset to the
ROAR masking baseline, which in centred space is exactly zero, and the change in the calibrated full
model's logit is recorded. Units are ranked by |change| at the fixed budget (top_k regional + top_k
site) and the mask is compared with the saved fixed-budget masks of the glass box's exact grad * x
(same model, same baseline), LightGBM TreeSHAP and EVEE's |delta| ranking. Overlap is out of
2 * top_k; the null pairs each variant with a random other variant in the same stratum, and the
excess over the null carries a 95% gene-bootstrap interval.

Port of evee-features-184-ref-roar/occlusion_glassbox.py. There, the model took scaled but uncentred
inputs, so exact contributions (from zero) and occlusion (to the reference mean) used different
baselines; here they share one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OTHERS = ("glassbox_fixed", "treeshap_fixed", "delta_fixed")
LEVELS = ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]


def occlusion(model, x, n_units: int):
    """logit(x) - logit(x with unit u at the baseline) for every unit u; x is centred, (b, n_inputs)."""
    import torch

    b = x.shape[0]
    X = x[:, None, :].repeat(1, n_units, 1)
    u = torch.arange(n_units, device=x.device)
    X[:, u, u] = 0.0
    X[:, u, n_units + u] = 0.0
    with torch.inference_mode():
        full = model(x)[:, 0]
        occ = model(X.reshape(b * n_units, -1))[:, 0].reshape(b, n_units)
    return (full[:, None] - occ).cpu().numpy()


def main() -> None:
    import pandas as pd
    import torch

    from .attribution import units
    from .cli import load_model
    from .config import load_config
    from .data import load_dataset, test_rows
    from .model import exact_attribution
    from .normalize import Normalizer
    from .selection import ranked_mask, unpack
    from .train import model_inputs

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run directory holding config.resolved.yaml; results go to summary/")
    parser.add_argument("--source", type=Path, default=None, help="run holding fold_XX/{normalizer,full,masks} (default: run)")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--n", type=int, default=40_000, help="held-out missense rows to sample (0 = all)")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    source = args.source or args.run
    fold_dir = source / f"fold_{args.fold:02d}"
    config = load_config(args.run / "config.resolved.yaml")
    n_units, n_regional, top_k = config["data"]["n_units"], config["data"]["n_regional"], config["selection"]["top_k"]
    data = load_dataset(config)
    genes = pd.read_parquet(config["data"]["cohort"], columns=["gene_name"])["gene_name"].to_numpy().astype(str)
    labels = data.cohort["label_binary"].to_numpy()
    rng = np.random.default_rng(args.seed)
    rows = test_rows(data, args.fold)
    if args.n and args.n < len(rows):
        rows = np.sort(rng.choice(rows, args.n, replace=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalizer = Normalizer.load(fold_dir / "normalizer.npz")
    model = load_model(config, fold_dir / "full" / "calibrated.pt").to(device).eval()

    occ, exact = [], []
    for start in range(0, len(rows), args.batch):
        raw = np.asarray(data.features[rows[start:start + args.batch]], dtype=np.float32)
        x = torch.from_numpy(model_inputs(raw, normalizer, None, config)).to(device)
        occ.append(occlusion(model, x, n_units))
        exact.append(units(exact_attribution(model, x)[0].cpu().numpy(), n_units))
    occ, exact = np.concatenate(occ), np.concatenate(exact)
    fixed = np.full((len(rows), 2), top_k)
    masks = {"occ": ranked_mask(occ, fixed, n_regional), "exact_recomputed": ranked_mask(exact, fixed, n_regional)}
    for arm in OTHERS:
        masks[arm] = unpack(np.asarray(np.load(fold_dir / "masks" / f"{arm}.npy", mmap_mode="r")[rows]), n_units)
    if not np.array_equal(masks["exact_recomputed"], masks["glassbox_fixed"]):
        print("warning: recomputed exact mask differs from saved glassbox_fixed on",
              int((masks["exact_recomputed"] != masks["glassbox_fixed"]).any(1).sum()), "rows", flush=True)

    out_dir = args.run / "summary"
    out_dir.mkdir(exist_ok=True)
    tag = f"fold{args.fold:02d}" + ("_all" if not args.n else "")
    np.savez_compressed(out_dir / f"occlusion_{tag}_sample.npz", rows=rows, occlusion=occ.astype(np.float32),
                        exact=exact.astype(np.float32))

    target = data.target[rows]
    strata = {"evee": (np.clip((target * 5).astype(int), 0, 4), LEVELS),
              "group": (np.where(labels[rows] == 1, 2, np.where(labels[rows] == 0, 0, 1)), ["B/LB", "VUS", "P/LP"]),
              "all": (np.zeros(len(rows), int), ["all"])}
    ug, gi = np.unique(genes[rows], return_inverse=True)
    members = np.split(np.argsort(gi, kind="stable"), np.cumsum(np.bincount(gi))[:-1])
    boots = [np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(200)]
    out = {"n": int(len(rows)), "fold": args.fold, "budget": f"{top_k} regional + {top_k} site",
           "model": str(fold_dir / "full" / "calibrated.pt"), "baseline": "centred (delta 0, reference = missense mean)",
           "pairs": {}}
    for k in list(OTHERS) + ["exact_recomputed"]:
        ov = (masks["occ"] & masks[k]).sum(1)
        out["pairs"][k] = {}
        for s, (lv, names) in strata.items():
            rr = []
            for j, name in enumerate(names):
                idx = np.flatnonzero(lv == j)
                null = np.mean([(masks["occ"][idx] & masks[k][rng.permutation(idx)]).sum(1).mean() for _ in range(10)])
                ci = np.percentile([ov[b[lv[b] == j]].mean() - null for b in boots], [2.5, 97.5]).tolist()
                rr.append({"level": name, "n": int(len(idx)), "overlap": float(ov[idx].mean()), "null": float(null),
                           "excess": float(ov[idx].mean() - null), "excess_ci": ci})
            out["pairs"][k][s] = rr
    (out_dir / f"occlusion_{tag}.json").write_text(json.dumps(out, indent=1))
    for k in out["pairs"]:
        a = out["pairs"][k]["all"][0]
        print(f'occlusion vs {k:18s} overlap {a["overlap"]:.2f}/{2 * top_k} null {a["null"]:.2f} excess {a["excess"]:+.2f}',
              "| by EVEE:", " ".join(f'{r["excess"]:+.2f}' for r in out["pairs"][k]["evee"]),
              "| by group:", " ".join(f'{r["level"]} {r["excess"]:+.2f}' for r in out["pairs"][k]["group"]))


if __name__ == "__main__":
    main()
