"""Donor-fill control for per-variant selection arms.

    python scripts/donor_fill.py train   --fold 1 --arm glassbox_fixed [--max-epochs 1]
    python scripts/donor_fill.py predict --fold 1 --arm glassbox_fixed
    python scripts/donor_fill.py summarize

Masks and normalizers come from an existing run (`--source`, default the S3 test bundle); each fold dir in
`--out` links to them. Students use the same model, hyperparameters, seeds, early stopping and calibration
as the zero-fill arms. Test predictions average `--draws` deterministic donor sets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO.parent / "evee-faithfulness-s3test/s3_bundle/runs/main"
DEFAULT_OUT = REPO / "runs/donor_fill"
BUDGETS = {"fixed": (("glassbox_fixed", "treeshap_fixed", "delta_fixed", "random_fixed"), "delta_fixed"),
           "display": (("glassbox_matched", "treeshap_matched", "evee"), "evee")}
ALL_ARMS = tuple(a for arms, _ in BUDGETS.values() for a in arms)


def fold_dir(out: Path, source: Path, fold: int) -> Path:
    d = out / f"fold_{fold:02d}"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("masks", "normalizer.npz"):
        link = d / name
        if not link.exists():
            link.symlink_to(source / f"fold_{fold:02d}" / name)
    return d


def setup(args):
    from glassbox_roar.cli import device
    from glassbox_roar.config import load_config
    from glassbox_roar.data import load_dataset
    from glassbox_roar.donor import DonorSelector
    from glassbox_roar.normalize import Normalizer
    from glassbox_roar.train import evee_task

    config = load_config(REPO / "configs/default.yaml")
    data = load_dataset(config)
    directory = fold_dir(args.out, args.source, args.fold)
    task = evee_task(data, args.fold, config)
    selector = DonorSelector(args.arm, config, directory, data, args.fold, task.seed)
    return config, data, directory, task, selector, Normalizer.load(directory / "normalizer.npz"), device()


def cmd_train(args) -> None:
    from glassbox_roar.train import train

    config, data, directory, task, selector, normalizer, dev = setup(args)
    record = train(data, normalizer, selector, args.fold, config, directory / selector.arm, dev, args.max_epochs, task)
    print(json.dumps({k: v for k, v in record.items() if k != "history"}, indent=2), flush=True)


def cmd_predict(args) -> None:
    from glassbox_roar.cli import load_model
    from glassbox_roar.data import test_rows
    from glassbox_roar.train import predict_logits

    config, data, directory, task, selector, normalizer, dev = setup(args)
    path = directory / "predictions" / f"{selector.arm}.npy"
    if path.exists():
        return
    model = load_model(config, directory / selector.arm / "calibrated.pt")
    rows = test_rows(data, args.fold)
    probs = []
    for draw in range(args.draws):
        selector.draw = draw
        logits = predict_logits(model, data, rows, normalizer, selector, config, dev)
        probs.append(1 / (1 + np.exp(-logits)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.mean(probs, axis=0).astype(np.float32))
    print("wrote", path, flush=True)


def holm_adjust(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def cmd_summarize(args) -> None:
    ARMS, REFERENCE = BUDGETS[args.budget]
    from scipy import stats
    from sklearn.metrics import roc_auc_score

    from glassbox_roar.config import load_config
    from glassbox_roar.data import load_dataset, test_rows

    config = load_config(REPO / "configs/default.yaml")
    data = load_dataset(config)
    labels_all = data.cohort["label_binary"].to_numpy()
    folds = [f for f in range(1, 6) if all((args.out / f"fold_{f:02d}/predictions/donor_{a}.npy").exists() for a in ARMS)]
    per_fold = {}
    pooled = {"rows": []}
    for f in folds:
        rows = test_rows(data, f)
        y, lab = data.target[rows], labels_all[rows]
        pooled["rows"].append(rows)
        for fill, root, prefix in (("donor", args.out, "donor_"), ("zero", args.source, "")):
            for a in ARMS:
                p = np.load(root / f"fold_{f:02d}/predictions/{prefix}{a}.npy")
                key = f"{fill}/{a}"
                pooled.setdefault(key, []).append(p)
                m = lab >= 0
                per_fold.setdefault(key, []).append({
                    "r2": 1 - float(np.mean((y - p) ** 2)) / float(np.var(y)),
                    "auroc": float(roc_auc_score(lab[m], p[m]))})
    rows = np.concatenate(pooled.pop("rows"))
    y, lab = data.target[rows], labels_all[rows]
    m = lab >= 0
    result = {"folds": folds, "arms": {}, "gaps": {}}
    for key, parts in pooled.items():
        p = np.concatenate(parts)
        result["arms"][key] = {"r2": 1 - float(np.mean((y - p) ** 2)) / float(np.var(y)),
                               "auroc": float(roc_auc_score(lab[m], p[m]))}
    tests = []
    for fill in ("donor", "zero"):
        for a in ARMS:
            if a == REFERENCE:
                continue
            for metric in ("r2", "auroc"):
                d = np.array([x[metric] - r[metric] for x, r in zip(per_fold[f"{fill}/{a}"], per_fold[f"{fill}/{REFERENCE}"])])
                pt = result["arms"][f"{fill}/{a}"][metric] - result["arms"][f"{fill}/{REFERENCE}"][metric]
                p = float(stats.ttest_1samp(d, 0).pvalue) if len(d) > 1 else float("nan")
                tests.append((f"{fill}/{a}/{metric}", pt, d, p))
    for fill in ("donor", "zero"):
        fam = [t for t in tests if t[0].startswith(fill) and "random" not in t[0]]
        if fam and len(folds) > 1:
            holm = holm_adjust([t[3] for t in fam])
            for t, h in zip(fam, holm):
                result["gaps"][t[0]] = {"pooled_gap": t[1], "fold_gaps": t[2].tolist(), "p_fold_t": t[3], "p_holm": float(h),
                                        "folds_positive": int((t[2] > 0).sum())}
    out = args.out / ("summary.json" if args.budget == "fixed" else f"summary_{args.budget}.json")
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["arms"], indent=1))
    for k, v in result["gaps"].items():
        print(f"{k:32s} gap {v['pooled_gap']:+.4f}  folds+ {v['folds_positive']}/{len(folds)}  p_holm {v['p_holm']:.3g}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "predict", "summarize"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--arm", choices=ALL_ARMS)
    parser.add_argument("--budget", choices=tuple(BUDGETS), default="fixed")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    {"train": cmd_train, "predict": cmd_predict, "summarize": cmd_summarize}[args.command](args)


if __name__ == "__main__":
    main()
