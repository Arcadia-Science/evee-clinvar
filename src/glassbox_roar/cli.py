"""Command line for the glass box keep-and-retrain (ROAR) experiments.

Per fold (all commands are resumable and skip finished work):
    prepare   fit the centring normalizer
    train     train an arm (`full`, `evee`, `{selector}_{budget}`, `maskonly_<arm>`)
    selector  train a label-supervised glass box selector (clinvar | missense)
    lightgbm  train the LightGBM model used for TreeSHAP ranking
    masks     write `{selector}_{budget}` masks for the given selectors
    evaluate  predict held-out missense rows for every finished arm and score the fold
    valueswap re-predict each value student with selected values swapped between variants sharing them
    overlap   compare this run's attribution masks with an external directory of packed masks
Across folds:
    summarize pool folds: R², AUROC, gene-bootstrap CIs, paired and leakage-adjusted differences
    pipeline  run everything above for the configured folds and arms, in parallel
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import load_config, portable
from .data import load_dataset, test_rows, training_rows
from .model import build_model
from .normalize import Normalizer, fit_normalizer
from .selection import (ARMS, HEURISTIC_SELECTORS, LABEL_SELECTORS, SELECTED_ARMS, SELECTORS, SET_SELECTORS, BUDGETS, Selector,
                        mask_path, unpack)


def fold_dir(out: Path, fold: int) -> Path:
    return out / f"fold_{fold:02d}"


def arm_dir(out: Path, fold: int, arm: str, replicate: int = 1) -> Path:
    base = fold_dir(out, fold)
    return base / arm if replicate == 1 else base / f"replicate_{replicate}" / arm


def prediction_path(out: Path, fold: int, arm: str, replicate: int = 1) -> Path:
    suffix = "" if replicate == 1 else f"__replicate_{replicate}"
    return fold_dir(out, fold) / "predictions" / f"{arm}{suffix}.npy"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(config: dict, path: Path, mask_only: bool = False):
    model = build_model(config, mask_only).to(device())
    model.load_state_dict(torch.load(path, map_location=device(), weights_only=True))
    return model.eval()


def normalizer_for(data, fold: int, config: dict, out: Path) -> Normalizer:
    path = fold_dir(out, fold) / "normalizer.npz"
    if path.exists():
        return Normalizer.load(path)
    train_rows, _ = training_rows(data, fold, config["data"]["validation_buckets"])
    normalizer = fit_normalizer(data.features, train_rows, data.missense, config["data"]["n_units"])
    path.parent.mkdir(parents=True, exist_ok=True)
    normalizer.save(path)
    return normalizer


def cmd_prepare(args, config, data) -> None:
    normalizer_for(data, args.fold, config, args.out)


def mask_dir(args) -> Path:
    """Fold directory holding the selection masks: this run's, or --masks-from's (e.g. the main run)."""
    return fold_dir(getattr(args, "masks_from", None) or args.out, args.fold)


def reuse_normalizer(args) -> None:
    """With --masks-from, copy that run's fold normalizer instead of refitting (same data, same result)."""
    source = getattr(args, "masks_from", None)
    target = fold_dir(args.out, args.fold) / "normalizer.npz"
    if source and not target.exists() and (fold_dir(source, args.fold) / "normalizer.npz").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((fold_dir(source, args.fold) / "normalizer.npz").read_bytes())


def cmd_train(args, config, data) -> None:
    from .train import evee_task, train

    reuse_normalizer(args)
    normalizer = normalizer_for(data, args.fold, config, args.out)
    task = evee_task(data, args.fold, config)
    task.seed += config["train"]["replicate_seed_stride"] * (args.replicate - 1)
    record = train(data, normalizer, Selector(args.arm, config, mask_dir(args)), args.fold, config,
                   arm_dir(args.out, args.fold, args.arm, args.replicate), device(), args.max_epochs, task)
    print(json.dumps({k: v for k, v in record.items() if k != "history"}, indent=2))


def cmd_selector(args, config, data) -> None:
    from .train import label_task, train

    normalizer = normalizer_for(data, args.fold, config, args.out)
    directory = fold_dir(args.out, args.fold)
    record = train(data, normalizer, Selector("full", config, directory), args.fold, config,
                   directory / "selectors" / args.kind, device(), task=label_task(data, args.fold, config, args.kind))
    print(json.dumps({k: v for k, v in record.items() if k != "history"}, indent=2))


def cmd_lightgbm(args, config, data) -> None:
    from .trees import train_lightgbm

    print(train_lightgbm(data, args.fold, config, fold_dir(args.out, args.fold) / "selectors" / "lightgbm"))


def cmd_masks(args, config, data) -> None:
    from .attribution import glassbox_scorer, heuristic_scorer, write_masks
    from .trees import treeshap_scorer

    directory = fold_dir(args.out, args.fold)
    todo = [s for s in args.selectors if not all(mask_path(directory, f"{s}_{b}").exists() for b in BUDGETS)]
    if not todo:
        return
    normalizer = Normalizer.load(directory / "normalizer.npz")
    scorers = {}
    for name in todo:
        if name in HEURISTIC_SELECTORS:
            scorers[name] = heuristic_scorer(name, normalizer, config, args.fold)
        elif name == "treeshap":
            scorers[name] = treeshap_scorer(directory / "selectors" / "lightgbm" / "model.txt", config)
        else:
            weights = directory / ("full" if name == "glassbox" else f"selectors/{name}") / "calibrated.pt"
            scorers[name] = glassbox_scorer(load_model(config, weights), normalizer, config, device())
    print("wrote", ", ".join(map(str, write_masks(scorers, data, config, directory))))


def cmd_evaluate(args, config, data) -> None:
    """Cache held-out missense predictions for every finished arm, then score the fold."""
    from .evaluate import score_arms
    from .train import predict_logits

    directory = fold_dir(args.out, args.fold)
    reuse_normalizer(args)
    normalizer = Normalizer.load(directory / "normalizer.npz")
    rows = test_rows(data, args.fold)
    preds = {}
    for replicate in (1, 2):
        for arm in ARMS:
            path = prediction_path(args.out, args.fold, arm, replicate)
            weights = arm_dir(args.out, args.fold, arm, replicate)
            if not path.exists():
                if not (weights / "complete.json").exists():
                    continue
                selector = Selector(arm, config, mask_dir(args))
                model = load_model(config, weights / "calibrated.pt", selector.mask_only)
                logits = predict_logits(model, data, rows, normalizer, selector, config, device())
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, (1 / (1 + np.exp(-logits))).astype(np.float32))
            if replicate == 1:
                preds[arm] = np.load(path)
    preds["evee_score"] = data.target[rows]
    boot = config["evaluate"]
    point, r2, auc = score_arms(data.target[rows], data.cohort["label_binary"].to_numpy()[rows],
                                data.cohort["gene_group"].to_numpy()[rows], preds, boot["bootstrap"],
                                boot["bootstrap_seed"])
    result = {arm: point[arm] | {"r2_ci95": np.quantile(r2[arm], (.025, .975)).tolist(),
                                 "auroc_ci95": np.quantile(auc[arm], (.025, .975)).tolist()} for arm in point}
    (directory / "metrics.json").write_text(json.dumps({"fold": args.fold, "arms": result}, indent=2))
    for arm, r in result.items():
        print(f"{arm:28s} R2={r['r2']:.4f} AUROC={r['auroc']:.4f}")


def swap_values(raw: np.ndarray, mask: np.ndarray, n_units: int, rng: np.random.Generator) -> np.ndarray:
    """For every unit, permute its (delta, reference) values among the rows where it is selected.

    Each variant keeps exactly which units are selected, but every selected unit carries the value of
    another variant for which the same selector also chose that unit.
    """
    swapped = raw.copy()
    for u in range(n_units):
        rows = np.flatnonzero(mask[:, u])
        donors = rng.permutation(rows)
        swapped[rows, u] = raw[donors, u]
        swapped[rows, u + n_units] = raw[donors, u + n_units]
    return swapped


def cmd_valueswap(args, config, data) -> None:
    """Value-swap test: re-score each finished value student with its selected units' values swapped
    between held-out variants that share the unit's selection. The drop measures how much the
    selected values matter given which units were selected."""
    from .train import model_inputs

    directory = fold_dir(args.out, args.fold)
    normalizer = Normalizer.load(directory / "normalizer.npz")
    rows = test_rows(data, args.fold)
    raw = np.asarray(data.features[rows], np.float32)
    n_units = config["data"]["n_units"]
    for arm in ARMS:
        path = prediction_path(args.out, args.fold, arm + "__valueswap")
        weights = arm_dir(args.out, args.fold, arm)
        if arm == "full" or arm.startswith("maskonly_") or path.exists() or not (weights / "complete.json").exists():
            continue
        selector = Selector(arm, config, directory)
        mask = selector(rows, raw)
        rng = np.random.default_rng(config["evaluate"]["valueswap_seed"] + args.fold)
        x = model_inputs(swap_values(raw, mask, n_units, rng), normalizer, mask, config)
        model = load_model(config, weights / "calibrated.pt")
        with torch.inference_mode():
            logits = np.concatenate([model(torch.from_numpy(x[s:s + 8192]).to(device()))[:, 0].cpu().numpy()
                                     for s in range(0, len(x), 8192)])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, (1 / (1 + np.exp(-logits))).astype(np.float32))
        print("wrote", path, flush=True)


def cmd_summarize(args, config, data) -> None:
    from .summary import summarize

    summarize(args.out, config, data, args.folds)


def cmd_overlap(args, config, data) -> None:
    """Shared selected units between this run's masks and reference masks (packed, same cohort rows)
    on held-out missense rows, against a row-shuffled null."""
    directory = fold_dir(args.out, args.fold)
    n_units = config["data"]["n_units"]
    rng = np.random.default_rng(config["evaluate"]["bootstrap_seed"])
    rows = test_rows(data, args.fold)
    rows = np.sort(rng.choice(rows, min(args.sample, len(rows)), replace=False))
    ours = {arm: unpack(np.load(mask_path(directory, arm), mmap_mode="r")[rows], n_units) for arm in SELECTED_ARMS
            if mask_path(directory, arm).exists()}
    theirs = {p.stem: unpack(np.load(p, mmap_mode="r")[rows], n_units)
              for p in sorted(args.reference_masks.glob("*.npy")) if p.stem != "base"}
    result = {"fold": args.fold, "n_rows": len(rows), "reference_masks": str(args.reference_masks), "overlap": {}}
    for name, a in ours.items():
        budget = name.rsplit("_", 1)[1]
        for ref, b in theirs.items():
            if not ref.endswith(f"_{budget}"):
                continue
            shared = float((a & b).sum(1).mean())
            null = float(np.mean([(a & b[rng.permutation(len(b))]).sum(1).mean() for _ in range(5)]))
            result["overlap"][f"{name} vs {ref}"] = {"selected": float(a.sum(1).mean()), "shared": shared,
                                                     "null": null, "excess": shared - null}
            print(f"{name:18s} vs {ref:22s} shared={shared:.2f} null={null:.2f} excess={shared - null:+.2f}")
    (directory / "overlap.json").write_text(json.dumps(result, indent=2))


COMMANDS = {"prepare": cmd_prepare, "train": cmd_train, "selector": cmd_selector, "lightgbm": cmd_lightgbm,
            "masks": cmd_masks, "evaluate": cmd_evaluate, "valueswap": cmd_valueswap, "overlap": cmd_overlap, "summarize": cmd_summarize}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (*COMMANDS, "pipeline"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--data-root", type=Path, help="overrides data_root in the config")
        p.add_argument("--out", type=Path, required=True)
        if name in ("summarize", "pipeline"):
            p.add_argument("--folds", type=int, nargs="+", choices=range(1, 6))
        else:
            p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
        if name in ("train", "evaluate"):
            p.add_argument("--masks-from", type=Path,
                           help="run directory whose fold_XX/masks (and normalizer) to use, e.g. runs/main")
        if name == "train":
            p.add_argument("--arm", choices=ARMS, required=True)
            p.add_argument("--replicate", type=int, default=1, help="training-seed replicate (1 = primary)")
            p.add_argument("--max-epochs", type=int, help="smoke test only; does not mark completion")
        if name == "selector":
            p.add_argument("--kind", choices=LABEL_SELECTORS, required=True)
        if name == "masks":
            p.add_argument("--selectors", nargs="+", choices=SELECTORS, default=[s for s in SELECTORS if s not in SET_SELECTORS])
        if name == "overlap":
            p.add_argument("--reference-masks", type=Path, required=True,
                           help="directory of packed (n_rows, ceil(n_units/8)) uint8 masks to compare against")
            p.add_argument("--sample", type=int, default=200_000)
        if name == "pipeline":
            p.add_argument("--gpu-jobs", type=int, help="overrides experiment.gpu_jobs")
    args = parser.parse_args(argv)
    if args.command == "pipeline":
        from .pipeline import run_pipeline

        run_pipeline(args)
        return
    config = load_config(args.config, args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.resolved.yaml").write_text(yaml.safe_dump(portable(config), sort_keys=False))
    COMMANDS[args.command](args, config, load_dataset(config))


if __name__ == "__main__":
    main()
