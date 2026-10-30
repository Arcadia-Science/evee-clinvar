"""LightGBM keep-and-retrain students: does the selector ranking hold for a second model family?

    python -m glassbox_roar.lgbm_students train     --config configs/default.yaml --out runs/main --fold 1
    python -m glassbox_roar.lgbm_students summarize --config configs/default.yaml --out runs/main
    python -m glassbox_roar.lgbm_students train     ... --fold 1 --arms maskonly_evee ...  # leakage control
    python -m glassbox_roar.lgbm_students train     ... --fold 1 --save-models          # keep boosters
    python -m glassbox_roar.lgbm_students valueswap --config configs/default.yaml --out runs/main --fold 1

For each arm, a LightGBM model of EVEE's score is trained on the same inputs as the glass box student:
centred features with every unselected unit at the masking baseline (exactly 0), using the run's
existing masks. Early stopping on validation-missense MSE. Held-out missense predictions go to
`fold_XX/lgbm_students/<arm>.npy`; `summarize` pools folds with the run's gene bootstrap and reports
paired differences from each budget's EVEE reference arm, next to the glass box students.

`maskonly_<arm>` students see only which units were selected (the 0/1 mask), as in the glass box leakage
control. With `--save-models` the booster is written to `<arm>.txt`; for an arm whose predictions already
exist it is retrained only to save the booster, and its predictions must match the saved ones. `valueswap`
re-predicts each saved booster with selected values swapped between variants sharing the selection
(`<arm>__valueswap.npy`), as in the glass box value-swap test.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .cli import fold_dir
from .config import load_config
from .data import load_dataset, test_rows, training_rows
from .evaluate import ci, p_value, score_arms
from .normalize import Normalizer
from .selection import MASK_ONLY_PREFIX, Selector
from .train import model_inputs

ARMS = {"matched": ["evee"] + [f"{s}_matched" for s in ("treeshap", "glassbox", "clinvar", "missense", "random")],
        "fixed": ["delta_fixed"] + [f"{s}_fixed" for s in ("treeshap", "glassbox", "clinvar", "missense", "random")]}
MASK_ONLY_ARMS = [MASK_ONLY_PREFIX + a for arms in ARMS.values() for a in arms if not a.startswith("random")]
PARAMS = {"objective": "regression_l2", "metric": "l2", "learning_rate": 0.1, "num_leaves": 31,
          "min_data_in_leaf": 200, "max_bin": 127, "num_threads": 8, "verbosity": -1, "deterministic": True,
          "force_col_wise": True}
ROUNDS, EARLY_STOPPING, CHUNK = 20_000, 50, 262_144


def inputs(data, rows, normalizer, selector, config) -> np.ndarray:
    width = config["data"]["n_units"] if selector.mask_only else data.features.shape[1]
    out = np.empty((len(rows), width), np.float32)
    for start in range(0, len(rows), CHUNK):
        r = rows[start:start + CHUNK]
        raw = data.features[r]
        mask = selector(r, raw)
        out[start:start + len(r)] = mask if selector.mask_only else model_inputs(raw, normalizer, mask, config)
    return out


def train_fold(config: dict, data, out: Path, fold: int, arms: list[str], max_rows: int | None,
               save_models: bool = False) -> None:
    import lightgbm as lgb

    directory = fold_dir(out, fold)
    dest = directory / "lgbm_students"
    dest.mkdir(exist_ok=True)
    normalizer = Normalizer.load(directory / "normalizer.npz")
    train, val = training_rows(data, fold, config["data"]["validation_buckets"])
    val = val[data.missense[val]]
    test = test_rows(data, fold)
    if max_rows:  # smoke test only
        rng = np.random.default_rng(0)
        train, val, test = (np.sort(rng.choice(r, min(max_rows, len(r)), replace=False)) for r in (train, val, test))
    for arm in arms:
        path = dest / f"{arm}.npy"
        if path.exists() and not max_rows and (not save_models or (dest / f"{arm}.txt").exists()):
            continue
        started = time.monotonic()
        selector = Selector(arm, config, directory)
        booster = lgb.train(
            PARAMS | {"seed": config["lightgbm"]["seed"] + fold - 1},
            lgb.Dataset(inputs(data, train, normalizer, selector, config), label=data.target[train]),
            num_boost_round=ROUNDS,
            valid_sets=[lgb.Dataset(inputs(data, val, normalizer, selector, config), label=data.target[val])],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)])
        pred = np.clip(booster.predict(inputs(data, test, normalizer, selector, config)), 0, 1).astype(np.float32)
        info = {"arm": arm, "fold": fold, "best_iteration": booster.best_iteration,
                "runtime_seconds": time.monotonic() - started, "smoke_rows": max_rows}
        if max_rows:
            print(json.dumps(info))
            continue
        if save_models:
            booster.save_model(str(dest / f"{arm}.txt"), num_iteration=booster.best_iteration)
        if path.exists():  # retrained only to keep the booster
            max_diff = float(np.abs(np.load(path) - pred).max())
            print(f"fold {fold} {arm:18s} booster saved; max |pred - saved pred| = {max_diff:.2e}", flush=True)
            continue
        np.save(path, pred)
        (dest / f"{arm}.json").write_text(json.dumps(info))
        y = data.target[test]
        print(f"fold {fold} {arm:18s} R2={1 - np.mean((y - pred) ** 2) / np.var(y):.4f} "
              f"rounds={booster.best_iteration} {info['runtime_seconds'] / 60:.1f} min", flush=True)


def summarize(config: dict, data, out: Path) -> dict:
    folds = [f for f in range(1, 6) if all((fold_dir(out, f) / "lgbm_students" / f"{a}.npy").exists()
                                           for arms in ARMS.values() for a in arms)]
    rows = np.concatenate([test_rows(data, f) for f in folds])
    preds = {}
    for arms in ARMS.values():
        for arm in arms:
            preds[f"lgbm:{arm}"] = np.concatenate([np.load(fold_dir(out, f) / "lgbm_students" / f"{arm}.npy")
                                                   for f in folds])
            preds[f"glassbox:{arm}"] = np.concatenate([np.load(fold_dir(out, f) / "predictions" / f"{arm}.npy")
                                                       for f in folds])
    boot = config["evaluate"]
    point, r2, auc = score_arms(data.target[rows], data.cohort["label_binary"].to_numpy()[rows],
                                data.cohort["gene_group"].to_numpy()[rows], preds, boot["bootstrap"],
                                boot["bootstrap_seed"])
    result = {"folds": folds, "students": {}}
    for student in ("lgbm", "glassbox"):
        for budget, arms in ARMS.items():
            ref = f"{student}:{arms[0]}"
            for arm in arms:
                key = f"{student}:{arm}"
                entry = {m: point[key][m] for m in ("r2", "auroc")} | {
                    "r2_ci95": ci(r2[key]), "auroc_ci95": ci(auc[key])}
                if key != ref:
                    for metric, draws in (("r2", r2), ("auroc", auc)):
                        d, gap = draws[key] - draws[ref], point[key][metric] - point[ref][metric]
                        entry[f"{metric}_minus_ref"] = {"mean": gap, "ci95": ci(d), "p": p_value(d, gap)}
                result["students"].setdefault(student, {}).setdefault(budget, {})[arm] = entry
    (out / "summary" / "lgbm_students.json").write_text(json.dumps(result, indent=1))
    for budget, arms in ARMS.items():
        print(f"\n{budget}: R² / AUROC (Δ vs {arms[0]})   LightGBM student | glass box student")
        for arm in arms:
            cells = []
            for student in ("lgbm", "glassbox"):
                e = result["students"][student][budget][arm]
                d = e.get("r2_minus_ref", {}).get("mean")
                cells.append(f"{e['r2']:.4f} / {e['auroc']:.4f}" + (f" ({d:+.4f})" if d is not None else " (ref)    "))
            print(f"  {arm:18s} {cells[0]} | {cells[1]}")
    return result


def valueswap_fold(config: dict, data, out: Path, fold: int) -> None:
    import lightgbm as lgb

    from .cli import swap_values

    directory = fold_dir(out, fold)
    dest = directory / "lgbm_students"
    normalizer = Normalizer.load(directory / "normalizer.npz")
    rows = test_rows(data, fold)
    raw = np.asarray(data.features[rows], np.float32)
    for arms in ARMS.values():
        for arm in arms:
            path, model = dest / f"{arm}__valueswap.npy", dest / f"{arm}.txt"
            if path.exists() or not model.exists():
                continue
            selector = Selector(arm, config, directory)
            mask = selector(rows, raw)
            rng = np.random.default_rng(config["evaluate"]["valueswap_seed"] + fold)
            x = model_inputs(swap_values(raw, mask, config["data"]["n_units"], rng), normalizer, mask, config)
            pred = np.clip(lgb.Booster(model_file=str(model)).predict(x), 0, 1).astype(np.float32)
            np.save(path, pred)
            print("wrote", path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("train", "valueswap", "summarize"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--arms", nargs="+", default=[a for arms in ARMS.values() for a in arms])
    parser.add_argument("--save-models", action="store_true", help="write each booster to <arm>.txt")
    parser.add_argument("--max-rows", type=int, help="smoke test on a row subsample; writes nothing")
    args = parser.parse_args()
    config = load_config(args.config)
    data = load_dataset(config)
    if args.step == "train":
        train_fold(config, data, args.out, args.fold, args.arms, args.max_rows, args.save_models)
    elif args.step == "valueswap":
        valueswap_fold(config, data, args.out, args.fold)
    else:
        summarize(config, data, args.out)


if __name__ == "__main__":
    main()
