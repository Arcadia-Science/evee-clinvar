"""Pool held-out predictions over folds into the paper's ROAR table."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import Dataset, test_rows
from .evaluate import ci, p_value, score_arms
from .selection import ARMS, MASK_ONLY_PREFIX


def reference(arm: str) -> str | None:
    """Each selected arm is compared with EVEE's ranking at the same budget: the display (evee) at the
    matched budget, the |Δ| ranking (delta_fixed, delta_pooled) at the fixed and pooled budgets."""
    if arm.removeprefix(MASK_ONLY_PREFIX) in ("full", "evee", "delta_fixed", "delta_pooled"):
        return None
    ref = next((f"delta_{b}" for b in ("fixed", "pooled") if arm.endswith(f"_{b}")), "evee")
    return MASK_ONLY_PREFIX + ref if arm.startswith(MASK_ONLY_PREFIX) else ref


def _pooled(out: Path, folds: list[int], data: Dataset, replicate: int, suffix: str = "") -> tuple[np.ndarray, dict]:
    from .cli import prediction_path

    rows = np.concatenate([test_rows(data, f) for f in folds])
    preds = {}
    for arm in ARMS:
        paths = [prediction_path(out, f, arm + suffix, replicate) for f in folds]
        if all(p.exists() for p in paths):
            preds[arm] = np.concatenate([np.load(p) for p in paths])
    return rows, preds


def _fmt(point: float, interval: list[float], signed: bool = False) -> str:
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(point)} ({f.format(interval[0])} to {f.format(interval[1])})"


def summarize(out: Path, config: dict, data: Dataset, folds: list[int] | None = None) -> dict:
    folds = folds or config["experiment"]["folds"]
    rows, preds = _pooled(out, folds, data, 1)
    y = data.target[rows]
    labels = data.cohort["label_binary"].to_numpy()[rows]
    genes = data.cohort["gene_group"].to_numpy()[rows]
    preds["evee_score"] = y
    boot = config["evaluate"]
    point, r2, auc = score_arms(y, labels, genes, preds, boot["bootstrap"], boot["bootstrap_seed"])

    result = {"folds": folds, "n_missense": len(y), "n_labeled": int((labels >= 0).sum()), "arms": {}}
    for arm in preds:
        entry = point[arm] | {"r2_ci95": ci(r2[arm]), "auroc_ci95": ci(auc[arm])}
        ref = reference(arm)
        if ref in preds:
            for metric, draws in (("r2", r2), ("auroc", auc)):
                d = draws[arm] - draws[ref]
                gap = point[arm][metric] - point[ref][metric]
                entry[f"{metric}_minus_{ref}"] = {"mean": gap, "ci95": ci(d), "p": p_value(d, gap)}
        mask_arm, mask_ref = MASK_ONLY_PREFIX + arm, MASK_ONLY_PREFIX + (ref or "")
        if ref in preds and mask_arm in preds and mask_ref in preds:
            # Leakage-adjusted gain: value-student gap minus the mask-only students' gap.
            for metric, draws in (("r2", r2), ("auroc", auc)):
                d = (draws[arm] - draws[ref]) - (draws[mask_arm] - draws[mask_ref])
                gap = (point[arm][metric] - point[ref][metric]) - (point[mask_arm][metric] - point[mask_ref][metric])
                entry[f"{metric}_leakage_adjusted"] = {"mean": gap, "ci95": ci(d), "p": p_value(d, gap)}
        result["arms"][arm] = entry

    # Value-swap test: same selected units, values swapped between variants sharing each unit's selection.
    _, swapped = _pooled(out, folds, data, 1, suffix="__valueswap")
    if swapped:
        sp, sr2, sauc = score_arms(y, labels, genes, swapped, boot["bootstrap"], boot["bootstrap_seed"])
        result["valueswap"] = {}
        for arm in swapped:
            entry = {"r2": sp[arm]["r2"], "auroc": sp[arm]["auroc"]}
            for metric, draws, sdraws in (("r2", r2, sr2), ("auroc", auc, sauc)):
                d = draws[arm] - sdraws[arm]
                gap = point[arm][metric] - sp[arm][metric]
                entry[f"{metric}_drop"] = {"mean": gap, "ci95": ci(d), "p": p_value(d, gap)}
            result["valueswap"][arm] = entry

    result["per_fold"] = {f: json.loads((out / f"fold_{f:02d}/metrics.json").read_text())["arms"]
                          for f in folds if (out / f"fold_{f:02d}/metrics.json").exists()}
    _, rep2 = _pooled(out, folds, data, 2)
    result["replicate_2"] = {arm: {"r2": point_r2, "r2_replicate_1": point[arm]["r2"]}
                             for arm, p in rep2.items()
                             for point_r2 in [1 - float(np.mean((y - p) ** 2)) / float(np.var(y))]}

    lines = [f"Pooled held-out missense, folds {folds}: R² vs EVEE (n={len(y):,}), "
             f"ClinVar AUROC (n={result['n_labeled']:,}); 95% gene-bootstrap CIs.", "",
             "| arm | R² | AUROC | ΔR² vs ref | ΔAUROC vs ref | leakage-adj. ΔR² | leakage-adj. ΔAUROC |",
             "|---|---|---|---|---|---|---|"]
    for arm, e in result["arms"].items():
        ref = reference(arm)
        cells = [arm + (f" (ref {ref})" if ref in preds else ""),
                 "—" if arm == "evee_score" else _fmt(e["r2"], e["r2_ci95"]), _fmt(e["auroc"], e["auroc_ci95"])]
        for key in (f"r2_minus_{ref}", f"auroc_minus_{ref}", "r2_leakage_adjusted", "auroc_leakage_adjusted"):
            cells.append(_fmt(e[key]["mean"], e[key]["ci95"], True) if key in e else "")
        lines.append("| " + " | ".join(cells) + " |")
    if result.get("valueswap"):
        lines += ["", "Value-swap test: each student keeps its selected units, but each selected unit's values come",
                  "from another held-out variant where the same selector chose that unit.", "",
                  "| arm | R² true values | R² swapped | R² drop | AUROC true | AUROC swapped | AUROC drop |",
                  "|---|---|---|---|---|---|---|"]
        for arm, e in result["valueswap"].items():
            a = result["arms"][arm]
            lines.append(f"| {arm} | {a['r2']:.4f} | {e['r2']:.4f} | {_fmt(e['r2_drop']['mean'], e['r2_drop']['ci95'], True)} | "
                         f"{a['auroc']:.4f} | {e['auroc']:.4f} | {_fmt(e['auroc_drop']['mean'], e['auroc_drop']['ci95'], True)} |")
    if result["replicate_2"]:
        lines += ["", "| arm | R² replicate 1 | R² replicate 2 |", "|---|---|---|"]
        lines += [f"| {a} | {v['r2_replicate_1']:.4f} | {v['r2']:.4f} |" for a, v in result["replicate_2"].items()]
    (out / "summary").mkdir(exist_ok=True)
    (out / "summary" / "summary.json").write_text(json.dumps(result, indent=2))
    (out / "summary" / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return result
