"""End-to-end smoke test of the pipeline on a tiny synthetic cohort."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from glassbox_roar.config import DATA_ENV
from glassbox_roar.evaluate import GeneBootstrap, auroc_draws, r2_draws
from glassbox_roar.selection import budget_mask


def test_bootstrap_matches_point_estimate_with_unit_weights():
    rng = np.random.default_rng(0)
    labels, pred = rng.integers(0, 2, 500), rng.random(500).round(2)
    boot = GeneBootstrap(np.arange(500), 3, 0)
    boot.counts[:] = 1
    assert np.allclose(auroc_draws(labels, pred, boot), roc_auc_score(labels, pred))
    y = rng.random(500)
    assert np.allclose(r2_draws(y, pred, boot), 1 - np.mean((y - pred) ** 2) / np.var(y))


def test_budgets():
    scores = np.array([[0.1, -0.9, 0.5, 0.2, -0.3, 0.0]])
    display = np.array([[True, False, False, True, False, False]])
    assert budget_mask("matched", scores, display, 3, 2)[0].tolist() == [False, True, False, False, True, False]
    assert budget_mask("fixed", scores, display, 3, 2).sum() == 4
    assert budget_mask("pooled", scores, display, 3, 1)[0].tolist() == [False, True, True, False, False, False]


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_ENV, raising=False)  # an exported real data root would override the synthetic one
    rng = np.random.default_rng(0)
    n, n_units = 4000, 6
    features = rng.normal(0, 0.2, (n, 2 * n_units)).astype(np.float32)
    target = (1 / (1 + np.exp(-(features[:, :n_units].sum(1) * 3 - 1)))).astype(np.float32)
    genes = rng.integers(0, 200, n)
    cohort = pd.DataFrame({
        "gene_group": genes, "outer_fold": genes % 5, "inner_bucket": (genes * 37) % 100,
        "consequence_class": np.where(rng.random(n) < 0.7, "Missense", "Other"),
        "label_binary": np.where(rng.random(n) < 0.5, (target > 0.3).astype(int), -1)})
    cohort.to_parquet(tmp_path / "cohort.parquet")
    np.save(tmp_path / "features.npy", features)
    np.save(tmp_path / "target.npy", target)
    config = yaml.safe_load(open("configs/default.yaml"))
    config["data"].update(cohort="cohort.parquet", features="features.npy", target="target.npy",
                          n_units=n_units, n_regional=3)
    config["data_root"] = str(tmp_path)
    config["model"].update(hidden_size=16, n_layers=2)
    config["train"].update(max_epochs=2, early_stop_start=1, batch_size=256)
    config["label_selectors"]["epochs"] = 1
    config["selection"]["top_k"] = 2
    config["lightgbm"].update(rounds=5)
    config["evaluate"]["bootstrap"] = 20
    config["experiment"].update(folds=[1, 2], gpu_jobs=4)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "glassbox_roar.cli", "pipeline", "--config", str(path),
                    "--out", str(out)], check=True)
    summary = json.loads((out / "summary/summary.json").read_text())
    expected = {"evee", "glassbox_matched", "treeshap_pooled", "random_fixed", "maskonly_clinvar_fixed"}
    assert expected <= set(summary["arms"])
    assert "r2_leakage_adjusted" in summary["arms"]["glassbox_matched"]
    assert summary["replicate_2"]
    assert "glassbox_matched" in summary["valueswap"]
