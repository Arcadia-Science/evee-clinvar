"""Held-out scoring against EVEE (R² on missense) and ClinVar (AUROC on labeled missense), with a
gene-cluster bootstrap whose draws are shared across arms so paired differences have CIs."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


class GeneBootstrap:
    """Resample genes with replacement; each row is weighted by its gene's draw count."""

    def __init__(self, genes: np.ndarray, n_boot: int, seed: int) -> None:
        _, self.group = np.unique(genes, return_inverse=True)
        n_genes = self.group.max() + 1
        draws = np.random.default_rng(seed).integers(n_genes, size=(n_boot, n_genes))
        self.counts = np.stack([np.bincount(d, minlength=n_genes) for d in draws]).astype(np.float32)

    def weights(self, rows: slice = slice(None)) -> np.ndarray:
        return self.counts[rows][:, self.group]


def r2_draws(y: np.ndarray, pred: np.ndarray, boot: GeneBootstrap) -> np.ndarray:
    g = boot.group.max() + 1
    y, pred = y.astype(np.float64), pred.astype(np.float64)
    n, sy, sy2 = (np.bincount(boot.group, w, g) for w in (np.ones_like(y), y, y * y))
    sse = np.bincount(boot.group, (y - pred) ** 2, g)
    c = boot.counts.astype(np.float64)
    sst = c @ sy2 - (c @ sy) ** 2 / (c @ n)
    return 1 - (c @ sse) / sst


def auroc_draws(labels: np.ndarray, pred: np.ndarray, boot: GeneBootstrap, chunk: int = 100) -> np.ndarray:
    """Weighted Mann-Whitney AUROC per bootstrap draw (ties count one half)."""
    order = np.argsort(pred, kind="stable")
    _, starts = np.unique(pred[order], return_index=True)
    y = labels[order].astype(np.float32)
    out = []
    for lo in range(0, len(boot.counts), chunk):
        w = boot.weights(slice(lo, lo + chunk))[:, order]
        pos = np.add.reduceat(w * y, starts, axis=1)
        neg = np.add.reduceat(w * (1 - y), starts, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        out.append((pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1)))
    return np.concatenate(out)


def ci(draws: np.ndarray) -> list[float]:
    return np.quantile(draws, (0.025, 0.975)).tolist()


def p_value(draws: np.ndarray, point: float) -> float:
    """Two-sided normal-approximation p-value of a paired bootstrap difference."""
    se = float(np.std(draws, ddof=1))
    return float(2 * norm.sf(abs(point) / se)) if se > 0 else 1.0


def score_arms(y: np.ndarray, labels: np.ndarray, genes: np.ndarray, preds: dict[str, np.ndarray],
               n_boot: int, seed: int) -> tuple[dict, dict, dict]:
    """Point estimates and bootstrap draws of R² (all rows) and AUROC (labeled rows) per arm."""
    labeled = labels >= 0
    boot_r2 = GeneBootstrap(genes, n_boot, seed)
    boot_auc = GeneBootstrap(genes[labeled], n_boot, seed)
    point, r2, auc = {}, {}, {}
    for arm, p in preds.items():
        mse = float(np.mean((y - p) ** 2))
        point[arm] = {"n": len(y), "mse": mse, "r2": 1 - mse / float(np.var(y)),
                      "auroc": float(roc_auc_score(labels[labeled], p[labeled]))}
        r2[arm] = r2_draws(y, p, boot_r2)
        auc[arm] = auroc_draws(labels[labeled], p[labeled], boot_auc)
    return point, r2, auc
