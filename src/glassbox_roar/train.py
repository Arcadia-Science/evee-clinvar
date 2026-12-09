"""Train a glass box against EVEE's probability (soft BCE) with early stopping and calibration."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from .data import Dataset, training_rows
from .model import build_model, intercept
from .normalize import Normalizer
from .selection import Selector, keep_selected


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_multiplier(epoch: int, max_epochs: int) -> float:
    """Two-epoch linear warmup, then cosine decay to 5% of the base rate."""
    if epoch <= 1:
        return 0.5 * (epoch + 1)
    progress = min(max((epoch - 2) / max(max_epochs - 2, 1), 0.0), 1.0)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def fit_temperature(logits: np.ndarray, target: np.ndarray) -> float:
    """Positive temperature minimizing probability MSE."""
    logits, target = np.asarray(logits, np.float64), np.asarray(target, np.float64)

    def loss(log_t: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(logits / np.exp(log_t), -50, 50)))
        return float(np.mean((p - target) ** 2))

    fitted = minimize_scalar(loss, bounds=(-5.0, 5.0), method="bounded")
    if not fitted.success:
        raise RuntimeError(f"Temperature fit failed: {fitted.message}")
    return float(np.exp(fitted.x))


def distance_inputs(distance: np.ndarray, mask: np.ndarray | None, n_regional: int) -> np.ndarray:
    """Binned peak distances of the regional heads, zeroed for unselected heads so they stay at the baseline."""
    d = np.asarray(distance, np.float32).reshape(len(distance), n_regional, -1)
    if mask is not None:
        d = d * mask[:, :n_regional, None]
    return d.reshape(len(d), -1)


def model_inputs(raw: np.ndarray, normalizer: Normalizer, mask: np.ndarray | None, config: dict,
                 distance: np.ndarray | None = None) -> np.ndarray:
    """Centred inputs with unselected units at the baseline (0), then (with data.distance) each selected
    regional head's binned distance, plus the optional constant input."""
    x = keep_selected(normalizer(raw), mask)
    if config["data"].get("distance"):
        if distance is None:
            raise ValueError("config sets data.distance but no distance rows were passed to model_inputs")
        x = np.concatenate([x, distance_inputs(distance, mask, config["data"]["n_regional"])], axis=1)
    if intercept(config) == "input":
        x = np.concatenate([x, np.ones((len(x), 1), np.float32)], axis=1)
    return x


def batch_inputs(data: Dataset, rows: np.ndarray, normalizer: Normalizer, selector: Selector,
                 config: dict) -> np.ndarray:
    raw = np.asarray(data.features[rows], dtype=np.float32)
    mask = selector(rows, raw)
    if data.distance is not None and (selector.mask_only or hasattr(selector, "fill")):
        raise NotImplementedError("distance inputs are supported for value students only (not mask-only or donor-fill)")
    if selector.mask_only:
        x = mask.astype(np.float32)
        if intercept(config) == "input":
            x = np.concatenate([x, np.ones((len(x), 1), np.float32)], axis=1)
        return x
    if hasattr(selector, "fill"):  # donor-fill control (donor.py)
        x = selector.fill(raw, rows, mask, normalizer)
        if intercept(config) == "input":
            x = np.concatenate([x, np.ones((len(x), 1), np.float32)], axis=1)
        return x
    distance = None if data.distance is None else np.asarray(data.distance[rows])
    return model_inputs(raw, normalizer, mask, config, distance)


def predict_logits(model: torch.nn.Module, data: Dataset, rows: np.ndarray, normalizer: Normalizer,
                   selector: Selector, config: dict, device: torch.device, batch: int = 8192) -> np.ndarray:
    output = np.empty(len(rows), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            x = batch_inputs(data, rows[start:start + batch], normalizer, selector, config)
            output[start:start + len(x)] = model(torch.from_numpy(x).to(device))[:, 0].cpu().numpy()
    return output


@dataclass
class Task:
    """What a model is trained on: a soft or hard target, its rows, and the rows that score
    validation (probability MSE, used for checkpoint selection and temperature)."""
    name: str
    target: np.ndarray
    train_rows: np.ndarray
    val_rows: np.ndarray
    seed: int
    max_epochs: int
    dropout: float


def evee_task(data: Dataset, fold: int, config: dict) -> Task:
    """Regress EVEE's probability; validate on missense rows."""
    hp = config["train"]
    train_rows, val_rows = training_rows(data, fold, config["data"]["validation_buckets"])
    return Task("evee_probability", data.target, train_rows, val_rows[data.missense[val_rows]],
                hp["seed"] + 1000 * (fold - 1), hp["max_epochs"], config["model"]["dropout"])


def label_task(data: Dataset, fold: int, config: dict, kind: str) -> Task:
    """Glass box selectors trained on labels other than EVEE's score.

    clinvar: P/LP (1) vs B/LB (0), labeled rows only. missense: missense (1) vs other consequence (0).
    """
    spec = config["label_selectors"]
    train_rows, val_rows = training_rows(data, fold, config["data"]["validation_buckets"])
    if kind == "clinvar":
        labels = data.cohort["label_binary"].to_numpy()
        keep = labels >= 0
        target = np.where(keep, labels, 0).astype(np.float32)
        train_rows, val_rows = train_rows[keep[train_rows]], val_rows[keep[val_rows]]
    elif kind == "missense":
        target = data.missense.astype(np.float32)
    else:
        raise ValueError(f"Unknown label selector {kind!r}")
    seed = spec["seed"][kind] + spec["seed_stride"][kind] * (fold - 1)
    return Task(kind, target, train_rows, val_rows, seed, spec["epochs"], spec["dropout"])


def train(data: Dataset, normalizer: Normalizer, selector: Selector, fold: int, config: dict, directory: Path,
          device: torch.device, max_epochs: int | None = None, task: Task | None = None) -> dict:
    """Train one arm on one fold (default task: EVEE's probability); resumable from `state.pt`.
    Returns the completion record."""
    arm = selector.arm
    hp = config["train"]
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "complete.json"
    if done.exists():
        return json.loads(done.read_text())
    task = task or evee_task(data, fold, config)
    train_rows, val_rows, seed = task.train_rows, task.val_rows, task.seed
    val_target = task.target[val_rows]
    epochs = task.max_epochs if max_epochs is None else max_epochs

    seed_everything(seed)
    model = build_model(config, selector.mask_only, dropout=task.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_multiplier(e, hp["max_epochs"]))
    rng = np.random.default_rng(seed)
    state = {"epoch": 0, "best": float("inf"), "stale": 0, "best_epoch": 0, "history": []}
    state_path, best_path = directory / "state.pt", directory / "raw.pt"
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.bit_generator.state = saved["rng"]
        state = saved["summary"]

    started = time.monotonic()
    for epoch in range(state["epoch"], epochs):
        model.train()
        order = rng.permutation(train_rows)
        for start in range(0, len(order), hp["batch_size"]):
            rows = order[start:start + hp["batch_size"]]
            x = torch.from_numpy(batch_inputs(data, rows, normalizer, selector, config)).to(device)
            y = torch.from_numpy(task.target[rows]).to(device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"])
            optimizer.step()
        scheduler.step()

        logits = predict_logits(model, data, val_rows, normalizer, selector, config, device)
        mse = float(np.mean((1 / (1 + np.exp(-logits)) - val_target) ** 2))
        improved = mse < state["best"] - hp["min_delta"]
        if mse < state["best"]:
            state["best"], state["best_epoch"] = mse, epoch + 1
            torch.save(model.state_dict(), best_path)
        state["stale"] = 0 if improved else state["stale"] + 1
        state["epoch"] = epoch + 1
        state["history"].append({"epoch": epoch + 1, "val_mse": mse})
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": rng.bit_generator.state,
                    "summary": state}, state_path)
        print(f"{arm} task={task.name} fold={fold} epoch={epoch + 1} val_mse={mse:.6f}", flush=True)
        if epoch + 1 >= hp["early_stop_start"] and state["stale"] >= hp["patience"]:
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    logits = predict_logits(model, data, val_rows, normalizer, selector, config, device)
    temperature = fit_temperature(logits, val_target)
    model.fold_temperature_(temperature)
    torch.save(model.state_dict(), directory / "calibrated.pt")
    record = {"arm": arm, "task": task.name, "fold": fold, "seed": seed, "selected_epoch": state["best_epoch"],
              "epochs_completed": state["epoch"], "val_mse": state["best"],
              "temperature": temperature, "runtime_seconds": time.monotonic() - started,
              "history": state["history"]}
    if max_epochs is None:  # truncated smoke runs never mark completion
        done.write_text(json.dumps(record, indent=2))
    return record
