"""The glass box: a bias-free residual MLP whose logit decomposes exactly as sum(grad * x)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class VmapPReLU(nn.PReLU):
    """PReLU that evaluates as a fixed-slope leaky ReLU (vmap/jacrev compatible)."""

    def __init__(self) -> None:
        super().__init__()
        self._cached_slope: float | None = None

    def train(self, mode: bool = True):
        self._cached_slope = None  # any mode switch may follow a weight change
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cached_slope = None  # load_state_dict() can change the slope while staying in eval mode
        super()._load_from_state_dict(*args, **kwargs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.training:
            return F.prelu(inputs, self.weight)
        if self._cached_slope is None:
            self._cached_slope = self.weight.item()
        return F.leaky_relu(inputs, self._cached_slope)


class LayerNormDetached(nn.Module):
    """Bias-free layer norm whose variance is detached at evaluation time (degree-1 homogeneous)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        mean = inputs.mean(dim=-1, keepdim=True)
        source = inputs if self.training else inputs.detach()
        variance = source.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (inputs - mean) / torch.sqrt(variance + 1e-12)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.normalization = LayerNormDetached(width)
        self.linear = nn.Linear(width, width, bias=False)
        self.activation = VmapPReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.dropout(self.activation(self.linear(self.normalization(inputs))))


class GlassBox(nn.Module):
    """Input projection, n_layers - 1 normalized residual blocks and a scalar head, all bias-free."""

    def __init__(self, input_dim: int, hidden_size: int = 768, n_layers: int = 5, dropout: float = 0.2,
                 head_bias: bool = False) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_size, bias=False), VmapPReLU(), nn.Dropout(dropout))
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_size, dropout) for _ in range(n_layers - 1)])
        self.head = nn.Linear(hidden_size, 1, bias=head_bias)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, a=0.25, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.input_projection(inputs)))

    def fold_temperature_(self, temperature: float) -> None:
        """Fold logit / temperature into the head weights in place."""
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        with torch.no_grad():
            self.head.weight.div_(temperature)
            if self.head.bias is not None:
                self.head.bias.div_(temperature)


INTERCEPTS = ("none", "input", "head")


def intercept(config: dict) -> str:
    value = config["model"]["intercept"]
    if value not in INTERCEPTS:
        raise ValueError(f"model.intercept must be one of {INTERCEPTS}, got {value!r}")
    return value


def input_dim(config: dict, mask_only: bool = False) -> int:
    """Model input width: delta (and reference, unless data.reference is false) per unit plus any extra
    columns and, with data.distance, 7 distance inputs per regional head, or one indicator per unit for mask-only students; plus the constant input when
    intercept == 'input'."""
    from .data import DISTANCE_PER_HEAD

    data = config["data"]
    n_units = data["n_units"]
    width = n_units * (2 if data.get("reference", True) else 1) + len(data.get("extra_columns", []))
    if data.get("distance"):
        width += data["n_regional"] * DISTANCE_PER_HEAD
    return (n_units if mask_only else width) + int(intercept(config) == "input")


def build_model(config: dict, mask_only: bool = False, **overrides) -> GlassBox:
    params = {k: v for k, v in config["model"].items() if k != "intercept"} | overrides
    return GlassBox(input_dim(config, mask_only), head_bias=intercept(config) == "head", **params)


def exact_attribution(model: nn.Module, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-input contributions grad * x and the logits. In eval mode the contributions sum to the
    logit minus the head bias, if the model has one."""
    model.eval()
    probe = inputs.detach().clone().requires_grad_(True)
    logits = model(probe)[:, 0]
    gradients = torch.autograd.grad(logits.sum(), probe)[0]
    return (gradients * probe).detach(), logits.detach()
