"""Common interface for every forecaster.

A forecaster maps a batch of univariate input windows (B, L) to direct
multi-step forecasts (B, H), with no autoregressive rollout (PLAN D2). It receives
inputs in source-z units and returns forecasts in the same units.

``alpha`` is the shared-weight scale (PLAN D11). Only the TCN family uses it;
every other model sets ``supports_alpha = False`` and rejects alpha != 1 instead
of silently ignoring it.

``fit_method`` says how ``runner.train_run`` fits the model: "gradient" (Adam on
the D14 loss, ``train.fit``) or "ridge" (closed-form readout, ``train.fit_ridge``).
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn


class Forecaster(nn.Module):
    supports_alpha: ClassVar[bool] = False
    fit_method: ClassVar[str] = "gradient"

    def __init__(self, L: int, H: int):
        super().__init__()
        if L <= 0 or H <= 0:
            raise ValueError("L and H must be positive")
        self.L = L
        self.H = H

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.L:
            raise ValueError(f"expected input (B, {self.L}), got {tuple(x.shape)}")
        if not self.supports_alpha and alpha != 1.0:
            raise ValueError(f"{type(self).__name__} has no shared-weight scale; got alpha={alpha}")
        y = self._forward(x, alpha)
        if y.shape != (x.shape[0], self.H):
            raise RuntimeError(f"{type(self).__name__} returned {tuple(y.shape)}, expected (B, {self.H})")
        return y

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        raise NotImplementedError

    def describe(self) -> dict:
        """Constructor arguments and parameter count, stored in run records."""
        return {
            "class": type(self).__name__,
            "L": self.L,
            "H": self.H,
            "n_params": sum(p.numel() for p in self.parameters()),
        }
