"""A single linear map from input to forecast: the minimal trainable model.

Used by the trainer gate tests (single-batch overfitting) and, bias-free, by the
RevIN flat-input test (PLAN Phase 2 gate).
"""

from __future__ import annotations

import torch
from torch import nn

from weight_agnostic.models.base import Forecaster


class LinearForecaster(Forecaster):
    def __init__(self, L: int, H: int, bias: bool = True):
        super().__init__(L, H)
        self.bias = bias
        self.linear = nn.Linear(L, H, bias=bias)

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        return self.linear(x)

    def describe(self) -> dict:
        return {**super().describe(), "bias": self.bias}
