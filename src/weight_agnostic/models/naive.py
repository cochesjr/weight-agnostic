"""Training-free baselines (PLAN D12).

Both forecasts are equivariant under affine maps of the input, so they give the
same raw-unit forecast whichever normalization is applied around them.
"""

from __future__ import annotations

import torch

from weight_agnostic.models.base import Forecaster


class Persistence(Forecaster):
    """Repeat the last observed value H times (the DLinear paper's "Repeat")."""

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        return x[:, -1:].expand(-1, self.H).clone()


class SeasonalNaive(Forecaster):
    """y[h] = x[L - period + (h mod period)]: the last full period, tiled to fill H."""

    def __init__(self, L: int, H: int, period: int = 24):
        super().__init__(L, H)
        if not 0 < period <= L:
            raise ValueError(f"period must be in (0, L={L}], got {period}")
        self.period = period
        idx = (L - period) + torch.arange(H) % period
        self.register_buffer("idx", idx, persistent=False)

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        return x[:, self.idx]

    def describe(self) -> dict:
        return {**super().describe(), "period": self.period}


NAIVE_MODELS = {"persistence": Persistence, "seasonal_naive": SeasonalNaive}
