"""DLinear (PLAN D12), ported from the official implementation.

Zeng, Chen, Zhang, Xu. "Are Transformers Effective for Time Series Forecasting?"
AAAI 2023. Code: https://github.com/cure-lab/LTSF-Linear (models/DLinear.py).

With ``individual=False`` the official model applies one shared pair of linear
layers to every channel, so it is exactly channel-independent: running it on
univariate windows (PLAN D2) computes the same function. The port keeps:

* the moving-average trend: AvgPool1d(kernel 25, stride 1) over the input padded
  at both ends by repeating the first/last value (kernel - 1) // 2 times;
* seasonal = input - trend;
* forecast = Linear_Seasonal(seasonal) + Linear_Trend(trend), each nn.Linear(L, H)
  with bias and PyTorch's default initialization (the official code's
  ``(1/seq_len) * ones`` weight initialization is commented out there).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from weight_agnostic.models.base import Forecaster


def moving_average(x: torch.Tensor, kernel: int) -> torch.Tensor:
    """Edge-replicated moving average along the last axis; same length as x (B, L)."""
    pad = (kernel - 1) // 2
    front = x[:, :1].expand(-1, pad)
    end = x[:, -1:].expand(-1, pad)
    padded = torch.cat([front, x, end], dim=1)
    return F.avg_pool1d(padded.unsqueeze(1), kernel_size=kernel, stride=1).squeeze(1)


class DLinear(Forecaster):
    def __init__(self, L: int, H: int, kernel: int = 25):
        super().__init__(L, H)
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"kernel must be odd and positive (output length L), got {kernel}")
        self.kernel = kernel
        self.linear_seasonal = nn.Linear(L, H)
        self.linear_trend = nn.Linear(L, H)

    def decompose(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(seasonal, trend), both (B, L)."""
        trend = moving_average(x, self.kernel)
        return x - trend, trend

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        seasonal, trend = self.decompose(x)
        return self.linear_seasonal(seasonal) + self.linear_trend(trend)

    def describe(self) -> dict:
        return {**super().describe(), "kernel": self.kernel, "individual": False}
