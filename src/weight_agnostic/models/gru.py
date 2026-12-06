"""GRU baseline (PLAN D12; Cho et al. 2014).

One GRU layer (hidden 128) reads the input window one step at a time from a zero
initial state; its last hidden state goes through a linear layer to all H outputs
at once (direct multi-step, D2). Biases and PyTorch's default initialization are
kept: unlike the TCN, the GRU is not part of the masked family.
"""

from __future__ import annotations

import torch
from torch import nn

from weight_agnostic.models.base import Forecaster


class GRUForecaster(Forecaster):
    def __init__(self, L: int, H: int, hidden: int = 128):
        super().__init__(L, H)
        if hidden <= 0:
            raise ValueError(f"hidden must be positive, got {hidden}")
        self.hidden = hidden
        self.gru = nn.GRU(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, H)

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        _, h_last = self.gru(x.unsqueeze(-1))  # h_last: (1, B, hidden)
        return self.head(h_last[0])

    def describe(self) -> dict:
        return {**super().describe(), "hidden": self.hidden, "layers": 1}
