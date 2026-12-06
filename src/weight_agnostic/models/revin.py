"""Non-affine reversible instance normalization (PLAN D6).

Kim et al., "Reversible Instance Normalization for Accurate Time-Series
Forecasting against Distribution Shift", ICLR 2022. As in the reference code,
each input window is normalized by its own mean and sqrt(var + eps) (population
variance, statistics detached), the wrapped model runs on the normalized window,
and its forecast is mapped back with the same statistics. There are no affine
parameters, so the wrapper adds no trained weights.

The wrapper's input and output are global z-units, like every Forecaster, so the
D14 loss is computed after de-normalization. Consequences:

* For a > 0, f(a x + b) = a f(x) + b up to the eps term, which is negligible
  when a * std(x) >> sqrt(eps).
* A flat window normalizes to zeros; a bias-free inner model then forecasts
  exactly the window mean.
"""

from __future__ import annotations

import torch

from weight_agnostic.models.base import Forecaster


class RevIN(Forecaster):
    def __init__(self, inner: Forecaster, eps: float = 1e-5):
        super().__init__(inner.L, inner.H)
        if eps < 0:
            raise ValueError("eps must be non-negative")
        self.inner = inner
        self.eps = eps

    @property
    def supports_alpha(self) -> bool:  # alpha belongs to the wrapped model (D11)
        return self.inner.supports_alpha

    @property
    def fit_method(self) -> str:  # the wrapper adds no trained weights
        return self.inner.fit_method

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        mean = x.mean(dim=1, keepdim=True).detach()
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        return (x - mean) / std, (mean, std)

    @staticmethod
    def denormalize(z: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mean, std = stats
        return z * std + mean

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        z, stats = self.normalize(x)
        return self.denormalize(self.inner(z, alpha=alpha), stats)

    def describe(self) -> dict:
        return {"class": "RevIN", "affine": False, "eps": self.eps, "L": self.L, "H": self.H,
                "n_params": sum(p.numel() for p in self.parameters()),
                "inner": self.inner.describe()}  # fmt: skip
