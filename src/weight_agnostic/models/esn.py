"""Echo state network baseline (PLAN D12, D13), implemented in-house.

Jaeger, "The 'echo state' approach to analysing and training recurrent neural
networks", GMD Report 148, 2001; Lukoševičius, "A Practical Guide to Applying Echo
State Networks", Neural Networks: Tricks of the Trade, 2012 (leaky-integrator form,
hyperparameters, ridge readout).

Per window, from a zero state (reset for every window, D13):

    s_t = (1 - leak) * s_{t-1} + leak * tanh(W_in [u_t; 1] + W s_{t-1}),   t = 1..L
    forecast = [s_L; 1] @ W_out                                            (H outputs)

* W (units x units): dense, entries U(-1, 1), rescaled so its spectral radius is
  ``spectral_radius``. W_in (units x 2): entries U(-1, 1) times ``input_scaling``;
  its second column multiplies a constant 1 (the input bias). Both are fixed
  buffers drawn from the global torch RNG, which ``train_run`` seeds with the run
  seed, so the reservoir seed is the run seed (D13).
* W_out ((units + 1) x H) is the only trained part, a non-gradient parameter fitted
  in closed form by ``train.fit_ridge``. Its last row is the readout bias.

Under RevIN (D6) the reservoir reads the RevIN-normalized window and W_out produces
a normalized forecast. The ridge fit weights each window by its RevIN variance
(sigma^2 + eps), which makes its data term exactly the D14 loss (D13).
"""

from __future__ import annotations

import torch
from torch import nn

from weight_agnostic.models.base import Forecaster


def max_abs_eigenvalue(w: torch.Tensor) -> float:
    return float(torch.linalg.eigvals(w.detach().double().cpu()).abs().max())


class ESN(Forecaster):
    fit_method = "ridge"

    def __init__(self, L: int, H: int, units: int = 500, spectral_radius: float = 0.9,
                 leak: float = 0.3, input_scaling: float = 1.0):  # fmt: skip
        super().__init__(L, H)
        if units <= 0 or spectral_radius <= 0 or input_scaling <= 0 or not 0 < leak <= 1:
            raise ValueError(f"bad ESN hyperparameters: units={units}, spectral_radius={spectral_radius}, "
                             f"leak={leak}, input_scaling={input_scaling}")  # fmt: skip
        self.units = units
        self.rho = float(spectral_radius)
        self.leak = float(leak)
        self.input_scaling = float(input_scaling)
        w = torch.rand(units, units, dtype=torch.float64) * 2 - 1
        w *= self.rho / max_abs_eigenvalue(w)
        w_in = (torch.rand(units, 2, dtype=torch.float64) * 2 - 1) * self.input_scaling
        self.register_buffer("w_res", w.float())
        self.register_buffer("w_in", w_in.float())
        self.readout = nn.Parameter(torch.zeros(units + 1, H), requires_grad=False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """[s_L; 1] for each window: (B, units + 1)."""
        s = x.new_zeros(x.shape[0], self.units)
        w_u, w_b = self.w_in[:, 0], self.w_in[:, 1]
        w_t = self.w_res.T
        for t in range(x.shape[1]):
            pre = x[:, t : t + 1] * w_u + w_b + s @ w_t
            s = (1 - self.leak) * s + self.leak * torch.tanh(pre)
        return torch.cat([s, s.new_ones(s.shape[0], 1)], dim=1)

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        return self.features(x) @ self.readout

    def describe(self) -> dict:
        return {**super().describe(), "units": self.units, "spectral_radius": self.rho, "leak": self.leak,
                "input_scaling": self.input_scaling, "input_bias": True,
                "n_fixed": self.units * self.units + 2 * self.units}  # fmt: skip
