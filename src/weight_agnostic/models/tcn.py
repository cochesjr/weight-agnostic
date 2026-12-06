"""Dense bias-free dilated TCN (PLAN D9-D11), the network the masks are later learned over.

Architecture (proposal §3, after Bai, Kolter, Koltun 2018, "An Empirical Evaluation of
Generic Convolutional and Recurrent Networks for Sequence Modeling"):

    x (B, L) -> conv(1->C, k=5, d=1) -> tanh -> conv(C->C, k=5, d=2) -> tanh
             -> conv(C->C, k=5, d=4) -> tanh -> flatten (B, C*L) -> linear(C*L -> H)

* No biases and no normalization layers anywhere, so the network is a composition
  of four linear maps and three odd activations: negating every weight leaves the
  output unchanged (two sign flips cancel through the odd tanh layers).
* "Same" zero padding (d * (k - 1) / 2 per side), so every layer keeps length L and
  the output layer reads the whole C x L feature map (D10). Receptive field 29 steps.
* Parameters: 5C + 2 * 5C^2 + L*H*C = 5C + 10C^2 + 2304C at L=96, H=24 (D10).
* ``alpha`` (D11) is the shared-weight scale: every weight of every layer is
  multiplied by alpha in the forward pass. It is 1 for the dense baseline; the
  masked conditions train and evaluate over a range of alpha.
* Initialization: zero-mean normal with the layer's Kaiming standard deviation
  sigma_l = sqrt(2 / fan_in) (He et al. 2015), the same sigma_l that scales the
  frozen weights of the masked conditions (proposal §3). ``kaiming_std`` is the
  single definition of sigma_l.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from weight_agnostic.models.base import Forecaster

KERNEL = 5
DILATIONS = (1, 2, 4)
# The training set of shared-weight values of condition (4) (proposal §3, PLAN D21), also
# the alpha-ensemble of evaluation mode (e) (D23).
ALPHA_SET = (0.5, 1.0, 1.5, 2.0)


def kaiming_std(weight: torch.Tensor) -> float:
    """sigma_l = sqrt(2 / fan_in) for a linear (out, in) or conv (out, in, k) weight."""
    fan_in = math.prod(weight.shape[1:])
    return math.sqrt(2.0 / fan_in)


def tcn_param_count(width: int, L: int, H: int, kernel: int = KERNEL, n_conv: int = len(DILATIONS)) -> int:
    """D10: kernel*C (first conv) + (n_conv - 1) * kernel*C^2 + L*C*H (output layer)."""
    return kernel * width + (n_conv - 1) * kernel * width**2 + L * width * H


class TCN(Forecaster):
    supports_alpha = True

    def __init__(self, L: int, H: int, width: int = 128, kernel: int = KERNEL,
                 dilations: tuple[int, ...] = DILATIONS):  # fmt: skip
        super().__init__(L, H)
        if width <= 0:
            raise ValueError(f"width must be positive, got {width}")
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"kernel must be odd and positive for 'same' padding, got {kernel}")
        self.width = width
        self.kernel = kernel
        self.dilations = tuple(int(d) for d in dilations)
        chans = [1] + [width] * len(self.dilations)
        self.convs = nn.ParameterList(
            nn.Parameter(torch.empty(chans[i + 1], chans[i], kernel)) for i in range(len(self.dilations))
        )
        self.out = nn.Parameter(torch.empty(H, width * L))  # (out, in), like nn.Linear.weight
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for w in [*self.convs, self.out]:
            w.normal_(0.0, kaiming_std(w))

    def weights(self) -> list[torch.Tensor]:
        """Every weight tensor, input layer first (the masks of later conditions apply to these)."""
        return [*self.convs, self.out]

    def effective_weights(self, alpha: float) -> list[torch.Tensor]:
        """The weights the forward pass uses, input layer first: alpha * W.

        The forward pass reads its weights only through this method, so ``MaskedTCN``
        overrides it (alpha * W * M(S), D18) and shares everything else.
        """
        return [alpha * w for w in self.weights()]

    def _conv_stack(self, x: torch.Tensor, convs: list[torch.Tensor]) -> torch.Tensor:
        h = x.unsqueeze(1)  # (B, 1, L)
        for w, d in zip(convs, self.dilations):
            h = torch.tanh(F.conv1d(h, w, padding=d * (self.kernel - 1) // 2, dilation=d))
        return h

    def feature_map(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Output of the last tanh layer: (B, C, L)."""
        return self._conv_stack(x, self.effective_weights(alpha)[:-1])

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        *convs, out = self.effective_weights(alpha)
        return F.linear(self._conv_stack(x, convs).flatten(1), out)

    def describe(self) -> dict:
        return {**super().describe(), "width": self.width, "kernel": self.kernel,
                "dilations": list(self.dilations), "bias": False, "init": "kaiming_normal_fan_in"}  # fmt: skip
