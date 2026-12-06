"""Masked TCN: conditions (2)-(4) of proposal §3 on the dense TCN (PLAN D18-D20).

Each layer l keeps frozen weights W_l (buffers) and learns scores S_l (the only
parameters). The forward pass uses W_eff = alpha * W_l * M(S_l), where M keeps the
m_l = ceil(k * n_l) highest raw scores of the layer (edge-popup, Ramanujan et al. 2020,
"What's Hidden in a Randomly Weighted Neural Network?"). The mask has no gradient, so the
straight-through estimator passes dL/dW_eff through it: dL/dS = alpha * W * dL/dW_eff.

* Every layer is masked, the output layer included, each with its own top-k (D18).
  m_l is computed in integer arithmetic from k in hundredths. Equal scores go to the
  lower flat index, so the mask is a deterministic function of the scores alone.
* Frozen weights share the dense TCN's draw (D19): at run seed s, the model draws its
  weights exactly as ``TCN`` does (``TCN.__init__``, same layer order), then
  ``weights="kaiming"`` (condition 2) keeps those N(0, sigma_l^2) values and
  ``weights="signed_constant"`` (conditions 3 and 4) keeps sigma_l * sign(w0), with
  sign(0) = +1. Scores are drawn afterwards from the same RNG, i.i.d. U(SCORE_INIT).
* Conditions (3) and (4) are the same model; they differ only in the training alphas
  (``TrainConfig.train_alphas``, D21).

The forward pass, ``feature_map`` and alpha handling are the dense TCN's: this class
only overrides ``weights`` (the frozen tensors) and ``effective_weights``.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from weight_agnostic.models.tcn import DILATIONS, KERNEL, TCN, kaiming_std

WEIGHT_MODES = ("kaiming", "signed_constant")
# Score initialization U(low, high) (D19). D20 allows one change of this scale, decided on
# the D22 toy task before any ETT run; see PLAN Phase 4.
SCORE_INIT = (0.0, 1.0)


def k_hundredths(k: float) -> int:
    """k as an integer number of hundredths, 1..100 (D18); refuses finer values."""
    pct = round(k * 100)
    if not 1 <= pct <= 100 or not math.isclose(k * 100, pct, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"k must be a multiple of 0.01 in (0, 1], got {k}")
    return pct


def mask_size(k_pct: int, n: int) -> int:
    """m = ceil(k * n) with k = k_pct / 100, in integer arithmetic."""
    return -(-k_pct * n // 100)


def top_k_mask(scores: torch.Tensor, m: int) -> torch.Tensor:
    """Boolean mask of the ``m`` highest raw scores; equal scores go to the lower flat index.

    A stable descending sort keeps equal scores in index order, so the result is a
    deterministic function of ``scores`` on every device.
    """
    flat = scores.detach().flatten()
    order = torch.sort(flat, descending=True, stable=True).indices
    mask = torch.zeros(flat.shape, dtype=torch.bool, device=flat.device)
    return mask.index_fill_(0, order[:m], True).view_as(scores)  # no host-to-device copy, unlike mask[i] = True


class _StraightThroughMask(torch.autograd.Function):
    """forward: weight * mask; backward: dL/dscores = weight * dL/dout (weight = alpha * W, mask = M(scores))."""

    @staticmethod
    def forward(ctx, scores: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight)
        return torch.where(mask, weight, torch.zeros((), dtype=weight.dtype, device=weight.device))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (weight,) = ctx.saved_tensors
        return grad_out * weight, None, None


class MaskedTCN(TCN):
    def __init__(self, L: int, H: int, width: int = 128, k: float = 0.5, weights: str = "signed_constant",
                 kernel: int = KERNEL, dilations: tuple[int, ...] = DILATIONS):  # fmt: skip
        if weights not in WEIGHT_MODES:
            raise ValueError(f"weights must be one of {WEIGHT_MODES}, got {weights!r}")
        k_pct = k_hundredths(k)
        super().__init__(L, H, width=width, kernel=kernel, dilations=dilations)  # the dense D10 draw (D19)
        drawn = [w.detach().clone() for w in (*self.convs, self.out)]
        del self.convs, self.out
        self.k, self.k_pct = k, k_pct
        self.weight_mode = weights
        for i, w0 in enumerate(drawn):
            if weights == "signed_constant":
                sign = torch.where(w0 >= 0, 1.0, -1.0).to(w0.dtype)  # sign(0) = +1
                w0 = kaiming_std(w0) * sign
            self.register_buffer(f"weight{i}", w0)
        low, high = SCORE_INIT
        self.scores = nn.ParameterList(nn.Parameter(torch.empty_like(w).uniform_(low, high)) for w in drawn)
        self.mask_sizes = tuple(mask_size(self.k_pct, w.numel()) for w in drawn)

    def weights(self) -> list[torch.Tensor]:
        """The frozen weight tensors, input layer first."""
        return [getattr(self, f"weight{i}") for i in range(len(self.scores))]

    def masks(self) -> list[torch.Tensor]:
        """The current boolean masks, input layer first, recomputed from the scores on every call.

        Not cached: a cache keyed on the scores' version counters goes stale under fused
        optimizers and ``.data`` edits, and it saved about 10 ms per condition-(4) epoch.
        """
        return [top_k_mask(s, m) for s, m in zip(self.scores, self.mask_sizes)]

    def effective_weights(self, alpha: float) -> list[torch.Tensor]:
        """alpha * W * M(S) per layer, with the straight-through gradient to the scores (D20)."""
        return [_StraightThroughMask.apply(s, alpha * w, mk)
                for s, w, mk in zip(self.scores, self.weights(), self.masks())]  # fmt: skip

    def describe(self) -> dict:
        return {**super().describe(), "k": self.k, "weights": self.weight_mode, "score_init": list(SCORE_INIT),
                "init": "dense_tcn_draw", "mask_sizes": list(self.mask_sizes),
                "n_frozen": sum(w.numel() for w in self.weights())}  # fmt: skip
