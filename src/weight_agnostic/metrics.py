"""Forecast metrics (PLAN D16) and the shift gap (PLAN D17).

All error computations run in float64. Every window has the same horizon H, so
pooled means over windows equal the mean over all (window, step) pairs.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

from weight_agnostic.data.ett import VARIABLES


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(d * d))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(np.abs(d)))


def window_errors(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-window squared and absolute error, each averaged over the horizon: (N,), (N,)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"pred {pred.shape} and target {target.shape} must be equal (N, H)")
    d = pred - target
    return np.mean(d * d, axis=1), np.mean(np.abs(d), axis=1)


def _pooled(se: np.ndarray, ae: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"mse": float("nan"), "mae": float("nan"), "n_windows": 0}
    return {"mse": float(se[mask].mean()), "mae": float(ae[mask].mean()), "n_windows": n}


def summarize(
    pred: np.ndarray,
    target: np.ndarray,
    var: np.ndarray,
    flat_input: np.ndarray,
    variables: Sequence[str] = VARIABLES,
) -> dict:
    """Every D16 metric for one (model, dataset, split) evaluation.

    * ``all``: headline, pooled over every window of every variable.
    * ``OT``: oil temperature only.
    * ``per_variable``: one entry per variable.
    * ``nonflat`` / ``nonflat_per_variable``: the D5 secondary metric, which drops
      windows whose raw input has zero variance (pooled over the remaining windows).
    """
    se, ae = window_errors(pred, target)
    var = np.asarray(var)
    keep = ~np.asarray(flat_input, dtype=bool)
    every = np.ones_like(keep)
    per_var = {v: _pooled(se, ae, var == j) for j, v in enumerate(variables)}
    nonflat_per_var = {v: _pooled(se, ae, (var == j) & keep) for j, v in enumerate(variables)}
    nonflat = _pooled(se, ae, keep)
    nonflat["n_excluded"] = int((~keep).sum())
    return {
        "all": _pooled(se, ae, every),
        "OT": per_var["OT"] if "OT" in per_var else None,
        "per_variable": per_var,
        "nonflat": nonflat,
        "nonflat_per_variable": nonflat_per_var,
    }


def seed_stats(values: Sequence[float]) -> dict:
    """Mean and sample std (ddof=1) over seeds. std is NaN for a single seed."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("no values")
    std = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    return {"mean": float(v.mean()), "std": std, "n": int(v.size)}


def shift_gap(cross_mse: Sequence[float], target_mse: Sequence[float]) -> dict:
    """D17 shift gap from per-seed all-variable target-test MSEs.

    cross_mse: models trained on the source, evaluated on the target test split.
    target_mse: the same model class trained on the target.
    Ratio of seed means; the uncertainty band is the min and max ratio over all seed pairs.
    """
    c = np.asarray(cross_mse, dtype=np.float64)
    t = np.asarray(target_mse, dtype=np.float64)
    if c.size == 0 or t.size == 0:
        raise ValueError("need at least one seed on each side")
    pairs = [a / b for a, b in itertools.product(c, t)]
    return {
        "ratio": float(c.mean() / t.mean()),
        "pair_min": float(min(pairs)),
        "pair_max": float(max(pairs)),
        "n_pairs": len(pairs),
    }
