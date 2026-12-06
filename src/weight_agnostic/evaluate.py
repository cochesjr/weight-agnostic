"""Score any forecaster on any (dataset, split) (PLAN D4).

Unit path: raw -> source-z -> model -> source-z forecast -> raw -> evaluated-z.
"source" is the dataset the model was trained on, whose train statistics shaped
its inputs. Metrics are in z-units of the *evaluated* dataset's own train split,
so a cross-station error and a same-station error share units (needed by the
D17 shift gap). Raw-unit forecasts are kept too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from weight_agnostic.data.ett import ETTSeries
from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.windows import WindowIndex, gather, make_windows, zero_variance_inputs
from weight_agnostic.metrics import summarize
from weight_agnostic.models.base import Forecaster


@dataclass(eq=False)
class EvalResult:
    dataset: str
    split: str
    source: str
    alpha: float
    index: WindowIndex
    pred_raw: np.ndarray  # (N, H) float64
    target_raw: np.ndarray
    pred_z: np.ndarray  # evaluated-dataset z-units
    target_z: np.ndarray
    flat_input: np.ndarray  # (N,) bool
    metrics: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Unique per evaluation setting, so several alphas/horizons/sources can share a run."""
        return f"{self.dataset}_{self.split}_H{self.index.H}_from-{self.source}_alpha{self.alpha:g}"

    def save_predictions(self, path: Path) -> None:
        np.savez_compressed(
            path,
            start=self.index.start,
            var=self.index.var,
            pred_raw=self.pred_raw,
            target_raw=self.target_raw,
            pred_z=self.pred_z,
            target_z=self.target_z,
            flat_input=self.flat_input,
        )

    def summary(self) -> dict:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "source": self.source,
            "alpha": self.alpha,
            "L": self.index.L,
            "H": self.index.H,
            "n_windows": len(self.index),
            "metrics": self.metrics,
        }


@torch.no_grad()
def predict_z(
    model: Forecaster,
    x_z: np.ndarray,
    device: torch.device | str = "cpu",
    batch_size: int = 8192,
    alpha: float = 1.0,
) -> np.ndarray:
    """Run the model on source-z inputs (float32 on device); return float64 forecasts.

    ``x_z`` may already be a float32 tensor on ``device`` (``PreparedSplit``); converting
    it is then a no-op, so both paths feed the model identical batches.
    """
    was_training = model.training
    model.eval()
    try:
        x = torch.as_tensor(x_z, dtype=torch.float32, device=device)
        out = [model(x[i : i + batch_size], alpha=alpha) for i in range(0, len(x), batch_size)]
        return torch.cat(out).double().cpu().numpy()
    finally:
        model.train(was_training)


class PreparedSplit:
    """One (dataset, split)'s windows prepared for scoring, so many forecasts can reuse them.

    ``evaluate`` is exactly ``PreparedSplit(...).evaluate(model, alpha)``. Derived runs that
    score one split at many alphas or weight perturbations (Phase 5 alpha modes) build this
    once: the windows, the source-z inputs on the device, the evaluated-z targets and the
    flat-input mask are computed a single time, and every forecast goes through the same
    arithmetic as ``evaluate``, so the results are bit-identical.
    """

    def __init__(self, series: ETTSeries, split: str, source_norm: Normalizer, eval_norm: Normalizer,
                 L: int, H: int, device: torch.device | str = "cpu"):  # fmt: skip
        for role, norm in (("source", source_norm), ("eval", eval_norm)):
            if norm.split != "train":
                raise ValueError(f"{role} normalizer was fitted on {norm.split!r}; only train is allowed")
        if eval_norm.dataset != series.name:
            raise ValueError(
                f"metrics must use {series.name}'s own train statistics, got {eval_norm.dataset}'s"
            )
        self.dataset, self.split, self.device = series.name, split, device
        self.source_norm, self.eval_norm = source_norm, eval_norm
        self.index = make_windows(series.name, split, L, H)
        x_raw, self.target_raw = gather(series.values, self.index)
        x_src = source_norm.to_z(x_raw, self.index.var)
        self.x = torch.as_tensor(x_src, dtype=torch.float32, device=device)  # what predict_z feeds the model
        self.target_z = eval_norm.to_z(self.target_raw, self.index.var)
        self.flat = zero_variance_inputs(x_raw)
        self.variables = series.variables

    def forecast(self, model: Forecaster, alpha: float = 1.0, batch_size: int = 8192) -> np.ndarray:
        """The model's source-z forecasts (float64), exactly as ``evaluate`` computes them."""
        if (model.L, model.H) != (self.index.L, self.index.H):
            raise ValueError(f"model has L, H = {model.L}, {model.H}; split prepared for "
                             f"{self.index.L}, {self.index.H}")  # fmt: skip
        return predict_z(model, self.x, device=self.device, batch_size=batch_size, alpha=alpha)

    def result(self, pred_src: np.ndarray, alpha: float = 1.0) -> EvalResult:
        """Score source-z forecasts ``pred_src`` (N, H) on this split."""
        pred_raw = self.source_norm.from_z(pred_src, self.index.var)
        pred_z = self.eval_norm.to_z(pred_raw, self.index.var)
        result = EvalResult(
            dataset=self.dataset,
            split=self.split,
            source=self.source_norm.dataset,
            alpha=alpha,
            index=self.index,
            pred_raw=pred_raw,
            target_raw=self.target_raw,
            pred_z=pred_z,
            target_z=self.target_z,
            flat_input=self.flat,
        )
        result.metrics = summarize(pred_z, self.target_z, self.index.var, self.flat, self.variables)
        return result

    def evaluate(self, model: Forecaster, alpha: float = 1.0, batch_size: int = 8192) -> EvalResult:
        return self.result(self.forecast(model, alpha, batch_size), alpha)


def evaluate(
    model: Forecaster,
    series: ETTSeries,
    split: str,
    source_norm: Normalizer,
    eval_norm: Normalizer,
    device: torch.device | str = "cpu",
    batch_size: int = 8192,
    alpha: float = 1.0,
) -> EvalResult:
    prepared = PreparedSplit(series, split, source_norm, eval_norm, model.L, model.H, device)
    return prepared.evaluate(model, alpha=alpha, batch_size=batch_size)
