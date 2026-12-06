"""Global per-variable z-scoring with train-split statistics (PLAN D3, D4).

Statistics follow sklearn's StandardScaler as used by the Informer/DLinear code:
mean and population std (ddof=0) over the train split rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from weight_agnostic.data.datasets import splits_for, variables_for
from weight_agnostic.data.ett import ETTSeries
from weight_agnostic.data.splits import Split


@dataclass(frozen=True, eq=False)
class Normalizer:
    dataset: str  # dataset whose statistics these are
    split: str  # split the statistics were fitted on; evaluate() accepts only "train"
    mean: np.ndarray  # (n_vars,) float64: 7 for ETT, 1 for Mackey-Glass
    std: np.ndarray  # (n_vars,) float64

    @classmethod
    def fit(cls, series: ETTSeries, split: Split | None = None) -> Normalizer:
        """Statistics over ``split``'s rows, by default the dataset's own train split (D1 or D29)."""
        split = splits_for(series.name)["train"] if split is None else split
        # Contiguous copy: bit-identical statistics regardless of the caller's memory layout.
        rows = np.ascontiguousarray(series.values[split.start : split.end], dtype=np.float64)
        mean = rows.mean(axis=0)
        std = rows.std(axis=0, ddof=0)
        if not (std > 0).all():
            raise ValueError(f"{series.name}: zero train std for {np.array(variables_for(series.name))[std <= 0]}")
        mean.setflags(write=False)
        std.setflags(write=False)
        return cls(dataset=series.name, split=split.name, mean=mean, std=std)

    def _stats(self, var: np.ndarray | None, ndim: int) -> tuple[np.ndarray, np.ndarray]:
        if var is None:  # x is (..., 7): one column per variable
            return self.mean, self.std
        var = np.asarray(var)
        shape = var.shape + (1,) * (ndim - var.ndim)  # broadcast over trailing time axes
        return self.mean[var].reshape(shape), self.std[var].reshape(shape)

    def to_z(self, x: np.ndarray, var: np.ndarray | None = None) -> np.ndarray:
        """Raw -> z. With ``var``, x is (N, T) and row n belongs to variable var[n]."""
        x = np.asarray(x, dtype=np.float64)
        mean, std = self._stats(var, x.ndim)
        return (x - mean) / std

    def from_z(self, z: np.ndarray, var: np.ndarray | None = None) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        mean, std = self._stats(var, z.ndim)
        return z * std + mean

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "mean": dict(zip(variables_for(self.dataset), self.mean.tolist(), strict=True)),
            "std": dict(zip(variables_for(self.dataset), self.std.tolist(), strict=True)),
        }
