"""Channel-independent univariate sliding windows (PLAN D2).

A window is identified by (start, var): input rows [start, start+L) and target rows
[start+L, start+L+H) of variable ``var``. Windows of a split are those whose
targets lie entirely inside the split. Inputs may reach back into the previous
split, but never before row 0.

Canonical order is time-major, variable-minor: sorted by start, ties broken by
variable order. The D8 adaptation windows rely on this order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from weight_agnostic.data.datasets import get_split, variables_for
from weight_agnostic.data.splits import Split


@dataclass(frozen=True, eq=False)
class WindowIndex:
    dataset: str
    split: str
    L: int
    H: int
    start: np.ndarray  # (N,) int64, first input row
    var: np.ndarray  # (N,) int64, variable index into the dataset's variables (ett.VARIABLES for ETT)

    def __len__(self) -> int:
        return len(self.start)

    @property
    def target_start(self) -> np.ndarray:
        return self.start + self.L

    def input_rows(self) -> np.ndarray:
        return self.start[:, None] + np.arange(self.L)

    def target_rows(self) -> np.ndarray:
        return self.target_start[:, None] + np.arange(self.H)

    def subset(self, mask: np.ndarray) -> WindowIndex:
        return WindowIndex(self.dataset, self.split, self.L, self.H, self.start[mask], self.var[mask])


def make_windows(
    dataset: str,
    split: Split | str,
    L: int,
    H: int,
    n_vars: int | None = None,
) -> WindowIndex:
    """Every window of ``split`` (a name is looked up in ``dataset``'s splits: ETT D1 or Mackey-Glass
    D29); ``n_vars`` defaults to the dataset's variable count (7 for ETT, 1 for Mackey-Glass)."""
    split = get_split(dataset, split) if isinstance(split, str) else split
    n_vars = len(variables_for(dataset)) if n_vars is None else n_vars
    if L <= 0 or H <= 0:
        raise ValueError("L and H must be positive")
    first_target = max(split.start, L)  # inputs cannot start before row 0
    starts = np.arange(first_target - L, split.end - L - H + 1, dtype=np.int64)
    if starts.size == 0:
        raise ValueError(f"split {split.name} too short for L={L}, H={H}")
    start = np.repeat(starts, n_vars)
    var = np.tile(np.arange(n_vars, dtype=np.int64), starts.size)
    idx = WindowIndex(dataset, split.name, L, H, start, var)
    # Guard the defining property: no target row outside its own split.
    assert idx.target_start.min() >= split.start and idx.target_start.max() + H <= split.end
    return idx


def gather(values: np.ndarray, index: WindowIndex) -> tuple[np.ndarray, np.ndarray]:
    """Slice (inputs (N, L), targets (N, H)) from a (rows, vars) array."""
    col = index.var[:, None]
    return values[index.input_rows(), col], values[index.target_rows(), col]


def zero_variance_inputs(x_raw: np.ndarray) -> np.ndarray:
    """Windows whose raw input is exactly constant (PLAN D5 secondary metric).

    Uses max == min on raw float64 values, which is exact, unlike a std threshold.
    """
    return x_raw.max(axis=1) == x_raw.min(axis=1)
