"""Which splits, variables, and D15 selection dataset a dataset name has.

ETT (D1, D2) and the Mackey-Glass regimes (D28, D29) share one windowing, normalization, and
evaluation path; only these facts differ. Every name that is not a Mackey-Glass regime keeps the
ETT behaviour exactly (the ETT splits and its 7 variables), as before this registry existed.
"""

from __future__ import annotations

from weight_agnostic.data import ett, mackey_glass
from weight_agnostic.data.splits import SPLITS, Split, get_split as _ett_split


def is_mackey_glass(name: str) -> bool:
    return name in mackey_glass.DATASETS


def splits_for(name: str) -> dict[str, Split]:
    return mackey_glass.SPLITS if is_mackey_glass(name) else SPLITS


def get_split(name: str, split: str) -> Split:
    """Dataset ``name``'s split ``split``."""
    if not is_mackey_glass(name):
        return _ett_split(split)
    try:
        return mackey_glass.SPLITS[split]
    except KeyError:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(mackey_glass.SPLITS)}") from None


def variables_for(name: str) -> tuple[str, ...]:
    return mackey_glass.VARIABLES if is_mackey_glass(name) else ett.VARIABLES


def selection_dataset(train_dataset: str) -> str:
    """The one dataset whose val split D15 selections use: ETTh1 (D15), or tau = 17 (D29)."""
    return mackey_glass.SOURCE if is_mackey_glass(train_dataset) else "ETTh1"
