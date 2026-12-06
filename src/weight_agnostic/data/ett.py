"""Loading and validation of the ETT-small hourly datasets.

Values are parsed as float64; every number equals Python's ``float()`` of the
CSV text (pandas >= 3 parses round-trip exactly; a test guards this). Arrays are read-only to prevent accidental
in-place edits of the raw series.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from weight_agnostic.paths import DATA_DIR

VARIABLES: tuple[str, ...] = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
DATASETS: tuple[str, ...] = ("ETTh1", "ETTh2")
N_ROWS = 17_420
FIRST_TIMESTAMP = pd.Timestamp("2016-07-01 00:00:00")
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# SHA-256 of the files as stored in git (LF line endings, enforced by .gitattributes).
EXPECTED_SHA256: dict[str, str] = {
    "ETTh1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
}


class DataValidationError(ValueError):
    """Raised when a dataset file does not meet the expected format."""


@dataclass(frozen=True, eq=False)
class ETTSeries:
    """One ETT dataset: raw values (rows x variables) and hourly timestamps."""

    name: str
    timestamps: pd.DatetimeIndex
    values: np.ndarray  # (N_ROWS, 7) float64, read-only, raw units
    path: Path
    sha256: str

    @property
    def variables(self) -> tuple[str, ...]:
        return VARIABLES

    @property
    def n_rows(self) -> int:
        return self.values.shape[0]

    def column(self, variable: str) -> np.ndarray:
        return self.values[:, VARIABLES.index(variable)]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return Path(data_dir) / f"{name}.csv"


def validate_frame(df: pd.DataFrame, name: str = "<frame>") -> pd.DatetimeIndex:
    """Check structure and content of a raw ETT frame; return the parsed timestamps.

    Collects every problem before raising, so one run reports all defects.
    """
    problems: list[str] = []
    expected_cols = ["date", *VARIABLES]
    if list(df.columns) != expected_cols:
        problems.append(f"columns {list(df.columns)} != expected {expected_cols}")
    if len(df) != N_ROWS:
        problems.append(f"{len(df)} rows, expected {N_ROWS}")
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        problems.append(f"{n_missing} missing values")

    timestamps = None
    if "date" in df.columns:
        try:
            timestamps = pd.DatetimeIndex(pd.to_datetime(df["date"], format=TIMESTAMP_FORMAT))
        except (ValueError, TypeError) as e:
            problems.append(f"unparseable timestamps: {e}")
    if timestamps is not None and len(timestamps) > 0:
        if timestamps[0] != FIRST_TIMESTAMP:
            problems.append(f"first timestamp {timestamps[0]}, expected {FIRST_TIMESTAMP}")
        # Compare Timedeltas, not raw integers: pandas 3 may parse at s/us resolution.
        steps = timestamps[1:] - timestamps[:-1]
        bad = np.flatnonzero(np.asarray(steps != pd.Timedelta(hours=1)))
        if bad.size:
            problems.append(
                f"{bad.size} non-hourly steps, first after row {bad[0]} ({timestamps[bad[0]]})"
            )

    present = [v for v in VARIABLES if v in df.columns]
    for v in present:
        col = df[v]
        if not pd.api.types.is_float_dtype(col):
            problems.append(f"column {v} has non-float dtype {col.dtype}")
        elif not np.isfinite(col.to_numpy(dtype=np.float64, na_value=np.nan)[~col.isna()]).all():
            problems.append(f"column {v} has non-finite values")

    if problems:
        raise DataValidationError(f"{name}: " + "; ".join(problems))
    assert timestamps is not None
    return timestamps


def load_ett(name: str, data_dir: Path = DATA_DIR, verify_checksum: bool = True) -> ETTSeries:
    """Load and validate one ETT dataset."""
    path = dataset_path(name, data_dir)
    sha = file_sha256(path)
    if verify_checksum and sha != EXPECTED_SHA256[name]:
        raise DataValidationError(
            f"{name}: SHA-256 {sha} != pinned {EXPECTED_SHA256[name]}. The file was modified, "
            "or checked out with CRLF line endings (see .gitattributes)."
        )
    df = pd.read_csv(path)  # pandas >= 3 parses floats round-trip exactly (checked in tests)
    timestamps = validate_frame(df, name)
    # C order: reductions over rows must not depend on pandas' internal layout.
    values = np.ascontiguousarray(df[list(VARIABLES)].to_numpy(dtype=np.float64, copy=True))
    values.setflags(write=False)
    return ETTSeries(name=name, timestamps=timestamps, values=values, path=path, sha256=sha)


def check_aligned(series: list[ETTSeries]) -> None:
    """All datasets must share identical timestamps (needed for cross-station comparisons)."""
    first = series[0]
    for s in series[1:]:
        if not first.timestamps.equals(s.timestamps):
            raise DataValidationError(f"timestamps of {first.name} and {s.name} differ")
