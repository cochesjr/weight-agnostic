"""Detection of constant stretches (sensor outages) in raw ETT series (PLAN D5).

A constant run is a maximal stretch of consecutive rows with exactly equal raw
values. ETT has two sources of long constant runs:

* real outages: a sensor stuck at a value, often 0, for hours to weeks;
* a day-31 fill: in both ETTh1 and ETTh2, every variable is constant for the
  full 24 hours of each 31st calendar day, apparently an artifact of how the
  hourly data was built.

``kind`` separates the two. A run is a ``day31_fill`` when it covers a full
calendar day 31 and would not reach the length threshold without that day.
Every other qualifying run is an ``outage``. Nothing is removed; this is a
report only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from weight_agnostic.data.ett import VARIABLES, ETTSeries
from weight_agnostic.data.splits import splits_overlapping

MIN_RUN_HOURS = 24


def constant_runs(x: np.ndarray, min_length: int = MIN_RUN_HOURS) -> list[tuple[int, int]]:
    """(start, length) of every maximal run of exactly equal values with length >= min_length."""
    x = np.asarray(x)
    if x.size == 0:
        return []
    change = np.r_[True, x[1:] != x[:-1]]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.r_[starts, x.size])
    keep = lengths >= min_length
    return list(zip(starts[keep].tolist(), lengths[keep].tolist()))


def _day31_rows(timestamps: pd.DatetimeIndex, start: int, length: int) -> int:
    """Rows of full calendar day-31 blocks (00:00-23:00) lying inside [start, start+length)."""
    ts = timestamps[start : start + length]
    is31 = np.asarray(ts.day == 31)
    if not is31.any():
        return 0
    days = ts[is31].normalize()
    counts = pd.Series(1, index=days).groupby(level=0).size()
    return int(24 * (counts == 24).sum())


def outage_report(series: ETTSeries, min_length: int = MIN_RUN_HOURS) -> pd.DataFrame:
    rows = []
    for j, variable in enumerate(VARIABLES):
        x = series.values[:, j]
        for start, length in constant_runs(x, min_length):
            day31 = _day31_rows(series.timestamps, start, length)
            rows.append(
                {
                    "dataset": series.name,
                    "variable": variable,
                    "start_row": start,
                    "length_h": length,
                    "start_time": series.timestamps[start],
                    "end_time": series.timestamps[start + length - 1],
                    "value": float(x[start]),
                    "splits": "+".join(splits_overlapping(start, start + length)),
                    "kind": "day31_fill" if day31 and length - day31 < min_length else "outage",
                }
            )
    columns = ["dataset", "variable", "start_row", "length_h", "start_time", "end_time",
               "value", "splits", "kind"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)
