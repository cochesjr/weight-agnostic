"""Gate: the outage report lists every constant run >= 24 h, including the D5 examples."""

import numpy as np
import pandas as pd
import pytest

from weight_agnostic.data.ett import DATASETS, VARIABLES
from weight_agnostic.data.outages import constant_runs, outage_report


def _brute_force_runs(x, min_length):
    """Reference implementation: plain loop, no vectorization."""
    runs, i = [], 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[j + 1] == x[i]:
            j += 1
        if j - i + 1 >= min_length:
            runs.append((i, j - i + 1))
        i = j + 1
    return runs


def test_constant_runs_toy():
    x = np.array([1, 1, 1, 2, 3, 3, 3, 3, 1, 1])
    assert constant_runs(x, 3) == [(0, 3), (4, 4)]
    assert constant_runs(x, 1) == _brute_force_runs(x, 1)
    assert constant_runs(np.array([]), 1) == []


def _ref_splits(start, end):
    """Independent split labelling from the D1 row borders."""
    borders = [("train", 0, 8640), ("val", 8640, 11520), ("test", 11520, 14400), ("unused", 14400, 10**9)]
    return "+".join(n for n, a, b in borders if start < b and end > a)


@pytest.mark.parametrize("name", DATASETS)
def test_report_lists_every_run(bundle, raw_csv, name):
    """Every run's start, length, value, splits and timestamps match a brute-force scan."""
    rep = outage_report(bundle[name])
    ref = raw_csv[name]
    for j, v in enumerate(VARIABLES):
        rows = rep[rep.variable == v]
        runs = _brute_force_runs(ref["values"][:, j], 24)
        assert list(zip(rows.start_row, rows.length_h)) == runs
        for r, (start, length) in zip(rows.itertuples(), runs):
            assert r.value == ref["values"][start, j]
            assert r.splits == _ref_splits(start, start + length)
            assert str(r.start_time) == ref["dates"][start]
            assert str(r.end_time) == ref["dates"][start + length - 1]


def _find(rep, variable, start_time):
    hit = rep[(rep.variable == variable) & (rep.start_time == pd.Timestamp(start_time))]
    assert len(hit) == 1, f"{variable} run at {start_time} missing"
    return hit.iloc[0]


def test_d5_examples_present(bundle):
    h2 = outage_report(bundle["ETTh2"])
    mufl = _find(h2, "MUFL", "2017-04-19 19:00:00")
    assert mufl.length_h == 1025 and mufl.value == pytest.approx(88.298, abs=1e-3)
    assert mufl.splits == "train" and mufl.kind == "outage"
    hull = _find(h2, "HULL", "2017-10-30 11:00:00")
    assert hull.length_h == 226 and hull.value == 0 and hull.splits == "test"

    h1 = outage_report(bundle["ETTh1"])
    for v in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"):
        dec = h1[(h1.variable == v) & (h1.start_time.dt.strftime("%Y-%m") == "2016-12") & (h1.value == 0)]
        assert len(dec) == 1 and 58 <= dec.iloc[0].length_h <= 73 and dec.iloc[0].kind == "outage"


@pytest.mark.parametrize("name", DATASETS)
def test_day31_fill_classified(bundle, name):
    """Every (day-31, variable) block is constant, and is reported either as its own
    day31_fill run or as part of a longer outage that contains it."""
    s = bundle[name]
    rep = outage_report(s)
    ts = s.timestamps
    day_starts = np.flatnonzero(np.asarray((ts.day == 31) & (ts.hour == 0)))
    assert len(day_starts) == 14
    for j, v in enumerate(VARIABLES):
        runs = rep[rep.variable == v]
        for d in day_starts:
            block = s.values[d : d + 24, j]
            assert (block == block[0]).all()
            hit = runs[(runs.start_row <= d) & (runs.start_row + runs.length_h >= d + 24)]
            assert len(hit) == 1
            kind, length = hit.iloc[0].kind, hit.iloc[0].length_h
            assert kind == ("day31_fill" if length < 48 else "outage")
    assert (rep.loc[rep.kind == "day31_fill", "length_h"] < 48).all()
