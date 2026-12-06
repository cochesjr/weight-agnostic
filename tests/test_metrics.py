"""Gate: metric functions match hand-computed values."""

import math

import numpy as np
import pytest

from weight_agnostic.metrics import mae, mse, seed_stats, shift_gap, summarize, window_errors


def test_mse_mae_hand_values():
    pred = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[0.0, 2.0], [5.0, 1.0]])
    # errors: 1, 0, -2, 3  -> squares 1, 0, 4, 9; abs 1, 0, 2, 3
    assert mse(pred, target) == pytest.approx(14 / 4)
    assert mae(pred, target) == pytest.approx(6 / 4)
    se, ae = window_errors(pred, target)
    np.testing.assert_allclose(se, [0.5, 6.5])
    np.testing.assert_allclose(ae, [0.5, 2.5])


def test_window_errors_shape_check():
    with pytest.raises(ValueError):
        window_errors(np.zeros((2, 3)), np.zeros((2, 4)))


def test_summarize_hand_values():
    variables = ("A", "OT")
    # 4 windows, H=2. var: A, OT, A, OT. Window 2 has a flat input.
    pred = np.array([[1.0, 1.0], [0.0, 0.0], [2.0, 0.0], [1.0, -1.0]])
    target = np.array([[0.0, 0.0], [0.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
    var = np.array([0, 1, 0, 1])
    flat = np.array([False, False, True, False])
    # per-window se: 1, 2, 2, 1   ae: 1, 1, 1, 1
    m = summarize(pred, target, var, flat, variables)
    assert m["all"] == {"mse": 1.5, "mae": 1.0, "n_windows": 4}
    assert m["per_variable"]["A"] == {"mse": 1.5, "mae": 1.0, "n_windows": 2}
    assert m["OT"] == m["per_variable"]["OT"] == {"mse": 1.5, "mae": 1.0, "n_windows": 2}
    assert m["nonflat"] == {"mse": 4 / 3, "mae": 1.0, "n_windows": 3, "n_excluded": 1}
    assert m["nonflat_per_variable"]["A"] == {"mse": 1.0, "mae": 1.0, "n_windows": 1}


def test_summarize_all_flat_variable_is_nan():
    m = summarize(np.zeros((2, 1)), np.ones((2, 1)), np.array([0, 1]), np.array([True, False]), ("A", "OT"))
    assert math.isnan(m["nonflat_per_variable"]["A"]["mse"])
    assert m["nonflat_per_variable"]["A"]["n_windows"] == 0


def test_headline_equals_mean_of_per_variable_when_balanced():
    rng = np.random.default_rng(0)
    pred, target = rng.normal(size=(70, 5)), rng.normal(size=(70, 5))
    var = np.tile(np.arange(7), 10)
    m = summarize(pred, target, var, np.zeros(70, bool))
    per = [m["per_variable"][v]["mse"] for v in m["per_variable"]]
    assert m["all"]["mse"] == pytest.approx(np.mean(per))


def test_seed_stats_uses_sample_std():
    s = seed_stats([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0) and s["n"] == 3
    assert math.isnan(seed_stats([5.0])["std"])


def test_shift_gap_hand_values():
    g = shift_gap([2.0, 4.0, 6.0], [1.0, 2.0, 3.0])
    assert g["ratio"] == pytest.approx(4.0 / 2.0)
    assert g["pair_min"] == pytest.approx(2.0 / 3.0)
    assert g["pair_max"] == pytest.approx(6.0)
    assert g["n_pairs"] == 9
