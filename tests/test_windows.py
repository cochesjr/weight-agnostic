"""Gate: window counts, no target outside its split, normalization uses train only,
and de-normalized windows match hand-sliced rows of the raw CSV."""

from dataclasses import replace

import numpy as np
import pytest

from weight_agnostic.data.ett import DATASETS, VARIABLES
from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.splits import SPLITS, TEST_END
from weight_agnostic.data.windows import gather, make_windows, zero_variance_inputs

L = 96


@pytest.mark.parametrize("H, counts", [(24, (59_647, 19_999, 19_999)), (96, (59_143, 19_495, 19_495))])
def test_window_counts(H, counts):
    for split, n in zip(("train", "val", "test"), counts):
        assert len(make_windows("ETTh1", split, L, H)) == n


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.parametrize("H", [24, 96])
def test_targets_stay_in_split(split, H):
    sp = SPLITS[split]
    idx = make_windows("ETTh1", split, L, H)
    rows = idx.target_rows()
    assert rows.min() >= sp.start and rows.max() < sp.end
    assert idx.input_rows().min() >= 0
    assert rows.max() < TEST_END
    # Contiguous coverage: every split row that can be a first target is one.
    first = np.unique(idx.target_start)
    np.testing.assert_array_equal(first, np.arange(max(sp.start, L), sp.end - H + 1))


def test_lookback_crosses_border_only_for_inputs():
    idx = make_windows("ETTh1", "val", L, 24)
    assert idx.start.min() == SPLITS["val"].start - L  # input reaches back L rows into train
    assert idx.target_start.min() == SPLITS["val"].start


def test_canonical_order_time_major():
    idx = make_windows("ETTh1", "val", L, 24)
    key = idx.start * len(VARIABLES) + idx.var
    assert (np.diff(key) > 0).all()
    np.testing.assert_array_equal(np.bincount(idx.var), np.full(7, len(idx) // 7))


def test_normalization_depends_only_on_train(bundle):
    s = bundle["ETTh1"]
    base = Normalizer.fit(s)
    rng = np.random.default_rng(0)
    perturbed = s.values.copy()
    perturbed[SPLITS["train"].end :] = rng.normal(1e3, 1e2, perturbed[SPLITS["train"].end :].shape)
    moved = Normalizer.fit(replace(s, values=perturbed))
    np.testing.assert_array_equal(base.mean, moved.mean)
    np.testing.assert_array_equal(base.std, moved.std)
    # ...and train values do move them.
    perturbed[:10] += 100.0
    assert not np.array_equal(base.mean, Normalizer.fit(replace(s, values=perturbed)).mean)


def test_normalization_stats_match_reference(bundle, raw_csv):
    """Population std (ddof=0) over rows 0-8639, as sklearn's StandardScaler in Informer/DLinear."""
    for name in DATASETS:
        train = raw_csv[name]["values"][:8640]
        norm = bundle.norms[name]
        np.testing.assert_allclose(norm.mean, train.mean(0), rtol=1e-13)
        np.testing.assert_allclose(norm.std, np.sqrt(((train - train.mean(0)) ** 2).mean(0)), rtol=1e-12)


def test_normalizer_roundtrip_and_layouts(bundle):
    norm = bundle.norms["ETTh2"]
    x = bundle["ETTh2"].values[:500]
    np.testing.assert_allclose(norm.from_z(norm.to_z(x)), x, rtol=0, atol=1e-11)
    idx = make_windows("ETTh2", "test", L, 24)
    xr, _ = gather(bundle["ETTh2"].values, idx)
    z = norm.to_z(xr, idx.var)
    # Per-window layout agrees with column layout.
    zc = norm.to_z(bundle["ETTh2"].values)
    np.testing.assert_allclose(z, zc[idx.input_rows(), idx.var[:, None]], rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", DATASETS)
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_denormalized_windows_match_raw_csv(bundle, raw_csv, name, split):
    s, norm, ref = bundle[name], bundle.norms[name], raw_csv[name]
    idx = make_windows(name, split, L, 24)
    xr, yr = gather(s.values, idx)
    xz, yz = norm.to_z(xr, idx.var), norm.to_z(yr, idx.var)
    rng = np.random.default_rng(1234)
    for n in rng.choice(len(idx), size=50, replace=False):
        t, j = int(idx.start[n]), int(idx.var[n])
        hand_x = ref["values"][t : t + L, j]
        hand_y = ref["values"][t + L : t + L + 24, j]
        np.testing.assert_allclose(norm.from_z(xz[n : n + 1], idx.var[n : n + 1])[0], hand_x, atol=1e-9)
        np.testing.assert_allclose(norm.from_z(yz[n : n + 1], idx.var[n : n + 1])[0], hand_y, atol=1e-9)
        # Target begins exactly one hour after the input ends.
        assert ref["dates"][t + L - 1][11:13] != ref["dates"][t + L][11:13]


def test_zero_variance_detection():
    x = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0 + 1e-12], [0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(zero_variance_inputs(x), [True, False, True])


def test_zero_variance_fraction_etth2_train(bundle):
    idx = make_windows("ETTh2", "train", L, 24)
    xr, _ = gather(bundle["ETTh2"].values, idx)
    frac = zero_variance_inputs(xr).mean()
    assert 0.05 < frac < 0.056  # PLAN D5: about 5%
    xr1, _ = gather(bundle["ETTh1"].values, make_windows("ETTh1", "train", L, 24))
    assert not zero_variance_inputs(xr1).any()
