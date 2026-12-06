"""Gate: both CSVs pass validation; split borders and dates match D1."""

import numpy as np
import pandas as pd
import pytest

from weight_agnostic.data.ett import (
    DATASETS,
    EXPECTED_SHA256,
    N_ROWS,
    VARIABLES,
    DataValidationError,
    check_aligned,
    dataset_path,
    file_sha256,
    load_ett,
    validate_frame,
)
from weight_agnostic.data.splits import SPLITS, TEST_END, splits_overlapping


@pytest.mark.parametrize("name", DATASETS)
def test_csv_validates(bundle, raw_csv, name):
    s = bundle[name]
    assert s.values.shape == (N_ROWS, len(VARIABLES)) == (17_420, 7)
    assert raw_csv[name]["header"] == ["date", *VARIABLES]
    assert not np.isnan(s.values).any()
    steps = np.diff(s.timestamps.values).astype("timedelta64[s]").astype(np.int64)
    assert (steps == 3600).all()
    # Values match an independent float() parse exactly.
    np.testing.assert_array_equal(s.values, raw_csv[name]["values"])
    assert not s.values.flags.writeable


def test_timestamps_identical_across_datasets(bundle, raw_csv):
    assert bundle["ETTh1"].timestamps.equals(bundle["ETTh2"].timestamps)
    assert raw_csv["ETTh1"]["dates"] == raw_csv["ETTh2"]["dates"]


@pytest.mark.parametrize("name", DATASETS)
def test_checksum_pinned(name):
    assert file_sha256(dataset_path(name)) == EXPECTED_SHA256[name]


def _good_frame():
    return pd.read_csv(dataset_path("ETTh1"))


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda df: df.drop(index=5).reset_index(drop=True), "rows"),
        (lambda df: df.assign(OT=df["OT"].where(df.index != 10)), "missing"),
        (lambda df: df.rename(columns={"OT": "oil"}), "columns"),
        (lambda df: df[["date", *reversed(VARIABLES)]], "columns"),
        (lambda df: df.assign(date=df["date"].where(df.index != 3, df["date"][2])), "non-hourly"),
        (lambda df: df.assign(date=df["date"].where(df.index != 3, "2016-07-01 03:30:00")),
         "non-hourly"),
        (lambda df: df.assign(HUFL=df["HUFL"].where(df.index != 0, np.inf)), "non-finite"),
        (lambda df: df.assign(HUFL=df["HUFL"].astype(str)), "dtype"),
    ],
)
def test_validation_rejects_corruption(corrupt, message):
    df = _good_frame()
    validate_frame(df)  # sanity: the clean frame passes
    with pytest.raises(DataValidationError, match=message):
        validate_frame(corrupt(df.copy()))


def test_checksum_mismatch_rejected(tmp_path):
    text = dataset_path("ETTh1").read_bytes().replace(b"\n", b"\r\n")  # CRLF checkout
    (tmp_path / "ETTh1.csv").write_bytes(text)
    with pytest.raises(DataValidationError, match="SHA-256"):
        load_ett("ETTh1", data_dir=tmp_path)
    # The content itself is fine; only the bytes differ.
    assert load_ett("ETTh1", data_dir=tmp_path, verify_checksum=False).n_rows == N_ROWS


def test_misaligned_timestamps_rejected(bundle):
    from dataclasses import replace

    shifted = replace(bundle["ETTh2"], timestamps=bundle["ETTh2"].timestamps + pd.Timedelta(hours=1))
    with pytest.raises(DataValidationError, match="differ"):
        check_aligned([bundle["ETTh1"], shifted])


def test_split_borders_match_d1(bundle):
    assert (SPLITS["train"].start, SPLITS["train"].end) == (0, 8640)
    assert (SPLITS["val"].start, SPLITS["val"].end) == (8640, 11520)
    assert (SPLITS["test"].start, SPLITS["test"].end) == (11520, 14400)
    assert TEST_END == 14400
    ts = bundle["ETTh1"].timestamps
    expected = {
        "train": ("2016-07-01 00:00:00", "2017-06-25 23:00:00"),
        "val": ("2017-06-26 00:00:00", "2017-10-23 23:00:00"),
        "test": ("2017-10-24 00:00:00", "2018-02-20 23:00:00"),
    }
    for name, (first, last) in expected.items():
        sp = SPLITS[name]
        assert str(ts[sp.start]) == first and str(ts[sp.end - 1]) == last


def test_splits_overlapping():
    assert splits_overlapping(0, 10) == ["train"]
    assert splits_overlapping(8630, 8650) == ["train", "val"]
    assert splits_overlapping(14390, 14410) == ["test", "unused"]
    assert splits_overlapping(15000, 15100) == ["unused"]
