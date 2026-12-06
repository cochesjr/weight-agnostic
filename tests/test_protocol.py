"""Phase 2 gate: the DLinear protocol check, enforced from the committed run records."""

import importlib.util

import pytest

from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR
from weight_agnostic.report import (
    PROTOCOL_TOLERANCE,
    PUBLISHED_DLINEAR_L96_H96,
    collect_records,
    metric_rows,
    protocol_markdown,
    rows_to_csv,
)

KEY = "ETTh1_test_H96_from-ETTh1_alpha1"


def _script():
    spec = importlib.util.spec_from_file_location("run_protocol_check", REPO_ROOT / "scripts" / "run_protocol_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def records():
    recs = [r for r in collect_records(RUNS_DIR / "phase2") if r["config"].get("experiment") == "protocol_check"]
    # Committed artifacts: their absence is a gate failure, not a skip.
    assert recs, "no protocol_check records in runs/phase2; run scripts/run_protocol_check.py"
    return recs


def test_recipe_is_the_official_one():
    """LTSF-Linear etth1.sh / run_longExp.py: lr 0.005, batch 32, 10 epochs, patience 3, type1."""
    cfg = _script().protocol_config(0)
    assert cfg["model"] == "dlinear" and cfg["revin"] is False
    assert (cfg["L"], cfg["H"], cfg["train_dataset"]) == (96, 96, "ETTh1")
    assert cfg["train"] == {"lr": 0.005, "batch_size": 32, "max_epochs": 10, "patience": 3,
                            "lr_schedule": "ltsf_type1", "group_by_time": True, "drop_last": True}  # fmt: skip


def test_protocol_check_within_tolerance(records):
    script = _script()
    assert sorted(r["seed"] for r in records) == [0, 1, 2]
    for r in records:
        assert r["config"] == script.protocol_config(r["seed"]), "record was made with a different recipe"
        assert not r["git"]["dirty"], "committed records must come from a clean tree"
        assert r["evaluations"][KEY]["metrics"]["all"]["n_windows"] == 7 * (2880 - 96 + 1)
    mse = sum(r["evaluations"][KEY]["metrics"]["all"]["mse"] for r in records) / len(records)
    mae = sum(r["evaluations"][KEY]["metrics"]["all"]["mae"] for r in records) / len(records)
    pm, pa = PUBLISHED_DLINEAR_L96_H96["ETTh1"]
    assert abs(mse / pm - 1) <= PROTOCOL_TOLERANCE, mse
    assert abs(mae / pa - 1) <= PROTOCOL_TOLERANCE, mae


def test_committed_protocol_tables_match_records(records):
    out = RESULTS_DIR / "phase2"
    assert (out / "protocol_check.md").read_bytes() == protocol_markdown(records).encode("utf-8")
    assert (out / "protocol_check.csv").read_bytes() == rows_to_csv(metric_rows(records)).encode("utf-8")
