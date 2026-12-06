"""Phase 3 gate: the baseline sweep, enforced from the committed run records and tables."""

import importlib.util
import random

import pytest

from weight_agnostic.data.ett import DATASETS, VARIABLES
from weight_agnostic.metrics import seed_stats
from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR
from weight_agnostic.provenance import load_record
from weight_agnostic.report import (
    Phase3Records,
    collect_records,
    eval_key,
    load_selections,
    metric_rows,
    phase3_markdown,
    rows_to_csv,
    shift_gap_of,
)
from weight_agnostic.runner import apply_selection, choose_lr, esn_grid_configs, lr_grid_configs

SELECT = RUNS_DIR / "phase3" / "select"
# Trained models allowed to miss the seasonal-naive val bar, each with the PLAN entry that
# documents the investigation. Empty: every trained model beats it.
DOCUMENTED_VAL_FAILURES: dict[str, str] = {}


def _script():
    spec = importlib.util.spec_from_file_location("run_sweep", REPO_ROOT / "scripts" / "run_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _script()


@pytest.fixture(scope="module")
def records():
    recs = [r for r in collect_records(RUNS_DIR / "phase3") if r["config"].get("experiment") == "baselines"]
    # Committed artifacts: their absence is a gate failure, not a skip.
    assert recs, "no Phase 3 records in runs/phase3; run scripts/run_sweep.py"
    return recs


@pytest.fixture(scope="module")
def selections():
    return load_selections(SELECT)


def test_sweep_is_complete_and_matches_the_script(records, selections, sweep):
    got = {(r["config"]["label"], r["config"]["train_dataset"], r["seed"]) for r in records}
    want = {(n, ds, None) for n in sweep.NAIVE for ds in DATASETS}
    want |= {(n, ds, s) for n in sweep.TRAINED for ds in DATASETS for s in sweep.SEEDS}
    assert got == want
    assert set(selections) == set(sweep.TRAINED)
    for r in records:
        label, ds = r["config"]["label"], r["config"]["train_dataset"]
        if label in sweep.NAIVE:
            assert r["config"] == sweep.naive_config(label, ds)
        else:
            assert r["config"] == apply_selection(sweep.base_config(label, ds, r["seed"]), selections[label])
        assert not r["git"]["dirty"], f"{r['_run_dir']}: committed records must come from a clean tree"
        assert set(r["evaluations"]) == {eval_key(ds, d, s, 24) for d in DATASETS for s in ("val", "test")}


def test_shared_d14_settings(records, sweep):
    for r in records:
        if r["config"]["model"] not in ("esn", "persistence", "seasonal_naive"):
            t = r["config"]["train"]
            assert (t["batch_size"], t["max_epochs"], t["patience"], t["lr_schedule"]) == (256, 50, 10, "constant")
            assert t["lr"] in (3e-4, 1e-3, 3e-3)
        assert r["config"]["revin"] is (r["config"]["model"] not in sweep.NAIVE)


def test_d15_selections_follow_from_their_grid_records(selections, sweep):
    """Each selection.json is what the rule gives on its grid's records (seed 0, ETTh1 val only)."""
    for label, sel in selections.items():
        base = sweep.base_config(label)
        if "chosen_lr" in sel:
            configs = {f"lr{lr:g}": c for lr, c in lr_grid_configs(base).items()}
        else:
            configs = esn_grid_configs(base)
        vals, commits = {}, set()
        for name, cfg in configs.items():
            rec = load_record(SELECT / label / name)
            assert rec["status"] == "completed" and rec["config"] == cfg
            assert all(ev["split"] == "val" and ev["dataset"] == "ETTh1" for ev in rec["evaluations"].values())
            vals[name] = rec["fit"]["best_val_mse"]
            commits.add((rec["git"]["commit"], rec["git"]["dirty"]))
        assert len(commits) == 1 and not next(iter(commits))[1]
        if "chosen_lr" in sel:
            assert sel["chosen_lr"] == choose_lr({float(n[2:]): v for n, v in vals.items()})
        else:
            assert sel["chosen_run"] == min(configs, key=vals.get)


def test_seed0_run_reproduces_its_selection_run(records, selections):
    """Same config except the evaluation list: training must be bit-identical."""
    p = Phase3Records(records)
    for label, sel in selections.items():
        name = f"{sel['chosen_lr']:g}" if "chosen_lr" in sel else sel["chosen_run"]
        r0 = next(r for r in p.runs(label, "ETTh1") if r["seed"] == 0)
        assert r0["fit"]["best_val_mse"] == sel["runs"][name]["best_val_mse"], label


def test_every_trained_model_beats_seasonal_naive_on_etth1_val(records, sweep):
    p = Phase3Records(records)
    (sn,) = p.values("seasonal_naive", "ETTh1", "ETTh1", "val")
    for label in sweep.TRAINED:
        vals = p.values(label, "ETTh1", "ETTh1", "val")
        if label in DOCUMENTED_VAL_FAILURES:
            continue
        assert max(vals) < sn, f"{label} val MSE {vals} does not beat seasonal-naive {sn}"


def test_no_run_stopped_at_the_epoch_cap(records):
    """A best epoch at the limit would mean max_epochs, not early stopping, ended training."""
    for r in records:
        if "max_epochs" in r["config"].get("train", {}):
            assert r["fit"]["best_epoch"] < r["config"]["train"]["max_epochs"], r["_run_dir"]


def test_results_table_reports_every_metric_and_shift_gap(records, selections, sweep):
    p = Phase3Records(records)
    md = phase3_markdown(records, selections)
    for title in ("## Headline: all 7 variables", "## Oil temperature (OT) only", "## Secondary metric",
                  "## Per variable, test MSE", "## Per variable, test MAE", "## Per-variable shift gap"):  # fmt: skip
        assert title in md
    labels = [*sweep.NAIVE, *sweep.TRAINED]
    for label in labels:
        for scope in ("all", "OT", "nonflat", *VARIABLES):
            g = shift_gap_of(p, label, scope)
            assert g is not None and g["n_pairs"] == (1 if label in sweep.NAIVE else 9)
            for a, b in (("ETTh1", "ETTh1"), ("ETTh1", "ETTh2"), ("ETTh2", "ETTh2")):
                for metric in ("mse", "mae"):
                    v = p.values(label, a, b, "test", scope, metric)
                    assert len(v) == (1 if label in sweep.NAIVE else 3) and all(x == x for x in v)
    rows = metric_rows(records)
    for label in labels:
        scopes = {(r["scope"], r["variable"]) for r in rows if r["model"] == label}
        assert {("all", ""), ("nonflat", "")} | {(s, v) for s in ("variable", "nonflat_variable") for v in VARIABLES} == scopes


def test_naive_shift_gap_is_one(records, sweep):
    """Affine-equivariant forecasts do not depend on the source statistics."""
    p = Phase3Records(records)
    for label in sweep.NAIVE:
        assert shift_gap_of(p, label)["ratio"] == pytest.approx(1.0, rel=1e-6)


def test_committed_tables_match_records(records, selections):
    out = RESULTS_DIR / "phase3"
    assert (out / "baselines.md").read_bytes() == phase3_markdown(records, selections).encode("utf-8")
    assert (out / "baselines.csv").read_bytes() == rows_to_csv(metric_rows(records)).encode("utf-8")


def test_tables_independent_of_record_order(records, selections):
    shuffled = records[:]
    random.Random(0).shuffle(shuffled)
    assert phase3_markdown(shuffled, selections) == phase3_markdown(records, selections)
    assert rows_to_csv(metric_rows(shuffled)) == rows_to_csv(metric_rows(records))


def test_forecast_figures_exist(sweep):
    for label in [*sweep.NAIVE, *sweep.TRAINED]:
        f = RESULTS_DIR / "phase3" / f"forecasts_{label}.png"
        assert f.exists() and f.stat().st_size > 10_000, f


def test_seed_stats_use_sample_std(records):
    """D16: the reported spread is the ddof=1 std over the 3 seeds."""
    p = Phase3Records(records)
    v = p.values("dlinear", "ETTh1", "ETTh1", "test")
    m = sum(v) / 3
    assert seed_stats(v)["std"] == pytest.approx((sum((x - m) ** 2 for x in v) / 2) ** 0.5, rel=1e-12)
