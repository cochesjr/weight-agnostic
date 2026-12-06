"""Phase 4 gate: the toy validation and the dense TCN rerun, enforced from the committed records.

The dense TCN checks run at the TCN epoch cap of 100 (D14): runs/cap100/phase4/, results/cap100/phase4/.
"""

import importlib.util
import random

import pytest

from weight_agnostic import toy
from weight_agnostic.data.ett import DATASETS, VARIABLES
from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR, TCN_CAPS, cap_root
from weight_agnostic.provenance import load_record
from weight_agnostic.report import (
    DENSE_TCN_LABELS,
    MAIN_SHIFT,
    REVERSE_SHIFT,
    Phase3Records,
    collect_records,
    dense_tcn_markdown,
    dense_tcn_records,
    eval_key,
    load_selections,
    metric_rows,
    phase3_reproduction,
    rows_to_csv,
    shift_gap_of,
    toy_markdown,
)
from weight_agnostic.runner import TCN_LR_GRID, apply_selection, choose_lr, lr_grid_configs

TOY = RUNS_DIR / "phase4" / "toy"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _script("run_tcn_sweep")


@pytest.fixture(scope="module", params=TCN_CAPS, ids=[f"cap{c}" for c in TCN_CAPS])
def cap(request):
    return request.param


@pytest.fixture(scope="module")
def root(cap):
    path = cap_root(RUNS_DIR, cap) / "phase4"
    table = cap_root(RESULTS_DIR, cap) / "phase4" / "dense_tcn.md"
    if not table.exists():  # sweep progress before the tables are committed never fails
        pytest.skip(f"no committed dense TCN table at epoch cap {cap} yet ({table}); run scripts/run_tcn_sweep.py, "
                    "then scripts/make_tables.py")  # fmt: skip
    return path


@pytest.fixture(scope="module")
def phase4(root):
    recs = [r for r in collect_records(root) if r["config"].get("experiment") == "dense_tcn"]
    assert recs, f"no dense TCN records in {root}; run scripts/run_tcn_sweep.py"
    return recs


@pytest.fixture(scope="module")
def phase3():
    return [r for r in collect_records(RUNS_DIR / "phase3") if r["config"].get("experiment") == "baselines"]


@pytest.fixture(scope="module")
def selections(root):
    return load_selections(root / "select")


@pytest.fixture(scope="module")
def selections3():
    return load_selections(RUNS_DIR / "phase3" / "select")


@pytest.fixture(scope="module")
def toy_records():
    recs = collect_records(TOY)
    assert recs, "no toy records in runs/phase4/toy; run scripts/run_toy.py"
    return recs


# ---------------------------------------------------------------- toy (D22)


def test_toy_runs_are_complete_and_clean(toy_records):
    got = {(r["config"]["condition"], r["config"]["train"]["lr"]) for r in toy_records}
    assert got == {(c, lr) for c in toy.CONDITIONS for lr in TCN_LR_GRID}
    for r in toy_records:
        assert r["config"] == toy.toy_config(r["config"]["condition"], r["config"]["train"]["lr"])
        assert not r["git"]["dirty"]
    assert len({r["git"]["commit"] for r in toy_records}) == 1


def test_toy_gate(toy_records):
    """Best lr interior, condition (3) at <= 0.1x its initial val MSE with a moving mask, condition (4)
    finite (every run completed; fit stops a run on a non-finite loss) and below its initial criterion."""
    from test_masked import MASKED_OVERFIT_RATIO

    for cond in toy.CONDITIONS:
        runs = {r["config"]["train"]["lr"]: r for r in toy_records if r["config"]["condition"] == cond}
        best_lr = min(sorted(runs), key=lambda lr: runs[lr]["toy"]["best_val_criterion"])
        assert min(TCN_LR_GRID) < best_lr < max(TCN_LR_GRID), (cond, best_lr)
        t = runs[best_lr]["toy"]
        assert t["mask_entries_changed_fraction"] > 0.01
        assert t["ratio"] <= 0.1 if cond == 3 else t["ratio"] < 1.0
        assert t["ratio"] <= MASKED_OVERFIT_RATIO  # the single-batch bound is the toy's ratio
        for r in runs.values():  # recorded epoch losses are finite numbers (non-finite ones are strings or None)
            assert all(isinstance(e["train_loss"], float) and isinstance(e["val_mse"], float) for e in r["epochs"])


def test_toy_table_matches_records(toy_records):
    assert (RESULTS_DIR / "phase4" / "toy.md").read_bytes() == toy_markdown(toy_records).encode("utf-8")
    shuffled = toy_records[:]
    random.Random(0).shuffle(shuffled)
    assert toy_markdown(shuffled) == toy_markdown(toy_records)


# ---------------------------------------------------------------- dense TCN rerun (D14, D15)


def test_rerun_is_complete_and_matches_the_script(phase4, selections, sweep, cap):
    got = {(r["config"]["label"], r["config"]["train_dataset"], r["seed"]) for r in phase4}
    assert got == {(n, ds, s) for n in DENSE_TCN_LABELS for ds in DATASETS for s in sweep.SEEDS}
    assert sweep.SEEDS == (0, 1, 2, 3, 4)
    assert set(selections) == set(DENSE_TCN_LABELS)
    for r in phase4:
        label, ds = r["config"]["label"], r["config"]["train_dataset"]
        assert r["config"] == apply_selection(sweep.base_config(label, ds, r["seed"], cap), selections[label])
        assert r["config"]["train"]["max_epochs"] == cap
        assert r["config"]["train"]["train_alphas"] == r["config"]["train"]["val_alphas"] == [1.0]
        assert not r["git"]["dirty"], f"{r['_run_dir']}: committed records must come from a clean tree"
        assert set(r["evaluations"]) == {eval_key(ds, d, s, 24) for d in DATASETS for s in ("val", "test")}
    assert len({r["git"]["commit"] for r in phase4}) == 1


def test_selections_follow_from_their_grid_records(selections, sweep, cap, root):
    for label, sel in selections.items():
        assert sel["grid"] == list(TCN_LR_GRID)
        configs = {f"lr{lr:g}": c for lr, c in lr_grid_configs(sweep.base_config(label, cap=cap), TCN_LR_GRID).items()}
        vals, commits = {}, set()
        for name, cfg in configs.items():
            rec = load_record(root / "select" / label / name)
            assert rec["status"] == "completed" and rec["config"] == cfg
            assert all(ev["split"] == "val" and ev["dataset"] == "ETTh1" for ev in rec["evaluations"].values())
            vals[float(name[2:])] = rec["fit"]["best_val_mse"]
            commits.add((rec["git"]["commit"], rec["git"]["dirty"]))
        assert len(commits) == 1 and not next(iter(commits))[1]
        assert sel["chosen_lr"] == choose_lr(vals)
        finals = {load_record(root / f"{label}_{ds}_seed{s}")["git"]["commit"] for ds in DATASETS for s in sweep.SEEDS}
        assert finals == {next(iter(commits))[0]}  # grid and finals from the same code


def test_seed0_run_reproduces_its_selection_run(phase4, selections, root):
    p = Phase3Records(phase4, ("dense_tcn",))
    for label, sel in selections.items():
        r0 = next(r for r in p.runs(label, "ETTh1") if r["seed"] == 0)
        run = sel["runs"][f"{sel['chosen_lr']:g}"]
        assert r0["fit"]["best_val_mse"] == run["best_val_mse"], label
        assert r0["checkpoint"]["sha256"] == load_record(root / "select" / label / run["run"])["checkpoint"]["sha256"]


def test_unchanged_choices_reproduce_phase3_exactly(phase4, phase3, selections, selections3):
    rep = phase3_reproduction(phase4, phase3, selections3, selections)
    for label, r in rep.items():
        if r["phase3_lr"] == r["phase4_lr"]:
            assert r["reproduced"] is True, label
        else:
            assert r["reproduced"] is None


def test_beats_seasonal_naive_and_no_run_hit_the_cap(phase4, phase3):
    p = Phase3Records(dense_tcn_records(phase4, phase3), ("dense_tcn", "baselines"))
    (sn,) = p.values("seasonal_naive", "ETTh1", "ETTh1", "val")
    for label in DENSE_TCN_LABELS:
        assert max(p.values(label, "ETTh1", "ETTh1", "val")) < sn
    for r in phase4:
        assert r["fit"]["best_epoch"] < r["config"]["train"]["max_epochs"], r["_run_dir"]


def test_combined_table_has_both_settings_for_every_model(phase4, phase3, selections, selections3, cap):
    records = dense_tcn_records(phase4, phase3)
    assert not any(r["config"]["phase"] == 3 and r["config"]["label"] in DENSE_TCN_LABELS for r in records)
    p = Phase3Records(records, ("dense_tcn", "baselines"))
    md = dense_tcn_markdown(phase4, phase3, selections, selections3, cap=cap)
    assert "Shift gap ETTh1→ETTh2 | Shift gap ETTh2→ETTh1" in md
    for label in p.labels:
        n_seeds = 1 if label in ("persistence", "seasonal_naive") else (5 if label in DENSE_TCN_LABELS else 3)
        for scope in ("all", "OT", "nonflat", *VARIABLES):
            for setting in (MAIN_SHIFT, REVERSE_SHIFT):
                g = shift_gap_of(p, label, scope, setting)
                assert g is not None and g["n_pairs"] == n_seeds**2
            for a, b in (("ETTh1", "ETTh1"), ("ETTh1", "ETTh2"), ("ETTh2", "ETTh2"), ("ETTh2", "ETTh1")):
                assert len(p.values(label, a, b, "test", scope)) == n_seeds
    # The reverse gap is ETTh2-trained on ETTh1 test over ETTh1-trained on ETTh1 test (D7, D17).
    cross, own = p.values("tcn_C64", "ETTh2", "ETTh1", "test"), p.values("tcn_C64", "ETTh1", "ETTh1", "test")
    assert shift_gap_of(p, "tcn_C64", setting=REVERSE_SHIFT)["ratio"] == pytest.approx(
        (sum(cross) / len(cross)) / (sum(own) / len(own)), rel=1e-12)  # fmt: skip


def test_committed_tables_match_records(phase4, phase3, selections, selections3, cap):
    out = cap_root(RESULTS_DIR, cap) / "phase4"
    md = dense_tcn_markdown(phase4, phase3, selections, selections3, cap=cap)
    assert (out / "dense_tcn.md").read_bytes() == md.encode("utf-8")
    csv = rows_to_csv(metric_rows(dense_tcn_records(phase4, phase3)))
    assert (out / "dense_tcn.csv").read_bytes() == csv.encode("utf-8")
    s4, s3 = phase4[:], phase3[:]
    random.Random(0).shuffle(s4)
    random.Random(1).shuffle(s3)
    assert dense_tcn_markdown(s4, s3, selections, selections3, cap=cap) == md
