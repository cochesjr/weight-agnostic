"""Phase 6 gate, enforced from the committed records once recovery runs exist.

Like the Phase 5 gate, it checks the (setting, model, option) combinations that are **complete**: all 15
derived runs (N_a in {50, 200, 1000}, seeds 0-4) current, and listed as complete in the committed
``results/phase6/recovery.md``. Everything complete is checked strictly: its records against D26/D27, and
the regenerated tables and figures against the committed files, byte for byte. Combinations with some runs
but not yet in the committed tables are pending and reported as a warning. Before any official recovery run
exists, the record checks have nothing to check and the table checks are skipped; the infrastructure is
verified by ``tests/test_adapt.py`` and ``tests/test_phase6_report.py``.
"""

import importlib.util
import json
import warnings

import pytest

from weight_agnostic import adapt as ad
from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR, cap_root
from weight_agnostic.report import (
    Phase6Data,
    committed_recovery_pairs,
    phase6_markdown,
    phase6_rows,
    recovery_rows_to_csv,
)
from weight_agnostic.runner import parent_reference

TABLE = RESULTS_DIR / "phase6" / "recovery.md"
ROOT = cap_root(RUNS_DIR)  # the D27 source finals: the TCN family at the D14 epoch cap of 100
SOURCES_TABLE = RESULTS_DIR / "cap100" / "phase5" / "masked.md"  # committed once the source finals are complete
needs_sources = pytest.mark.skipif(not SOURCES_TABLE.exists(), reason=f"no committed cap-100 sources yet ({SOURCES_TABLE})")


def committed():
    return committed_recovery_pairs(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else []


@pytest.fixture(scope="module")
def d():
    return Phase6Data(ROOT, pairs_only=committed())


@pytest.fixture(scope="module")
def everything():
    return Phase6Data(ROOT)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_sources
def test_plan_has_600_runs():
    rr = _script("run_recovery")
    runs = rr.plan(list(ad.SETTINGS))
    assert len(runs) == 600 and len(set(runs)) == 600
    assert runs[0][:3] == ("main", "masked4_C128_k50", "alpha") and runs[300][0] == "reverse"
    assert [r[1:3] for r in runs[15:45:15]] == [("tcn_C128", "gain"), (rr.matched_label(), "gain")]


@needs_sources
def test_learning_rates_come_from_d15_selections():
    rr = _script("run_recovery")
    for label, option in ad.recovery_pairs(rr.matched_label()):
        pcfg = json.loads((rr.parent_dir(label, "ETTh1", 0) / "record.json").read_text(encoding="utf-8"))["config"]
        lr, src = rr.lr_for(label, option, pcfg)
        if option not in ad.GRADIENT_OPTIONS:
            assert lr is None and src is None
            continue
        sel = json.loads((REPO_ROOT / src).read_text(encoding="utf-8"))
        assert lr == sel["chosen_lr"]
        width = pcfg["model_kwargs"]["width"]
        if option == "scores":
            assert src == f"runs/cap100/phase5/select/{label}/selection.json"
        else:
            assert src in (f"runs/cap100/phase4/select/tcn_C{width}/selection.json",
                           f"runs/cap100/phase5/select/matched_C{width}/selection.json")  # fmt: skip


def test_recovery_records(d):
    rr = _script("run_recovery")
    for (setting, label, option, n_a, seed), r in d.runs.items():
        if (setting, label, option) not in d.complete:
            continue
        pdir = rr.parent_dir(label, ad.SETTINGS[setting], seed)
        pcfg = r["parent_config"]
        lr, src = rr.lr_for(label, option, pcfg)
        assert r["config"] == ad.recovery_config(parent_reference(pdir), pcfg, option, n_a, lr, src)
        assert not r["git"]["dirty"] and r["environment"]["deterministic_algorithms"]
        s = r["adaptation"]
        assert s["windows"]["n"] == n_a and s["windows"]["last_target_end"] == 11520
        assert s["n_updated"] == ad.n_updated(ad.build_adapted(pcfg, option))
        assert r["checkpoint"]["criterion"] == s["criterion"]


def test_committed_tables_match_records(d):
    if not TABLE.exists():
        pytest.skip("no committed recovery tables yet (scripts/run_recovery.py, then scripts/make_tables.py)")
    assert TABLE.read_bytes() == phase6_markdown(d).encode("utf-8"), "recovery.md is stale; rerun make_tables.py"
    csv = RESULTS_DIR / "phase6" / "recovery.csv"
    assert csv.read_bytes() == recovery_rows_to_csv(phase6_rows(d)).encode("utf-8")


def test_committed_figures_match_records(d, tmp_path):
    mod = _script("plot_recovery")
    for setting in d.settings:
        committed_fig = mod.figure_path(setting)
        made = mod.plot(d, setting, tmp_path / committed_fig.name)
        if not committed_fig.exists():
            assert not made, f"{committed_fig} is missing; run scripts/plot_recovery.py"
            continue
        assert made and committed_fig.read_bytes() == (tmp_path / committed_fig.name).read_bytes(), \
            f"{committed_fig} is stale; rerun scripts/plot_recovery.py"


def test_pending_combinations(d, everything):
    assert set(d.complete) <= set(everything.complete)
    not_tabled = [x for x in everything.complete if x not in d.complete]
    if everything.pending or not_tabled or everything.stale:
        warnings.warn(f"pending Phase 6 combinations: incomplete {everything.pending}, not in the committed tables "
                      f"{not_tabled}, stale records {everything.stale[:5]}")  # fmt: skip
