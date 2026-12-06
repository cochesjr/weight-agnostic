"""Phase 8 gate on the committed tables (PLAN Phase 8): the D35 verdicts, the recovery2 table and figures (D34), D36's
RevIN-off recovery and D37's aminus gaps regenerate byte for byte from the run records, and every reported verdict is
one of D35's states. Each check skips while its committed file does not exist (``scripts/make_tables.py`` writes them,
``scripts/plot_recovery.py --recovery2`` the figures)."""

import importlib.util

import pytest

from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR
from weight_agnostic.report import (
    INCONCLUSIVE,
    NOT_SUPPORTED,
    NOT_TESTABLE_D35,
    PENDING,
    SUPPORTED,
    Phase8Finals,
    Recovery2Data,
    d35_verdicts,
)

OUT = RESULTS_DIR / "phase8"
FILES = ("verdicts.md", "verdicts.csv", "recovery2.md", "recovery2.csv", "revin_off_recovery.md",
         "revin_off_recovery.csv", "revin_off_recovery_runs.csv", "aminus_gap.md", "aminus_gap.csv")  # fmt: skip


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    if not any((OUT / f).exists() for f in FILES):
        pytest.skip(f"no committed Phase 8 table yet ({OUT})")
    out = tmp_path_factory.mktemp("phase8")
    _script("make_tables").phase8(out)
    return out


@pytest.mark.parametrize("name", FILES)
def test_phase8_tables_regenerate_identically(regenerated, name):
    committed = OUT / name
    if not committed.exists():
        pytest.skip(f"{committed} is not committed")
    assert (regenerated / name).exists(), f"{name} is committed but its inputs are gone"
    assert committed.read_bytes() == (regenerated / name).read_bytes(), f"{committed} is stale; rerun make_tables.py"


@pytest.mark.skipif(not (OUT / "verdicts.md").exists(), reason="no committed D35 verdict table yet")
def test_every_d35_verdict_is_a_d35_state():
    for v in d35_verdicts(Phase8Finals(RUNS_DIR), Recovery2Data(RUNS_DIR)):
        allowed = {SUPPORTED, INCONCLUSIVE, NOT_SUPPORTED, PENDING} | ({NOT_TESTABLE_D35} if v["hypothesis"] == "H2" else set())
        assert v["verdict"] in allowed, (v["hypothesis"], v["setting"], v["verdict"])


@pytest.mark.parametrize("setting", ["main", "reverse"])
def test_recovery2_figures_regenerate_identically(tmp_path, setting):
    mod = _script("plot_recovery")
    committed = mod.figure_path2(setting)
    if not (OUT / "recovery2.md").exists():
        pytest.skip("no committed recovery2 table yet")
    made = mod.plot2(Recovery2Data(RUNS_DIR), setting, tmp_path / committed.name)
    if not committed.exists():
        assert not made, f"{committed} is missing; run scripts/plot_recovery.py --recovery2"
        return
    assert committed.read_bytes() == (tmp_path / committed.name).read_bytes(), (
        f"{committed} is stale; rerun scripts/plot_recovery.py --recovery2")
