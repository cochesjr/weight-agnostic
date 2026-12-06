"""Phase 7 gate on the committed analysis files: the D31 verdict table, the seed-paired comparison and the
condition (4) alpha diagnostic (both additions) regenerate byte for byte from the run records; every verdict is
one of D31's outcomes in each setting, H2's alone may be "not testable" (D31's headroom precondition, PLAN Phase 7
implementation notes), and that state agrees with the committed Phase 6 recovery table; and the verdicts read
the same numbers as the committed Phase 5 tables. Each check skips while its file does not exist (it is checked for
existence, as the Phase 5 and 6 gates do; scripts/make_tables.py writes the verdict files once the cap-100 Phase 5
and Phase 6 records exist). The Mackey-Glass and RevIN-off checks take the configurations their table lists as
complete as the subjects (``only=``), so a sweep that is still running never fails them; a Mackey-Glass table
without its figure fails (run scripts/plot_mg_gaps.py). The bare-network check (D30) runs on every completed
RevIN-off final, committed or not. The D33 alpha-set table (addition, analysis note 7) regenerates byte for byte
from its committed records and the cap-100 conditions (3) and (4)."""

import importlib.util
import re

import pytest

from weight_agnostic.data import mackey_glass as mg
from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR, TCN_CAP, cap_root
from weight_agnostic.report import (
    INCONCLUSIVE,
    MG_CSV_FIELDS,
    AlphaSetsData,
    alpha_sets,
    alpha_sets_markdown,
    alpha_sets_to_csv,
    MGData,
    RevinOffData,
    bare_network_check,
    committed_sweep_labels,
    mg_markdown,
    mg_rows,
    revin_off_markdown,
    revin_off_rows,
    rows_to_csv,
    sweep_rows_to_csv,
    NOT_SUPPORTED,
    NOT_TESTABLE,
    SUPPORTED,
    Phase5Data,
    Phase6Data,
    alpha_diagnostic,
    alpha_diagnostic_markdown,
    alpha_diagnostic_to_csv,
    committed_recovery_pairs,
    d31_verdicts,
    paired_comparison,
    paired_markdown,
    paired_to_csv,
    verdicts_markdown,
    verdicts_to_csv,
)

OUT = RESULTS_DIR / "phase7"
VERDICTS = OUT / "verdicts.md"
needs_verdicts = pytest.mark.skipif(not VERDICTS.exists(), reason=f"no committed verdict table yet ({VERDICTS})")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def d5():
    return Phase5Data(RUNS_DIR, cap=TCN_CAP)


@pytest.fixture(scope="module")
def d6():
    table = RESULTS_DIR / "phase6" / "recovery.md"
    return Phase6Data(cap_root(RUNS_DIR), pairs_only=committed_recovery_pairs(table.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def verdicts(d5, d6):
    return d31_verdicts(d5, d6)


@needs_verdicts
def test_verdict_table_regenerates_identically(verdicts, d5, d6):
    assert VERDICTS.read_bytes() == verdicts_markdown(verdicts, d5, d6).encode("utf-8"), \
        "verdicts.md is stale; rerun scripts/make_tables.py"
    assert (OUT / "verdicts.csv").read_bytes() == verdicts_to_csv(verdicts).encode("utf-8")


@needs_verdicts
def test_paired_and_diagnostic_regenerate_identically(d5):
    pc = paired_comparison(d5)
    assert not pc["missing"]
    assert (OUT / "paired.md").read_bytes() == paired_markdown(pc).encode("utf-8")
    assert (OUT / "paired.csv").read_bytes() == paired_to_csv(pc).encode("utf-8")
    ad_ = alpha_diagnostic(d5)
    assert not ad_["missing"]
    assert (OUT / "alpha_diagnostic.md").read_bytes() == alpha_diagnostic_markdown(ad_).encode("utf-8")
    assert (OUT / "alpha_diagnostic.csv").read_bytes() == alpha_diagnostic_to_csv(ad_).encode("utf-8")


@needs_verdicts
def test_every_hypothesis_has_a_d31_outcome_in_each_setting(verdicts):
    """Gate: each hypothesis gets supported, inconclusive, or not supported under D31, in each setting. The one
    exception allowed is H2 without D31's headroom, which D31 gives no outcome."""
    assert sorted((v["hypothesis"], v["setting"]) for v in verdicts) == [
        (h, s) for h in ("H1", "H2", "H3") for s in ("main", "reverse")]  # fmt: skip
    for v in verdicts:
        allowed = {SUPPORTED, INCONCLUSIVE, NOT_SUPPORTED} | ({NOT_TESTABLE} if v["hypothesis"] == "H2" else set())
        assert v["verdict"] in allowed, (v["hypothesis"], v["setting"], v["verdict"])


@needs_verdicts
def test_h2_headroom_agrees_with_the_recovery_table(verdicts):
    """Each H2 R clause is "no headroom" exactly where the committed recovery table reports no R for condition
    (4)'s alpha-only option, and R matches it where it is reported."""
    text = (RESULTS_DIR / "phase6" / "recovery.md").read_text(encoding="utf-8")
    for v in (v for v in verdicts if v["hypothesis"] == "H2"):
        section = text.split(f"### Recovery shares R (D31, {v['setting']} setting)")[1]
        (row,) = re.findall(r"^\| \(4\) C=128, k=0\.50 \| α only \| (.+) \|$", section.split("###")[0], flags=re.M)
        cells = dict(zip((50, 200, 1000), row.split(" | ")))
        for c in (c for c in v["clauses"] if c["a_name"] == "(4) α-only R"):
            n_a = int(re.match(r"N_a = (\d+)", c["clause"])[1])
            assert (c["outcome"] == "no headroom") == (cells[n_a] == "no headroom")
            if c["R"] is not None:
                assert cells[n_a] == f"{c['R']:.3f}"


@needs_verdicts
def test_verdicts_read_the_phase5_numbers(verdicts):
    """The H1 shift gaps and the H3 brittleness spans are the committed cap-100 alpha-mode table's numbers."""
    text = (cap_root(RESULTS_DIR, TCN_CAP) / "phase5" / "alpha_modes.md").read_text(encoding="utf-8")
    (gap_row,) = re.findall(r"^\| masked4_C128_k50 \| (\d.*) \|$", text.split("## Shift gaps under")[1].split("##")[0],
                            flags=re.M)  # fmt: skip
    gaps = gap_row.split(" | ")  # main alpha = 1, alpha*, (e); reverse alpha = 1, alpha*, (e)
    by = {(v["hypothesis"], v["setting"]): v for v in verdicts}
    for setting, cell in (("main", gaps[0]), ("reverse", gaps[3])):
        a = by[("H1", setting)]["clauses"][0]["a"]
        assert cell == f"{a['mean']:.3f} [{a['min']:.3f}, {a['max']:.3f}]"
    britt = text.split("## Brittleness read-outs")[1]
    for setting, train in (("main", "ETTh1"), ("reverse", "ETTh2")):
        for c in by[("H3", setting)]["clauses"]:
            split = c["clause"].split(":")[0]
            (row,) = re.findall(rf"^\| masked4_C128_k50 \| {train} \| {split} \| (.+) \|$", britt, flags=re.M)
            cdeg, ddeg, mm = row.split(" | ")
            s = lambda x: f"{x['mean']:.3f} [{x['min']:.3f}, {x['max']:.3f}]"  # noqa: E731
            if c["a_name"] == "(4) (c)":
                assert (s(c["a"]), s(c["b"])) == (cdeg, ddeg)
            else:
                assert s(c["a"]) == mm


# ---------------------------------------------------------------- Mackey-Glass (D29) and RevIN off (D30)

MG_TABLE, REVIN_TABLE = OUT / "mackey_glass_models.md", OUT / "revin_off.md"
needs_mg = pytest.mark.skipif(not MG_TABLE.exists(), reason=f"no committed Mackey-Glass model table yet ({MG_TABLE})")
needs_revin = pytest.mark.skipif(not REVIN_TABLE.exists(), reason=f"no committed RevIN-off table yet ({REVIN_TABLE})")


def _mg():
    """The committed table's configurations (each must still be complete), as the gate subjects."""
    committed = committed_sweep_labels(MG_TABLE.read_text(encoding="utf-8"))
    return MGData(RUNS_DIR / "phase7" / "mackey_glass", only=committed), committed


@needs_mg
def test_mg_tables_and_figure_regenerate_identically(tmp_path):
    d, committed = _mg()
    assert d.complete == committed
    assert MG_TABLE.read_bytes() == mg_markdown(d).encode("utf-8"), "rerun scripts/make_tables.py"
    assert (OUT / "mackey_glass_models.csv").read_bytes() == sweep_rows_to_csv(mg_rows(d), MG_CSV_FIELDS).encode("utf-8")
    mod = _script("plot_mg_gaps")
    made = mod.plot(d, tmp_path / "gaps.png")
    assert made == mod.OUT.exists(), f"{mod.OUT} is missing or should not exist; rerun scripts/plot_mg_gaps.py"
    if made:
        assert mod.OUT.read_bytes() == (tmp_path / "gaps.png").read_bytes(), "rerun scripts/plot_mg_gaps.py"


@needs_mg
def test_every_mg_model_beats_persistence_on_tau17_val():
    """Gate (Phase 7): every Mackey-Glass model beats persistence on tau = 17 val (every seed)."""
    d, committed = _mg()
    pv = d.persistence_mse(mg.SOURCE, "val")
    assert pv is not None, "the tau = 17 persistence record is missing (scripts/run_mg_sweep.py --only persistence)"
    for x in committed:
        assert all(v < pv for v in d.values(x, mg.SOURCE, mg.SOURCE, "val")), x


def _revin():
    committed = committed_sweep_labels(REVIN_TABLE.read_text(encoding="utf-8"))
    return RevinOffData(RUNS_DIR / "phase7" / "revin_off", only=committed), committed


@needs_revin
def test_revin_off_tables_regenerate_identically(d5):
    d, committed = _revin()
    assert d.complete == committed
    assert REVIN_TABLE.read_bytes() == revin_off_markdown(d, d5).encode("utf-8"), "rerun scripts/make_tables.py"
    assert (OUT / "revin_off.csv").read_bytes() == rows_to_csv(revin_off_rows(d)).encode("utf-8")


def test_revin_off_models_are_bare_networks():
    """Gate (Phase 7, D30): every completed RevIN-off final is the bare network: its record (class, no wrapper, no
    affine parameters, RevIN off, D10's trainable count) and, where the checkpoint is present (checkpoints are
    not committed), its tensor names: the TCN's or MaskedTCN's own, with no ``inner.`` wrapper prefix."""
    import torch

    d = RevinOffData(RUNS_DIR / "phase7" / "revin_off")
    for (label, ds, s), rec in d.finals.items():
        c = bare_network_check(rec)
        assert c["ok"], (label, ds, s, c)
        ckpt = d.root / rec["_run_dir"] / "checkpoint.pt"
        if ckpt.exists():
            names = list(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
            prefix = ("weight", "scores.") if rec["config"]["model"] == "masked_tcn" else ("convs.", "out")
            assert names and all(n.startswith(prefix) for n in names), (label, ds, s, names)


# ---------------------------------------------------------------- the alpha-set experiment (D33, addition)

ALPHA_SETS_TABLE = OUT / "alpha_sets.md"


@pytest.mark.skipif(not ALPHA_SETS_TABLE.exists(), reason=f"no committed alpha-set table yet ({ALPHA_SETS_TABLE})")
def test_alpha_sets_table_regenerates_identically(d5):
    r = alpha_sets(AlphaSetsData(RUNS_DIR / "phase7" / "alpha_sets"), d5)
    assert not r["missing"]
    assert ALPHA_SETS_TABLE.read_bytes() == alpha_sets_markdown(r).encode("utf-8"), "rerun scripts/make_tables.py"
    assert (OUT / "alpha_sets.csv").read_bytes() == alpha_sets_to_csv(r).encode("utf-8")
