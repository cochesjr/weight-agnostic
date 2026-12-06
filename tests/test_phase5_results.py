"""Phase 5 gate, enforced from the committed records: the headline masked configurations (C = 128, k = 0.5,
D24), every other complete masked configuration, the capacity-matched model (D25), and the alpha-mode
derived runs (D23) of every TCN-family final.

The masked grid keeps running after Phase 5's headline commit, so the gate is checked on the configurations
that are **complete**: selection, all 10 finals, a current alpha-mode record for every final, and listed as
complete in the committed tables (``results/cap100/phase5/masked.md``'s grid status). Everything complete is checked
strictly: a configuration the committed tables report must still have all of that, and the regenerated tables
must equal the committed files byte for byte. A configuration whose finals exist but whose alpha modes or
committed tables do not yet is **pending**: ``test_pending_configurations`` reports it (a warning), and it
becomes a gate subject once ``scripts/run_alpha_modes.py`` and ``scripts/make_tables.py`` are rerun and the
results committed. Sweep progress therefore never fails these tests.

Every check runs at the TCN epoch cap of 100 (D14): runs/cap100/, results/cap100/phase5/.
"""

import importlib.util
import json
import re
import warnings

import pytest

from weight_agnostic import alpha_modes as am
from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR, TCN_CAP, TCN_CAPS, cap_root
from weight_agnostic.provenance import load_record
from weight_agnostic.report import (
    FINAL_SEEDS,
    HEADLINE_LABELS,
    MASKED_LABELS,
    Phase5Data,
    alpha_rows_to_csv,
    cap_counts,
    edge_selections,
    metric_rows,
    p5_ordered,
    phase5_alpha_markdown,
    phase5_alpha_rows,
    phase5_masked_markdown,
    rows_to_csv,
)
from weight_agnostic.runner import TCN_LR_GRID, apply_selection, choose_lr

DATASETS = ("ETTh1", "ETTh2")
VAL_KEY = "ETTh1_val_H24_from-ETTh1_alpha1"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _script("run_tcn_sweep")


def committed_masked(cap: int) -> list[str]:
    """The masked configurations the committed ``<results>/phase5/masked.md`` lists as complete."""
    text = (cap_root(RESULTS_DIR, cap) / "phase5" / "masked.md").read_text(encoding="utf-8")
    return re.findall(r"^\| (masked\d_C\d+_k\d+) \| complete \|$", text, flags=re.M)


@pytest.fixture(scope="module", params=TCN_CAPS, ids=[f"cap{c}" for c in TCN_CAPS])
def cap(request):
    table = cap_root(RESULTS_DIR, request.param) / "phase5" / "masked.md"
    if not table.exists():  # sweep progress before the tables never fails
        pytest.skip(f"no committed Phase 5 tables at epoch cap {request.param} yet ({table}); run the sweep, "
                    "scripts/run_alpha_modes.py, then scripts/make_tables.py")  # fmt: skip
    return request.param


@pytest.fixture(scope="module")
def d(cap):
    """The gate subjects: every masked configuration the committed tables report (each must be complete, or
    Phase5Data raises), plus the dense and matched models."""
    data = Phase5Data(RUNS_DIR, masked_only=committed_masked(cap), cap=cap)
    missing = [x for x in HEADLINE_LABELS if x not in data.complete]
    assert not missing, f"headline configurations incomplete: {missing}; run scripts/run_tcn_sweep.py --group masked"
    return data


def masked_complete(d):
    return [x for x in d.complete if x.startswith("masked")]


def trained_complete(d):
    return [x for x in d.complete if not x.startswith(("persistence", "seasonal"))]


# ---------------------------------------------------------------- the runs themselves


def test_finals_match_the_sweep_script_and_are_clean(d, sweep):
    for label in trained_complete(d):
        sel = d.selections[label]
        for ds in DATASETS:
            runs = d.p.runs(label, ds)
            assert [r["seed"] for r in runs] == list(FINAL_SEEDS)
            for r in runs:
                assert r["config"] == apply_selection(sweep.base_config(label, ds, r["seed"], d.cap), sel)
                assert r["config"]["train"]["max_epochs"] == d.cap
                assert not r["git"]["dirty"], r["_run_dir"]
                assert r["environment"]["deterministic_algorithms"]


def test_selections_follow_from_their_grid_records(d, sweep):
    for label in trained_complete(d):
        sel = d.selections[label]
        assert sel["grid"] == list(TCN_LR_GRID)
        recs = d.selection_records(label)
        by_lr = {r["config"]["train"]["lr"]: r["fit"]["best_val_mse"] for r in recs}
        assert sel["chosen_lr"] == choose_lr(by_lr)
        for r in recs:
            assert r["config"]["eval"] == [["ETTh1", "val"]]  # selection never touches test (D15)
            assert r["config"]["train_dataset"] == "ETTh1" and r["seed"] == 0
            assert r["config"]["model_kwargs"] == sweep.base_config(label)["model_kwargs"]
            assert r["config"]["train"]["max_epochs"] == d.cap
            assert not r["git"]["dirty"]


def test_seed0_final_reproduces_its_selection_run(d):
    for label in trained_complete(d):
        sel = d.selections[label]
        (r0,) = [r for r in d.p.runs(label, "ETTh1") if r["seed"] == 0]
        assert r0["fit"]["best_val_mse"] == sel["runs"][f"{sel['chosen_lr']:g}"]["best_val_mse"]


def test_condition4_stops_on_the_alpha_set_mean(d):
    for label in masked_complete(d):
        for ds in DATASETS:
            for r in d.p.runs(label, ds):
                alphas = r["config"]["train"]["val_alphas"]
                assert alphas == ([0.5, 1.0, 1.5, 2.0] if label.startswith("masked4") else [1.0])
                if len(alphas) > 1:
                    by = r["fit"]["best_val_mse_by_alpha"]
                    assert r["fit"]["best_val_mse"] == pytest.approx(sum(by.values()) / 4, rel=1e-15)


# Finals that fail the seasonal-naive check after investigation, documented in PLAN.md (Phase 5 findings).
DOCUMENTED_SN_FAILURES: set[str] = set()


def test_every_final_beats_seasonal_naive_on_etth1_val(d):
    """Phase 3 rule, carried into Phase 5: every masked final (ETTh1-trained, as in Phase 3) beats seasonal-naive
    on ETTh1 val at alpha = 1, or the failure is investigated and documented (DOCUMENTED_SN_FAILURES). The table
    reports the same check for the dense and capacity-matched models."""
    sn = d.p.values("seasonal_naive", "ETTh1", "ETTh1", "val")[0]
    text = phase5_masked_markdown(d)
    for label in masked_complete(d):
        ok = all(v < sn for v in d.p.values(label, "ETTh1", "ETTh1", "val"))
        assert ok or label in DOCUMENTED_SN_FAILURES, label
        assert f"| {label} | " in text


def test_cap_counts_and_edges_are_reported(d):
    text = phase5_masked_markdown(d)
    assert "## Gate: runs at the epoch cap" in text and "Selections at a grid edge:" in text
    counts = cap_counts(d, trained_complete(d))
    assert {"(2)", "(3)", "(4)"} <= set(counts)
    for c in counts.values():
        assert c["n_selection"] == 4 * len(c["labels"]) and c["n_finals"] == 10 * len(c["labels"])
    edges = edge_selections(d, trained_complete(d))
    assert f"Selections at a grid edge: {', '.join(edges) if edges else 'none'}." in text


# ---------------------------------------------------------------- capacity-matched model (D25)


def test_match_follows_from_val_records_only(d, sweep):
    m = d.match
    assert m is not None, "run scripts/run_tcn_sweep.py --group matched"
    target = [load_record(d.tcn_root / "phase5" / f"{sweep.MATCH_TARGET}_ETTh1_seed{s}")["evaluations"][VAL_KEY]
              ["metrics"]["all"]["mse"] for s in FINAL_SEEDS]  # fmt: skip
    ref = [load_record(d.tcn_root / "phase4" / f"tcn_C64_ETTh1_seed{s}")["evaluations"][VAL_KEY]["metrics"]["all"]["mse"]
           for s in FINAL_SEEDS]  # fmt: skip
    assert m["target_val_mse_by_seed"] == target and m["v_star"] == sum(target) / 5
    assert m["reference_val_mse_by_seed"] == ref and m["reference_mean"] == sum(ref) / 5
    if m["chosen_width"] is None:
        assert m["v_star"] <= m["reference_mean"]
        assert not list((d.tcn_root / "phase5").glob("matched_C*_ETTh*_seed*/record.json"))  # nothing trained
        return
    selected = {}
    for c in sweep.MATCHED_WIDTHS:
        label = f"matched_C{c}"
        sel = d.selections[label]
        assert sel["grid"] == list(TCN_LR_GRID)
        run = load_record(d.tcn_root / "phase5" / "select" / label / f"lr{sel['chosen_lr']:g}")
        assert run["config"]["train"]["max_epochs"] == d.cap
        assert list(run["evaluations"]) == [VAL_KEY]  # ETTh1 val only (D7, D25)
        selected[c] = run["evaluations"][VAL_KEY]["metrics"]["all"]["mse"]
        assert m["candidates"][str(c)]["selected_val_mse"] == selected[c]
    assert m["chosen_width"] == sweep.choose_match(m["v_star"], m["reference_mean"], selected)
    assert m["chosen_label"] in d.complete
    assert [x for x in d.complete if x.startswith("matched_")] == [m["chosen_label"]]


# ---------------------------------------------------------------- alpha modes (D23)


def test_every_reported_final_has_current_alpha_modes(d):
    """Every complete configuration (the headline masked ones, every other complete masked one, the Phase 4
    dense TCN, the matched model) has a current alpha-mode record for each of its 10 finals."""
    must = [*HEADLINE_LABELS, "tcn_C64", "tcn_C128", "tcn_C256"]
    if d.match and d.match["chosen_label"]:
        must.append(d.match["chosen_label"])
    assert set(must) <= set(d.complete)
    lacking = [x for x in d.complete if x not in d.with_modes and x not in ("persistence", "seasonal_naive")]
    assert not lacking, f"run scripts/run_alpha_modes.py for {lacking}"
    assert not d.stale, f"stale alpha-mode records: {d.stale}"


def test_alpha_mode_records(d):
    for (label, train, seed), dr in d.derived.items():
        parent = next(r for r in d.finals if (r["_run_dir"], r["config"]["train_dataset"], r["seed"])
                      == (f"{label}_{train}_seed{seed}", train, seed))  # fmt: skip
        assert dr["config"] == am.alpha_mode_config(dr["config"]["parent"])
        assert dr["config"]["parent"]["checkpoint_sha256"] == parent["checkpoint"]["sha256"]
        assert dr["parent_config"] == parent["config"] and not dr["git"]["dirty"]
        s = dr["alpha_modes"]
        assert s["a_alphas"] == list(am.alpha_draws(seed))
        val = {float(a): v["mse"] for a, v in s["roles"]["source_val"]["curve"].items()}
        assert sorted(val) == list(am.ALPHA_GRID) and s["alpha_star"] == am.choose_alpha_star(val)
        for role, (ds, split) in am.splits_of(parent["config"]).items():
            key = f"{ds}_{split}_H24_from-{train}_alpha1"
            assert dr["evaluations"][key]["metrics"] == parent["evaluations"][key]["metrics"]  # exact
            assert s["roles"][role]["curve"]["1"]["mse"] == parent["evaluations"][key]["metrics"]["all"]["mse"]


def test_committed_tables_match_records(d):
    for name, text in (("masked.md", phase5_masked_markdown(d)), ("masked.csv", rows_to_csv(metric_rows(d.p.records))),
                       ("alpha_modes.md", phase5_alpha_markdown(d)),
                       ("alpha_modes.csv", alpha_rows_to_csv(phase5_alpha_rows(d)))):  # fmt: skip
        path = cap_root(RESULTS_DIR, d.cap) / "phase5" / name
        assert path.read_bytes() == text.encode("utf-8"), f"{path} is stale; rerun scripts/make_tables.py"


def test_tables_list_the_grid_status(d):
    text = phase5_masked_markdown(d)
    st = d.grid_status()
    assert set(st) == set(MASKED_LABELS if d.cap == TCN_CAP else d.masked_labels)
    assert len(st) == (21 if d.cap == TCN_CAP else 27)  # cut 2 applies from cap 100 on
    for label, status in st.items():
        assert f"| {label} | {status} |" in text
        assert (status == "complete") == (label in d.complete)


def test_match_file_is_json(d):
    path = d.tcn_root / "phase5" / "select" / "matched" / "match.json"
    assert json.loads(path.read_text(encoding="utf-8")) == d.match


def test_committed_grid_status_is_parsed(d):
    st = d.grid_status()
    # the status table lists configurations in report order (headline first, then by width, k, condition)
    assert committed_masked(d.cap) == p5_ordered([x for x in d.masked_labels if st[x] == "complete"])
    assert set(HEADLINE_LABELS) <= set(committed_masked(d.cap))


def test_pending_configurations(d):
    """Configurations whose finals exist but which the committed tables do not report yet (alpha modes or
    tables still to be produced). Reported, not failed; every one of them becomes a gate subject later."""
    everything = Phase5Data(RUNS_DIR, cap=d.cap)  # what make_tables.py would report now
    assert set(d.complete) <= set(everything.complete)  # nothing committed has gone missing
    without_modes = [x for x in everything.pending if x not in everything.complete]
    not_tabled = [x for x in everything.complete if x not in d.complete]
    if without_modes or not_tabled:
        warnings.warn(f"pending Phase 5 configurations: without alpha modes {without_modes} "
                      f"(run scripts/run_alpha_modes.py), not in the committed tables {not_tabled} "
                      f"(run scripts/make_tables.py and commit)")  # fmt: skip


def test_an_incomplete_configuration_cannot_be_reported(cap):
    with pytest.raises(ValueError, match="not complete"):
        Phase5Data(RUNS_DIR, masked_only=[*HEADLINE_LABELS, "masked4_C256_k70"], cap=cap)  # never run
