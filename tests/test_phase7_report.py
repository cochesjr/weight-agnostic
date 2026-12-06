"""Phase 7 report builders on synthetic inputs: the D31 comparison rule, the verdict logic for H1-H3 (including
the "not testable" state of H2 without headroom), the seed-paired comparison, and the condition (4) alpha
diagnostic, all regenerating identically. Inputs are hand-built so every expected outcome follows by hand."""

import numpy as np
import pytest

from weight_agnostic.report import (
    ALPHA_SET,
    C2_LABEL,
    C3_LABEL,
    C4_LABEL,
    DENSE_LABEL,
    FINAL_SEEDS,
    INCONCLUSIVE,
    NOT_IN_ORDER,
    NOT_SUPPORTED,
    NOT_TESTABLE,
    OVERLAPPING,
    PENDING,
    SEPARATED,
    SUPPORTED,
    Phase3Records,
    Phase6Data,
    alpha_diagnostic,
    alpha_diagnostic_markdown,
    alpha_diagnostic_to_csv,
    d31_below,
    d31_verdict,
    d31_verdicts,
    eval_key,
    paired_comparison,
    paired_markdown,
    paired_to_csv,
    per_seed_gap,
    verdicts_markdown,
    verdicts_to_csv,
)

MATCHED = "matched_C32"
LABELS = (C2_LABEL, C3_LABEL, C4_LABEL, DENSE_LABEL, MATCHED)
SETTINGS = {"main": ("ETTh1", "ETTh2"), "reverse": ("ETTh2", "ETTh1")}
GIT = {"commit": "abc1234def", "dirty": False}


def span(mean, lo, hi):
    return {"mean": mean, "min": lo, "max": hi}


def test_d31_below():
    assert d31_below(span(1.0, 0.9, 1.1), span(2.0, 1.5, 2.5)) == SEPARATED
    assert d31_below(span(1.0, 0.9, 1.6), span(2.0, 1.5, 2.5)) == OVERLAPPING
    assert d31_below(span(1.0, 0.9, 1.5), span(2.0, 1.5, 2.5)) == OVERLAPPING  # touching ranges overlap
    assert d31_below(span(2.0, 1.9, 2.1), span(2.0, 1.9, 2.1)) == NOT_IN_ORDER  # equal means are not in order
    assert d31_below(span(3.0, 2.9, 3.1), span(2.0, 1.5, 2.5)) == NOT_IN_ORDER


def test_d31_verdict_precedence():
    c = lambda e: {"effect": e}  # noqa: E731
    assert d31_verdict([c("holds"), c("holds")]) == SUPPORTED
    assert d31_verdict([c("holds"), c("unclear")]) == INCONCLUSIVE
    assert d31_verdict([c("unclear"), c("fails")]) == NOT_SUPPORTED
    assert d31_verdict([c("fails"), c("untestable")]) == NOT_TESTABLE  # the headroom precondition comes first


# ---------------------------------------------------------------- synthetic inputs


class FakeD5:
    """The parts of Phase5Data the Phase 7 builders read. At seed s, a model trained on A scores
    own[label] * t_s on A's test split (t_s = 0.20 + 0.002 s) and gap[label][setting] * own[label] * t_s on the
    other's, so every shift gap is gap[label][setting] (per seed and as a ratio of means), with seed-pair range
    gap * [t_0 / t_4, t_4 / t_0] = gap * [0.9615, 1.04]. Degradations: (c) c[label] + 0.01 s, (d) d[label] +
    0.01 s; the alpha-curve's max/min over the alpha set is about mm[label] + 0.01 s."""

    def __init__(self, gap, own=None, c=None, d=None, mm=None, complete=LABELS, matched=MATCHED, epochs=None,
                 match_file=True, seed_slope=0.0):
        self.complete = list(complete)
        self.match = {"chosen_label": matched} if match_file else None
        self.c, self.d, self.mm = c or {}, d or {}, mm or {}
        recs = []
        for label in LABELS:
            for setting, (a, b) in SETTINGS.items():
                for s in FINAL_SEEDS:
                    own_mse = (own or {}).get(label, 1.0) * (0.20 + 0.002 * s)
                    cross = gap[label][setting] * (1 + seed_slope * s) * own_mse  # seed_slope: per-seed gaps differ
                    ev = {eval_key(a, b, "test", 24): cross, eval_key(a, a, "test", 24): own_mse}
                    rec = {"config": {"experiment": "x", "H": 24, "model": "tcn", "label": label, "train_dataset": a}, "seed": s,
                           "git": GIT, "evaluations": {k: {"metrics": {"all": {"mse": v}}} for k, v in ev.items()}}
                    if epochs and label in epochs:
                        rec.update(epochs[label](a, s))
                    recs.append(rec)
        self.p = Phase3Records(recs, ("x",))
        self.derived = {(r["config"]["label"], r["config"]["train_dataset"], r["seed"]): {"git": GIT} for r in recs}

    def mode_values(self, label, train, role, mode, scope="all", metric="mse"):
        base = {"nominal": 1.0, "c_mean": self.c.get(label, 1.5), "d_mean": self.d.get(label, 2.0),
                "b": 0.30}[mode]  # fmt: skip
        return [1.0 if mode == "nominal" else base + 0.01 * s for s in FINAL_SEEDS]

    def curve(self, label, train, role, seed):
        lo = 0.40 if label == C4_LABEL else 0.39
        return {0.5: lo + 0.10, 1.0: lo + 0.001 * seed, 1.5: lo + 0.01, 2.0: (self.mm.get(label, 1.3) + 0.01 * seed) * lo}

    def alpha_stars(self, label, train):
        return [1.0, 1.1, 1.2, 1.1, 1.0]


GOOD_GAP = {C4_LABEL: {"main": 1.00, "reverse": 1.00}, DENSE_LABEL: {"main": 1.20, "reverse": 1.05},
            MATCHED: {"main": 1.20, "reverse": 1.20}, C2_LABEL: {"main": 1.1, "reverse": 1.1},
            C3_LABEL: {"main": 1.1, "reverse": 0.9}}  # fmt: skip
H3_OK = {"c": {C4_LABEL: 1.2}, "d": {C4_LABEL: 1.8}, "mm": {C4_LABEL: 1.2, C3_LABEL: 7.0}}


class FakeD6(Phase6Data):
    """Phase6Data's share / improvements over hand-set target-test MSEs: at seed s, N_a = 0 is 0.40 + 0.001 s;
    option o at N_a > 0 improves on it by imp[(label, o)] + spread[(label, o)] * s (imp may be {N_a: value})."""

    def __init__(self, imp, spread=None, complete=None):
        self.labels = [C4_LABEL, DENSE_LABEL, MATCHED]
        self.settings = ("main", "reverse")
        self.imp, self.spread = imp, spread or {}
        self.complete = complete if complete is not None else [
            (s, label, o) for s in self.settings for label, o in imp]  # fmt: skip
        self.runs = {}

    def values(self, setting, label, option, n_a, scope="all", metric="mse"):
        imp = self.imp[(label, option)]
        imp = imp[n_a] if isinstance(imp, dict) and n_a else imp
        return [0.40 + 0.001 * s - (0 if n_a == 0 else imp + self.spread.get((label, option), 0) * s)
                for s in FINAL_SEEDS]  # fmt: skip


NO_HEADROOM = {(C4_LABEL, "alpha"): 0.001, (C4_LABEL, "all"): 0.0, (DENSE_LABEL, "gain"): 0.004,
               (MATCHED, "gain"): 0.002}  # fmt: skip


def _by(verdicts):
    return {(v["hypothesis"], v["setting"]): v for v in verdicts}


def test_h1_outcomes():
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(NO_HEADROOM)))
    # main: 1.00 [0.9615, 1.04] against 1.20 [1.154, 1.248] for both -> separated, supported
    assert v[("H1", "main")]["verdict"] == SUPPORTED
    assert [c["outcome"] for c in v[("H1", "main")]["clauses"]] == [SEPARATED, SEPARATED]
    # reverse: dense 1.05 [1.0096, 1.092] overlaps (4)'s [0.9615, 1.04]; matched separated -> inconclusive
    assert v[("H1", "reverse")]["verdict"] == INCONCLUSIVE
    g = v[("H1", "reverse")]["clauses"][0]["a"]
    assert g["mean"] == pytest.approx(1.0) and g["min"] == pytest.approx(0.20 / 0.208) and g["n"] == 25
    worse = {**GOOD_GAP, C4_LABEL: {"main": 1.3, "reverse": 1.0}}
    v = _by(d31_verdicts(FakeD5(worse, **H3_OK), FakeD6(NO_HEADROOM)))
    assert v[("H1", "main")]["verdict"] == NOT_SUPPORTED
    assert v[("H1", "main")]["reported"][0]["clause"].startswith("ETTh1 test MSE")
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, complete=[x for x in LABELS if x != MATCHED], **H3_OK), FakeD6(NO_HEADROOM)))
    assert v[("H1", "main")]["verdict"] == PENDING and MATCHED in v[("H1", "main")]["notes"][0]


def test_h2_without_headroom_is_not_testable():
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(NO_HEADROOM)))
    for s in ("main", "reverse"):
        h = v[("H2", s)]
        assert h["verdict"] == NOT_TESTABLE
        r_clauses = [c for c in h["clauses"] if c["a_name"] == "(4) α-only R"]
        assert [c["outcome"] for c in r_clauses] == ["no headroom"] * 2 and all(c["R"] is None for c in r_clauses)
        # the improvement clause alone: 0.001 below dense's 0.004 -> not in order, shown for information
        assert 'would give "not supported"' in h["notes"][0]
        assert len(h["reported"]) == 2  # the matched model's output gain, alongside


def test_h2_supported_and_not_supported():
    ok = {(C4_LABEL, "alpha"): 0.04, (C4_LABEL, "all"): 0.05, (DENSE_LABEL, "gain"): 0.01}
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(ok)))
    h = v[("H2", "main")]
    assert h["verdict"] == SUPPORTED and not h["reported"]  # the matched model's gain runs are not complete
    assert h["clauses"][0]["R"] == pytest.approx(0.8) and h["clauses"][0]["outcome"] == "R ≥ 0.5"
    low = {**ok, (C4_LABEL, "alpha"): 0.02}  # R = 0.4
    assert _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(low)))[("H2", "main")]["verdict"] == NOT_SUPPORTED
    # R >= 0.5 but improvements overlap: (4) 0.04 + 0.001 s against dense 0.035 + 0.002 s
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK),
                         FakeD6({**ok, (DENSE_LABEL, "gain"): 0.035}, {(C4_LABEL, "alpha"): 0.001, (DENSE_LABEL, "gain"): 0.002})))  # fmt: skip
    assert v[("H2", "main")]["verdict"] == INCONCLUSIVE
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(ok, complete=[])))
    assert v[("H2", "main")]["verdict"] == PENDING


def test_h2_headroom_uses_the_larger_seed_std():
    """Phase 6 note 4: all weights must improve by more than the larger of the two seed stds. Here its runs have
    std 0.0047 (N_a = 0: 0.0016) and improve by 0.004 on average: headroom under the N_a = 0 std alone, none under
    the rule."""
    ok = {(C4_LABEL, "alpha"): 0.004, (C4_LABEL, "all"): 0.008, (DENSE_LABEL, "gain"): 0.001}
    d6 = FakeD6(ok, {(C4_LABEL, "all"): -0.002})  # improvement 0.008 - 0.002 s: mean 0.004
    sh = d6.share("main", C4_LABEL, "alpha", 200)
    std_all = float(np.std([0.001 * s + 0.002 * s for s in FINAL_SEEDS], ddof=1))
    assert sh["headroom"] == pytest.approx(0.004) and sh["threshold"] == pytest.approx(std_all)
    assert sh["status"] == "no headroom" and 0.004 > float(np.std([0.001 * s for s in FINAL_SEEDS], ddof=1))
    assert _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), d6))[("H2", "main")]["verdict"] == NOT_TESTABLE


def test_h2_precedence_with_mixed_headroom():
    """Headroom at N_a = 1000 only, where R = 0.2 < 0.5: the missing R at 200 still makes H2 not testable, and the
    information note says the other clauses fail."""
    mixed = {(C4_LABEL, "alpha"): {200: 0.0, 1000: 0.01}, (C4_LABEL, "all"): {200: 0.0, 1000: 0.05},
             (DENSE_LABEL, "gain"): 0.001}  # fmt: skip
    h = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(mixed)))[("H2", "main")]
    outcomes = [c["outcome"] for c in h["clauses"] if c["a_name"] == "(4) α-only R"]
    assert outcomes == ["no headroom", "R < 0.5"] and h["verdict"] == NOT_TESTABLE
    assert 'would give "not supported"' in h["notes"][0]


def test_missing_match_file_is_pending():
    d5 = FakeD5(GOOD_GAP, match_file=False, **H3_OK)
    v = _by(d31_verdicts(d5, FakeD6(NO_HEADROOM)))
    assert v[("H1", "main")]["verdict"] == PENDING and "match.json" in v[("H1", "main")]["notes"][0]
    assert paired_comparison(d5)["missing"] and v[("H3", "main")]["verdict"] == SUPPORTED


def test_h3_outcomes():
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, **H3_OK), FakeD6(NO_HEADROOM)))
    assert v[("H3", "main")]["verdict"] == SUPPORTED and len(v[("H3", "main")]["clauses"]) == 4
    assert [c["clause"].split(":")[0] for c in v[("H3", "reverse")]["clauses"]] == ["ETTh2 test"] * 2 + ["ETTh1 test"] * 2
    # (c) 1.2 + 0.01 s against (d) 1.21 + 0.01 s: in order, overlapping -> inconclusive
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, c={C4_LABEL: 1.2}, d={C4_LABEL: 1.21}, mm=H3_OK["mm"]), FakeD6(NO_HEADROOM)))
    assert v[("H3", "main")]["verdict"] == INCONCLUSIVE
    v = _by(d31_verdicts(FakeD5(GOOD_GAP, c={C4_LABEL: 2.5}, d={C4_LABEL: 1.8}, mm=H3_OK["mm"]), FakeD6(NO_HEADROOM)))
    assert v[("H3", "main")]["verdict"] == NOT_SUPPORTED


def test_verdict_tables_regenerate_identically():
    d5, d6 = FakeD5(GOOD_GAP, **H3_OK), FakeD6(NO_HEADROOM)
    md, csv = verdicts_markdown(d31_verdicts(d5, d6), d5, d6), verdicts_to_csv(d31_verdicts(d5, d6))
    assert md == verdicts_markdown(d31_verdicts(d5, d6), d5, d6) and csv == verdicts_to_csv(d31_verdicts(d5, d6))
    assert "| H1 | **supported** | **inconclusive** |" in md
    assert f"| H2 | **{NOT_TESTABLE}** | **{NOT_TESTABLE}** |" in md
    assert "| H3 | **supported** | **supported** |" in md
    # 2 settings x (H1: 2 clauses + 1 reported; H2: 4 clauses + 2 reported; H3: 4 clauses)
    assert len(csv.strip().splitlines()) == 1 + 2 * (3 + 6 + 4)
    assert "\r" not in md and "\r" not in csv


def test_paired_comparison_is_per_seed():
    sloped = FakeD5(GOOD_GAP, seed_slope=0.05, **H3_OK)
    g = per_seed_gap(sloped.p, C4_LABEL, ("ETTh1", "ETTh2"))
    assert g == pytest.approx([1.0 + 0.05 * s for s in FINAL_SEEDS])  # the diagonal, not the ratio of means 5 times
    d5 = FakeD5(GOOD_GAP, own={C4_LABEL: 1.1}, **H3_OK)
    g = per_seed_gap(d5.p, C4_LABEL, ("ETTh1", "ETTh2"))
    assert g == pytest.approx([1.0] * 5)  # cross_s / t_s on the diagonal
    pc = paired_comparison(d5)
    rows = {(r["setting"], r["quantity"], r["split"], r["b"]): r for r in pc["rows"]}
    r = rows[("main", "MSE, α = 1", "ETTh1 test", "dense C=128")]
    assert r["diff"] == pytest.approx([0.1 * (0.20 + 0.002 * s) for s in FINAL_SEEDS])
    r = rows[("main", "shift gap (per seed)", "ETTh1→ETTh2", "dense C=128")]
    assert r["diff"] == pytest.approx([-0.2] * 5)
    r = rows[("reverse", "(c) vs (d) degradation", "ETTh2 test", "(4) (d)")]
    assert r["diff"] == pytest.approx([-0.6] * 5)
    # 2 settings x (9 quantities: 2 MSE, the gap, 3 alpha-mode x 2 splits; x 4 comparators + 2 within-(4) rows)
    assert len(pc["rows"]) == 2 * (9 * 4 + 2)
    md = paired_markdown(pc)
    assert md == paired_markdown(paired_comparison(d5))
    assert "| shift gap (per seed) | ETTh1→ETTh2 | (4) | dense C=128 | 1.000 | 1.200 | -0.200 | -0.200 | -0.200 | 5/5 |" in md
    assert "not a D31 verdict" in md
    assert len(paired_to_csv(pc).strip().splitlines()) == 1 + 5 * len(pc["rows"])
    assert paired_comparison(FakeD5(GOOD_GAP, complete=[C4_LABEL], **H3_OK))["missing"]


def _epochs(train, seed):
    """Condition (4)'s training log: alpha = 1 val falls to 0.41 at epoch 3, the chosen (A-mean) epoch is 2."""
    a1 = [0.45, 0.42, 0.41, 0.43]
    return {"epochs": [{"val_mse_by_alpha": {"1": x}} for x in a1],
            "fit": {"best_epoch": 2, "epochs_run": 4, "best_val_mse_by_alpha": {"1": a1[1]}, "best_val_mse": 0.5}}


def _epochs3(train, seed):
    return {"epochs": [], "fit": {"best_epoch": 3, "epochs_run": 5, "best_val_mse": 0.40}}


def test_alpha_diagnostic():
    d5 = FakeD5(GOOD_GAP, epochs={C4_LABEL: _epochs, C3_LABEL: _epochs3}, **H3_OK)
    ad_ = alpha_diagnostic(d5)
    t = ad_["train"]["ETTh1"]
    assert t["source_val"]["by_alpha"][0.5] == pytest.approx([0.50] * 5)
    assert t["source_val"]["c3_alpha1"] == pytest.approx([0.39 + 0.001 * s for s in FINAL_SEEDS])
    st = t["stopping"][0]
    assert (st["at_best"], st["lowest"], st["lowest_epoch"], st["c3_best"]) == (0.42, 0.41, 3, 0.40)
    md = alpha_diagnostic_markdown(ad_)
    assert md == alpha_diagnostic_markdown(alpha_diagnostic(d5))
    assert "| 0 | 2/4 | 0.4200 | 0.4100 (3) | 0.4000 | 50% |" in md  # (0.42 - 0.41) / (0.42 - 0.40)
    # part A: alpha = 0.5 is 0.50 of 0.50 + (0.40 + 0.001 s) + 0.41 + (1.2 + 0.01 s) * 0.40; worst alpha 0.5 everywhere
    a05 = next(x for x in md.splitlines() if x.startswith("| 0.5 | 0.5000 [0.5000, 0.5000] | "))
    shares = [0.50 / (0.50 + (0.40 + 0.001 * s) + 0.41 + (1.2 + 0.01 * s) * 0.40) for s in FINAL_SEEDS]
    assert a05.split(" | ")[2] == f"{np.mean(shares):.3f} [{min(shares):.3f}, {max(shares):.3f}]"
    assert "with (4)'s highest ETTh1 val MSE, seeds 0-4: 0.5 / 0.5 / 0.5 / 0.5 / 0.5." in md
    # part B: mode b is 0.30 + 0.01 s against (3) at alpha = 1, 0.39 + 0.001 s
    assert "seeds 0-4: 1 / 1.1 / 1.2 / 1.1 / 1. Δ at α*: ETTh1 val -0.0720 [-0.0900, -0.0540], (4) worse on 0/5" in md
    shares = [np.mean([d5.curve(C4_LABEL, "ETTh1", "source_val", s)[a] for s in FINAL_SEEDS]) for a in ALPHA_SET]
    assert shares[0] == pytest.approx(0.50)
    csv = alpha_diagnostic_to_csv(ad_)
    assert len(csv.strip().splitlines()) == 1 + 2 * 5 * (2 * 6 + 3)
    assert alpha_diagnostic(FakeD5(GOOD_GAP, complete=[C4_LABEL], **H3_OK))["missing"] == [C3_LABEL]
