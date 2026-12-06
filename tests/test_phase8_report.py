"""Phase 8 report builders on synthetic records (PLAN D34-D37): the t quantile, D35's statistic and every outcome of
its H1 and H2 rules by hand (supported, not supported, inconclusive, not testable; headroom first; closed intervals
that touch 0; ties), the headline combination over N_a, pending on partial inputs, D36 never pooled with D34, D37's
read-out, and byte-identical regeneration of every table and figure. No Phase 8 result is read."""

import importlib.util
import json
import math
import shutil

import numpy as np
import pytest

from weight_agnostic import adapt as ad
from weight_agnostic.data.ett import VARIABLES
from weight_agnostic.paths import REPO_ROOT
from weight_agnostic.report import (
    AMINUS_LABEL,
    C2_LABEL,
    C3_LABEL,
    C4_LABEL,
    D35_SEEDS,
    D36_C4,
    D36_DENSE,
    DENSE_LABEL,
    INCONCLUSIVE,
    MEAN_NOT_ABOVE,
    MEAN_NOT_BELOW,
    NO_HEADROOM,
    NOT_SEPARATED,
    NOT_SUPPORTED,
    NOT_TESTABLE_D35,
    PENDING,
    SEP_ABOVE,
    SEP_BELOW,
    SUPPORTED,
    Phase8Finals,
    Recovery2Data,
    aminus_markdown,
    aminus_to_csv,
    betainc_reg,
    d35_clause,
    d35_combine,
    d35_h2,
    d35_markdown,
    d35_to_csv,
    d35_verdicts,
    d36_statistic,
    d36_to_csv,
    d37_aminus,
    eval_key,
    h2_headline,
    h2_statistic,
    paired_t,
    recovery2_markdown,
    recovery2_rows,
    recovery2_rows_to_csv,
    revin_off_recovery_markdown,
    separated_above_zero,
    separated_below_zero,
    t_cdf,
    t_quantile,
)
from weight_agnostic.runner import repo_relative

MATCHED = "matched_C32"
HEADLINE = (DENSE_LABEL, MATCHED, C2_LABEL, C3_LABEL, C4_LABEL)
SETTINGS = {"main": ("ETTh1", "ETTh2"), "reverse": ("ETTh2", "ETTh1")}
GIT = {"commit": "abc1234def", "dirty": False}
T19 = 2.0930240544083  # t_{0.975, 19}
T4 = 2.7764451051978  # t_{0.975, 4}

# t_{0.975, df} for df = 1..30, the standard printed table (3 decimals)
T_TABLE = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
           2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)  # fmt: skip


def e(s: int) -> int:
    """The seed pattern +1, -1, +1, ...: mean exactly 0 over seeds 0-19, sample sd sqrt(20/19)."""
    return 1 if s % 2 == 0 else -1


# ---------------------------------------------------------------- the t quantile


def test_t_quantile_matches_the_table_and_closed_forms():
    for df, want in enumerate(T_TABLE, start=1):
        assert t_quantile(0.975, df) == pytest.approx(want, abs=5.01e-4), df
    assert t_quantile(0.975, 1) == pytest.approx(math.tan(math.pi * 0.475), rel=1e-12)  # Cauchy
    p = 0.975  # df = 2: t = (2p - 1) / sqrt(2p(1 - p))
    assert t_quantile(p, 2) == pytest.approx((2 * p - 1) / math.sqrt(2 * p * (1 - p)), rel=1e-12)
    assert t_quantile(0.975, 19) == pytest.approx(T19, rel=1e-12)
    assert t_quantile(0.975, 4) == pytest.approx(T4, rel=1e-12)
    assert t_quantile(0.975, 10_000) == pytest.approx(1.959964 + (1.959964**3 + 1.959964) / 40_000, abs=1e-6)  # Cornish-Fisher
    assert t_quantile(0.5, 7) == 0.0
    assert t_quantile(0.975, 19) == t_quantile(0.975, 19)  # deterministic
    for bad in ((0.4, 5), (1.0, 5), (0.975, 0), (0.975, 2.5)):
        with pytest.raises(ValueError):
            t_quantile(*bad)


def test_t_cdf_closed_forms():
    for t in (-3.0, -0.7, 0.0, 0.4, 1.0, 2.5, 9.0):
        assert t_cdf(t, 1) == pytest.approx(0.5 + math.atan(t) / math.pi, abs=1e-13)
        assert t_cdf(t, 2) == pytest.approx(0.5 + t / (2 * math.sqrt(2 + t * t)), abs=1e-13)
        u = t / math.sqrt(3)
        assert t_cdf(t, 3) == pytest.approx(0.5 + (u / (1 + u * u) + math.atan(u)) / math.pi, abs=1e-13)
    assert betainc_reg(2.0, 3.0, 0.0) == 0.0 and betainc_reg(2.0, 3.0, 1.0) == 1.0
    x = 0.3  # I_x(1, b) = 1 - (1 - x)^b
    assert betainc_reg(1.0, 4.0, x) == pytest.approx(1 - (1 - x) ** 4, abs=1e-14)


# ---------------------------------------------------------------- the D35 statistic and clause


def test_paired_t_by_hand():
    v = [0.1 * e(s) - 0.3 for s in D35_SEEDS]
    st = paired_t(v)
    sd = 0.1 * math.sqrt(20 / 19)
    assert st["n"] == 20 and st["mean"] == pytest.approx(-0.3) and st["sd"] == pytest.approx(sd)
    assert st["lo"] == pytest.approx(-0.3 - T19 * sd / math.sqrt(20)) and st["hi"] == pytest.approx(-0.3 + T19 * sd / math.sqrt(20))
    assert st["below"] == 20 and st["above"] == 0
    st = paired_t([0.0, -1.0, 1.0, 0.0, 2.0])  # n = 5: ties at 0 count as neither sign
    assert (st["below"], st["above"], st["t"]) == (1, 2, pytest.approx(T4))
    assert st["hi"] == pytest.approx(0.4 + T4 * float(np.std([0, -1, 1, 0, 2], ddof=1)) / math.sqrt(5))
    with pytest.raises(ValueError):
        paired_t([1.0])


def test_clause_outcomes_and_closed_intervals():
    sep = [-0.2 + 0.05 * e(s) for s in D35_SEEDS]  # half-width 0.024
    assert d35_clause("x", "a", "b", sep)["outcome"] == SEP_BELOW
    assert d35_clause("x", "a", "b", [-x for x in sep], below=False)["outcome"] == SEP_ABOVE
    unclear = [-0.02 + 0.05 * e(s) for s in D35_SEEDS]  # [-0.044, +0.004]
    c = d35_clause("x", "a", "b", unclear)
    assert (c["outcome"], c["effect"]) == (NOT_SEPARATED, "unclear")
    assert d35_clause("x", "a", "b", [-x for x in unclear], below=False)["outcome"] == NOT_SEPARATED
    up = [0.02 + 0.05 * e(s) for s in D35_SEEDS]
    assert (d35_clause("x", "a", "b", up)["outcome"], d35_clause("x", "a", "b", up)["effect"]) == (MEAN_NOT_BELOW, "fails")
    assert d35_clause("x", "a", "b", [-x for x in up], below=False)["outcome"] == MEAN_NOT_ABOVE
    # a tie: every d_s = 0 is the closed interval [0, 0], which touches 0 and separates nothing; mean 0 fails both ways
    zero = [0.0] * 20
    assert d35_clause("x", "a", "b", zero)["outcome"] == MEAN_NOT_BELOW
    assert d35_clause("x", "a", "b", zero, below=False)["outcome"] == MEAN_NOT_ABOVE
    assert d35_clause("x", "a", "b", zero)["stat"]["below"] == 0
    # an end exactly at 0 does not separate
    assert not separated_below_zero({"hi": 0.0}) and separated_below_zero({"hi": -1e-300})
    assert not separated_above_zero({"lo": 0.0}) and separated_above_zero({"lo": 1e-300})
    # zero spread is a point interval: separated whenever the mean is off 0
    assert d35_clause("x", "a", "b", [-0.25] * 20)["outcome"] == SEP_BELOW


def test_headline_combination():
    assert d35_combine([]) == NOT_TESTABLE_D35
    assert d35_combine([SUPPORTED, SUPPORTED]) == SUPPORTED
    assert d35_combine([SUPPORTED, INCONCLUSIVE]) == INCONCLUSIVE
    assert d35_combine([INCONCLUSIVE, NOT_SUPPORTED, SUPPORTED]) == NOT_SUPPORTED
    with pytest.raises(ValueError):
        d35_combine([NOT_TESTABLE_D35])  # only N_a with headroom enter


# ---------------------------------------------------------------- H2 on hand-set MSEs


def mse0(s: int) -> float:
    """N_a = 0 target-test MSE at seed s: dyadic, so the hand-set improvements below are exact."""
    return 1.0 if s % 2 == 0 else 2.0


class FakeR2(Recovery2Data):
    """Recovery2Data's statistic over hand-set MSEs: option o of a model at N_a > 0 improves on N_a = 0 by
    imp[(label, o)], a number, a (base, spread) pair (base + spread * e(s)), or a dict {N_a: either}. ``drop``
    removes runs (setting, label, option, n_a, seed)."""

    def __init__(self, imp, family="revin", drop=()):
        self.family, self.imp = family, imp
        self.settings, self.source_of = tuple(ad.SETTINGS), dict(ad.SETTINGS)
        if family == "revin":
            self.match, self.matched = {"chosen_label": MATCHED}, MATCHED
            self.pairs, self.h2 = ad.recovery2_pairs(MATCHED, 0), ad.h2_pairs(MATCHED)
        else:
            self.match, self.matched = None, None
            self.pairs, self.h2 = ad.d36_pairs(), ad.d36_h2_pairs()
        self.labels = list(dict.fromkeys(x for x, _ in self.pairs))
        self.runs = {(s, x, o, n, seed): {} for s in self.settings for x, o in self.pairs for n in ad.N_A2
                     for seed in self.seeds_of(x, o) if (s, x, o, n, seed) not in drop}  # fmt: skip
        self.parents, self.stale = {}, []

    def _imp(self, label, option, n_a, s):
        v = self.imp.get((label, option), 0.0)
        v = v.get(n_a, 0.0) if isinstance(v, dict) else v
        base, spread = v if isinstance(v, tuple) else (v, 0.0)
        return base + spread * e(s)

    def values(self, setting, label, option, n_a, seeds=None, scope="all", metric="mse"):
        seeds = ad.SEEDS if seeds is None else seeds
        return [mse0(s) - (0.0 if n_a == 0 else self._imp(label, option, n_a, s)) for s in seeds]


# R = 0.25 / 0.5 = 0.5 exactly (a tie with the threshold holds); d = 0.25 - 0.125, zero spread: separated
GOOD = {(C4_LABEL, "all"): 0.5, (C4_LABEL, "alpha"): 0.25, (DENSE_LABEL, "gain"): 0.125, (MATCHED, "gain"): 0.0625,
        (C4_LABEL, "scores"): 0.375}  # fmt: skip


def _h2(imp, setting="main", **kw):
    return d35_h2(FakeR2(imp, **kw), setting)


def test_h2_supported_with_r_at_the_threshold():
    v = _h2(GOOD)
    assert v["verdict"] == SUPPORTED and v["headline_n_a"] == [200, 1000, 5000]
    for p in v["per_n_a"]:
        assert p["outcome"] == SUPPORTED and p["r"]["R"] == 0.5 and p["r"]["outcome"] == "R ≥ 0.5"
        assert p["headroom"]["outcome"] == SEP_ABOVE and p["headroom"]["stat"]["mean"] == 0.5
        assert p["means"] == {"0": 1.5, "alpha": 1.25, "all": 1.0}
        assert p["clause"]["outcome"] == SEP_ABOVE and p["clause"]["stat"]["mean"] == 0.125
        assert p["matched"]["clause"]["stat"]["mean"] == 0.1875  # alongside, not part of the verdict
        assert p["scores"]["R"] == 0.75 and p["scores"]["i"]["mean"] == 0.375
    assert [p["in_headline"] for p in v["per_n_a"]] == [False, True, True, True]


def test_h2_not_supported_by_r_or_by_the_mean():
    v = _h2({**GOOD, (C4_LABEL, "alpha"): 0.1875})  # R = 0.375
    assert v["verdict"] == NOT_SUPPORTED and v["per_n_a"][1]["r"]["outcome"] == "R < 0.5"
    assert v["per_n_a"][1]["clause"]["outcome"] == SEP_ABOVE  # the clause alone would hold
    v = _h2({**GOOD, (DENSE_LABEL, "gain"): 0.25})  # d_s = 0 at every seed: a tie, mean d <= 0
    p = v["per_n_a"][2]
    assert v["verdict"] == NOT_SUPPORTED and p["clause"]["outcome"] == MEAN_NOT_ABOVE and p["r"]["R"] == 0.5
    v = _h2({**GOOD, (DENSE_LABEL, "gain"): 0.3})  # dense recovers more than (4)'s alpha
    assert v["verdict"] == NOT_SUPPORTED and v["per_n_a"][3]["clause"]["outcome"] == MEAN_NOT_ABOVE


def test_h2_inconclusive():
    # R = 0.75; d = 0.25 + 0.6 e(s): half-width 0.288, so the interval [-0.038, +0.538] straddles 0
    v = _h2({**GOOD, (C4_LABEL, "alpha"): (0.375, 0.6)})
    p = v["per_n_a"][1]
    half = T19 * 0.6 * math.sqrt(20 / 19) / math.sqrt(20)
    assert p["clause"]["stat"]["lo"] == pytest.approx(0.25 - half) and p["clause"]["stat"]["lo"] < 0
    assert p["clause"]["outcome"] == NOT_SEPARATED and p["r"]["R"] == pytest.approx(0.75)
    assert p["outcome"] == INCONCLUSIVE and v["verdict"] == INCONCLUSIVE


def test_h2_without_headroom_is_not_testable_and_headroom_comes_first():
    v = _h2({**GOOD, (C4_LABEL, "all"): 0.0})  # I_s = 0: the closed interval [0, 0] touches 0
    assert v["verdict"] == NOT_TESTABLE_D35 and v["headline_n_a"] == []
    for p in v["per_n_a"]:
        assert p["headroom"]["outcome"] == NO_HEADROOM and p["r"]["R"] is None and p["outcome"] == NOT_TESTABLE_D35
        assert p["scores"]["R"] is None
    # mean I > 0 but the interval reaches below 0; the clause also fails: still not testable, not "not supported"
    v = _h2({**GOOD, (C4_LABEL, "all"): (0.05, 0.2), (DENSE_LABEL, "gain"): 0.3})
    p = v["per_n_a"][1]
    assert p["headroom"]["stat"]["mean"] == pytest.approx(0.05) and p["headroom"]["stat"]["lo"] < 0
    assert p["clause"]["outcome"] == MEAN_NOT_ABOVE and p["outcome"] == NOT_TESTABLE_D35
    assert v["verdict"] == NOT_TESTABLE_D35


def test_h2_headline_uses_only_headline_n_a_with_headroom():
    # headroom at N_a = 50 only: 50 is reported (supported) but never enters the headline
    v = _h2({**GOOD, (C4_LABEL, "all"): {50: 0.5}})
    assert v["per_n_a"][0]["outcome"] == SUPPORTED and v["verdict"] == NOT_TESTABLE_D35 and v["headline_n_a"] == []
    # headroom at 1000 and 5000: supported at 1000, inconclusive at 5000; 200 (no headroom) is left out
    imp = {**GOOD, (C4_LABEL, "all"): {1000: 0.5, 5000: 0.5}, (C4_LABEL, "alpha"): {1000: 0.25, 5000: (0.375, 0.6)}}
    v = _h2(imp)
    assert [p["outcome"] for p in v["per_n_a"]] == [NOT_TESTABLE_D35, NOT_TESTABLE_D35, SUPPORTED, INCONCLUSIVE]
    assert v["headline_n_a"] == [1000, 5000] and v["verdict"] == INCONCLUSIVE
    assert h2_headline(v["per_n_a"]) == {"n_a": [1000, 5000], "verdict": INCONCLUSIVE}
    # a failing N_a among them makes the headline not supported; a failing N_a = 50 does not
    v = _h2({**imp, (C4_LABEL, "alpha"): {1000: 0.25, 5000: 0.1}})
    assert v["verdict"] == NOT_SUPPORTED
    v = _h2({**GOOD, (C4_LABEL, "alpha"): {50: 0.0, 200: 0.25, 1000: 0.25, 5000: 0.25}})
    assert v["per_n_a"][0]["outcome"] == NOT_SUPPORTED and v["verdict"] == SUPPORTED


def test_h2_pending_on_partial_inputs():
    v = _h2(GOOD, drop={("main", C4_LABEL, "all", 5000, 17)})
    assert v["verdict"] == PENDING and "all weights" in v["notes"][0] and "seeds 0-19" in v["notes"][0]
    assert _h2(GOOD, "reverse", drop={("main", C4_LABEL, "all", 5000, 17)})["verdict"] == SUPPORTED
    # the matched gain and (4)'s scores are alongside only: missing, they leave the verdict and are noted
    v = _h2(GOOD, drop={("main", MATCHED, "gain", 50, 9), ("main", C4_LABEL, "scores", 200, 0)})
    assert v["verdict"] == SUPPORTED and all(p["matched"] is None and p["scores"] is None for p in v["per_n_a"])
    assert len(v["notes"]) == 2 and "Pending" in v["notes"][0]
    r = FakeR2(GOOD)
    r.match = r.matched = None
    assert d35_h2(r, "main")["verdict"] == PENDING


def test_d36_statistic_at_n5_and_never_pooled():
    imp = {(D36_C4, "all"): 0.5, (D36_C4, "alpha"): 0.3, (D36_DENSE, "gain"): (0.125, 0.25)}  # R = 0.6
    st = d36_statistic(FakeR2(imp, family="revin_off"))
    p = st["main"]["per_n_a"][1]
    d = [0.3 - (0.125 + 0.25 * e(s)) for s in ad.D36_SEEDS]  # e = +, -, +, -, +: mean 0.125
    assert p["clause"]["stat"]["n"] == 5 and p["clause"]["stat"]["t"] == pytest.approx(T4)
    assert p["clause"]["stat"]["mean"] == pytest.approx(np.mean(d))
    assert p["clause"]["stat"]["lo"] == pytest.approx(np.mean(d) - T4 * np.std(d, ddof=1) / math.sqrt(5))
    assert p["clause"]["outcome"] == NOT_SEPARATED and p["outcome"] == INCONCLUSIVE
    assert st["main"]["verdict"] == INCONCLUSIVE and p["matched"] is None  # D30 has no matched model
    assert d36_statistic(FakeR2(imp, family="revin_off", drop={("reverse", D36_DENSE, "gain", 50, 4)}))["reverse"]["missing"]
    with pytest.raises(ValueError, match="never pooled"):
        d36_statistic(FakeR2(GOOD))
    with pytest.raises(ValueError, match="never pooled"):
        d35_h2(FakeR2(imp, family="revin_off"), "main")


# ---------------------------------------------------------------- synthetic run records


def _metrics(mse: float) -> dict:
    leaf = lambda x: {"mse": x, "mae": x / 2, "n_windows": 100}  # noqa: E731
    return {"all": leaf(mse), "nonflat": leaf(mse * 1.01),
            "per_variable": {v: leaf(mse + i / 100) for i, v in enumerate(VARIABLES)}}  # fmt: skip


def _write(path, obj):
    path.mkdir(parents=True, exist_ok=True)
    (path / "record.json").write_text(json.dumps(obj), encoding="utf-8")


def own(s: int) -> float:
    """A final's MSE on its own training dataset's test split (dyadic: per-seed gaps are exact)."""
    return 0.25 if s % 2 == 0 else 0.5


def final_dir(root, label, ds, s):
    if s >= 5 or (label == AMINUS_LABEL and ds == "ETTh2"):
        return root / "phase8" / "seeds" / f"{label}_{ds}_seed{s}"
    if label == AMINUS_LABEL:
        return root / "phase7" / "alpha_sets" / f"{label}_{ds}_seed{s}"
    return root / "cap100" / f"phase{4 if label.startswith('tcn_') else 5}" / f"{label}_{ds}_seed{s}"


EXPERIMENT = {DENSE_LABEL: "dense_tcn", MATCHED: "matched_tcn", AMINUS_LABEL: "alpha_sets"}
DEFAULT_GAPS = {C4_LABEL: (1.0, 0.05), DENSE_LABEL: (1.2, 0.05), MATCHED: (1.2, 0.0), C2_LABEL: (0.95, 0.0),
                C3_LABEL: (1.1, 0.05), AMINUS_LABEL: (0.9, 0.05)}  # fmt: skip


def gap(gaps, label, setting, s):
    g = gaps[label] if label in gaps else DEFAULT_GAPS[label]
    g = g[setting] if isinstance(g, dict) else g
    return g[0] + g[1] * e(s)


def write_final(root, label, ds, s, gaps, revin=True, experiment=None, lr=3e-4):
    """A final trained on ``ds``: own(s) on its own test split, gap * own(s) on the other's."""
    other = "ETTh2" if ds == "ETTh1" else "ETTh1"
    setting = "main" if ds == "ETTh1" else "reverse"
    alphas = [0.5, 1.0, 1.5] if label == AMINUS_LABEL else [0.5, 1.0, 1.5, 2.0]
    cfg = {"label": label, "train_dataset": ds, "seed": s, "H": 24, "model": "tcn", "revin": revin,
           "experiment": experiment or EXPERIMENT.get(label, "masked_tcn"),
           "train": {"lr": lr, "train_alphas": alphas, "val_alphas": alphas}}  # fmt: skip
    evals = {eval_key(ds, ds, "test", 24): own(s), eval_key(ds, other, "test", 24): gap(gaps, label, setting, s) * own(s)}
    path = final_dir(root, label, ds, s) if revin else root / "phase7" / "revin_off" / f"{label}_{ds}_seed{s}"
    _write(path, {"status": "completed", "seed": s, "git": GIT, "config": cfg,
                  "checkpoint": {"sha256": f"sha-{label}-{ds}-{s}"},
                  "evaluations": {k: {"metrics": _metrics(v)} for k, v in evals.items()}})  # fmt: skip
    return path


def recovery_imp(option: str, n_a: int, s: int) -> float:
    """A synthetic improvement over N_a = 0: grows with N_a, all weights the most."""
    base = {"alpha": 0.02, "gain": 0.03, "scores": 0.04, "last": 0.05, "all": 0.08}[option]
    return base * math.log10(n_a) / 4 + 0.002 * e(s)


def write_recovery(pdir, parent, option, n_a, revin=True, version=ad.VERSION2):
    src = parent["config"]["train_dataset"]
    tgt = "ETTh2" if src == "ETTh1" else "ETTh1"
    m0 = parent["evaluations"][eval_key(src, tgt, "test", 24)]["metrics"]["all"]["mse"]
    cfg = {"kind": ad.KIND2, "version": version, "option": option, "n_a": n_a,
           "parent": {"run_dir": repo_relative(pdir), "checkpoint_sha256": parent["checkpoint"]["sha256"]}}  # fmt: skip
    if not revin:
        cfg["revin"] = False
    grad = option in ad.GRADIENT_OPTIONS
    a = {"n_updated": 1000 if grad else 1, "alpha_used": 0.9 if option == "alpha" else 1.0,
         "gain_used": 1.1 if option == "gain" else 1.0}  # fmt: skip
    if grad:
        a.update(lr=ad.LR_GRID2[option][(n_a + parent["seed"]) % 4], best_step=10, steps_run=60, best_stop_mse=0.1)
    _write(pdir / "derived" / ad.run_name2(option, n_a),
           {"status": "completed", "git": GIT, "config": cfg, "adaptation": a,
            "evaluations": {"k": {"metrics": _metrics(m0 - recovery_imp(option, n_a, parent["seed"]))}}})  # fmt: skip


def fake_runs(root, gaps=None, recovery=True, skip=()):
    """Every Phase 8 input: the D25 match file; the headline finals and aminus at seeds 0-19 on both datasets; the
    D30 RevIN-off finals (seeds 0-4); and every D34 and D36 recovery2 run. ``skip``: final directories to leave out."""
    gaps = gaps or {}
    match = root / "cap100" / "phase5" / "select" / "matched"
    match.mkdir(parents=True, exist_ok=True)
    (match / "match.json").write_text(json.dumps({"chosen_label": MATCHED}), encoding="utf-8")
    parents = {}
    for label in (*HEADLINE, AMINUS_LABEL):
        for ds in ("ETTh1", "ETTh2"):
            for s in D35_SEEDS:
                if (label, ds, s) not in skip:
                    parents[(label, ds, s)] = write_final(root, label, ds, s, gaps)
    off = {}
    for label in ("tcn_C128", "masked2_C128_k50", "masked3_C128_k50", "masked4_C128_k50"):
        for ds in ("ETTh1", "ETTh2"):
            for s in ad.D36_SEEDS:
                off[(label + ad.NOREVIN, ds, s)] = write_final(root, label + ad.NOREVIN, ds, s, {label + ad.NOREVIN:
                                                               (2.0 + 0.1 * len(label), 0.0)}, revin=False,
                                                               experiment="revin_off")  # fmt: skip
    if recovery:
        for setting, train in ad.SETTINGS.items():
            for s in D35_SEEDS:
                for label, option in ad.recovery2_pairs(MATCHED, s):
                    if (p := parents.get((label, train, s))) is not None:
                        for n_a in ad.N_A2:
                            write_recovery(p, json.loads((p / "record.json").read_text()), option, n_a)
            for label, option in ad.d36_pairs():
                for s in ad.D36_SEEDS:
                    p = off[(label, train, s)]
                    for n_a in ad.N_A2:
                        write_recovery(p, json.loads((p / "record.json").read_text()), option, n_a, revin=False)
    return root


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return fake_runs(tmp_path_factory.mktemp("runs8"))


# ---------------------------------------------------------------- H1 (D35) on records


def _h1(root, setting="main"):
    return {v["setting"]: v for v in d35_verdicts(Phase8Finals(root), Recovery2Data(root))
            if v["hypothesis"] == "H1"}[setting]


def test_h1_supported_with_d31_at_20_seeds_inconclusive(full):
    f = Phase8Finals(full)
    assert f.complete == [*HEADLINE, AMINUS_LABEL] and len(f.finals) == 6 * 40
    v = _h1(full)
    # d against dense: (1.0 + 0.05 e) - (1.2 + 0.05 e) = -0.2 at every seed; against matched -0.2 + 0.05 e
    assert v["verdict"] == SUPPORTED and [c["outcome"] for c in v["clauses"]] == [SEP_BELOW, SEP_BELOW]
    st = v["clauses"][1]["stat"]
    assert st["mean"] == pytest.approx(-0.2) and st["hi"] == pytest.approx(-0.2 + T19 * 0.05 / math.sqrt(19))
    assert st["below"] == 20 and v["per_seed_gap"][C4_LABEL] == pytest.approx([1.0 + 0.05 * e(s) for s in D35_SEEDS])
    # alongside: (2) at 0.95 is below (4) -> mean d >= 0; (3) at 1.1 + 0.05 e -> d = -0.1, separated
    assert [c["outcome"] for c in v["reported"]] == [MEAN_NOT_BELOW, SEP_BELOW]
    # D17 at 20 seeds: (4) mean cross 0.36875 over mean own 0.375; seed pairs [0.2625 / 0.5 ... 0.475 / 0.25]
    g = v["d17"][C4_LABEL]
    assert g["ratio"] == pytest.approx(0.36875 / 0.375) and g["n_pairs"] == 400
    assert (g["pair_min"], g["pair_max"]) == (pytest.approx(0.525), pytest.approx(1.9))
    assert v["d17"][MATCHED]["pair_min"] == pytest.approx(0.6) and v["d17"][MATCHED]["pair_max"] == pytest.approx(2.4)
    assert v["d31_outcome"] == INCONCLUSIVE  # the min-max ranges overlap where the paired interval separates


@pytest.mark.parametrize("gaps, verdict, outcomes", [
    ({MATCHED: (1.02, 0.1)}, INCONCLUSIVE, [SEP_BELOW, NOT_SEPARATED]),  # d = -0.02 - 0.05 e: [-0.044, +0.004]
    ({DENSE_LABEL: (0.98, 0.0)}, NOT_SUPPORTED, [MEAN_NOT_BELOW, SEP_BELOW]),
    ({DENSE_LABEL: (1.0, 0.05)}, NOT_SUPPORTED, [MEAN_NOT_BELOW, SEP_BELOW]),  # a tie: d_s = 0 at every seed
    ({MATCHED: (1.02, 0.1), DENSE_LABEL: (0.99, 0.0)}, NOT_SUPPORTED, [MEAN_NOT_BELOW, NOT_SEPARATED]),
])  # fmt: skip
def test_h1_outcomes(tmp_path, gaps, verdict, outcomes):
    root = fake_runs(tmp_path, gaps, recovery=False)
    v = _h1(root)
    assert v["verdict"] == verdict and [c["outcome"] for c in v["clauses"]] == outcomes
    if gaps.get(DENSE_LABEL) == (1.0, 0.05):
        assert v["clauses"][0]["stat"]["values"] == [0.0] * 20 and v["clauses"][0]["stat"]["below"] == 0


def test_h1_and_d37_pending_on_partial_finals(tmp_path):
    root = fake_runs(tmp_path, recovery=False, skip={(MATCHED, "ETTh2", 13), (AMINUS_LABEL, "ETTh2", 3)})
    f = Phase8Finals(root)
    assert MATCHED not in f.complete and AMINUS_LABEL not in f.complete and f.n_finals(MATCHED) == 39
    for s in ("main", "reverse"):
        v = _h1(root, s)
        assert v["verdict"] == PENDING and MATCHED in v["notes"][0]
    r = d37_aminus(f)
    assert len(r["missing"]) == 2 and "Pending" in aminus_markdown(r, f)
    assert aminus_to_csv(r) == "setting,quantity,split,a,b,seed,a_value,b_value,diff\n"
    (root / "cap100" / "phase5" / "select" / "matched" / "match.json").unlink()
    assert _h1(root)["verdict"] == PENDING and "match.json" in _h1(root)["notes"][0]


def test_extra_finals_must_differ_only_in_seed(tmp_path):
    root = fake_runs(tmp_path, recovery=False)
    write_final(root, C3_LABEL, "ETTh1", 11, {}, lr=1e-3)
    with pytest.raises(ValueError, match="differs from seed 0's"):
        Phase8Finals(root)


def test_recovery2_parents_must_differ_only_in_seed(tmp_path):
    root = fake_runs(tmp_path, recovery=False)
    write_final(root, DENSE_LABEL, "ETTh1", 9, {}, lr=1e-3)
    with pytest.raises(ValueError, match="parent config differs"):
        Recovery2Data(root)


def test_a_final_of_another_label_or_experiment_is_not_read(tmp_path):
    root = fake_runs(tmp_path, recovery=False)
    write_final(root, C2_LABEL, "ETTh2", 7, {}, experiment="revin_off")
    assert C2_LABEL not in Phase8Finals(root).complete


# ---------------------------------------------------------------- D37


def test_d37_aminus_readout(full):
    f = Phase8Finals(full)
    r = d37_aminus(f)
    s = r["settings"]["main"]
    # aminus 0.9 + 0.05 e: against dense (1.2 + 0.05 e) d = -0.3; matched 1.2 -> -0.3 + 0.05 e; (4) -> -0.1
    assert [c["stat"]["mean"] for c in s["clauses"].values()] == [pytest.approx(-0.3), pytest.approx(-0.3),
                                                                   pytest.approx(-0.1)]  # fmt: skip
    assert all(c["outcome"] == SEP_BELOW for c in s["clauses"].values()) and s["h1_rule"] == SUPPORTED
    assert list(s["clauses"]) == [DENSE_LABEL, MATCHED, C4_LABEL] and r["lrs"] == [3e-4]
    md, csv = aminus_markdown(r, f), aminus_to_csv(r)
    assert md == aminus_markdown(d37_aminus(Phase8Finals(full)), Phase8Finals(full)) and csv == aminus_to_csv(d37_aminus(f))
    # aminus: mean cross (0.95 * 0.25 + 0.85 * 0.5) / 2 over mean own 0.375; pairs 0.2375 / 0.5 ... 0.425 / 0.25
    assert "Descriptive, not a verdict" in md and "| 𝒜₋ | 0.883 [0.475, 1.700] | 0.900 [0.850, 0.950] |" in md
    assert len(csv.strip().splitlines()) == 1 + 2 * 3 * 20


def test_d37_refuses_another_alpha_set(tmp_path):
    root = fake_runs(tmp_path, recovery=False)
    for s in D35_SEEDS:  # every ETTh2 seed, so the config-identity check passes and the alpha check is reached
        q = final_dir(root, AMINUS_LABEL, "ETTh2", s) / "record.json"
        r = json.loads(q.read_text())
        r["config"]["train"]["train_alphas"] = r["config"]["train"]["val_alphas"] = [0.5, 1.0, 1.5, 2.0]
        q.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="trained on"):
        d37_aminus(Phase8Finals(root))


# ---------------------------------------------------------------- recovery2 records: loading, pooling, pending


def test_recovery2_records_are_read_by_family(full):
    r8, r36 = Recovery2Data(full), Recovery2Data(full, family="revin_off")
    assert len(r8.runs) == 800 + 600 and len(r36.runs) == 480 and not r8.stale and not r36.stale
    assert all(v.startswith("complete") for v in r8.status().values())
    assert r8.status()[("main", C4_LABEL, "alpha")] == "complete (seeds 0-19)"
    assert r8.status()[("main", C2_LABEL, "alpha")] == "complete (seeds 0-4)"
    assert r36.status()[("reverse", D36_DENSE, "gain")] == "complete (seeds 0-4)"
    # N_a = 0 is each parent's own target-test MSE: the RevIN-off dense final, not the RevIN one
    assert r36.values("main", D36_DENSE, "gain", 0) == pytest.approx([(2.0 + 0.1 * 8) * own(s) for s in range(5)])
    assert r8.values("main", DENSE_LABEL, "gain", 0) == pytest.approx([(1.2 + 0.05 * e(s)) * own(s) for s in range(5)])
    imp = r8.improvements("main", C4_LABEL, "all", 5000, D35_SEEDS)
    assert imp == pytest.approx([recovery_imp("all", 5000, s) for s in D35_SEEDS])


def test_d36_and_d34_records_are_never_pooled(tmp_path, full):
    root = fake_runs(tmp_path / "runs")  # its own root: parent references are absolute outside the repo
    # a D36-style gain record (revin False) in a RevIN parent, a D34-style one (no revin) in a RevIN-off parent, and
    # an old VERSION2: each is foreign to its family, ignored, and leaves its combination incomplete
    p = root / "cap100" / "phase4" / "tcn_C128_ETTh1_seed0"
    write_recovery(p, json.loads((p / "record.json").read_text()), "gain", 50, revin=False)
    q = root / "phase7" / "revin_off" / "tcn_C128_norevin_ETTh2_seed3"
    write_recovery(q, json.loads((q / "record.json").read_text()), "gain", 200, revin=True)
    u = root / "phase8" / "seeds" / "masked4_C128_k50_ETTh2_seed12"
    write_recovery(u, json.loads((u / "record.json").read_text()), "all", 1000, version=ad.VERSION2 + 1)
    r8, r36 = Recovery2Data(root), Recovery2Data(root, family="revin_off")
    assert r8.stale == ["tcn_C128_ETTh1_seed0/derived/recovery2_gain_n50",
                        "masked4_C128_k50_ETTh2_seed12/derived/recovery2_all_n1000"]  # fmt: skip
    assert r36.stale == ["tcn_C128_norevin_ETTh2_seed3/derived/recovery2_gain_n200"]
    assert r8.status()[("main", DENSE_LABEL, "gain")] == "not complete"
    assert r8.status()[("reverse", C4_LABEL, "all")] == "complete (seeds 0-4)"
    assert r36.status()[("reverse", D36_DENSE, "gain")] == "not complete"
    assert d35_h2(r8, "main")["verdict"] == PENDING and d35_h2(r8, "reverse")["verdict"] == PENDING
    assert d36_statistic(r36)["reverse"]["missing"] and not d36_statistic(r36)["main"]["missing"]
    # the RevIN-off parents never enter the D34 family and vice versa
    assert all(k[1] in Recovery2Data(full).labels for k in Recovery2Data(full).runs)
    assert not any(x.endswith(ad.NOREVIN) for x in Recovery2Data(full).labels)
    assert all(x.endswith(ad.NOREVIN) for x in Recovery2Data(full, family="revin_off").labels)


def test_retrained_parent_makes_its_runs_stale(tmp_path):
    root = fake_runs(tmp_path / "runs")  # its own root: parent references are absolute outside the repo
    p = root / "phase8" / "seeds" / "tcn_C128_ETTh1_seed6" / "record.json"
    rec = json.loads(p.read_text())
    rec["checkpoint"]["sha256"] = "retrained"
    p.write_text(json.dumps(rec))
    r8 = Recovery2Data(root)
    assert len([x for x in r8.stale if x.startswith("tcn_C128_ETTh1_seed6/")]) == 4  # gain at 4 N_a
    assert r8.status()[("main", DENSE_LABEL, "gain")] == "complete (seeds 0-4)"
    v = d35_h2(r8, "main")
    assert v["verdict"] == PENDING and "dense C=128 output gain" in v["notes"][0]


def test_partial_recovery_is_pending_in_every_table(tmp_path):
    root = fake_runs(tmp_path / "runs")  # its own root: parent references are absolute outside the repo
    shutil.rmtree(root / "phase8" / "seeds" / "masked4_C128_k50_ETTh1_seed17" / "derived" / "recovery2_all_n5000")
    shutil.rmtree(root / "cap100" / "phase5" / "masked2_C128_k50_ETTh2_seed1" / "derived" / "recovery2_last_n50")
    f, r8 = Phase8Finals(root), Recovery2Data(root)
    v = {(x["hypothesis"], x["setting"]): x for x in d35_verdicts(f, r8)}
    assert v[("H2", "main")]["verdict"] == PENDING and v[("H2", "reverse")]["verdict"] != PENDING
    md = d35_markdown(list(v.values()), f, r8)
    assert "### Main setting, ETTh1→ETTh2: pending" in md and "(4) all weights (recovery2, main, seeds 0-19)" in md
    rmd = recovery2_markdown(r8)
    assert "| main | masked4_C128_k50 | all | complete (seeds 0-4) |" in rmd
    assert "| reverse | masked2_C128_k50 | last | not complete |" in rmd
    rows = recovery2_rows(r8)
    assert not any(q["model"] == C2_LABEL and q["option"] == "last" and q["setting"] == "reverse" for q in rows)
    assert {q["seed"] for q in rows if q["model"] == C4_LABEL and q["option"] == "all" and q["setting"] == "main"} == set(range(5))


# ---------------------------------------------------------------- tables, CSVs, figures: regeneration


def test_tables_regenerate_identically(full):
    def build():
        f, r8, r36 = Phase8Finals(full), Recovery2Data(full), Recovery2Data(full, family="revin_off")
        v, st, a = d35_verdicts(f, r8), d36_statistic(r36), d37_aminus(f)
        return [d35_markdown(v, f, r8), d35_to_csv(v), recovery2_markdown(r8), recovery2_rows_to_csv(recovery2_rows(r8)),
                revin_off_recovery_markdown(r36, st), d36_to_csv(st), recovery2_rows_to_csv(recovery2_rows(r36)),
                aminus_markdown(a, f), aminus_to_csv(a)]  # fmt: skip

    first = build()
    assert first == build()
    assert not any("\r" in x for x in first)
    md, csv, rmd, rcsv, omd, ocsv, oruns = first[:7]
    assert "D31 at 5 seeds remains the primary pre-registered verdict" in md and "pre-registered follow-up" in md
    assert "| H1 (D35) | **supported** | **supported** |" in md
    assert "| H2 (D35) |" in md and "t₀.₉₇₅,₁₉ = 2.0930" in md
    # recovery2.csv: 10 H2 combinations at 20 seeds and 30 others at 5, each at N_a = 0 and the 4 N_a, 9 scopes
    assert len(rcsv.strip().splitlines()) == 1 + (10 * 20 + 30 * 5) * 5 * 9
    assert len(oruns.strip().splitlines()) == 1 + 24 * 5 * 5 * 9
    lr_rows = [q.split(",") for q in rcsv.splitlines()[1:] if ",all,1000,7,1000," in q and ",all,," in q]
    assert lr_rows and lr_rows[0][8] == f"{ad.LR_GRID2['all'][(1000 + 7) % 4]:g}"  # each run's chosen lr
    assert "| (4) C=128, k=0.50 | all weights | 1e-05, 3e-05, 0.0001, 0.0003 |" in rmd
    assert "Descriptive, not a verdict" in omd and "t₀.₉₇₅,₄ = 2.7764" in omd and "never pooled" in omd
    assert ocsv.startswith("hypothesis,setting,verdict,part") and '"H2 (D36, descriptive)",main,descriptive: ' in ocsv
    # verdicts.csv: per-seed values follow each statistic's summary row
    rows = csv.splitlines()
    i = next(k for k, q in enumerate(rows)
             if q.startswith("H1 (D35),main,supported,clause,,(4)'s per-seed shift gap separated below dense"))
    assert [q.split(",")[8] for q in rows[i + 1 : i + 21]] == [str(s) for s in D35_SEEDS]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_recovery2_figures_regenerate_identically(full, tmp_path):
    mod = _script("plot_recovery")
    for setting in ("main", "reverse"):
        a, b = tmp_path / f"a_{setting}.png", tmp_path / f"b_{setting}.png"
        assert mod.plot2(Recovery2Data(full), setting, a) and mod.plot2(Recovery2Data(full), setting, b)
        assert a.read_bytes() == b.read_bytes() and a.stat().st_size > 10_000
    with pytest.raises(ValueError):
        mod.plot2(Recovery2Data(full, family="revin_off"), "main", tmp_path / "x.png")
    empty = tmp_path / "empty"
    (empty / "cap100" / "phase5" / "select" / "matched").mkdir(parents=True)
    assert not mod.plot2(Recovery2Data(empty), "main", tmp_path / "y.png")


def test_make_tables_phase8_writes_or_skips(full, tmp_path, monkeypatch):
    mod = _script("make_tables")
    monkeypatch.setattr(mod, "RUNS_DIR", full)
    mod.phase8(tmp_path / "out")
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["aminus_gap.csv", "aminus_gap.md", "recovery2.csv", "recovery2.md", "revin_off_recovery.csv",
                     "revin_off_recovery.md", "revin_off_recovery_runs.csv", "verdicts.csv", "verdicts.md"]  # fmt: skip
    first = {n: (tmp_path / "out" / n).read_bytes() for n in names}
    mod.phase8(tmp_path / "out")
    assert first == {n: (tmp_path / "out" / n).read_bytes() for n in names}
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(mod, "RUNS_DIR", empty)
    mod.phase8(tmp_path / "none")
    assert not (tmp_path / "none").exists()
    # an aminus final alone (not a D35 input) writes the D37 table only
    only = tmp_path / "only"
    write_final(only, AMINUS_LABEL, "ETTh2", 0, {})
    monkeypatch.setattr(mod, "RUNS_DIR", only)
    mod.phase8(tmp_path / "out2")
    assert sorted(p.name for p in (tmp_path / "out2").iterdir()) == ["aminus_gap.csv", "aminus_gap.md"]


def test_statistic_on_records_matches_h2_statistic(full):
    """The record-backed statistic equals ``h2_statistic`` on the same values (H2 at 20 seeds, main setting)."""
    r8 = Recovery2Data(full)
    v = d35_h2(r8, "main")
    per = h2_statistic(r8, "main", D35_SEEDS, C4_LABEL, DENSE_LABEL, MATCHED, True)
    assert [p["outcome"] for p in v["per_n_a"]] == [p["outcome"] for p in per]
    p = v["per_n_a"][3]
    d = [recovery_imp("alpha", 5000, s) - recovery_imp("gain", 5000, s) for s in D35_SEEDS]
    assert p["clause"]["stat"]["mean"] == pytest.approx(np.mean(d)) and p["clause"]["outcome"] == MEAN_NOT_ABOVE
    assert p["r"]["R"] == pytest.approx(0.02 / 0.08)
