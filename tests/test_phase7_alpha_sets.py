"""The D33 alpha-set report (PLAN Phase 7 analysis note 7; results/phase7/alpha_sets.{md,csv}) on synthetic run
records: the alpha = 1 MSEs, the seed-paired differences against conditions (3) and (4), the per-seed share of the
(4) - (3) gap closed, note 7's read-out in each of its outcomes, the lr caveat, training lengths and the epoch-cap
count, the pending state, and identical regeneration. Every expected value follows by hand from the inputs."""

import importlib.util
import json

import numpy as np
import pytest

from weight_agnostic.paths import REPO_ROOT
from weight_agnostic.report import (
    ALPHA_SETS,
    AMINUS_LABEL,
    AMINUS_LR_CHECK_LABEL,
    APLUS_LABEL,
    C3_LABEL,
    C4_LABEL,
    FINAL_SEEDS,
    AlphaSetsData,
    Phase3Records,
    alpha_sets,
    alpha_sets_markdown,
    alpha_sets_plan,
    alpha_sets_to_csv,
    eval_key,
)

GIT = {"commit": "abc1234def", "dirty": False}
SPLITS = (("ETTh1", "val"), ("ETTh1", "test"), ("ETTh2", "test"))
BASE = {"ETTh1 val": 0.40, "ETTh1 test": 0.30, "ETTh2 test": 0.20}  # (3) at seed s: BASE + 0.001 s
GAP = 0.020  # (4) - (3) at every seed and split (unless a test overrides seed 0)
GRID = ("0.0001", "0.0003", "0.001", "0.003")
LRS = {APLUS_LABEL: 3e-4, AMINUS_LABEL: 1e-3}


def c3(sp, s):
    return BASE[sp] + 0.001 * s


def c4(sp, s, gap0=GAP):
    return c3(sp, s) + (gap0 if s == 0 else GAP)


def _train(alphas, lr):
    return {"train_alphas": list(alphas), "val_alphas": list(alphas), "max_epochs": 100, "lr": lr}


def _evals(mse):  # mse: "ds split" -> value
    return {eval_key("ETTh1", ds, split, 24): {"metrics": {"all": {"mse": mse[f"{ds} {split}"]}}} for ds, split in SPLITS}


def _write(path, obj):
    path.mkdir(parents=True, exist_ok=True)
    (path / "record.json").write_text(json.dumps(obj), encoding="utf-8")


def fake_alpha_sets(root, share, gap0=GAP, drop=(), alphas=None):
    """share[label][split]: per-seed shares of the (4) - (3) gap closed; X_s = (4)_s - share_s * gap_s. Finals stop
    early at best epoch 40 + s of 50 + s; the aminus lr 1e-4 selection run trains all 100 epochs (best epoch 100)."""
    for label, a in ALPHA_SETS.items():
        a = (alphas or {}).get(label, a)
        runs = {}
        for i, lr in enumerate(GRID):
            at_cap = label == AMINUS_LABEL and lr == "0.0001"
            fit = {"best_epoch": 100 if at_cap else 30, "epochs_run": 100 if at_cap else 40, "stopped_early": not at_cap}
            _write(root / "select" / label / f"lr{float(lr):g}", {"status": "completed", "git": GIT, "fit": fit,
                   "config": {"experiment": "alpha_sets", "label": label, "train": _train(a, float(lr))}})  # fmt: skip
            runs[lr] = {"best_val_mse": 0.45 + 0.01 * i, "best_epoch": fit["best_epoch"], "run": f"lr{float(lr):g}"}
        if (label, "selection") not in drop:
            (root / "select" / label / "selection.json").write_text(
                json.dumps({"chosen_lr": LRS[label], "runs": runs}), encoding="utf-8")  # fmt: skip
        for s in FINAL_SEEDS:
            if (label, s) in drop:
                continue
            mse = {sp: c4(sp, s, gap0) - share[label][sp][s] * (c4(sp, s, gap0) - c3(sp, s)) for sp in BASE}
            _write(root / f"{label}_ETTh1_seed{s}", {
                "status": "completed", "seed": s, "git": GIT, "evaluations": _evals(mse),
                "config": {"experiment": "alpha_sets", "label": label, "model": "masked_tcn", "train_dataset": "ETTh1",
                           "H": 24, "train": _train(a, LRS[label])},
                "fit": {"best_epoch": 40 + s, "epochs_run": 50 + s, "stopped_early": True}})  # fmt: skip
    return AlphaSetsData(root)


class FakeD5:
    """The parts of Phase5Data the builder reads: (3) and (4) ETTh1-trained finals at lr 3e-4; (4)'s seed 0 runs to
    the cap (best epoch 100 of 100)."""

    def __init__(self, gap0=GAP, complete=(C3_LABEL, C4_LABEL)):
        self.complete = list(complete)
        self.selections = {C3_LABEL: {"chosen_lr": 3e-4}, C4_LABEL: {"chosen_lr": 3e-4}}
        recs = []
        for label, f in ((C3_LABEL, c3), (C4_LABEL, lambda sp, s: c4(sp, s, gap0))):
            for s in FINAL_SEEDS:
                cap = label == C4_LABEL and s == 0
                fit = {"best_epoch": 100 if cap else 20 + s, "epochs_run": 100 if cap else 30 + s, "stopped_early": not cap}
                recs.append({"config": {"experiment": "x", "H": 24, "model": "masked_tcn", "label": label,
                                        "train_dataset": "ETTh1", "train": {"lr": 3e-4, "max_epochs": 100}},
                             "seed": s, "git": GIT, "fit": fit, "evaluations": _evals({sp: f(sp, s) for sp in BASE})})  # fmt: skip
        self.p = Phase3Records(recs, ("x",))


def per_seed(xs):
    xs = list(xs)
    return {sp: xs for sp in BASE}


NEITHER = {APLUS_LABEL: per_seed(0.1 * s for s in FINAL_SEEDS), AMINUS_LABEL: per_seed(0.9 - 0.1 * s for s in FINAL_SEEDS)}


def test_plan_matches_the_run_script():
    spec = importlib.util.spec_from_file_location("run_alpha_sets", REPO_ROOT / "scripts" / "run_alpha_sets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.LABELS == ALPHA_SETS
    assert mod.FIXED_LR == {AMINUS_LR_CHECK_LABEL: (ALPHA_SETS[AMINUS_LABEL], 3e-4)}
    finals = {d for k, _, d in mod.plan(tuple(mod.LABELS)) if k == "final"}
    assert finals == {mod.ROOT / f"{x}_{ds}_seed{s}" for x, (dss, ss, m) in alpha_sets_plan().items() for ds in dss
                      for s in ss}  # fmt: skip
    assert not any(m for _, _, m in alpha_sets_plan().values())  # no alpha modes (note 7)


def test_values_differences_and_shares(tmp_path):
    r = alpha_sets(fake_alpha_sets(tmp_path, NEITHER), FakeD5())
    assert not r["missing"] and r["splits"] == ["ETTh1 val", "ETTh1 test", "ETTh2 test"]
    assert r["values"][C3_LABEL]["ETTh1 test"] == pytest.approx([0.30 + 0.001 * s for s in FINAL_SEEDS])
    assert r["gap"]["ETTh2 test"] == pytest.approx([GAP] * 5)
    p, m = r["paired"][(APLUS_LABEL, "ETTh1 val")], r["paired"][(AMINUS_LABEL, "ETTh1 val")]
    # aplus: X - (3) = GAP (1 - 0.1 s); X - (4) = -0.1 s GAP; share 0.1 s
    assert p["vs_c3"] == pytest.approx([0.02 - 0.002 * s for s in FINAL_SEEDS])
    assert p["vs_c4"] == pytest.approx([-0.002 * s for s in FINAL_SEEDS])
    assert p["share"] == pytest.approx([0.1 * s for s in FINAL_SEEDS])
    # aminus: share 0.9 - 0.1 s; X - (3) = GAP (0.1 + 0.1 s); X - (4) = -GAP (0.9 - 0.1 s)
    assert m["vs_c3"] == pytest.approx([0.002 + 0.002 * s for s in FINAL_SEEDS])
    assert m["vs_c4"] == pytest.approx([-0.018 + 0.002 * s for s in FINAL_SEEDS])
    sp = r["shares"][(AMINUS_LABEL, "ETTh1 test")]
    assert (sp["mean"], sp["min"], sp["max"], sp["n"]) == pytest.approx((0.7, 0.5, 0.9, 5))
    assert r["closes"] == {APLUS_LABEL: False, AMINUS_LABEL: True} and r["outcome"] == "neither"
    md = alpha_sets_markdown(r)
    assert "| (3) `masked3_C128_k50` | α = 1 only | 0.0003 | 0.4020 [0.4000, 0.4040] | 0.3020 [0.3000, 0.3040] | " \
           "0.2020 [0.2000, 0.2040] |" in md
    assert "| 𝒜₊ | ETTh1 test | +0.0160 [+0.0120, +0.0200] | 0/5 | -0.0040 [-0.0080, +0.0000] | 4/5 |" in md
    assert "| 𝒜₋ | ETTh2 test | +0.0060 [+0.0020, +0.0100] | 0/5 | -0.0140 [-0.0180, -0.0100] | 5/5 |" in md
    assert "| 𝒜₊ | ETTh1 val | +0.0200 [+0.0200, +0.0200] | 0.20 [0.00, 0.40] | 5/5 |" in md
    assert "| 𝒜₋ | ETTh1 test | +0.0200 [+0.0200, +0.0200] | 0.70 [0.50, 0.90] | 5/5 |" in md
    assert "not a D31 verdict" in md


def test_readout_neither_and_lr_caveat(tmp_path):
    md = alpha_sets_markdown(alpha_sets(fake_alpha_sets(tmp_path, NEITHER), FakeD5()))
    assert ("Neither of note 7's anticipated outcomes holds. Both need 𝒜₊ to close most of the gap to (3), and it "
            "does not. 𝒜₋, the control, does.") in md  # fmt: skip
    assert ("- Dropping α = 0.5 (𝒜₊ = {1, 1.5, 2}) closes 0.20 [0.00, 0.40] of the ETTh1 val gap, 0.20 [0.00, 0.40] "
            "of the ETTh1 test gap, and 0.20 [0.00, 0.40] of the ETTh2 test gap. Seeds on which it is below (4): 4/5 "
            "on ETTh1 val, 4/5 on ETTh1 test, 4/5 on ETTh2 test.") in md  # fmt: skip
    assert "- Dropping α = 2 (𝒜₋ = {0.5, 1, 1.5}) closes 0.70 [0.50, 0.90] of the ETTh1 val gap" in md
    assert ("(4) and (3) were both trained at lr 0.0003. 𝒜₊ chose 0.0003, (4)'s lr. 𝒜₋ chose 0.001, so 𝒜₋ differs "
            "from (4) in its lr as well as its α set") in md  # fmt: skip


@pytest.mark.parametrize("plus, minus, outcome, text", [
    (0.6, 0.2, "small_alpha", "Note 7's first anticipated outcome holds: 𝒜₊ closes most of the gap to (3) and 𝒜₋ "
                              "does not, so small α is implicated."),
    (0.7, 0.8, "spread", "Note 7's second anticipated outcome holds: both sets close most of the gap to (3), so the "
                         "cost comes from the spread over α, not from small α."),
    (0.2, 0.2, "neither", "and it does not. Nor does 𝒜₋, the control."),
    (0.45, 0.8, "neither", "and it does not. 𝒜₋, the control, does."),
])  # fmt: skip
def test_readout_outcomes(tmp_path, plus, minus, outcome, text):
    share = {APLUS_LABEL: per_seed([plus] * 5), AMINUS_LABEL: per_seed([minus] * 5)}
    r = alpha_sets(fake_alpha_sets(tmp_path, share), FakeD5())
    assert r["outcome"] == outcome and text in alpha_sets_markdown(r)


def test_most_needs_both_val_and_test(tmp_path):
    plus = {"ETTh1 val": [0.4] * 5, "ETTh1 test": [0.9] * 5, "ETTh2 test": [0.9] * 5}
    r = alpha_sets(fake_alpha_sets(tmp_path, {APLUS_LABEL: plus, AMINUS_LABEL: per_seed([0.1] * 5)}), FakeD5())
    assert r["closes"][APLUS_LABEL] is False and r["outcome"] == "neither"


def test_share_undefined_where_4_is_not_above_3(tmp_path):
    r = alpha_sets(fake_alpha_sets(tmp_path, NEITHER, gap0=-0.001), FakeD5(gap0=-0.001))
    p = r["paired"][(AMINUS_LABEL, "ETTh1 test")]
    assert p["share"][0] is None and p["share"][1:] == pytest.approx([0.8, 0.7, 0.6, 0.5])
    s = r["shares"][(AMINUS_LABEL, "ETTh1 test")]
    assert (s["mean"], s["n"]) == pytest.approx((0.65, 4))
    md = alpha_sets_markdown(r)
    assert "| 𝒜₋ | ETTh1 test | +0.0158 [-0.0010, +0.0200] | 0.65 [0.50, 0.80] | 4/5 |" in md
    assert "masked4_C128_k50_aminus,share of the (4)-(3) gap closed,ETTh1 test,0,nan" in alpha_sets_to_csv(r)


def test_selections_training_length_and_cap(tmp_path):
    r = alpha_sets(fake_alpha_sets(tmp_path, NEITHER), FakeD5())
    assert r["lrs"] == {APLUS_LABEL: 3e-4, AMINUS_LABEL: 1e-3, C4_LABEL: 3e-4, C3_LABEL: 3e-4}
    assert r["caps"] == {"selection_at_cap": 1, "n_selection": 8, "finals_at_cap": 0, "n_finals": 10, "best_at_cap": 1}
    md = alpha_sets_markdown(r)
    assert "| 𝒜₋ | 0.4500 (100) | 0.4600 (30) | 0.4700 (30) | 0.4800 (30) | 0.001 |" in md
    assert "| (4) | 100/100* | 21/31 | 22/32 | 23/33 | 24/34 |" in md
    assert "| 𝒜₊ | 40/50 | 41/51 | 42/52 | 43/53 | 44/54 |" in md
    assert ("α-set runs at the epoch cap: 1 of 8 selection runs and 0 of 10 finals; best epoch at the cap: 1. For "
            "reference, (4)'s ETTh1-trained finals at the cap: 1 of 5.") in md  # fmt: skip
    assert "| abc1234def | False | 18 |" in md


def test_regenerates_identically_and_csv(tmp_path):
    d, d5 = fake_alpha_sets(tmp_path, NEITHER), FakeD5()
    md, csv = alpha_sets_markdown(alpha_sets(d, d5)), alpha_sets_to_csv(alpha_sets(d, d5))
    assert md == alpha_sets_markdown(alpha_sets(AlphaSetsData(tmp_path), FakeD5()))
    assert csv == alpha_sets_to_csv(alpha_sets(AlphaSetsData(tmp_path), FakeD5()))
    assert "\r" not in md and "\r" not in csv and md.endswith("|\n")
    # 4 models x 3 splits x 5 seeds MSEs; 2 sets x 3 splits x 5 seeds x (2 differences, share); 4 models x 5 seeds x
    # (lr, best epoch, epochs run); 2 sets x 4 selection runs
    lines = csv.strip().splitlines()
    assert lines[0] == "model,quantity,split,seed,value" and len(lines) == 1 + 60 + 90 + 60 + 8
    assert f"{APLUS_LABEL},diff vs {C4_LABEL},ETTh1 val,3,{-0.006:.6f}" in csv
    assert f"{AMINUS_LABEL},selection best val mse at lr 0.003,ETTh1 val,0,0.480000" in csv
    assert np.isclose(float(next(x for x in lines if x.startswith(f"{C4_LABEL},mse alpha=1,ETTh2 test,4")).split(",")[-1]),
                      0.224)  # fmt: skip


def test_pending_and_checks(tmp_path):
    d = fake_alpha_sets(tmp_path / "a", NEITHER, drop=[(AMINUS_LABEL, 2)])
    r = alpha_sets(d, FakeD5())
    assert r["missing"] == [AMINUS_LABEL]
    md = alpha_sets_markdown(r)
    assert f"\nPending: inputs not complete ({AMINUS_LABEL}).\n" in md and "\n## " not in md
    assert alpha_sets_to_csv(r) == "model,quantity,split,seed,value\n"
    d = fake_alpha_sets(tmp_path / "b", NEITHER, drop=[(APLUS_LABEL, "selection")])
    assert alpha_sets(d, FakeD5(complete=[C4_LABEL]))["missing"] == [APLUS_LABEL, C3_LABEL]
    d = fake_alpha_sets(tmp_path / "c", NEITHER, alphas={APLUS_LABEL: (0.5, 1.0, 1.5, 2.0)})
    with pytest.raises(ValueError, match="trained on"):
        alpha_sets(d, FakeD5())


# ---------------------------------------------------------------- the learning-rate check (aminus at (4)'s lr)


def fake_lr_check(root, share, lr=3e-4, seeds=FINAL_SEEDS, alphas=None):
    """share[split]: per-seed shares of the (4) - (3) gap closed by the check's finals, as fake_alpha_sets."""
    a = alphas or ALPHA_SETS[AMINUS_LABEL]
    for s in seeds:
        mse = {sp: c4(sp, s) - share[sp][s] * (c4(sp, s) - c3(sp, s)) for sp in BASE}
        _write(root / f"{AMINUS_LR_CHECK_LABEL}_ETTh1_seed{s}", {
            "status": "completed", "seed": s, "git": GIT, "evaluations": _evals(mse),
            "config": {"experiment": "alpha_sets", "label": AMINUS_LR_CHECK_LABEL, "model": "masked_tcn",
                       "train_dataset": "ETTh1", "H": 24, "train": _train(a, lr)},
            "fit": {"best_epoch": 30 + s, "epochs_run": 40 + s, "stopped_early": True}})  # fmt: skip


def test_lr_check_pending_until_every_final(tmp_path):
    d = fake_alpha_sets(tmp_path, NEITHER)
    fake_lr_check(tmp_path, per_seed([0.2] * 5), seeds=(0, 1, 2, 3))
    r = alpha_sets(d, FakeD5())
    assert r["lr_check"] == {"complete": False, "n": 4}
    md = alpha_sets_markdown(r)
    assert "## Learning-rate check" in md and "Pending: 4 of 5 finals complete" in md
    assert AMINUS_LR_CHECK_LABEL not in alpha_sets_to_csv(r)  # no rows until complete
    assert r["outcome"] == "neither"  # the planned read-out is unaffected


def test_lr_check_values_and_shares(tmp_path):
    d = fake_alpha_sets(tmp_path, NEITHER)  # aminus (D15) closes 0.9 - 0.1 s
    fake_lr_check(tmp_path, per_seed(0.1 + 0.1 * s for s in FINAL_SEEDS))  # the check closes 0.1 + 0.1 s
    r = alpha_sets(d, FakeD5())
    c = r["lr_check"]
    assert c["complete"] and c["lr"] == 3e-4
    # X - (4) = -GAP (0.1 + 0.1 s); X - aminus = GAP ((0.9 - 0.1 s) - (0.1 + 0.1 s)) = GAP (0.8 - 0.2 s)
    assert c["vs_c4"]["ETTh1 test"] == pytest.approx([-0.002 - 0.002 * s for s in FINAL_SEEDS])
    assert c["vs_aminus"]["ETTh1 val"] == pytest.approx([0.016 - 0.004 * s for s in FINAL_SEEDS])
    sh = c["shares"]["ETTh2 test"]
    assert (sh["mean"], sh["min"], sh["max"], sh["n"]) == pytest.approx((0.3, 0.1, 0.5, 5))
    assert r["outcome"] == "neither" and r["closes"] == {APLUS_LABEL: False, AMINUS_LABEL: True}  # read-out unchanged
    md = alpha_sets_markdown(r)
    assert "| 𝒜₋ at (4)'s lr | 0.0003 | " in md and "| 𝒜₋, D15-selected | 0.001 | " in md
    assert "| ETTh1 test | -0.0060 [-0.0100, -0.0020] | 5/5 | +0.0080 [+0.0000, +0.0160] | 0.30 [0.10, 0.50] "            "| 0.70 [0.50, 0.90] |" in md
    assert "Best epoch / epochs run by seed: 30/40, 31/41, 32/42, 33/43, 34/44." in md
    rows = [x for x in alpha_sets_to_csv(r).splitlines() if x.startswith(AMINUS_LR_CHECK_LABEL)]
    assert len(rows) == 3 * 5 * 4 + 5 * 3  # 4 quantities per split and seed, then lr / best epoch / epochs run
    assert f"{AMINUS_LR_CHECK_LABEL},share of the (4)-(3) gap closed,ETTh1 test,4,0.500000" in rows


@pytest.mark.parametrize("kw", [{"lr": 1e-3}, {"alphas": (1.0, 1.5, 2.0)}])
def test_lr_check_refuses_another_lr_or_alpha_set(tmp_path, kw):
    d = fake_alpha_sets(tmp_path, NEITHER)
    fake_lr_check(tmp_path, per_seed([0.2] * 5), **kw)
    with pytest.raises(ValueError, match="not"):
        alpha_sets(d, FakeD5())
