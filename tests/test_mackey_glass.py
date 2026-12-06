"""Phase 7 data gate (PLAN D28, D29): the Mackey-Glass generator, its checksums, splits, windows,
normalization, and the shared pipeline (evaluate, train_run, alpha modes) on the regimes."""

import importlib.util
import zlib
from dataclasses import replace

import numpy as np
import pytest

from weight_agnostic.data import mackey_glass as mg
from weight_agnostic.data.bundle import MGBundle, load_bundle
from weight_agnostic.data.datasets import get_split, selection_dataset, splits_for, variables_for
from weight_agnostic.data.ett import DataValidationError
from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.windows import gather, make_windows, zero_variance_inputs
from weight_agnostic.evaluate import PreparedSplit, evaluate
from weight_agnostic.models.naive import Persistence
from weight_agnostic.paths import REPO_ROOT

L, H = 96, 24
COUNTS = {"train": 29_881, "val": 9_977, "test": 9_977}


@pytest.fixture(scope="module")
def mgb():
    return load_bundle(mg.DATASETS)


def _script(name):
    spec = importlib.util.spec_from_file_location(f"_t_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def textbook_rk4(tau: int, t_end: int, steps_per_unit: int = mg.STEPS_PER_UNIT) -> np.ndarray:
    """Independent reference: RK4 stage by stage (k1..k4) in plain Python floats, history 1.2,
    half-step delays by linear interpolation; the grid t = 0, h, ..., t_end."""
    h = 1.0 / steps_per_unit
    m = tau * steps_per_unit
    n_steps = t_end * steps_per_unit
    x = [1.2] * (m + 1) + [0.0] * n_steps

    def f(xt, d):
        return 0.2 * d / (1.0 + d**10) - 0.1 * xt

    for n in range(n_steps):
        xn, d0, d1 = x[n + m], x[n], x[n + 1]
        dh = 0.5 * (d0 + d1)
        k1 = f(xn, d0)
        k2 = f(xn + 0.5 * h * k1, dh)
        k3 = f(xn + 0.5 * h * k2, dh)
        k4 = f(xn + h * k3, d1)
        x[n + m + 1] = xn + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return np.array(x[m:])


# ---------------------------------------------------------------- generator (D28)


@pytest.mark.parametrize("tau", mg.TAUS)
def test_vectorized_step_is_rk4(tau):
    """The affine block formulation is RK4 itself: it matches the stage-by-stage reference to rounding
    over the first 300 time units (before chaos amplifies rounding differences)."""
    ref = textbook_rk4(tau, 300)
    got = mg.integrate(tau, 300)
    assert got.shape == ref.shape == (3001,)
    assert np.abs(got - ref).max() < 1e-12
    assert got[0] == 1.2


def test_rk4_coefficients_are_exact():
    from fractions import Fraction

    c, w0, wh, w1 = mg.rk4_coefficients()
    q = Fraction(1, 100)  # gamma h
    assert c == float(1 - q + q**2 / 2 - q**3 / 6 + q**4 / 24)
    assert w1 == float(Fraction(1, 60))
    # Constant forcing g: the step must reproduce RK4's weights summing to h (1/6 + 4/6 + 1/6 at q = 0).
    assert abs((w0 + wh + w1) - 0.1 * (1 - 0.01 / 2 + 0.01**2 / 6 - 0.01**3 / 24)) < 1e-15


@pytest.mark.parametrize("tau", mg.TAUS)
def test_step_halving_trajectory(tau):
    """D28 gate, first part: h = 0.05 agrees with h = 0.1 within 1e-3 (max abs) over the first 300 time units."""
    coarse = mg.sample(mg.integrate(tau, 300))
    fine = mg.sample(mg.integrate(tau, 300, steps_per_unit=20), steps_per_unit=20)
    assert coarse.shape == fine.shape == (301,)
    assert np.abs(coarse - fine).max() < 1e-3


# Statistics whose h = 0.05 vs h = 0.1 difference exceeds the gate's 1% (PLAN Phase 7 gate, not met as
# written): the series minimum at tau = 26 (1.3%) and tau = 30 (6.3%). An extreme value of a chaotic series
# varies that much between disjoint 50,000-unit stretches of one run at a fixed step (1.6% and 9.4%).
OVER_ONE_PERCENT = {(26, "min"), (30, "min")}


@pytest.mark.parametrize("tau", mg.TAUS)
def test_step_halving_statistics(tau):
    """D28 gate, second part: each regime's 50,000-point mean, std, min, and max at h = 0.05 agree with
    h = 0.1 within 1%, except OVER_ONE_PERCENT, whose difference stays within the spread of that statistic
    over three disjoint 50,000-unit stretches of a single h = 0.1 run (so it is not a step-size effect)."""
    a, b = mg.generate(tau), mg.generate(tau, steps_per_unit=20)
    long = mg.sample(mg.integrate(tau, mg.BURN_IN + 3 * mg.N_POINTS - 1))[mg.BURN_IN :]
    segments = long.reshape(3, mg.N_POINTS)
    np.testing.assert_array_equal(segments[0], a)
    over = set()
    for stat in (np.mean, np.std, np.min, np.max):
        rel = abs(stat(a) - stat(b)) / abs(stat(b))
        if rel >= 0.01:
            over.add((tau, stat.__name__))
            per_segment = [stat(s) for s in segments]
            assert abs(stat(a) - stat(b)) < max(per_segment) - min(per_segment), stat.__name__
    assert over == {x for x in OVER_ONE_PERCENT if x[0] == tau}


@pytest.mark.parametrize("name", mg.DATASETS)
def test_range_and_shape(mgb, name):
    s = mgb[name]
    assert s.values.shape == (50_000, 1) and s.values.dtype == np.float64
    assert ((s.values > 0) & (s.values < 1.5)).all()
    assert not s.values.flags.writeable
    assert s.variables == ("x",) and s.tau == mg.tau_of(name)


def test_sampling_and_burn_in():
    """Samples are the trajectory at integer t = 1000, ..., 50999 (steps of 1 / h grid points)."""
    tau = 17
    traj = mg.integrate(tau, 1100)
    np.testing.assert_array_equal(mg.generate(tau)[:101], traj[10_000 :: 10])


@pytest.mark.parametrize("name", mg.DATASETS)
def test_checksums_pinned(name):
    mg.generate.cache_clear()  # regenerate from scratch
    assert mg.array_sha256(mg.generate(mg.tau_of(name))) == mg.EXPECTED_SHA256[name]
    assert mg.load_mg(name).sha256 == mg.EXPECTED_SHA256[name]


def test_checksum_mismatch_rejected(monkeypatch):
    monkeypatch.setitem(mg.EXPECTED_SHA256, "MG20", "0" * 64)
    with pytest.raises(DataValidationError, match="SHA-256"):
        mg.load_mg("MG20")
    assert mg.load_mg("MG20", verify_checksum=False).n_rows == 50_000


def test_generation_is_deterministic():
    mg.generate.cache_clear()
    a = mg.generate(26).copy()
    mg.generate.cache_clear()
    np.testing.assert_array_equal(a, mg.generate(26))


def test_regimes_differ(mgb):
    """The four delays give four different series, and their spread grows with tau."""
    stds = [mgb[n].values.std() for n in mg.DATASETS]
    assert all(a < b for a, b in zip(stds, stds[1:]))
    for a in mg.DATASETS:
        for b in mg.DATASETS:
            if a < b:
                assert not np.array_equal(mgb[a].values, mgb[b].values)


# ---------------------------------------------------------------- splits, windows, normalization (D29)


@pytest.mark.parametrize("name", mg.DATASETS)
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_window_counts_and_targets_stay_in_split(name, split):
    sp = mg.SPLITS[split]
    idx = make_windows(name, split, L, H)
    assert len(idx) == COUNTS[split]
    assert (idx.var == 0).all()
    rows = idx.target_rows()
    assert rows.min() >= sp.start and rows.max() < sp.end
    assert idx.input_rows().min() >= 0 and idx.input_rows().max() < mg.TEST_END
    np.testing.assert_array_equal(np.unique(idx.target_start), np.arange(max(sp.start, L), sp.end - H + 1))
    if split != "train":
        assert idx.start.min() == sp.start - L  # val/test inputs look back L rows (D1, D29)


def test_split_borders():
    assert {k: (v.start, v.end) for k, v in mg.SPLITS.items()} == {
        "train": (0, 30_000), "val": (30_000, 40_000), "test": (40_000, 50_000)}  # fmt: skip
    assert get_split("MG17", "val") == mg.SPLITS["val"] and splits_for("MG30") is mg.SPLITS
    with pytest.raises(ValueError, match="unknown split"):
        get_split("MG17", "unused")
    # Every other name keeps the ETT behaviour (D1, D2).
    from weight_agnostic.data.ett import VARIABLES
    from weight_agnostic.data.splits import SPLITS

    assert splits_for("ETTh1") is SPLITS and variables_for("ETTh2") == VARIABLES and len(variables_for("x")) == 7
    assert len(make_windows("ETTh1", "train", L, H)) == 59_647


def test_normalization_uses_only_tau17_train(mgb):
    """The source statistics (tau = 17 train) are unchanged when tau = 17 val/test or any other regime
    change, and move when tau = 17 train does. Source-z inputs of the tau = 17 model on a target regime use
    them, while metrics use the target's own train statistics (D4)."""
    s17 = mgb[mg.SOURCE]
    base = mgb.norms[mg.SOURCE]
    assert base.dataset == mg.SOURCE and base.split == "train"
    rng = np.random.default_rng(0)
    v = s17.values.copy()
    v[mg.TRAIN_END :] = rng.uniform(0.1, 1.4, v[mg.TRAIN_END :].shape)
    pert = {n: replace(s, values=rng.uniform(0.1, 1.4, s.values.shape)) for n, s in mgb.series.items()}
    pert[mg.SOURCE] = replace(s17, values=v)
    moved = MGBundle(series=pert, norms={n: Normalizer.fit(s) for n, s in pert.items()})
    np.testing.assert_array_equal(moved.norms[mg.SOURCE].mean, base.mean)
    np.testing.assert_array_equal(moved.norms[mg.SOURCE].std, base.std)
    v[:10] += 0.01
    assert Normalizer.fit(replace(s17, values=v)).mean[0] != base.mean[0]
    # Hand statistics: population mean and std of tau = 17 rows 0..29999.
    tr = s17.values[:30_000, 0]
    assert base.mean[0] == tr.mean() and base.std[0] == tr.std(ddof=0)
    assert base.to_dict() == {"dataset": "MG17", "split": "train", "mean": {"x": tr.mean()}, "std": {"x": tr.std()}}
    # The tau = 17 model's inputs on tau' test use tau = 17 statistics; its metrics use tau' statistics.
    for tgt in mg.TARGETS:
        ps = PreparedSplit(mgb[tgt], "test", base, mgb.norms[tgt], L, H)
        x_raw, y_raw = gather(mgb[tgt].values, ps.index)
        np.testing.assert_array_equal(ps.x.numpy(), ((x_raw - tr.mean()) / tr.std()).astype(np.float32))
        t_tr = mgb[tgt].values[:30_000, 0]
        np.testing.assert_array_equal(ps.target_z, (y_raw - t_tr.mean()) / t_tr.std())


@pytest.mark.parametrize("name", mg.DATASETS)
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_sampled_windows_match_hand_slices(mgb, name, split):
    """De-normalized windows equal hand slices of the generated series."""
    s, norm = mgb[name], mgb.norms[name]
    idx = make_windows(name, split, L, H)
    x_raw, y_raw = gather(s.values, idx)
    x_back = norm.from_z(norm.to_z(x_raw, idx.var), idx.var)
    series = mg.generate(s.tau)
    rng = np.random.default_rng(zlib.crc32(f"{name}/{split}".encode()))
    for i in rng.choice(len(idx), size=20, replace=False):
        t0 = int(idx.start[i])
        np.testing.assert_allclose(x_back[i], series[t0 : t0 + L], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(y_raw[i], series[t0 + L : t0 + L + H])
    # The first val window's input is the last L train rows, its target the first H val rows.
    if split == "val":
        np.testing.assert_array_equal(x_raw[0], series[30_000 - L : 30_000])
        np.testing.assert_array_equal(y_raw[0], series[30_000 : 30_000 + H])


@pytest.mark.parametrize("name", mg.DATASETS)
def test_no_zero_variance_windows(name):
    """D5's secondary metric excludes nothing here: no input window is constant."""
    for split in ("train", "val", "test"):
        x_raw, _ = gather(mg.load_mg(name).values, make_windows(name, split, L, H))
        assert not zero_variance_inputs(x_raw).any()


def test_bundles_do_not_mix():
    with pytest.raises(ValueError, match="not both"):
        load_bundle(("ETTh1", "MG17"))


# ---------------------------------------------------------------- the shared pipeline on the regimes


def test_persistence_through_evaluate(mgb):
    """Persistence through evaluate() equals a hand computation in the regime's own train z-units."""
    model = Persistence(L, H)
    for name in mg.DATASETS:
        r = evaluate(model, mgb[name], "test", mgb.norms[mg.SOURCE], mgb.norms[name])
        series = mgb[name].values[:, 0]
        mu, sd = series[:30_000].mean(), series[:30_000].std()
        starts = np.arange(40_000 - L, 50_000 - L - H + 1)
        last = series[starts + L - 1]
        tgt = series[starts[:, None] + L + np.arange(H)]
        mse = np.mean(((tgt - last[:, None]) / sd) ** 2)
        assert np.isclose(r.metrics["all"]["mse"], mse, rtol=1e-6, atol=0)  # model inputs are float32
        assert set(r.metrics["per_variable"]) == {"x"} and r.metrics["OT"] is None
        assert r.metrics["nonflat"]["n_excluded"] == 0 and r.metrics["all"]["n_windows"] == 9_977
        assert r.key == f"{name}_test_H{H}_from-{mg.SOURCE}_alpha1"


def test_selection_uses_tau17_val():
    from weight_agnostic.runner import _selection_config

    assert selection_dataset("MG20") == "MG17" and selection_dataset("ETTh2") == "ETTh1"
    base = {"train_dataset": "MG17", "train": {}, "model_kwargs": {}, "seed": 3, "eval": [["MG20", "test"]]}
    c = _selection_config(base, train={"lr": 1e-3})
    assert c["eval"] == [["MG17", "val"]] and c["seed"] == 0
    with pytest.raises(ValueError, match="MG17 val only"):
        _selection_config({**base, "train_dataset": "MG26"})
    with pytest.raises(ValueError, match="ETTh1 val only"):
        _selection_config({**base, "train_dataset": "ETTh2"})


def test_train_run_and_alpha_modes_on_mackey_glass(mgb, tmp_path):
    """A tiny TCN trains through train_run on tau = 17, is evaluated on every regime, and its alpha-mode
    derived run covers source val, source test, and every target's test split (CPU)."""
    from weight_agnostic import alpha_modes as am
    from weight_agnostic.provenance import configure_determinism
    from weight_agnostic.runner import derived_dir, derived_run, parent_reference, train_run

    configure_determinism()
    ev = [[d, s] for d in mg.DATASETS for s in ("val", "test")]
    cfg = {"phase": 7, "model": "masked_tcn", "model_kwargs": {"width": 2, "k": 0.5, "weights": "signed_constant"},
           "revin": True, "train_dataset": "MG17", "L": L, "H": H, "seed": 0,
           "train": {"batch_size": 256, "max_epochs": 1, "patience": 1, "lr": 1e-3, "lr_schedule": "constant",
                     "group_by_time": False, "drop_last": False}, "eval": ev}  # fmt: skip
    rec = train_run(tmp_path / "p", cfg, mgb, "cpu")
    assert len(rec["evaluations"]) == 8
    assert rec["data"]["files"]["MG17"]["sha256"] == mg.EXPECTED_SHA256["MG17"]
    assert rec["data"]["normalization"]["MG17"]["mean"].keys() == {"x"}
    parent = tmp_path / "p"
    out = derived_run(derived_dir(parent, am.KIND), parent, am.alpha_mode_config(parent_reference(parent), phase=7),
                      am.run_alpha_modes, mgb, "cpu")  # fmt: skip
    roles = out[am.KIND]["roles"]
    assert list(roles) == ["source_val", "source_test", "target_test_MG20", "target_test_MG26", "target_test_MG30"]
    assert {r: (e["dataset"], e["split"]) for r, e in roles.items()} == {
        r: v for r, v in am.splits_of(cfg).items()}  # fmt: skip
    for role, e in roles.items():
        assert ("a" in e) == (role != "source_val")
    # The alpha = 1 point equals the parent's train_run evaluation (checked bit for bit at run time too).
    key = f"MG26_test_H{H}_from-MG17"
    assert out["evaluations"][f"{key}_alpha1"]["metrics"] == rec["evaluations"][f"{key}_alpha1"]["metrics"]
    # A tau'-trained final is only the D17 denominator: its own val and test.
    assert am.splits_of({"train_dataset": "MG30"}) == {"source_val": ("MG30", "val"), "source_test": ("MG30", "test")}
    assert am.splits_of({"train_dataset": "ETTh2"})["target_test"] == ("ETTh1", "test")


# ---------------------------------------------------------------- sweep scripts (Phase 7, not run here)


def test_mg_sweep_plan_and_configs():
    sweep, tcn = _script("run_mg_sweep"), _script("run_tcn_sweep")
    base = _script("run_sweep")
    runs = sweep.plan()
    count = lambda kind, labels=None: sum(k == kind and (labels is None or x in labels) for k, x, _ in runs)
    assert count("naive") == 4
    assert count("select", sweep.TCN_LABELS) == 16 and count("final", sweep.TCN_LABELS) == 80
    assert count("select", ("dlinear",)) == 3 and count("final", ("dlinear",)) == 12
    assert count("select", ("esn",)) == 108 and count("final", ("esn",)) == 12
    assert count("alpha_modes") == 80
    assert len({d for *_, d in runs}) == len(runs)
    for label in sweep.TCN_LABELS:
        for ds in mg.DATASETS:
            c = sweep.base_config(label, ds, 3)
            ett = tcn.base_config(label, "ETTh1", 3)
            # Model and every training setting (D14, incl. the TCN family's epoch cap) come from the ETT sweep.
            assert {k: v for k, v in c.items() if k not in ("phase", "experiment", "train_dataset", "eval")} == \
                {k: v for k, v in ett.items() if k not in ("phase", "experiment", "train_dataset", "eval")}
            assert c["train_dataset"] == ds and c["revin"] is True and c["phase"] == 7
            assert c["eval"] == [[d, s] for d in mg.DATASETS for s in ("val", "test")]
    assert sweep.base_config("masked4_C128_k50")["model_kwargs"] == {"width": 128, "k": 0.5, "weights": "signed_constant"}
    assert sweep.base_config("masked4_C128_k50")["train"]["train_alphas"] == [0.5, 1.0, 1.5, 2.0]
    assert sweep.base_config("dlinear")["train"] == base.base_config("dlinear")["train"]
    assert sweep.SEEDS["tcn_C128"] == (0, 1, 2, 3, 4) and sweep.SEEDS["esn"] == (0, 1, 2)
    assert sweep.naive_config("persistence", "MG20")["train_dataset"] == "MG20"


def test_revin_off_configs_are_bare_networks():
    """D30: RevIN-off models are the bare network, with no wrapper and no affine parameters."""
    from weight_agnostic.models.masked_tcn import MaskedTCN
    from weight_agnostic.models.revin import RevIN
    from weight_agnostic.models.tcn import TCN
    from weight_agnostic.runner import _model_from_config

    ab, tcn = _script("run_revin_off"), _script("run_tcn_sweep")
    assert len(ab.plan()) == 16 + 40 + 40
    for label, on in ab.LABELS.items():
        c = ab.base_config(label, "ETTh2", 4)
        assert c["revin"] is False and c["label"] == label and c["phase"] == 7
        assert {k: v for k, v in c.items() if k not in ("revin", "label", "phase", "experiment")} == \
            {k: v for k, v in tcn.base_config(on, "ETTh2", 4).items() if k not in ("revin", "label", "phase", "experiment")}
        m = _model_from_config({**c, "model_kwargs": {**c["model_kwargs"], "width": 4}})
        assert not isinstance(m, RevIN) and isinstance(m, TCN)
        assert isinstance(m, MaskedTCN) == (c["model"] == "masked_tcn")
        assert not any(isinstance(x, RevIN) for x in m.modules())
        # Only the D10 weights (dense) or their scores (masked): 5C + 10C^2 + 2304C at C = 4, nothing affine.
        assert sum(p.numel() for p in m.parameters()) == 5 * 4 + 10 * 16 + 2304 * 4
        prefix = ("scores.",) if c["model"] == "masked_tcn" else ("convs.", "out")
        assert all(n.startswith(prefix) for n, _ in m.named_parameters()), [n for n, _ in m.named_parameters()]


def test_revin_off_alpha_modes_end_to_end(bundle, tmp_path):
    """D30 finals get alpha modes like every TCN-family final: a tiny bare (RevIN-off) masked TCN trains on
    ETTh1 and its alpha-mode derived run reproduces the parent at alpha = 1 (CPU)."""
    from weight_agnostic import alpha_modes as am
    from weight_agnostic.models.revin import RevIN
    from weight_agnostic.provenance import configure_determinism
    from weight_agnostic.runner import (SWEEP_EVAL, _model_from_config, derived_dir, derived_run, parent_reference,
                                        train_run)  # fmt: skip

    configure_determinism()
    cfg = {"phase": 7, "model": "masked_tcn", "model_kwargs": {"width": 2, "k": 0.5, "weights": "signed_constant"},
           "revin": False, "train_dataset": "ETTh1", "L": L, "H": H, "seed": 0,
           "train": {"batch_size": 256, "max_epochs": 1, "patience": 1, "lr": 1e-3, "lr_schedule": "constant",
                     "group_by_time": False, "drop_last": False}, "eval": SWEEP_EVAL}  # fmt: skip
    assert not isinstance(_model_from_config(cfg), RevIN)
    train_run(tmp_path / "p", cfg, bundle, "cpu")
    out = derived_run(derived_dir(tmp_path / "p", am.KIND), tmp_path / "p",
                      am.alpha_mode_config(parent_reference(tmp_path / "p"), phase=7), am.run_alpha_modes, bundle,
                      "cpu")  # fmt: skip
    assert list(out[am.KIND]["roles"]) == list(am.ROLES)
    assert out["model"]["class"] != "RevIN"


# ---------------------------------------------------------------- committed artifacts


def test_persistence_reference_recorded():
    """The persistence reference is recorded (gate) and the data report regenerates identically."""
    rep = _script("mg_report")
    assert rep.PNG.exists(), "run scripts/mg_report.py"
    recs = rep.persistence_records()
    for name, rec in recs.items():
        assert rec["config"]["train_dataset"] == name and rec["config"]["model"] == "persistence"
        assert not rec["git"].get("dirty"), f"{name}: persistence reference from a dirty tree"
        assert rec["data"]["files"][name]["sha256"] == mg.EXPECTED_SHA256[name]
    assert rep.MD.read_text(encoding="utf-8") == rep.markdown(rep.regime_stats(), recs)
