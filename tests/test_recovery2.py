"""Phase 8 gate for recovery protocol v2 (PLAN D34): the stopping block S, the lr grid and its tie rule, the
frozen tensors, the N_a = 0 identity, independence from target test, and deterministic, resumable derived
runs that refuse a changed parent. On small trained parents, as tests/test_adapt.py."""

import dataclasses
import importlib.util
import json
import math
import shutil

import numpy as np
import pytest
import torch

from weight_agnostic import adapt as ad
from weight_agnostic.alpha_modes import check_against_parent
from weight_agnostic.data.bundle import ETTBundle
from weight_agnostic.data.ett import ETTSeries
from weight_agnostic.data.splits import SPLITS
from weight_agnostic.data.windows import gather, make_windows
from weight_agnostic.evaluate import PreparedSplit
from weight_agnostic.models.tcn import ALPHA_SET
from weight_agnostic.paths import REPO_ROOT
from weight_agnostic.provenance import (
    CHECKPOINT_FILE,
    RunExistsError,
    configure_determinism,
    load_checkpoint,
    load_record,
)
from weight_agnostic.runner import ParentError, SWEEP_EVAL, _model_from_config, derived_dir, derived_run, parent_reference, train_run

L, H = 96, 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MASKED = {"width": 4, "k": 0.5, "weights": "signed_constant"}
TARGETS = ["ETTh2", "ETTh1"]  # main setting, reverse setting


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


def parent_config(model="tcn", kwargs=None, train_dataset="ETTh1", seed=0, condition=1):
    return {"phase": 8, "experiment": "test", "label": f"test_{model}", "condition": condition, "model": model,
            "model_kwargs": kwargs or {"width": 4}, "revin": True, "train_dataset": train_dataset, "L": L, "H": H,
            "seed": seed, "train": {"lr": 1e-3, "batch_size": 256, "max_epochs": 1, "patience": 3,
                                    "train_alphas": [1.0], "val_alphas": [1.0]},
            "eval": SWEEP_EVAL}  # fmt: skip


@pytest.fixture(scope="module")
def parents(tmp_path_factory, bundle):
    root = tmp_path_factory.mktemp("parents2")
    c4 = parent_config("masked_tcn", MASKED, condition=4)
    c4["train"] = {**c4["train"], "train_alphas": list(ALPHA_SET), "val_alphas": list(ALPHA_SET)}
    cfgs = {"dense": parent_config(), "masked4": c4, "dense_h2": parent_config(train_dataset="ETTh2", seed=1)}
    out = {}
    for name, cfg in cfgs.items():
        train_run(root / name, cfg, bundle, DEVICE)
        out[name] = root / name
    return out


def reloaded(parent_dir):
    rec = load_record(parent_dir)
    m = _model_from_config(rec["config"]).to(DEVICE)
    load_checkpoint(parent_dir / CHECKPOINT_FILE, m)
    return m.eval(), rec


def options_for(rec):
    masked = rec["config"]["model"] == "masked_tcn"
    return [o for o in ad.OPTIONS if (o != "scores" or masked) and (o != "gain" or not masked)]


def fit_and_stop(bundle, src, n_a):
    tgt = ad.target_of(src)
    return (ad.adaptation_windows(bundle[tgt], bundle.norms[src], n_a, L, H, DEVICE),
            ad.stopping_windows(bundle[tgt], bundle.norms[src], L, H, DEVICE))  # fmt: skip


def cfg2(option, steps=30, lrs=None):
    return ad.Adapt2Config(lrs=tuple(lrs or ad.LR_GRID2.get(option, ())), max_steps=steps)


def cells(idx):
    """The set of (row, variable) cells a window index reads, inputs and targets."""
    rows = np.concatenate([idx.input_rows(), idx.target_rows()], axis=1)
    return set(zip(rows.ravel().tolist(), np.repeat(idx.var, L + H).tolist()))


# ---------------------------------------------------------------- the stopping block S


@pytest.mark.parametrize("target", TARGETS)
def test_stopping_block_counts(target):
    val = make_windows(target, "val", L, H)
    assert len(val) == 19_999 and len(np.unique(val.start)) == 2857
    s_star = int(val.start[len(val) - 5000])
    assert s_star == 10_686 == int(ad.adaptation_index(target, 5000, L, H).start[0])
    assert int((val.start <= s_star - (L + H)).sum()) == 14_161
    s = ad.stopping_index(target, L, H)
    assert len(s) == ad.STOP_N == 1000 and s.dataset == target and s.split == "val"
    keys = list(zip(s.start.tolist(), s.var.tolist()))
    assert keys == sorted(keys) and len(set(keys)) == 1000
    # the last 1000 eligible windows: every eligible window not in S is earlier, every later one ineligible
    allk = list(zip(val.start.tolist(), val.var.tolist()))
    eligible = [k for k in allk if k[0] <= s_star - (L + H)]
    assert keys == eligible[-1000:]
    assert (int(s.start[0]), int(s.var[0]), int(s.start[-1]), int(s.var[-1])) == (10_424, 1, 10_566, 6)
    # S lies inside target val (targets) and never reaches test
    assert int(s.target_rows().min()) >= SPLITS["val"].start and int(s.target_rows().max()) < SPLITS["test"].start


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_a", ad.N_A2)
def test_stopping_block_is_disjoint_from_every_fit_window(target, n_a):
    s = ad.stopping_index(target, L, H)
    f = ad.adaptation_index(target, n_a, L, H)
    assert len(f) == n_a
    # every S row (input or target) precedes every fit row by construction: s* - (L + H) + L + H - 1 < s*
    assert int(s.target_rows().max()) < int(f.input_rows().min())
    assert int(s.target_rows().max()) == 10_685 and int(f.input_rows().min()) >= 10_686
    assert not cells(s) & cells(f)  # no input or target cell shared, checked cell by cell
    assert not set(s.input_rows().ravel()) & set(f.target_rows().ravel())
    assert not set(s.target_rows().ravel()) & set(f.input_rows().ravel())


@pytest.mark.parametrize("src", ["ETTh1", "ETTh2"])
def test_stopping_block_is_fixed_and_uses_source_statistics(bundle, src):
    tgt = ad.target_of(src)
    s1 = ad.stopping_windows(bundle[tgt], bundle.norms[src], L, H, DEVICE)
    s2 = ad.stopping_windows(bundle[tgt], bundle.norms[src], L, H, DEVICE)
    assert torch.equal(s1.x, s2.x) and torch.equal(s1.y64, s2.y64)
    x_raw, y_raw = gather(bundle[tgt].values, s1.index)
    assert np.array_equal(s1.x.cpu().numpy(), bundle.norms[src].to_z(x_raw, s1.index.var).astype(np.float32))
    assert np.array_equal(s1.y64.cpu().numpy(), bundle.norms[src].to_z(y_raw, s1.index.var))
    assert torch.equal(s1.y, s1.y64.float())
    i, v = int(s1.index.start[0]), int(s1.index.var[0])
    assert np.array_equal(x_raw[0], bundle[tgt].values[i : i + L, v])
    assert np.array_equal(y_raw[0], bundle[tgt].values[i + L : i + L + H, v])


# ---------------------------------------------------------------- adapt2: the lr grid, frozen tensors, N_a = 0


def test_lr_grids_and_config(parents):
    assert ad.LR_GRID2 == {"scores": (1e-4, 3e-4, 1e-3, 3e-3), "last": (1e-5, 3e-5, 1e-4, 3e-4),
                           "all": (1e-5, 3e-5, 1e-4, 3e-4)}  # fmt: skip
    assert ad.N_A2 == (50, 200, 1000, 5000) and ad.MAX_STEPS2 == 1000 and (ad.CHECK_EVERY, ad.PATIENCE) == (10, 5)
    assert (ad.KIND2, ad.VERSION2) == ("recovery2", 1) and (ad.KIND, ad.VERSION, ad.N_A) == ("recovery", 1, (50, 200, 1000))
    d = parents["dense"]
    pcfg, ref = load_record(d)["config"], parent_reference(d)
    c = ad.recovery2_config(ref, pcfg, "all", 5000)
    assert (c["kind"], c["version"], c["setting"], c["target"], c["n_a"]) == ("recovery2", 1, "main", "ETTh2", 5000)
    assert c["lr_grid"] == [1e-5, 3e-5, 1e-4, 3e-4] and c["gradient"]["max_steps"] == 1000
    assert c["stop"]["n"] == 1000 and c["stop"]["before"] == 5000
    g = ad.recovery2_config(ref, pcfg, "gain", 50)
    assert g["lr_grid"] is None and g["gradient"] is None and g["stop"] is None
    with pytest.raises(ValueError):
        ad.recovery2_config(ref, pcfg, "all", 100)
    with pytest.raises(ValueError):
        ad.recovery2_config(ref, pcfg, "everything", 50)
    assert ad.run_name2("all", 5000) == "recovery2_all_n5000" != ad.run_name("all", 1000)


def test_lr_choice_lowest_best_stop_ties_to_smaller(bundle, parents, monkeypatch):
    m, rec = reloaded(parents["dense"])
    w, s = fit_and_stop(bundle, "ETTh1", 50)
    fake = {1e-5: 0.30, 3e-5: 0.20, 1e-4: 0.20, 3e-4: 0.25}  # a tie between 3e-5 and 1e-4

    def descend(model, fit, stop, cfg, record_nonfinite=False):
        assert record_nonfinite and fit is w and stop is s and cfg.max_steps == 30
        return {"steps_run": 10, "best_step": 10, "stopped_early": False, "best_stop_mse": fake[cfg.lr],
                "checks": [], "fit_loss_before_step": []}  # fmt: skip

    monkeypatch.setattr(ad, "descend", descend)
    _, log = ad.adapt2(m, "all", w, s, cfg2("all"))
    assert log["lr"] == 3e-5 and log["best_stop_mse"] == 0.20
    assert [g["lr"] for g in log["lr_grid"]] == list(ad.LR_GRID2["all"])
    for bad in ((3e-4, 1e-4), (1e-4, 1e-4), (), (0.0, 1e-4)):
        with pytest.raises(ValueError):
            ad.adapt2(m, "all", w, s, ad.Adapt2Config(lrs=bad))


@pytest.mark.parametrize("which,option", [("dense", "all"), ("dense", "last"), ("masked4", "scores"),
                                          ("masked4", "all")])  # fmt: skip
def test_gradient_option_log_and_choice(bundle, parents, which, option):
    m, rec = reloaded(parents[which])
    w, s = fit_and_stop(bundle, rec["config"]["train_dataset"], 200)
    a, log = ad.adapt2(m, option, w, s, cfg2(option, steps=40))
    grid = log["lr_grid"]
    assert [g["lr"] for g in grid] == list(ad.LR_GRID2[option])  # every grid point's log is recorded
    assert log["n_fit"] == 200 and log["n_stop"] == 1000  # all N_a windows fitted, S stops
    best = min(g["best_stop_mse"] for g in grid)
    chosen = next(g for g in grid if g["best_stop_mse"] == best)  # the first (smallest lr) of the lowest
    assert log["lr"] == chosen["lr"] and log["best_step"] == chosen["best_step"]
    assert log["best_stop_mse"] == best == log["criterion"] == ad.adaptation_criterion(a, w, s)
    step0 = grid[0]["checks"][0]["stop_mse"]
    assert all(g["checks"][0] == {"step": 0, "stop_mse": step0} for g in grid)  # one starting model
    assert step0 == float(ad.window_mse(ad.starting_model(m, option), s))
    for g in grid:
        assert [c["step"] for c in g["checks"]] == list(range(0, g["steps_run"] + 1, 10))
        assert g["best_stop_mse"] <= step0 and len(g["fit_loss_before_step"]) == g["steps_run"]
        assert g["best_stop_mse"] == min(c["stop_mse"] for c in g["checks"])
    assert ad.frozen_differences(m, a) == []


def test_one_parameter_options_fit_all_windows(bundle, parents):
    m, rec = reloaded(parents["dense"])
    w, s = fit_and_stop(bundle, "ETTh1", 200)
    for option in ("alpha", "gain"):
        a2, l2 = ad.adapt2(m, option, w, s, ad.Adapt2Config())
        a1, l1 = ad.adapt(m, option, w, ad.AdaptConfig())  # D27's one-parameter fits, unchanged
        assert l1 == l2 and (a1.alpha, a1.gain) == (a2.alpha, a2.gain)
        assert l2["criterion"] == float(ad.window_mse(a2, w))
        assert ad.frozen_differences(m, a2) == []


@pytest.mark.parametrize("which", ["dense", "masked4", "dense_h2"])
def test_starting_models_equal_the_source_evaluation(bundle, parents, which):
    """N_a = 0: every option's starting model reproduces the parent's own target-test evaluation exactly."""
    m, rec = reloaded(parents[which])
    src = rec["config"]["train_dataset"]
    tgt = ad.target_of(src)
    ps = PreparedSplit(bundle[tgt], "test", bundle.norms[src], bundle.norms[tgt], L, H, DEVICE)
    for option in options_for(rec):
        check_against_parent(parents[which], rec, ps.evaluate(ad.starting_model(m, option), 1.0))


def test_no_improvement_returns_the_source_model(bundle, parents):
    """If no lr improves on S at any check, every grid point keeps its initial state, the smallest lr is
    chosen by the tie rule, and the adapted model is the (densified) source model bit for bit."""
    m, rec = reloaded(parents["dense"])
    w, s = fit_and_stop(bundle, "ETTh1", 50)
    a, log = ad.adapt2(m, "all", w, s, cfg2("all", steps=200, lrs=(3.0, 10.0, 30.0)))  # far too large
    assert all(g["best_step"] == 0 for g in log["lr_grid"]) and log["lr"] == 3.0
    ref = ad.densified(m).state_dict()
    assert all(torch.equal(v, ref[k.removeprefix("base.")]) for k, v in a.state_dict().items() if not k.startswith("adapt_"))


def test_a_diverging_grid_point_is_kept_and_scored_by_its_best_finite_state(bundle, parents):
    """An lr whose descent goes non-finite (lr = 1e30 overflows float32 within a few steps) does not end the
    run: it keeps its initial state, its non-finite values are logged as null, and the log is strict JSON.
    D27's descent still raises."""
    m, rec = reloaded(parents["dense"])
    w, s = fit_and_stop(bundle, "ETTh1", 50)
    a, log = ad.adapt2(m, "all", w, s, cfg2("all", steps=60, lrs=(3e-4, 1e30)))
    json.dumps(log, allow_nan=False)  # records are written with allow_nan=False
    fine, bad = log["lr_grid"]
    assert "first_nonfinite_step" not in fine
    k = bad["first_nonfinite_step"]
    assert 2 <= k <= 10 and bad["fit_loss_before_step"][0] is not None
    assert all(v is None for v in bad["fit_loss_before_step"][k - 1 :]) and None not in bad["fit_loss_before_step"][: k - 1]
    assert all(c["stop_mse"] is None for c in bad["checks"][1:]) and bad["stopped_early"]
    assert bad["best_step"] == 0 and bad["best_stop_mse"] == bad["checks"][0]["stop_mse"] == fine["checks"][0]["stop_mse"]
    assert log["lr"] == 3e-4  # strictly better, or a tie that goes to the smaller lr
    assert all(torch.isfinite(p).all() for p in a.parameters())
    with pytest.raises(FloatingPointError):
        ad.descend(ad.starting_model(m, "all"), w, s, ad.AdaptConfig(lr=1e30, max_steps=20))


def test_adapt2_is_deterministic_and_leaves_the_source(bundle, parents):
    m, rec = reloaded(parents["masked4"])
    before = {k: v.clone() for k, v in m.state_dict().items()}
    w, s = fit_and_stop(bundle, "ETTh1", 200)
    for option in ("scores", "all"):
        a1, l1 = ad.adapt2(m, option, w, s, cfg2(option))
        a2, l2 = ad.adapt2(m, option, w, s, cfg2(option))
        assert l1 == l2 and all(torch.equal(v, a2.state_dict()[k]) for k, v in a1.state_dict().items())
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())


def _perturbed_test(series: ETTSeries, rng) -> ETTSeries:
    v = series.values.copy()
    t = SPLITS["test"]
    v[t.start : t.end] += rng.normal(0, 3.0, size=v[t.start : t.end].shape)
    v.setflags(write=False)
    return dataclasses.replace(series, values=v)


@pytest.mark.parametrize("which", ["masked4", "dense_h2"])
def test_adapt2_ignores_target_test_values(bundle, parents, which):
    m, rec = reloaded(parents[which])
    src = rec["config"]["train_dataset"]
    tgt = ad.target_of(src)
    pert = _perturbed_test(bundle[tgt], np.random.default_rng(0))
    w0, s0 = fit_and_stop(bundle, src, 200)
    w1 = ad.adaptation_windows(pert, bundle.norms[src], 200, L, H, DEVICE)
    s1 = ad.stopping_windows(pert, bundle.norms[src], L, H, DEVICE)
    for option in options_for(rec):
        a0, l0 = ad.adapt2(m, option, w0, s0, cfg2(option, steps=20))
        a1, l1 = ad.adapt2(m, option, w1, s1, cfg2(option, steps=20))
        assert l0 == l1, option
        assert all(torch.equal(v, a1.state_dict()[k]) for k, v in a0.state_dict().items()), option


# ---------------------------------------------------------------- derived runs


def recovery2_cfg(parent_dir, option, n_a, steps=30):
    c = ad.recovery2_config(parent_reference(parent_dir), load_record(parent_dir)["config"], option, n_a)
    if c["gradient"] is not None:
        c["gradient"]["max_steps"] = steps
    return c


@pytest.fixture(scope="module")
def runs2(parents, bundle):
    out = {}
    for which in ("dense", "masked4"):
        d = parents[which]
        for option in options_for(load_record(d)):
            for n_a in ((50, 5000) if option in ("all", "gain") else (50,)):
                out[(which, option, n_a)] = derived_run(derived_dir(d, ad.run_name2(option, n_a)), d,
                                                        recovery2_cfg(d, option, n_a), ad.run_recovery2, bundle, DEVICE)  # fmt: skip
    return out


def test_recovery2_records(parents, runs2, bundle):
    spans = set()
    for (which, option, n_a), r in runs2.items():
        d = parents[which]
        pcfg = load_record(d)["config"]
        assert r["status"] == "completed" and r["config"]["kind"] == "recovery2"
        a = r["adaptation"]
        assert a["option"] == option and a["n_a"] == n_a == a["windows"]["n"]
        assert a["windows"]["last_target_end"] == SPLITS["val"].end and a["windows"]["first_start"] >= 10_686
        assert r["checkpoint"]["criterion"] == a["criterion"]
        if option in ad.GRADIENT_OPTIONS:
            assert [g["lr"] for g in a["lr_grid"]] == r["config"]["lr_grid"] and a["n_fit"] == n_a
            assert a["criterion"] == a["best_stop_mse"]
            spans.add(tuple(sorted(a["stop_windows"].items())))
        else:
            assert "stop_windows" not in a
        run_dir = derived_dir(d, ad.run_name2(option, n_a))
        m = ad.build_adapted(pcfg, option).to(DEVICE)
        load_checkpoint(run_dir / CHECKPOINT_FILE, m)
        key = ad.eval_key(pcfg, option, n_a)
        ps = PreparedSplit(bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], L, H, DEVICE)
        with np.load(run_dir / r["evaluations"][key]["predictions_file"]) as f:
            assert np.array_equal(f["pred_z"], ps.evaluate(m).pred_z)
    # S is the same for every N_a, option and model of the setting
    assert spans == {(("first_start", 10_424), ("last_start", 10_566), ("last_target_end", 10_686), ("n", 1000))}


def test_recovery2_is_deterministic_and_resumable(tmp_path, parents, runs2, bundle):
    d = parents["masked4"]
    for option in ("scores", "alpha"):
        cfg = recovery2_cfg(d, option, 50)
        first = runs2[("masked4", option, 50)]
        calls = []
        again = derived_run(derived_dir(d, ad.run_name2(option, 50)), d, cfg, lambda ctx: calls.append(1), bundle, DEVICE)
        assert calls == [] and again["finished_at"] == first["finished_at"]  # resume skips
        other = derived_run(tmp_path / option, d, cfg, ad.run_recovery2, bundle, DEVICE)
        assert other["checkpoint"]["sha256"] == first["checkpoint"]["sha256"]
        assert other["adaptation"] == first["adaptation"]
        assert all(other["evaluations"][k]["metrics"] == first["evaluations"][k]["metrics"] for k in first["evaluations"])


def test_recovery2_refuses_changed_parent(tmp_path, parents, bundle):
    parent = tmp_path / "p"
    shutil.copytree(parents["dense"], parent, ignore=shutil.ignore_patterns("derived"))
    cfg = recovery2_cfg(parent, "all", 50, steps=10)
    out = derived_dir(parent, ad.run_name2("all", 50))
    rec = derived_run(out, parent, cfg, ad.run_recovery2, bundle, DEVICE)
    ckpt = parent / CHECKPOINT_FILE
    good = ckpt.read_bytes()
    ckpt.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ParentError):  # on resume
        derived_run(out, parent, cfg, ad.run_recovery2, bundle, DEVICE)
    with pytest.raises(ParentError):  # fresh
        derived_run(tmp_path / "fresh", parent, cfg, ad.run_recovery2, bundle, DEVICE)
    ckpt.write_bytes(good)
    assert derived_run(out, parent, cfg, ad.run_recovery2, bundle, DEVICE)["finished_at"] == rec["finished_at"]
    (out / CHECKPOINT_FILE).unlink()
    with pytest.raises(RunExistsError):
        derived_run(out, parent, cfg, ad.run_recovery2, bundle, DEVICE)
    train_run(parent, {**load_record(parent)["config"], "train": {**parent_config()["train"], "lr": 3e-3}}, bundle,
              DEVICE, overwrite=True)  # fmt: skip
    with pytest.raises(RunExistsError):  # a retrained parent no longer matches the stored derived config
        derived_run(out, parent, recovery2_cfg(parent, "all", 50, steps=10), ad.run_recovery2, bundle, DEVICE)


def test_frozen_tensors_are_checked_before_and_after_reload(tmp_path, parents, bundle, monkeypatch):
    d = parents["masked4"]
    cfg = recovery2_cfg(d, "scores", 50, steps=10)
    real_adapt2, real_build = ad.adapt2, ad.build_adapted

    def leaky(*a, **k):  # adaptation that also changes a frozen weight
        m, log = real_adapt2(*a, **k)
        with torch.no_grad():
            m.base.inner.weight1.add_(1.0)
        return m, log

    monkeypatch.setattr(ad, "adapt2", leaky)
    with pytest.raises(RuntimeError, match="changed"):
        derived_run(tmp_path / "a", d, cfg, ad.run_recovery2, bundle, DEVICE)
    monkeypatch.setattr(ad, "adapt2", real_adapt2)

    def broken(pcfg, option):  # a reload that does not reproduce the adapted model
        m = real_build(pcfg, option)
        m.register_load_state_dict_post_hook(lambda mod, _k: setattr(mod, "_gain", 1.5))
        return m

    monkeypatch.setattr(ad, "build_adapted", broken)
    with pytest.raises(RuntimeError, match="criterion"):
        derived_run(tmp_path / "b", d, cfg, ad.run_recovery2, bundle, DEVICE)

    @torch.no_grad()
    def pruned_edit(mod, _keys):  # a frozen weight changed where the reloaded mask is 0: same forecasts
        core = mod.base.inner
        core.weight1[~core.masks()[1]] += 1.0

    def silent(pcfg, option):
        m = real_build(pcfg, option)
        m.register_load_state_dict_post_hook(pruned_edit)
        return m

    monkeypatch.setattr(ad, "build_adapted", silent)
    with pytest.raises(RuntimeError, match="reloaded tensors outside option 'scores' differ"):
        derived_run(tmp_path / "c", d, cfg, ad.run_recovery2, bundle, DEVICE)


def test_reverse_setting_derived_runs(tmp_path, parents, bundle):
    """The reverse setting end to end: S of ETTh1, the same at every N_a, and a bit-identical rerun."""
    d = parents["dense_h2"]
    spans = set()
    for n_a in (200, 5000):
        cfg = recovery2_cfg(d, "all", n_a, steps=20)
        r = derived_run(tmp_path / f"a{n_a}", d, cfg, ad.run_recovery2, bundle, DEVICE)
        again = derived_run(tmp_path / f"b{n_a}", d, cfg, ad.run_recovery2, bundle, DEVICE)
        assert r["checkpoint"]["sha256"] == again["checkpoint"]["sha256"] and r["adaptation"] == again["adaptation"]
        assert r["config"]["setting"] == "reverse" and list(r["evaluations"])[0].startswith("ETTh1_test")
        spans.add(tuple(sorted(r["adaptation"]["stop_windows"].items())))
    assert spans == {(("first_start", 10_424), ("last_start", 10_566), ("last_target_end", 10_686), ("n", 1000))}


def test_recovery2_run_ignores_target_test_values(tmp_path, parents, bundle):
    d = parents["masked4"]
    pert = ETTBundle(series={**bundle.series, "ETTh2": _perturbed_test(bundle["ETTh2"], np.random.default_rng(1))},
                     norms=bundle.norms)  # fmt: skip
    for option in ("alpha", "all"):
        cfg = recovery2_cfg(d, option, 200, steps=20)
        a = derived_run(tmp_path / f"a_{option}", d, cfg, ad.run_recovery2, bundle, DEVICE)
        b = derived_run(tmp_path / f"b_{option}", d, cfg, ad.run_recovery2, pert, DEVICE)
        assert a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"] and a["adaptation"] == b["adaptation"]
        (k,) = a["evaluations"]
        assert a["evaluations"][k]["metrics"] != b["evaluations"][k]["metrics"]


def test_run_refuses_wrong_windows(tmp_path, parents, bundle):
    d = parents["dense"]
    cfg = recovery2_cfg(d, "all", 50, steps=10)
    w, s = fit_and_stop(bundle, "ETTh1", 200)
    with pytest.raises(ValueError, match="D8"):
        derived_run(tmp_path / "a", d, cfg, lambda ctx: ad.run_recovery2(ctx, windows=w, stop=s), bundle, DEVICE)
    w50, _ = fit_and_stop(bundle, "ETTh1", 50)
    with pytest.raises(ValueError, match="S"):
        derived_run(tmp_path / "b", d, cfg, lambda ctx: ad.run_recovery2(ctx, windows=w50, stop=w), bundle, DEVICE)


# ---------------------------------------------------------------- the plan (scripts/run_recovery2.py)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plan(tmp_path):
    rr2 = _script("run_recovery2")
    assert rr2.EXTRA_ROOT == _script("run_phase8_seeds").ROOT  # where D35's extra finals are trained
    runs = rr2.plan(list(ad.SETTINGS), matched="matched_C32", extra_root=tmp_path)
    keys = [r[:5] for r in runs]
    assert len(runs) == 1400 and len(set(keys)) == 1400
    assert sum(r[4] < 5 for r in runs) == 800 and sum(r[4] >= 5 for r in runs) == 600
    h2 = [("masked4_C128_k50", "alpha"), ("masked4_C128_k50", "all"), ("tcn_C128", "gain"), ("matched_C32", "gain"),
          ("masked4_C128_k50", "scores")]  # fmt: skip
    assert ad.h2_pairs("matched_C32") == h2
    assert {(r[1], r[2]) for r in runs if r[4] >= 5} == set(h2)
    assert {(r[1], r[2]) for r in runs} == set(ad.recovery_pairs("matched_C32"))
    first = [r for r in runs if (r[1], r[2]) not in h2]
    assert keys.index(first[0][:5]) == 5 * 4 * 20 * 2  # every H2 run (both settings, all seeds) comes first
    assert [r[0] for r in runs[:800]] == ["main"] * 400 + ["reverse"] * 400
    assert [(r[1], r[2]) for r in runs[:400:80]] == h2 and runs[0][3:5] == (50, 0)
    for s, label, option, n_a, seed, p in runs:
        train = ad.SETTINGS[s]
        if seed >= 5:
            assert p == tmp_path / f"{label}_{train}_seed{seed}"
            assert rr2.status(p, option, n_a) == "NO PARENT"  # not trained yet: listed, not a crash
        else:
            assert p == _script("run_recovery").parent_dir(label, train, seed)
    sub = rr2.plan(["reverse"], seeds=[0, 1], pairs="h2", n_as=[5000], matched="matched_C32", extra_root=tmp_path)
    assert len(rr2.plan(["main"], seeds=[0], pairs="rest", matched="matched_C32", extra_root=tmp_path)) == 15 * 4
    assert len(sub) == 10 and {r[0] for r in sub} == {"reverse"} and {r[3] for r in sub} == {5000}
    assert rr2.parse_seeds(["0-4", "7"]) == [0, 1, 2, 3, 4, 7]


def test_status_sees_a_changed_config(parents, runs2, monkeypatch):
    """Resume compares the whole config: after a VERSION2 bump a current record is OLD CONFIG, not done."""
    rr2 = _script("run_recovery2")
    assert rr2.status(parents["dense"], "gain", 50) == "done"
    assert rr2.status(parents["dense"], "gain", 200) == "todo"
    monkeypatch.setattr(ad, "VERSION2", ad.VERSION2 + 1)
    assert rr2.status(parents["dense"], "gain", 50) == "OLD CONFIG"
