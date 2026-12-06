"""Phase 8 gate for recovery without RevIN (PLAN D36): recovery2 (D34) on bare TCN-family parents (RevIN off,
D30). The adapted model wraps the bare network, the gain is a scalar on its output, every option's starting
model reproduces the parent's own target-test evaluation, frozen tensors stay bitwise, the gain is the least
squares minimizer, target test cannot move an adaptation, runs are deterministic and resumable, and the plan
is D36's 480 runs. RevIN-on (D34) configs are unchanged. On small trained bare parents, as
tests/test_recovery2.py."""

import dataclasses
import importlib.util

import numpy as np
import pytest
import torch

from weight_agnostic import adapt as ad
from weight_agnostic.alpha_modes import ALPHA_GRID, check_against_parent, choose_alpha_star
from weight_agnostic.data.bundle import ETTBundle
from weight_agnostic.data.splits import SPLITS
from weight_agnostic.evaluate import PreparedSplit
from weight_agnostic.models.masked_tcn import MaskedTCN
from weight_agnostic.models.revin import RevIN
from weight_agnostic.models.tcn import ALPHA_SET, TCN, tcn_param_count
from weight_agnostic.paths import REPO_ROOT
from weight_agnostic.provenance import CHECKPOINT_FILE, configure_determinism, load_checkpoint, load_record
from weight_agnostic.runner import SWEEP_EVAL, _model_from_config, derived_dir, derived_run, parent_reference, train_run

L, H = 96, 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MASKED = {"width": 4, "k": 0.5, "weights": "signed_constant"}


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


def bare_config(model="tcn", kwargs=None, train_dataset="ETTh1", seed=0, condition=1, revin=False):
    return {"phase": 8, "experiment": "test", "label": f"test_{model}_norevin", "condition": condition,
            "model": model, "model_kwargs": kwargs or {"width": 4}, "revin": revin, "train_dataset": train_dataset,
            "L": L, "H": H, "seed": seed,
            "train": {"lr": 1e-3, "batch_size": 256, "max_epochs": 1, "patience": 3, "train_alphas": [1.0],
                      "val_alphas": [1.0]},
            "eval": SWEEP_EVAL}  # fmt: skip


@pytest.fixture(scope="module")
def parents(tmp_path_factory, bundle):
    root = tmp_path_factory.mktemp("parents_norevin")
    c4 = bare_config("masked_tcn", MASKED, condition=4)
    c4["train"] = {**c4["train"], "train_alphas": list(ALPHA_SET), "val_alphas": list(ALPHA_SET)}
    cfgs = {"dense": bare_config(), "masked4": c4, "masked2": bare_config("masked_tcn", MASKED, condition=2),
            "dense_h2": bare_config(train_dataset="ETTh2", seed=1), "dense_revin": bare_config(revin=True),
            "masked4_revin": {**c4, "revin": True}}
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


def d36_options(rec):
    """D36's options of a parent: alpha and all for every model, gain for dense, scores for masked."""
    masked = rec["config"]["model"] == "masked_tcn"
    return [o for o in ad.D36_OPTIONS if (o != "scores" or masked) and (o != "gain" or not masked)]


def fit_and_stop(bundle, src, n_a):
    tgt = ad.target_of(src)
    return (ad.adaptation_windows(bundle[tgt], bundle.norms[src], n_a, L, H, DEVICE),
            ad.stopping_windows(bundle[tgt], bundle.norms[src], L, H, DEVICE))  # fmt: skip


def cfg2(option, steps=30):
    return ad.Adapt2Config(lrs=tuple(ad.LR_GRID2.get(option, ())), max_steps=steps)


def _script(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the bare structure


def test_parents_are_bare(parents):
    for which in ("dense", "masked4", "masked2", "dense_h2"):
        m, rec = reloaded(parents[which])
        assert rec["config"]["revin"] is False and not isinstance(m, RevIN) and isinstance(m, TCN)
        assert not any(k.startswith("inner.") for k in m.state_dict())


@pytest.mark.parametrize("width", [128, 4])
def test_parameter_counts_and_structure(width):
    """D26's counts hold without RevIN; the adapted model wraps the bare network (dense for last and all)."""
    P = tcn_param_count(width, L, H)
    expect = {"alpha": 1, "gain": 1, "scores": P, "last": L * H * width, "all": P}
    for name, kw in (("tcn", {"width": width}), ("masked_tcn", {"width": width, "k": 0.5})):
        cfg = {"model": name, "L": L, "H": H, "revin": False, "model_kwargs": kw}
        for option in ad.OPTIONS:
            if option == "scores" and name == "tcn":
                with pytest.raises(TypeError):
                    ad.build_adapted(cfg, option)
                continue
            m = ad.build_adapted(cfg, option)
            assert not m.revin and not isinstance(m.base, RevIN)
            assert type(m.base) is (TCN if option in ("last", "all") or name == "tcn" else MaskedTCN)
            assert ad.n_updated(m) == expect[option], (name, option)
            assert sum(p.numel() for p in m.parameters() if p.requires_grad) == (
                0 if option in ("alpha", "gain") else expect[option])
            keys = set(m.state_dict())
            assert {"adapt_option", "adapt_alpha", "adapt_gain"} <= keys
            assert all(k.startswith("adapt_") or (k.startswith("base.") and not k.startswith("base.inner.")) for k in keys)
            assert m.describe()["revin"] is False
    assert "revin" not in ad.build_adapted({"model": "tcn", "L": L, "H": H, "revin": True,
                                            "model_kwargs": {"width": 4}}, "gain").describe()  # fmt: skip


@pytest.mark.parametrize("which", ["dense", "masked4", "masked2", "dense_h2"])
def test_starting_models_equal_the_source_evaluation(bundle, parents, which):
    """N_a = 0 on a bare parent: every option's starting model (alpha = g = 1, densified for last and all)
    reproduces the parent's own target-test evaluation exactly, metrics and predictions."""
    m, rec = reloaded(parents[which])
    src = rec["config"]["train_dataset"]
    tgt = ad.target_of(src)
    ps = PreparedSplit(bundle[tgt], "test", bundle.norms[src], bundle.norms[tgt], L, H, DEVICE)
    options = [o for o in ad.OPTIONS if o != ("gain" if rec["config"]["model"] == "masked_tcn" else "scores")]
    for option in options:
        a = ad.starting_model(m, option)
        assert not a.revin
        check_against_parent(parents[which], rec, ps.evaluate(a, 1.0))


# ---------------------------------------------------------------- one-parameter options


def _golden(f, lo, hi, iters=200):
    phi = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    for _ in range(iters):
        if f(c) < f(d):
            b, d = d, c
            c = b - phi * (b - a)
        else:
            a, c = c, d
            d = a + phi * (b - a)
    return (a + b) / 2


@pytest.mark.parametrize("which", ["dense", "dense_h2"])
@pytest.mark.parametrize("n_a", [200, 5000])
def test_gain_is_a_scalar_on_the_network_output_and_the_least_squares_minimizer(bundle, parents, which, n_a):
    m, rec = reloaded(parents[which])
    w, s = fit_and_stop(bundle, rec["config"]["train_dataset"], n_a)
    a, log = ad.adapt2(m, "gain", w, s, ad.Adapt2Config())
    with torch.no_grad():
        f = m(w.x).double().cpu().numpy()  # the bare network's output at alpha = 1
        assert torch.equal(a.network_output(w.x), m(w.x))
        assert torch.equal(a(w.x), m(w.x) * a.gain)  # prediction g * f(x)
    y = w.y64.cpu().numpy()
    loss = lambda g: float(np.mean((g * f - y) ** 2))  # noqa: E731
    g_num = _golden(loss, -10.0, 10.0)
    assert log["gain"] == a.gain == pytest.approx(float((f * y).sum() / (f * f).sum()), rel=1e-12)  # sum order
    assert abs(a.gain - g_num) <= 1e-6 * max(1.0, abs(g_num))
    assert loss(a.gain) <= min(loss(a.gain + 1e-4), loss(a.gain - 1e-4))
    assert log["criterion"] == pytest.approx(loss(a.gain), rel=1e-5)
    with pytest.raises(TypeError):
        a.inner_forecast(w.x)
    assert ad.frozen_differences(m, a) == []


def test_alpha_option_is_the_grid_argmin(bundle, parents):
    m, rec = reloaded(parents["masked4"])
    w, s = fit_and_stop(bundle, "ETTh1", 200)
    a, log = ad.adapt2(m, "alpha", w, s, ad.Adapt2Config())
    grid = {float(k): v for k, v in log["grid_mse"].items()}
    assert sorted(grid) == list(ALPHA_GRID) and a.alpha == log["alpha"] == choose_alpha_star(grid)
    assert log["criterion"] == grid[a.alpha]
    with torch.no_grad():
        assert torch.equal(a(w.x), m(w.x, alpha=a.alpha))  # the bare network at alpha*, exactly


# ---------------------------------------------------------------- gradient options, frozen tensors


@pytest.mark.parametrize("which", ["dense", "masked4"])
def test_only_the_option_changes(bundle, parents, which):
    m, rec = reloaded(parents[which])
    before = {k: v.clone() for k, v in m.state_dict().items()}
    w, s = fit_and_stop(bundle, rec["config"]["train_dataset"], 200)
    for option in d36_options(rec):
        a, log = ad.adapt2(m, option, w, s, cfg2(option, steps=40))
        assert ad.frozen_differences(m, a) == [], option
        assert log["n_updated"] == ad.n_updated(a) and not a.revin
        if option in ad.GRADIENT_OPTIONS:
            assert log["criterion"] == log["best_stop_mse"] == ad.adaptation_criterion(a, w, s)
            assert [g["lr"] for g in log["lr_grid"]] == list(ad.LR_GRID2[option])
        if option == "scores":
            for w0, w1 in zip(m.weights(), a.base.weights()):
                assert torch.equal(w0, w1)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())  # the source is untouched


def test_frozen_differences_detects_a_change_on_a_bare_model(bundle, parents):
    w, s = fit_and_stop(bundle, "ETTh1", 50)
    for which, option, tensor in (("masked4", "scores", "base.weight1"), ("masked4", "alpha", "base.scores.2"),
                                  ("dense", "gain", "base.out"), ("dense", "alpha", "base.convs.0")):  # fmt: skip
        m, _ = reloaded(parents[which])
        a, _ = ad.adapt2(m, option, w, s, cfg2(option, steps=10))
        with torch.no_grad():
            a.state_dict()[tensor].add_(1.0)
        assert ad.frozen_differences(m, a) == [tensor.removeprefix("base.")]


def _perturbed_test(series, rng):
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
    for option in d36_options(rec):
        a0, l0 = ad.adapt2(m, option, w0, s0, cfg2(option, steps=20))
        a1, l1 = ad.adapt2(m, option, w1, s1, cfg2(option, steps=20))
        assert l0 == l1, option
        assert all(torch.equal(v, a1.state_dict()[k]) for k, v in a0.state_dict().items()), option


# ---------------------------------------------------------------- configs


def test_d36_configs_add_only_the_revin_fields(parents):
    """A RevIN-off parent's config is the D34 config plus ``revin: False`` (and ``gain_form`` for the gain);
    a RevIN-on parent's config has neither, so every D34 config is unchanged."""
    for bare, on, option in [(parents["dense"], parents["dense_revin"], o) for o in ("alpha", "gain", "all")] + [
            (parents["masked4"], parents["masked4_revin"], o) for o in ("alpha", "scores", "all")]:  # fmt: skip
        for n_a in ad.N_A2:
            c_on = ad.recovery2_config(parent_reference(on), load_record(on)["config"], option, n_a)
            c_off = ad.recovery2_config(parent_reference(bare), load_record(bare)["config"], option, n_a)
            assert "revin" not in c_on and "gain_form" not in c_on
            extra = {"revin": False, **({"gain_form": c_off.get("gain_form")} if option == "gain" else {})}
            assert c_off == {**c_on, "parent": c_off["parent"], **extra}
            assert (option == "gain") == ("gain_form" in c_off)
            assert (c_off["kind"], c_off["version"], c_off["phase"]) == ("recovery2", 1, 8)
    assert ad.run_name2("gain", 50) == "recovery2_gain_n50"  # the D34 name, under the RevIN-off final


def test_run_refuses_a_config_of_the_other_family(tmp_path, parents, bundle):
    d = parents["dense"]
    cfg = ad.recovery2_config(parent_reference(d), load_record(d)["config"], "gain", 50)
    del cfg["revin"], cfg["gain_form"]  # a RevIN-on config naming a bare parent
    with pytest.raises(ValueError, match="not a recovery2 config"):
        derived_run(tmp_path / "a", d, cfg, ad.run_recovery2, bundle, DEVICE)
    on = parents["dense_revin"]
    cfg = {**ad.recovery2_config(parent_reference(on), load_record(on)["config"], "gain", 50), "revin": False}
    with pytest.raises(ValueError, match="not a recovery2 config"):  # a D36 config naming a RevIN parent
        derived_run(tmp_path / "b", on, cfg, ad.run_recovery2, bundle, DEVICE)
    v1 = ad.recovery_config(parent_reference(d), load_record(d)["config"], "gain", 50, None, None)
    with pytest.raises(ValueError, match="RevIN parents only"):  # D27 runs on RevIN parents only
        derived_run(tmp_path / "c", d, v1, ad.run_recovery, bundle, DEVICE)


# ---------------------------------------------------------------- derived runs


def recovery2_cfg(parent_dir, option, n_a, steps=30):
    c = ad.recovery2_config(parent_reference(parent_dir), load_record(parent_dir)["config"], option, n_a)
    if c["gradient"] is not None:
        c["gradient"]["max_steps"] = steps
    return c


@pytest.fixture(scope="module")
def runs(parents, bundle):
    out = {}
    for which in ("dense", "masked4"):
        d = parents[which]
        for option in d36_options(load_record(d)):
            for n_a in ((50, 5000) if option in ("all", "gain") else (50,)):
                out[(which, option, n_a)] = derived_run(derived_dir(d, ad.run_name2(option, n_a)), d,
                                                        recovery2_cfg(d, option, n_a), ad.run_recovery2, bundle, DEVICE)  # fmt: skip
    return out


def test_records(parents, runs, bundle):
    for (which, option, n_a), r in runs.items():
        d = parents[which]
        pcfg = load_record(d)["config"]
        assert r["status"] == "completed" and r["config"]["kind"] == "recovery2" and r["config"]["revin"] is False
        assert r["model"]["class"] in ("TCN", "MaskedTCN") and "inner" not in r["model"]  # the bare parent
        a = r["adaptation"]
        assert a["option"] == option and a["n_a"] == n_a == a["windows"]["n"]
        assert a["windows"]["last_target_end"] == SPLITS["val"].end
        assert r["checkpoint"]["criterion"] == a["criterion"]
        if option in ad.GRADIENT_OPTIONS:
            assert a["stop_windows"] == {"first_start": 10_424, "last_start": 10_566, "last_target_end": 10_686, "n": 1000}
        run_dir = derived_dir(d, ad.run_name2(option, n_a))
        sd = torch.load(run_dir / CHECKPOINT_FILE, map_location="cpu", weights_only=True)["state_dict"]
        assert not any(k.startswith("base.inner.") for k in sd)
        m = ad.build_adapted(pcfg, option).to(DEVICE)
        load_checkpoint(run_dir / CHECKPOINT_FILE, m)
        assert (m.alpha, m.gain) == (a["alpha_used"], a["gain_used"])
        if option == "gain":
            assert m.gain == a["gain"] != 1.0
        ps = PreparedSplit(bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], L, H, DEVICE)
        with np.load(run_dir / r["evaluations"][ad.eval_key(pcfg, option, n_a)]["predictions_file"]) as f:
            assert np.array_equal(f["pred_z"], ps.evaluate(m).pred_z)


def test_deterministic_and_resumable(tmp_path, parents, runs, bundle):
    d = parents["masked4"]
    for option in ("scores", "alpha"):
        cfg = recovery2_cfg(d, option, 50)
        first = runs[("masked4", option, 50)]
        calls = []
        again = derived_run(derived_dir(d, ad.run_name2(option, 50)), d, cfg, lambda ctx: calls.append(1), bundle, DEVICE)
        assert calls == [] and again["finished_at"] == first["finished_at"]  # resume skips
        other = derived_run(tmp_path / option, d, cfg, ad.run_recovery2, bundle, DEVICE)
        assert other["checkpoint"]["sha256"] == first["checkpoint"]["sha256"]
        assert other["adaptation"] == first["adaptation"]
        assert all(other["evaluations"][k]["metrics"] == first["evaluations"][k]["metrics"] for k in first["evaluations"])


def test_reverse_setting_run(tmp_path, parents, bundle):
    d = parents["dense_h2"]
    cfg = recovery2_cfg(d, "all", 200, steps=20)
    r = derived_run(tmp_path / "a", d, cfg, ad.run_recovery2, bundle, DEVICE)
    again = derived_run(tmp_path / "b", d, cfg, ad.run_recovery2, bundle, DEVICE)
    assert r["checkpoint"]["sha256"] == again["checkpoint"]["sha256"] and r["adaptation"] == again["adaptation"]
    assert r["config"]["setting"] == "reverse" and list(r["evaluations"])[0].startswith("ETTh1_test")


def test_run_ignores_target_test_values(tmp_path, parents, bundle):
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


def test_frozen_tensors_are_checked_in_the_run(tmp_path, parents, bundle, monkeypatch):
    d = parents["masked4"]
    cfg = recovery2_cfg(d, "scores", 50, steps=10)
    real = ad.adapt2

    def leaky(*a, **k):  # adaptation that also changes a frozen weight of the bare network
        m, log = real(*a, **k)
        with torch.no_grad():
            m.base.weight1.add_(1.0)
        return m, log

    monkeypatch.setattr(ad, "adapt2", leaky)
    with pytest.raises(RuntimeError, match="changed"):
        derived_run(tmp_path / "a", d, cfg, ad.run_recovery2, bundle, DEVICE)

    def scaled(*a, **k):  # an alpha-only run that also moves the gain (an adapt_* buffer, outside the frozen check)
        m, log = real(*a, **k)
        m.gain = 1.5
        log["criterion"] = ad.adaptation_criterion(m, *a[2:4])
        return m, log

    monkeypatch.setattr(ad, "adapt2", scaled)
    with pytest.raises(RuntimeError, match="does not own"):
        derived_run(tmp_path / "b", d, recovery2_cfg(d, "alpha", 50), ad.run_recovery2, bundle, DEVICE)


# ---------------------------------------------------------------- the plan (scripts/run_recovery2.py --family revin_off)


def test_d36_pairs():
    c4, dense = "masked4_C128_k50_norevin", "tcn_C128_norevin"
    assert ad.d36_h2_pairs() == [(c4, "alpha"), (c4, "all"), (dense, "gain"), (c4, "scores")]
    pairs = ad.d36_pairs()
    assert pairs[:4] == ad.d36_h2_pairs() and len(pairs) == len(set(pairs)) == 12
    want = {(dense, o) for o in ("alpha", "gain", "all")}
    want |= {(f"masked{c}_C128_k50_norevin", o) for c in (2, 3, 4) for o in ("alpha", "scores", "all")}
    assert set(pairs) == want
    assert set(_script("run_revin_off").LABELS) == {lab for lab, _ in pairs}  # D30's labels


def test_plan(tmp_path):
    rr2 = _script("run_recovery2")
    assert rr2.REVIN_OFF_ROOT == _script("run_revin_off").ROOT  # where D30's finals are
    runs = rr2.plan(list(ad.SETTINGS), family="revin_off", revin_off_root=tmp_path)
    keys = [r[:5] for r in runs]
    assert len(runs) == 480 == 12 * 4 * 5 * 2 and len(set(keys)) == 480
    assert {r[4] for r in runs} == set(range(5)) and {r[3] for r in runs} == set(ad.N_A2)
    assert {(r[1], r[2]) for r in runs} == set(ad.d36_pairs())
    h2 = ad.d36_h2_pairs()
    assert [(r[1], r[2]) in h2 for r in runs] == [True] * (4 * 4 * 5 * 2) + [False] * (8 * 4 * 5 * 2)
    assert [r[0] for r in runs[:160]] == ["main"] * 80 + ["reverse"] * 80
    assert [(r[1], r[2]) for r in runs[:80:20]] == h2 and runs[0][3:5] == (50, 0)
    for s, label, option, n_a, seed, p in runs:
        assert p == tmp_path / f"{label}_{ad.SETTINGS[s]}_seed{seed}"
        assert rr2.status(p, option, n_a) == "NO PARENT"
    assert len(rr2.plan(["main"], pairs="h2", n_as=[5000], family="revin_off", revin_off_root=tmp_path)) == 20
    assert len(rr2.plan(["reverse"], seeds=[0], pairs="rest", family="revin_off", revin_off_root=tmp_path)) == 32
    with pytest.raises(ValueError):
        rr2.plan(["main"], seeds=[5], family="revin_off")
    with pytest.raises(SystemExit):
        rr2.parse_seeds(["0-5"], "revin_off")
    assert rr2.parse_seeds(["0-4"], "revin_off") == [0, 1, 2, 3, 4]
    assert len(rr2.plan(list(ad.SETTINGS), matched="matched_C32", extra_root=tmp_path)) == 1400  # D34 unchanged


def test_plan_on_the_d30_finals():
    """Where the D30 finals are present locally, every D36 parent is a completed bare final of the right
    label, dataset and seed."""
    rr2 = _script("run_recovery2")
    runs = rr2.plan(list(ad.SETTINGS), family="revin_off")
    present = {p for *_, p in runs if (p / "record.json").exists()}
    if not present:
        pytest.skip("the D30 RevIN-off finals are not present")
    for s, label, option, n_a, seed, p in runs:
        if p in present:
            c = load_record(p)["config"]
            assert (c["label"], c["train_dataset"], c["seed"], c["revin"]) == (label, ad.SETTINGS[s], seed, False)


def test_status_sees_a_changed_config(parents, runs, monkeypatch):
    rr2 = _script("run_recovery2")
    assert rr2.status(parents["dense"], "gain", 50) == "done"
    assert rr2.status(parents["dense"], "gain", 200) == "todo"
    monkeypatch.setattr(ad, "VERSION2", ad.VERSION2 + 1)
    assert rr2.status(parents["dense"], "gain", 50) == "OLD CONFIG"
