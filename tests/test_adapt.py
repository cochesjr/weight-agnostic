"""Phase 6 gate: adaptation options (D26), the D8 windows, and the recovery derived runs (D27), on small
trained parents and on one official final (read only, or copied into a temporary directory)."""

import copy
import dataclasses
import shutil

import numpy as np
import pytest
import torch

from weight_agnostic import adapt as ad
from weight_agnostic.alpha_modes import ALPHA_GRID, check_against_parent, choose_alpha_star
from weight_agnostic.data.ett import ETTSeries
from weight_agnostic.data.splits import SPLITS
from weight_agnostic.data.windows import gather, make_windows
from weight_agnostic.evaluate import PreparedSplit
from weight_agnostic.models.masked_tcn import MaskedTCN
from weight_agnostic.models.registry import build_model
from weight_agnostic.models.tcn import ALPHA_SET, tcn_param_count
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import (
    CHECKPOINT_FILE,
    RunExistsError,
    configure_determinism,
    load_checkpoint,
    load_record,
)
from weight_agnostic.runner import (
    ParentError,
    SWEEP_EVAL,
    _model_from_config,
    derived_dir,
    derived_run,
    parent_reference,
    train_run,
)

L, H = 96, 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MASKED = {"width": 4, "k": 0.5, "weights": "signed_constant"}
LR = 3e-3  # large enough that a few steps move tiny models


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


def parent_config(model="tcn", kwargs=None, train_dataset="ETTh1", seed=0, condition=1):
    return {"phase": 6, "experiment": "test", "label": f"test_{model}", "condition": condition, "model": model,
            "model_kwargs": kwargs or {"width": 4}, "revin": True, "train_dataset": train_dataset, "L": L, "H": H,
            "seed": seed, "train": {"lr": 1e-3, "batch_size": 256, "max_epochs": 1, "patience": 3,
                                    "train_alphas": [1.0], "val_alphas": [1.0]},
            "eval": SWEEP_EVAL}  # fmt: skip


@pytest.fixture(scope="module")
def parents(tmp_path_factory, bundle):
    root = tmp_path_factory.mktemp("parents")
    c4 = parent_config("masked_tcn", MASKED, condition=4)
    c4["train"] = {**c4["train"], "train_alphas": list(ALPHA_SET), "val_alphas": list(ALPHA_SET)}
    cfgs = {"dense": parent_config(), "masked4": c4,
            "masked2": parent_config("masked_tcn", {**MASKED, "weights": "kaiming"}, condition=2, seed=1),
            "dense_h2": parent_config(train_dataset="ETTh2", seed=1)}  # fmt: skip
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
    return [o for o in ad.OPTIONS if (o != "scores" or masked)]


def windows_for(bundle, src, n_a):
    return ad.adaptation_windows(bundle[ad.target_of(src)], bundle.norms[src], n_a, L, H, DEVICE)


def small_cfg(lr=LR, steps=40):
    return ad.AdaptConfig(lr=lr, max_steps=steps, check_every=10, patience=5)


# ---------------------------------------------------------------- D8 windows


@pytest.mark.parametrize("target", ["ETTh2", "ETTh1"])  # main setting, reverse setting (mirrored)
@pytest.mark.parametrize("n_a", ad.N_A)
def test_d8_windows(target, n_a):
    idx = ad.adaptation_index(target, n_a, L, H)
    assert len(idx) == n_a and idx.dataset == target and idx.split == "val"
    keys = list(zip(idx.start.tolist(), idx.var.tolist()))
    assert keys == sorted(keys) and len(set(keys)) == n_a  # (start, variable) order
    val, test = SPLITS["val"], SPLITS["test"]
    assert int(idx.target_rows().max()) + 1 == val.end == test.start  # last target ends at the val/test border
    assert int(idx.target_rows().min()) >= val.start
    # the N_a most recent: every val window not chosen is earlier in (start, variable) order
    full = make_windows(target, "val", L, H)
    rest = set(zip(full.start.tolist(), full.var.tolist())) - set(keys)
    assert max(rest) < min(keys)
    # no overlap with target test windows: no adaptation row (input or target) is a test row
    assert int(idx.input_rows().max()) < test.start and int(idx.target_rows().max()) < test.start
    t = make_windows(target, "test", L, H)
    assert int(t.target_rows().min()) >= test.start


@pytest.mark.parametrize("n_a,k", [(50, 40), (200, 160), (1000, 800)])
def test_fit_stop_split_is_chronological(bundle, n_a, k):
    w = windows_for(bundle, "ETTh1", n_a)
    fit, stop = w.split()
    assert ad.n_fit(n_a) == k and len(fit) == k and len(stop) == n_a - k
    assert np.array_equal(np.concatenate([fit.index.start, stop.index.start]), w.index.start)
    last_fit = (int(fit.index.start[-1]), int(fit.index.var[-1]))
    first_stop = (int(stop.index.start[0]), int(stop.index.var[0]))
    assert last_fit < first_stop
    assert torch.equal(torch.cat([fit.x, stop.x]), w.x) and torch.equal(torch.cat([fit.y64, stop.y64]), w.y64)


@pytest.mark.parametrize("src", ["ETTh1", "ETTh2"])
def test_adaptation_windows_use_source_statistics(bundle, src):
    tgt = ad.target_of(src)
    w = windows_for(bundle, src, 200)
    x_raw, y_raw = gather(bundle[tgt].values, w.index)
    assert np.array_equal(w.x.cpu().numpy(), bundle.norms[src].to_z(x_raw, w.index.var).astype(np.float32))
    assert np.array_equal(w.y64.cpu().numpy(), bundle.norms[src].to_z(y_raw, w.index.var))
    # hand slice of the last window
    s, v = int(w.index.start[-1]), int(w.index.var[-1])
    assert np.array_equal(x_raw[-1], bundle[tgt].values[s : s + L, v])
    assert np.array_equal(y_raw[-1], bundle[tgt].values[s + L : s + L + H, v])


# ---------------------------------------------------------------- D26 parameter counts


@pytest.mark.parametrize("width", [128, 32])
def test_parameter_counts_match_d26(width):
    P = tcn_param_count(width, L, H)
    assert (width != 128) or (P == 459_392 and L * H * width == 294_912)
    expect = {"alpha": 1, "gain": 1, "scores": P, "last": L * H * width, "all": P}
    for name, kw in (("tcn", {"width": width}), ("masked_tcn", {"width": width, "k": 0.5})):
        cfg = {"model": name, "L": L, "H": H, "revin": True, "model_kwargs": kw}
        for option in ad.OPTIONS:
            if option == "scores" and name == "tcn":
                with pytest.raises(TypeError):
                    ad.build_adapted(cfg, option)
                continue
            m = ad.build_adapted(cfg, option)
            assert ad.n_updated(m) == expect[option], (name, option)
            assert sum(p.numel() for p in m.parameters() if p.requires_grad) == (
                0 if option in ("alpha", "gain") else expect[option])


# ---------------------------------------------------------------- N_a = 0 and the reparameterizations


@pytest.mark.parametrize("which", ["dense", "masked4", "masked2", "dense_h2"])
def test_unadapted_forms_equal_the_source_evaluation(bundle, parents, which):
    """The N_a = 0 point: every option's starting model (alpha = gain = 1, densified for last and all) scores
    target test exactly as the source run's own alpha = 1 evaluation (metrics and predictions)."""
    m, rec = reloaded(parents[which])
    src = rec["config"]["train_dataset"]
    tgt = ad.target_of(src)
    ps = PreparedSplit(bundle[tgt], "test", bundle.norms[src], bundle.norms[tgt], L, H, DEVICE)
    for option in options_for(rec):
        base = ad.densified(m) if option in ("last", "all") else copy.deepcopy(m)
        check_against_parent(parents[which], rec, ps.evaluate(ad.Adapted(base, option), 1.0))


# ---------------------------------------------------------------- adaptation itself


@pytest.mark.parametrize("which", ["dense", "masked4", "masked2"])
def test_only_the_option_changes(bundle, parents, which):
    m, rec = reloaded(parents[which])
    before = copy.deepcopy(m.state_dict())
    w = windows_for(bundle, rec["config"]["train_dataset"], 200)
    for option in options_for(rec):
        a, log = ad.adapt(m, option, w, small_cfg())
        assert ad.frozen_differences(m, a) == [], option
        assert log["n_updated"] == ad.n_updated(a)
        if option in ad.GRADIENT_OPTIONS and log["best_step"] > 0:
            ref = ad.densified(m) if option in ("last", "all") else m
            ref_sd = ref.state_dict()
            changed = [n for n in ad.updated_names(a) if not torch.equal(a.state_dict()[n], ref_sd[n.removeprefix("base.")])]
            assert changed, option
        if option == "scores":
            core = a.base.inner
            assert isinstance(core, MaskedTCN)
            for w0, w1 in zip(m.inner.weights(), core.weights()):
                assert torch.equal(w0, w1)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())  # the source is untouched


def test_frozen_differences_detects_a_change(bundle, parents):
    m, rec = reloaded(parents["masked4"])
    w = windows_for(bundle, "ETTh1", 50)
    for option, tensor in (("scores", "base.inner.weight1"), ("last", "base.inner.convs.0"),
                           ("gain", "base.inner.scores.2")):  # fmt: skip
        a, _ = ad.adapt(m, option, w, small_cfg(steps=10))
        with torch.no_grad():
            a.state_dict()[tensor].add_(1.0)
        assert ad.frozen_differences(m, a) == [tensor.removeprefix("base.")]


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


@pytest.mark.parametrize("which", ["dense", "masked4"])
def test_closed_form_gain_equals_numeric_minimizer(bundle, parents, which):
    m, rec = reloaded(parents[which])
    w = windows_for(bundle, rec["config"]["train_dataset"], 1000)
    a, log = ad.adapt(m, "gain", w, ad.AdaptConfig())
    with torch.no_grad():
        f, (mu, sigma) = a.inner_forecast(w.x)
    f, mu, sigma, y = (t.double().cpu().numpy() for t in (f, mu, sigma, w.y64))
    loss = lambda g: float(np.mean((mu + sigma * g * f - y) ** 2))
    g_num = _golden(loss, -10.0, 10.0)
    assert log["gain"] == a.gain
    assert abs(a.gain - g_num) <= 1e-6 * max(1.0, abs(g_num))
    assert loss(a.gain) <= min(loss(a.gain + 1e-4), loss(a.gain - 1e-4))
    assert log["criterion"] == pytest.approx(loss(a.gain), rel=1e-5)  # the float32 forward vs float64


def test_alpha_option_is_the_grid_argmin(bundle, parents):
    m, rec = reloaded(parents["masked4"])
    w = windows_for(bundle, "ETTh1", 200)
    a, log = ad.adapt(m, "alpha", w, ad.AdaptConfig())
    grid = {float(k): v for k, v in log["grid_mse"].items()}
    assert sorted(grid) == list(ALPHA_GRID) and a.alpha == log["alpha"] == choose_alpha_star(grid)
    assert log["criterion"] == grid[a.alpha]  # the adapted forward is the model at alpha*, exactly


def test_gradient_log_and_early_stopping(bundle, parents):
    m, rec = reloaded(parents["dense"])
    w = windows_for(bundle, "ETTh1", 50)
    a, log = ad.adapt(m, "all", w, small_cfg(lr=0.3, steps=500))  # a huge lr: the stopping slice gets worse
    assert log["n_fit"] == 40 and log["n_stop"] == 10
    assert log["checks"][0] == {"step": 0, "stop_mse": log["checks"][0]["stop_mse"]}
    steps = [c["step"] for c in log["checks"]]
    assert steps == list(range(0, log["steps_run"] + 1, 10))
    best = min(log["checks"], key=lambda c: (c["stop_mse"], c["step"]))
    assert log["best_step"] == best["step"] and log["best_stop_mse"] == best["stop_mse"] == log["criterion"]
    if log["stopped_early"]:
        assert (log["steps_run"] - log["best_step"]) // 10 == 5
    assert len(log["fit_loss_before_step"]) == log["steps_run"]
    if log["best_step"] == 0:  # the initial state was kept: the source model
        check = ad.densified(m)
        assert all(torch.equal(v, check.state_dict()[k.removeprefix("base.")]) for k, v in a.state_dict().items()
                   if not k.startswith("adapt_"))


def test_adaptation_is_deterministic(bundle, parents):
    m, rec = reloaded(parents["masked4"])
    w = windows_for(bundle, "ETTh1", 200)
    for option in ("scores", "all"):
        a1, l1 = ad.adapt(m, option, w, small_cfg())
        a2, l2 = ad.adapt(m, option, w, small_cfg())
        assert l1 == l2
        assert all(torch.equal(v, a2.state_dict()[k]) for k, v in a1.state_dict().items())


def _perturbed_test(series: ETTSeries, rng) -> ETTSeries:
    v = series.values.copy()
    t = SPLITS["test"]
    v[t.start : t.end] += rng.normal(0, 3.0, size=v[t.start : t.end].shape)
    v.setflags(write=False)
    return dataclasses.replace(series, values=v)


@pytest.mark.parametrize("which", ["masked4", "dense_h2"])
def test_adaptation_ignores_target_test_values(bundle, parents, which):
    m, rec = reloaded(parents[which])
    src = rec["config"]["train_dataset"]
    tgt = ad.target_of(src)
    pert = _perturbed_test(bundle[tgt], np.random.default_rng(0))
    w0 = windows_for(bundle, src, 200)
    w1 = ad.adaptation_windows(pert, bundle.norms[src], 200, L, H, DEVICE)
    for option in options_for(rec):
        a0, l0 = ad.adapt(m, option, w0, small_cfg())
        a1, l1 = ad.adapt(m, option, w1, small_cfg())
        assert l0 == l1, option
        assert all(torch.equal(v, a1.state_dict()[k]) for k, v in a0.state_dict().items()), option
    # the perturbation did reach target test
    ps0 = PreparedSplit(bundle[tgt], "test", bundle.norms[src], bundle.norms[tgt], L, H, DEVICE)
    ps1 = PreparedSplit(pert, "test", bundle.norms[src], bundle.norms[tgt], L, H, DEVICE)
    assert ps0.evaluate(m).metrics["all"]["mse"] != ps1.evaluate(m).metrics["all"]["mse"]


# ---------------------------------------------------------------- derived runs


def recovery_cfg(parent_dir, option, n_a, steps=None):
    rec = load_record(parent_dir)
    lr = LR if option in ad.GRADIENT_OPTIONS else None
    cfg = ad.recovery_config(parent_reference(parent_dir), rec["config"], option, n_a, lr, "test" if lr else None)
    if steps is not None:
        cfg["gradient"]["max_steps"] = steps
    return cfg


@pytest.fixture(scope="module")
def recovery_runs(parents, bundle):
    out = {}
    for which in ("dense", "masked4"):
        d = parents[which]
        for option in options_for(load_record(d)):
            cfg = recovery_cfg(d, option, 50, steps=40)
            out[(which, option)] = derived_run(derived_dir(d, f"recovery_{option}_n50"), d, cfg, ad.run_recovery,
                                               bundle, DEVICE)  # fmt: skip
    return out


def test_recovery_records(parents, recovery_runs, bundle):
    for (which, option), r in recovery_runs.items():
        d = parents[which]
        pcfg = load_record(d)["config"]
        assert r["status"] == "completed" and r["parent_config"] == pcfg
        s = r["adaptation"]
        assert s["option"] == option and s["n_a"] == 50 and s["windows"]["last_target_end"] == SPLITS["val"].end
        assert s["n_updated"] == ad.n_updated(ad.build_adapted(pcfg, option))
        key = ad.eval_key(pcfg, option, 50)
        assert list(r["evaluations"]) == [key] and r["evaluations"][key]["dataset"] == "ETTh2"
        assert r["checkpoint"]["criterion"] == s["criterion"]
        # the saved checkpoint, reloaded from the parent config and option alone, reproduces the predictions
        run_dir = derived_dir(d, f"recovery_{option}_n50")
        m = ad.build_adapted(pcfg, option).to(DEVICE)
        load_checkpoint(run_dir / CHECKPOINT_FILE, m)
        ps = PreparedSplit(bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], L, H, DEVICE)
        res = ps.evaluate(m)
        with np.load(run_dir / r["evaluations"][key]["predictions_file"]) as f:
            assert np.array_equal(f["pred_z"], res.pred_z)
        assert (m.alpha, m.gain) == (s["alpha_used"], s["gain_used"])
        if option == "alpha":
            assert m.alpha == s["alpha"]
        if option == "gain":
            assert m.gain == s["gain"] and m.alpha == 1.0


def test_recovery_run_is_deterministic_and_resumable(tmp_path, parents, recovery_runs, bundle):
    d = parents["masked4"]
    for option in ("scores", "gain"):
        cfg = recovery_cfg(d, option, 50, steps=40)
        first = recovery_runs[("masked4", option)]
        calls = []
        again = derived_run(derived_dir(d, f"recovery_{option}_n50"), d, cfg, lambda ctx: calls.append(1), bundle,
                            DEVICE)  # fmt: skip
        assert calls == [] and again["finished_at"] == first["finished_at"]  # resume skips
        other = derived_run(tmp_path / option, d, cfg, ad.run_recovery, bundle, DEVICE)
        assert other["checkpoint"]["sha256"] == first["checkpoint"]["sha256"]  # bit-identical weights
        assert other["evaluations"] == first["evaluations"] or all(
            other["evaluations"][k]["metrics"] == first["evaluations"][k]["metrics"] for k in first["evaluations"])
        assert other["adaptation"] == first["adaptation"]


def test_recovery_refuses_changed_parent(tmp_path, parents, bundle):
    parent = tmp_path / "p"
    shutil.copytree(parents["dense"], parent, ignore=shutil.ignore_patterns("derived"))
    cfg = recovery_cfg(parent, "gain", 50)
    out = derived_dir(parent, "recovery_gain_n50")
    rec = derived_run(out, parent, cfg, ad.run_recovery, bundle, DEVICE)
    ckpt = parent / CHECKPOINT_FILE
    good = ckpt.read_bytes()
    ckpt.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ParentError):  # on resume
        derived_run(out, parent, cfg, ad.run_recovery, bundle, DEVICE)
    with pytest.raises(ParentError):  # fresh
        derived_run(tmp_path / "fresh", parent, cfg, ad.run_recovery, bundle, DEVICE)
    ckpt.write_bytes(good)
    assert derived_run(out, parent, cfg, ad.run_recovery, bundle, DEVICE)["finished_at"] == rec["finished_at"]
    # a missing adapted checkpoint makes the completed run refuse to be reused
    (out / CHECKPOINT_FILE).unlink()
    with pytest.raises(RunExistsError):
        derived_run(out, parent, cfg, ad.run_recovery, bundle, DEVICE)
    # a retrained parent no longer matches the stored derived config
    train_run(parent, {**load_record(parent)["config"], "train": {**parent_config()["train"], "lr": 3e-3}}, bundle,
              DEVICE, overwrite=True)  # fmt: skip
    with pytest.raises(RunExistsError):
        derived_run(out, parent, recovery_cfg(parent, "gain", 50), ad.run_recovery, bundle, DEVICE)


def test_reload_mismatch_is_refused(tmp_path, parents, bundle, monkeypatch):
    d = parents["masked4"]
    cfg = recovery_cfg(d, "scores", 50, steps=20)
    real = ad.build_adapted

    def broken(pcfg, option):  # a reload that does not reproduce the adapted model
        m = real(pcfg, option)
        m.register_load_state_dict_post_hook(lambda mod, _k: setattr(mod, "_gain", 1.5))
        return m

    monkeypatch.setattr(ad, "build_adapted", broken)
    with pytest.raises(RuntimeError, match="reloaded"):
        derived_run(tmp_path / "x", d, cfg, ad.run_recovery, bundle, DEVICE)


def test_recovery_config_rules(parents):
    d = parents["dense"]
    pcfg = load_record(d)["config"]
    ref = parent_reference(d)
    with pytest.raises(ValueError):
        ad.recovery_config(ref, pcfg, "scores_and_more", 50, 1e-3, "x")
    with pytest.raises(ValueError):
        ad.recovery_config(ref, pcfg, "all", 100, 1e-3, "x")  # N_a not in D27
    with pytest.raises(ValueError):
        ad.recovery_config(ref, pcfg, "all", 50, None, None)  # gradient options need an lr
    with pytest.raises(ValueError):
        ad.recovery_config(ref, pcfg, "alpha", 50, 1e-3, "x")  # one-parameter options take none
    c = ad.recovery_config(ref, pcfg, "all", 1000, 3e-4, "x")
    assert (c["setting"], c["source"], c["target"]) == ("main", "ETTh1", "ETTh2")
    assert c["gradient"]["max_steps"] == 500 and c["gradient"]["check_every"] == 10 and c["gradient"]["patience"] == 5
    c2 = ad.recovery_config(parent_reference(parents["dense_h2"]), load_record(parents["dense_h2"])["config"],
                            "gain", 50, None, None)  # fmt: skip
    assert (c2["setting"], c2["target"]) == ("reverse", "ETTh1")


# ---------------------------------------------------------------- an official final (read only / copied)

OFFICIAL = RUNS_DIR / "cap100" / "phase5" / "masked4_C128_k50_ETTh1_seed0"


@pytest.mark.skipif(not (OFFICIAL / CHECKPOINT_FILE).exists(), reason="official final not present")
def test_official_final_unadapted_forms_and_smoke(tmp_path, bundle):
    """On the headline condition (4) final: every option's starting model equals the final's own ETTh2-test
    evaluation exactly (N_a = 0), and one gain adaptation runs end to end on a copy outside runs/."""
    m, rec = reloaded(OFFICIAL)
    ps = PreparedSplit(bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], L, H, DEVICE)
    for option in ad.OPTIONS:
        base = ad.densified(m) if option in ("last", "all") else copy.deepcopy(m)
        check_against_parent(OFFICIAL, rec, ps.evaluate(ad.Adapted(base, option), 1.0))
    parent = tmp_path / OFFICIAL.name
    shutil.copytree(OFFICIAL, parent, ignore=shutil.ignore_patterns("derived"))
    cfg = ad.recovery_config(parent_reference(parent), rec["config"], "gain", 50, None, None)
    r = derived_run(derived_dir(parent, "recovery_gain_n50"), parent, cfg,
                    lambda ctx: ad.run_recovery(ctx, prepared=ps), bundle, DEVICE)  # fmt: skip
    assert r["status"] == "completed" and np.isfinite(r["adaptation"]["gain"])


def test_recovery_run_ignores_target_test_values(tmp_path, parents, bundle):
    """End to end through derived_run: perturbing target-test values changes the scores, not the adaptation."""
    from weight_agnostic.data.bundle import ETTBundle

    d = parents["masked4"]
    pert = ETTBundle(series={**bundle.series, "ETTh2": _perturbed_test(bundle["ETTh2"], np.random.default_rng(1))},
                     norms=bundle.norms)  # fmt: skip
    for option in ("alpha", "scores"):
        cfg = recovery_cfg(d, option, 200, steps=30)
        a = derived_run(tmp_path / f"a_{option}", d, cfg, ad.run_recovery, bundle, DEVICE)
        b = derived_run(tmp_path / f"b_{option}", d, cfg, ad.run_recovery, pert, DEVICE)
        assert a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"] and a["adaptation"] == b["adaptation"]
        (ka,) = a["evaluations"]
        assert a["evaluations"][ka]["metrics"] != b["evaluations"][ka]["metrics"]  # the perturbation reached test
