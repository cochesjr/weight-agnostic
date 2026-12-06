"""Phase 5 gate: alpha evaluation modes (D23) and derived runs, on small trained parents."""

import copy
import dataclasses

import numpy as np
import pytest
import torch

from weight_agnostic import alpha_modes as am
from weight_agnostic.data.ett import ETTSeries
from weight_agnostic.data.splits import SPLITS
from weight_agnostic.evaluate import PreparedSplit, evaluate
from weight_agnostic.models.registry import build_model
from weight_agnostic.models.tcn import ALPHA_SET, TCN, kaiming_std, tcn_param_count
from weight_agnostic.provenance import (
    CHECKPOINT_FILE,
    RunExistsError,
    configure_determinism,
    load_checkpoint,
    load_record,
    seed_everything,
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


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


def parent_config(model="tcn", kwargs=None, train_dataset="ETTh1", seed=0, condition=1):
    return {"phase": 5, "experiment": "test", "label": f"test_{model}", "condition": condition, "model": model,
            "model_kwargs": kwargs or {"width": 4}, "revin": True, "train_dataset": train_dataset, "L": L, "H": H,
            "seed": seed, "train": {"lr": 1e-3, "batch_size": 256, "max_epochs": 1, "patience": 3,
                                    "train_alphas": [1.0], "val_alphas": [1.0]},
            "eval": SWEEP_EVAL}  # fmt: skip


MASKED = {"width": 4, "k": 0.5, "weights": "signed_constant"}


@pytest.fixture(scope="module")
def parents(tmp_path_factory, bundle):
    root = tmp_path_factory.mktemp("parents")
    out = {}
    c4 = parent_config("masked_tcn", MASKED, condition=4)
    c4["train"] = {**c4["train"], "train_alphas": list(ALPHA_SET), "val_alphas": list(ALPHA_SET)}
    c2 = parent_config("masked_tcn", {**MASKED, "weights": "kaiming"}, condition=2, seed=1)
    for name, cfg in {"dense": parent_config(), "masked": parent_config("masked_tcn", MASKED, condition=3),
                      "masked4": c4, "masked2": c2,
                      "dense_h2": parent_config(train_dataset="ETTh2", seed=1)}.items():  # fmt: skip
        train_run(root / name, cfg, bundle, DEVICE)
        out[name] = root / name
    return out


@pytest.fixture(scope="module")
def derived(parents, bundle):
    out = {}
    for name, d in parents.items():
        cfg = am.alpha_mode_config(parent_reference(d))
        out[name] = derived_run(derived_dir(d, am.KIND), d, cfg, am.run_alpha_modes, bundle, DEVICE)
    return out


def reloaded(parent_dir):
    rec = load_record(parent_dir)
    m = _model_from_config(rec["config"]).to(DEVICE)
    load_checkpoint(parent_dir / CHECKPOINT_FILE, m)
    return m.eval(), rec


def prepared_splits(bundle, src="ETTh1"):
    return {role: PreparedSplit(bundle[ds], split, bundle.norms[src], bundle.norms[ds], L, H, DEVICE)
            for role, (ds, split) in am.splits_of({"train_dataset": src}).items()}  # fmt: skip


# ---------------------------------------------------------------- the shared evaluation path


def test_prepared_split_equals_evaluate(bundle, parents):
    m, _ = reloaded(parents["masked"])
    ps = PreparedSplit(bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], L, H, DEVICE)
    for alpha in (1.0, 0.7, 2.3):
        a = evaluate(m, bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], DEVICE, alpha=alpha)
        b = ps.evaluate(m, alpha)
        assert a.metrics == b.metrics
        for f in ("pred_raw", "pred_z", "target_z", "target_raw", "flat_input"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), f


def test_grid_and_splits():
    assert len(am.ALPHA_GRID) == 29 and am.ALPHA_GRID[0] == 0.2 and am.ALPHA_GRID[-1] == 3.0
    assert set(ALPHA_SET) <= set(am.ALPHA_GRID) and 1.0 in am.ALPHA_GRID
    assert am.splits_of({"train_dataset": "ETTh1"}) == {"source_val": ("ETTh1", "val"),
                                                         "source_test": ("ETTh1", "test"),
                                                         "target_test": ("ETTh2", "test")}  # fmt: skip
    assert am.splits_of({"train_dataset": "ETTh2"})["target_test"] == ("ETTh1", "test")


# ---------------------------------------------------------------- (a)


def test_a_draws_in_range_reproducible_and_seed_only(derived):
    for seed in range(5):
        d = am.alpha_draws(seed)
        assert len(d) == 10 and all(0.5 <= a <= 2.0 for a in d)
        assert d == am.alpha_draws(seed)
    assert am.alpha_draws(0) != am.alpha_draws(1)
    # identical across models at a seed: the dense and masked parents are both seed 0
    assert derived["dense"]["alpha_modes"]["a_alphas"] == derived["masked"]["alpha_modes"]["a_alphas"]
    assert derived["dense"]["alpha_modes"]["a_alphas"] == list(am.alpha_draws(0))
    assert derived["dense_h2"]["alpha_modes"]["a_alphas"] == list(am.alpha_draws(1))


def test_a_mean_and_worst(derived):
    for rec in derived.values():
        for role in am.TEST_ROLES:
            a = rec["alpha_modes"]["roles"][role]["a"]
            mses = [x["mse"] for x in a["draws"]]
            assert len(mses) == 10
            assert a["mean"]["all"]["mse"] == pytest.approx(np.mean(mses), rel=1e-12)
            assert a["worst"]["metrics"]["all"]["mse"] == max(mses)
            assert a["worst"]["alpha"] == rec["alpha_modes"]["a_alphas"][int(np.argmax(mses))]


# ---------------------------------------------------------------- (b)


def test_alpha_star_rule():
    assert am.choose_alpha_star({0.5: 2.0, 1.0: 1.0, 1.5: 3.0}) == 1.0
    assert am.choose_alpha_star({0.8: 1.0, 1.0: 2.0, 1.2: 1.0}) == 0.8  # tie at equal distance: the smaller
    assert am.choose_alpha_star({0.7: 1.0, 1.2: 1.0, 2.0: 5.0}) == 1.2  # tie: the one closer to 1
    # equal distances in exact tenths, though |1.4 - 1| < |0.6 - 1| in floats
    for lo, hi in ((0.6, 1.4), (0.9, 1.1), (0.7, 1.3), (0.2, 1.8), (0.5, 1.5)):
        curve = {a: 5.0 for a in am.ALPHA_GRID}
        curve[lo] = curve[hi] = 1.0
        assert am.choose_alpha_star(curve) == lo
    with pytest.raises(FloatingPointError):
        am.choose_alpha_star({1.0: float("nan"), 2.0: 1.0})


def _perturbed_test(series: ETTSeries, rng) -> ETTSeries:
    v = series.values.copy()
    t = SPLITS["test"]
    v[t.start : t.end] += rng.normal(0, 3.0, size=v[t.start : t.end].shape)
    v.setflags(write=False)
    return dataclasses.replace(series, values=v)


def test_alpha_star_ignores_test_values(bundle, parents):
    m, _ = reloaded(parents["masked"])
    base = am.compute_alpha_modes(m, prepared_splits(bundle), seed=0)
    rng = np.random.default_rng(0)
    pert = {n: _perturbed_test(bundle[n], rng) for n in ("ETTh1", "ETTh2")}
    ps = {role: PreparedSplit(pert[ds], split, bundle.norms["ETTh1"], bundle.norms[ds], L, H, DEVICE)
          for role, (ds, split) in am.splits_of({"train_dataset": "ETTh1"}).items()}  # fmt: skip
    other = am.compute_alpha_modes(m, ps, seed=0)
    assert other["alpha_star"] == base["alpha_star"]
    val = lambda r: {a: x.metrics for a, x in r["curve"]["source_val"].items()}
    assert val(other) == val(base)
    for role in am.TEST_ROLES:  # the perturbation did reach the test splits
        assert other["curve"][role][1.0].metrics["all"]["mse"] != base["curve"][role][1.0].metrics["all"]["mse"]


def test_alpha_star_is_val_argmin(derived):
    for rec in derived.values():
        s = rec["alpha_modes"]
        curve = {float(a): v["mse"] for a, v in s["roles"]["source_val"]["curve"].items()}
        assert len(curve) == 29
        assert s["alpha_star"] == am.choose_alpha_star(curve)
        for role in am.ROLES:
            ev = next(v for v in rec["evaluations"].values() if v["mode"] == "b" and v["role"] == role)
            assert ev["alpha"] == s["alpha_star"]
            assert ev["metrics"]["all"]["mse"] == s["roles"][role]["curve"][f"{s['alpha_star']:g}"]["mse"]


# ---------------------------------------------------------------- (c), (d)


def _models(seed=0, width=8):
    seed_everything(seed)
    dense = build_model("tcn", L, H, True, {"width": width}).to(DEVICE)
    seed_everything(seed)
    masked = build_model("masked_tcn", L, H, True, {"width": width, "k": 0.5, "weights": "kaiming"}).to(DEVICE)
    return dense, masked


def test_weight_draws_shared_across_models_of_a_width():
    dense, masked = _models()
    for fn in (am.magnitude_draws, am.sign_draws):
        a, b = fn(dense, 3), fn(masked, 3)
        assert len(a) == 5
        for da, db in zip(a, b):
            assert all(np.array_equal(x, y) for x, y in zip(da, db))
        c = fn(dense, 4)
        assert not np.array_equal(a[0][1], c[0][1])
        assert not np.array_equal(a[0][1], a[1][1])  # draws differ from each other


@pytest.mark.parametrize("which", ["dense", "masked"])
def test_c_keeps_masks_and_signs_magnitudes_in_range(which):
    m = dict(zip(("dense", "masked"), _models()))[which]
    orig = copy.deepcopy(m)
    core = am.tcn_core(m)
    for draw in am.magnitude_draws(m, 0):
        p = am.perturbed(m, "c", draw)
        pc = am.tcn_core(p)
        for w0, w1, u in zip(core.weights(), pc.weights(), draw):
            s = kaiming_std(w0)
            assert torch.equal(torch.where(w0 >= 0, 1.0, -1.0), torch.where(w1 >= 0, 1.0, -1.0))
            r = (w1.detach().double().abs() / s).cpu().numpy()
            assert r.min() >= 0.5 * (1 - 1e-6) and r.max() <= 2.0 * (1 + 1e-6)
            assert np.allclose(r, u, rtol=1e-6, atol=0)
        if which == "masked":
            assert all(torch.equal(a, b) for a, b in zip(core.masks(), pc.masks()))
            assert all(torch.equal(a, b) for a, b in zip(core.scores, pc.scores))
    # the original model is untouched
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), orig.state_dict().values()))


@pytest.mark.parametrize("which", ["dense", "masked"])
def test_d_keeps_masks_and_magnitudes(which):
    m = dict(zip(("dense", "masked"), _models()))[which]
    core = am.tcn_core(m)
    for draw in am.sign_draws(m, 0):
        p = am.perturbed(m, "d", draw)
        pc = am.tcn_core(p)
        flips = 0
        for w0, w1, r in zip(core.weights(), pc.weights(), draw):
            assert torch.equal(w0.abs(), w1.abs())
            assert set(np.unique(r)) <= {-1.0, 1.0}
            flips += int((torch.sign(w0) != torch.sign(w1)).sum())
        assert flips > 0
        if which == "masked":
            assert all(torch.equal(a, b) for a, b in zip(core.masks(), pc.masks()))


def test_c_d_are_evaluated_at_alpha_1_with_masks(bundle, parents):
    """A (c) draw's forecast equals the perturbed model's evaluate() at alpha = 1, and differs from nominal."""
    m, _ = reloaded(parents["masked"])
    ps = prepared_splits(bundle)["target_test"]
    draw = am.magnitude_draws(m, 0)[0]
    p = am.perturbed(m, "c", draw)
    a = evaluate(p, bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh2"], DEVICE)
    assert a.metrics == ps.evaluate(p).metrics
    assert a.metrics != ps.evaluate(m).metrics


# ---------------------------------------------------------------- (e)


def test_e_is_mean_of_four_forecasts(bundle, parents):
    m, rec = reloaded(parents["dense"])
    res = am.compute_alpha_modes(m, prepared_splits(bundle), seed=0)
    for role, (ds, split) in am.splits_of(rec["config"]).items():
        sep = [evaluate(m, bundle[ds], split, bundle.norms["ETTh1"], bundle.norms[ds], DEVICE, alpha=a) for a in ALPHA_SET]
        mean_raw = np.mean(np.stack([r.pred_raw for r in sep]), axis=0)
        assert np.allclose(res["e"][role].pred_raw, mean_raw, rtol=1e-12, atol=1e-12)
        src = [PreparedSplit(bundle[ds], split, bundle.norms["ETTh1"], bundle.norms[ds], L, H, DEVICE).forecast(m, a)
               for a in ALPHA_SET]  # fmt: skip
        exact = (src[0] + src[1] + src[2] + src[3]) / 4
        assert np.allclose(am.ensemble_forecast(dict(zip(ALPHA_SET, src))), exact, rtol=1e-15, atol=1e-15)


# ---------------------------------------------------------------- nominal = parent, derived runs


def test_alpha1_equals_parent_train_run_evaluation(parents, derived):
    for name, rec in derived.items():
        parent = load_record(parents[name])
        src = parent["config"]["train_dataset"]
        for role, (ds, split) in am.splits_of(parent["config"]).items():
            pkey = f"{ds}_{split}_H{H}_from-{src}_alpha1"
            ev = rec["evaluations"][pkey]
            assert ev["metrics"] == parent["evaluations"][pkey]["metrics"]
            assert rec["alpha_modes"]["roles"][role]["curve"]["1"]["mse"] == parent["evaluations"][pkey]["metrics"]["all"]["mse"]
            assert (parents[name] / "derived" / "alpha_modes" / ev["parent_predictions_file"]).exists()


def test_derived_record_and_provenance(parents, derived):
    for name, rec in derived.items():
        assert rec["status"] == "completed"
        assert rec["config"]["parent"]["checkpoint_sha256"] == load_record(parents[name])["checkpoint"]["sha256"]
        assert rec["parent_config"] == load_record(parents[name])["config"]
        assert rec["seed"] == rec["parent_config"]["seed"]
        assert rec["git"]["commit"] and rec["data"]["files"]
        modes = {v["mode"] for v in rec["evaluations"].values()}
        assert modes == {"nominal", "b", "e"}
        assert len(rec["evaluations"]) == 9


def test_derived_resume_skips(parents, derived, bundle):
    d = parents["dense"]
    calls = []
    rec = derived_run(derived_dir(d, am.KIND), d, am.alpha_mode_config(parent_reference(d)),
                      lambda ctx: calls.append(1), bundle, DEVICE)  # fmt: skip
    assert calls == [] and rec["finished_at"] == derived["dense"]["finished_at"]


def test_derived_refuses_changed_or_missing_parent(tmp_path, bundle):
    parent = tmp_path / "p"
    train_run(parent, parent_config(seed=2), bundle, DEVICE)
    cfg = am.alpha_mode_config(parent_reference(parent))
    out = derived_dir(parent, "noop")
    noop = lambda ctx: ctx.recorder.set_summary("x", 1)
    rec = derived_run(out, parent, cfg, noop, bundle, DEVICE)
    assert rec["status"] == "completed"
    # a config naming another checkpoint refuses
    bad = copy.deepcopy(cfg)
    bad["parent"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ParentError):
        derived_run(out, parent, bad, noop, bundle, DEVICE)
    # a changed parent checkpoint refuses, also for the already-completed derived run
    ckpt = parent / CHECKPOINT_FILE
    good = ckpt.read_bytes()
    ckpt.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ParentError):
        derived_run(out, parent, cfg, noop, bundle, DEVICE)
    # a missing parent checkpoint refuses
    ckpt.unlink()
    with pytest.raises(ParentError):
        derived_run(out, parent, cfg, noop, bundle, DEVICE)
    ckpt.write_bytes(good)
    assert derived_run(out, parent, cfg, noop, bundle, DEVICE)["finished_at"] == rec["finished_at"]
    # a retrained parent (new checkpoint, new record) no longer matches the stored derived config
    train_run(parent, {**parent_config(seed=2), "train": {**parent_config()["train"], "lr": 3e-3}}, bundle, DEVICE,
              overwrite=True)  # fmt: skip
    with pytest.raises(RunExistsError):
        derived_run(out, parent, am.alpha_mode_config(parent_reference(parent)), noop, bundle, DEVICE)
    # an incomplete parent refuses
    with pytest.raises(ParentError):
        parent_reference(tmp_path / "nothing")


def test_tiny_widths_match_d10():
    for c, n in {1: 2_319, 2: 4_658, 4: 9_396, 8: 19_112, 16: 39_504, 32: 84_128}.items():
        m = TCN(L, H, width=c)
        assert sum(p.numel() for p in m.parameters()) == tcn_param_count(c, L, H) == n
        assert all("bias" not in name for name, _ in m.named_parameters())


def test_alpha_modes_cover_d23_splits_and_files(parents, derived):
    for name, rec in derived.items():
        roles = rec["alpha_modes"]["roles"]
        assert set(roles) == set(am.ROLES)
        assert not {"a", "c", "d"} & set(roles["source_val"])  # val: the curve only (29 forecasts)
        for role in am.TEST_ROLES:
            assert len(roles[role]["a"]["draws"]) == 10
            assert len(roles[role]["c"]["draws"]) == len(roles[role]["d"]["draws"]) == 5
        run_dir = parents[name] / "derived" / am.KIND
        for ev in rec["evaluations"].values():
            if ev["mode"] == "nominal" or (ev["mode"] == "b" and rec["alpha_modes"]["alpha_star"] == 1.0):
                assert "predictions_file" not in ev and (run_dir / ev["parent_predictions_file"]).exists()
            else:
                assert (run_dir / ev["predictions_file"]).exists()
        assert rec["config"]["version"] == am.VERSION


def test_condition4_and_condition2_parents(derived):
    for name in ("masked4", "masked2"):
        assert derived[name]["status"] == "completed"
        assert derived[name]["parent_config"]["condition"] == int(name[-1])


def test_check_against_parent_refuses_differences(tmp_path, bundle, parents):
    import json
    import shutil

    m, rec = reloaded(parents["dense"])
    r = prepared_splits(bundle)["target_test"].evaluate(m)
    am.check_against_parent(parents["dense"], rec, r)
    bad = json.loads(json.dumps(rec))
    key = "ETTh2_test_H24_from-ETTh1_alpha1"
    bad["evaluations"][key]["metrics"]["all"]["mse"] += 1e-12
    with pytest.raises(RuntimeError, match="metrics"):
        am.check_against_parent(parents["dense"], bad, r)
    copy_dir = tmp_path / "p"
    shutil.copytree(parents["dense"], copy_dir, ignore=shutil.ignore_patterns("derived"))
    f = copy_dir / rec["evaluations"][key]["predictions_file"]
    with np.load(f) as z:
        arrays = dict(z)
    arrays["pred_z"][0, 0] += 1e-9
    np.savez_compressed(f, **arrays)
    with pytest.raises(RuntimeError, match="predictions"):
        am.check_against_parent(copy_dir, rec, r)
    with pytest.raises(ValueError):
        am.check_against_parent(parents["dense"], rec, prepared_splits(bundle)["target_test"].evaluate(m, 1.5))


def test_add_evaluation_extra_cannot_override(tmp_path, bundle, parents):
    from weight_agnostic.provenance import RunRecorder

    m, _ = reloaded(parents["dense"])
    r = prepared_splits(bundle)["source_val"].evaluate(m)
    with RunRecorder(tmp_path / "x", {"a": 1}, bundle.provenance()) as rec:
        with pytest.raises(ValueError):
            rec.add_evaluation(r, save_predictions=False, key="k", extra={"metrics": {}})
        rec.add_evaluation(r, save_predictions=False, key="k", extra={"mode": "nominal"})


def test_current_derived_detects_stale_records(tmp_path, bundle):
    from weight_agnostic.runner import current_derived

    parent = tmp_path / "p"
    train_run(parent, parent_config(seed=3), bundle, DEVICE)
    out = derived_dir(parent, "noop")
    derived_run(out, parent, am.alpha_mode_config(parent_reference(parent)), lambda ctx: None, bundle, DEVICE)
    assert current_derived(out, parent) is not None
    train_run(parent, {**parent_config(seed=3), "train": {**parent_config()["train"], "lr": 3e-3}}, bundle, DEVICE,
              overwrite=True)  # fmt: skip
    assert current_derived(out, parent) is None  # still "completed" on disk, but stale


def _sweep_module(path, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_choose_match_rule():
    from weight_agnostic.paths import REPO_ROOT

    sweep = _sweep_module(REPO_ROOT / "scripts" / "run_tcn_sweep.py", "sweep_now")
    sel = {1: 0.50, 2: 0.46, 4: 0.44, 8: 0.42, 16: 0.41, 32: 0.40}
    assert sweep.choose_match(0.437, 0.398, sel) == 4
    assert sweep.choose_match(0.423, 0.398, sel) == 8
    assert sweep.choose_match(0.9, 0.398, sel) == 1
    assert sweep.choose_match(0.399, 0.398, sel) == 32
    assert sweep.choose_match(0.5, 0.5, sel) is None  # v* equal to the dense C = 64 mean: no matched model
    assert sweep.choose_match(0.39, 0.398, sel) is None
    t = {1: 0.25, 2: 0.75}  # exactly representable: a true tie goes to the smaller width
    assert sweep.choose_match(0.5, 0.1, t) == 1
