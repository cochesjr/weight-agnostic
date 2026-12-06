"""Phase 3 gate: the dense TCN (D9-D11), GRU, and ESN (D12, D13), and their training paths."""

import math

import numpy as np
import pytest
import torch

from weight_agnostic.data.windows import gather, make_windows
from weight_agnostic.models.esn import ESN, max_abs_eigenvalue
from weight_agnostic.models.gru import GRUForecaster
from weight_agnostic.models.registry import MODELS, REVIN_EPS, TCN_FAMILY, build_model
from weight_agnostic.models.revin import RevIN
from weight_agnostic.models.tcn import TCN, kaiming_std, tcn_param_count
from weight_agnostic.provenance import CHECKPOINT_FILE, configure_determinism, load_record, seed_everything
from weight_agnostic.runner import (
    apply_selection,
    esn_grid_configs,
    eval_run,
    missing_artifacts,
    select_esn,
    train_run,
)
from weight_agnostic.train import (
    RidgeConfig,
    TrainConfig,
    WindowData,
    fit,
    fit_ridge,
    ridge_system,
    solve_readout,
    val_mse,
    window_data,
)

L, H = 96, 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
D10_PARAMS = {64: 188_736, 128: 459_392, 256: 1_246_464}


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


@pytest.fixture(scope="module")
def z_windows(bundle):
    """Real ETTh1 train windows in source-z units (float64), spread over the split."""
    idx = make_windows("ETTh1", "train", L, H)
    idx = idx.subset(np.arange(len(idx)) % 211 == 0)
    x_raw, _ = gather(bundle["ETTh1"].values, idx)
    return torch.as_tensor(bundle.norms["ETTh1"].to_z(x_raw, idx.var))


@pytest.fixture(scope="module")
def one_batch(bundle):
    """32 ETTh1 train windows spread across the split, on the training device."""
    full = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", L, H, DEVICE)
    sel = torch.arange(0, len(full), len(full) // 32, device=DEVICE)[:32]
    return WindowData(full.index.subset(sel.cpu().numpy()), full.x[sel], full.y[sel], full.y64[sel])


# ---------------------------------------------------------------- TCN (D9-D11)


@pytest.mark.parametrize("C", sorted(D10_PARAMS))
def test_tcn_bias_free_and_d10_parameter_count(C):
    m = TCN(L, H, width=C)
    assert m.describe()["n_params"] == D10_PARAMS[C] == tcn_param_count(C, L, H)
    assert 5 * C + 10 * C**2 + 2304 * C == D10_PARAMS[C]
    shapes = {n: tuple(p.shape) for n, p in m.named_parameters()}
    assert shapes == {"convs.0": (C, 1, 5), "convs.1": (C, C, 5), "convs.2": (C, C, 5), "out": (H, C * L)}
    assert not any("bias" in n for n, _ in m.named_parameters())
    assert not list(m.buffers())  # no normalization statistics either
    # RevIN adds no parameters (D6).
    assert sum(p.numel() for p in build_model("tcn", L, H, True, {"width": C}).parameters()) == D10_PARAMS[C]


def test_tcn_matches_reference_layers(z_windows):
    """Same output as nn.Conv1d(padding='same', dilation=d, bias=False) layers + a bias-free nn.Linear."""
    torch.manual_seed(0)
    m = TCN(L, H, width=16).double()
    ref = []
    for w, d in zip(m.convs, (1, 2, 4)):
        conv = torch.nn.Conv1d(w.shape[1], w.shape[0], 5, padding="same", dilation=d, bias=False).double()
        conv.weight.data.copy_(w.data)
        ref += [conv, torch.nn.Tanh()]
    head = torch.nn.Linear(16 * L, H, bias=False).double()
    head.weight.data.copy_(m.out.data)
    ref = torch.nn.Sequential(*ref, torch.nn.Flatten(), head)
    with torch.no_grad():
        torch.testing.assert_close(m(z_windows), ref(z_windows.unsqueeze(1)), rtol=1e-12, atol=1e-12)


def test_tcn_receptive_field_is_29_steps():
    """Dilations 1, 2, 4 with kernel 5: a feature at time s sees inputs s-14 .. s+14."""
    torch.manual_seed(0)
    m = TCN(L, H, width=8).double()
    x = torch.randn(1, L, dtype=torch.float64)
    t = 48
    x2 = x.clone()
    x2[0, t] += 1.0
    with torch.no_grad():
        changed = (m.feature_map(x2) - m.feature_map(x)).abs().amax(dim=(0, 1)) > 0
    assert changed.nonzero().flatten().tolist() == list(range(t - 14, t + 15))


def test_tcn_init_is_kaiming_normal():
    torch.manual_seed(0)
    m = TCN(L, H, width=256)
    for w, fan_in in zip(m.weights(), (5, 5 * 256, 5 * 256, 256 * L)):
        assert kaiming_std(w) == pytest.approx(math.sqrt(2 / fan_in))
        assert w.std().item() == pytest.approx(kaiming_std(w), rel=0.03)
        assert abs(w.mean().item()) < 4 * kaiming_std(w) / math.sqrt(w.numel())  # 4 standard errors


@pytest.mark.parametrize("revin", [False, True])
def test_tcn_odd_symmetry(z_windows, revin):
    """Negating every weight leaves the output unchanged (proposal §3)."""
    torch.manual_seed(0)
    m = build_model("tcn", L, H, revin, {"width": 32}).double()
    neg = build_model("tcn", L, H, revin, {"width": 32}).double()
    neg.load_state_dict({k: -v for k, v in m.state_dict().items()})
    with torch.no_grad():
        y, y_neg = m(z_windows), neg(z_windows)
        assert (y - y_neg).abs().max() < 1e-12
        # Negating only the output layer does change it (the property is not vacuous).
        part = build_model("tcn", L, H, revin, {"width": 32}).double()
        part.load_state_dict({k: (-v if k.endswith("out") else v) for k, v in m.state_dict().items()})
        y_part = part(z_windows)
    if revin:  # RevIN(-f)(x) = mean - std * f(z), so compare in the normalized space
        z, (mean, std) = m.normalize(z_windows)
        torch.testing.assert_close((y_part - mean) / std, -(y - mean) / std, rtol=1e-10, atol=1e-10)
    else:
        torch.testing.assert_close(y_part, -y, rtol=1e-12, atol=1e-12)


def test_tcn_alpha_scales_every_weight(z_windows):
    torch.manual_seed(0)
    m = TCN(L, H, width=16).double()
    scaled = TCN(L, H, width=16).double()
    for a in (0.5, 1.5, 2.0):
        scaled.load_state_dict({k: a * v for k, v in m.state_dict().items()})
        with torch.no_grad():
            torch.testing.assert_close(m(z_windows, alpha=a), scaled(z_windows), rtol=1e-12, atol=1e-12)
            assert (m(z_windows, alpha=a) - m(z_windows)).abs().max() > 1e-3  # alpha is not ignored
    with torch.no_grad():
        assert torch.equal(m(z_windows, alpha=1.0), m(z_windows))
    r = RevIN(TCN(L, H, width=16))
    assert r.supports_alpha
    r(torch.randn(3, L), alpha=2.0)


# ---------------------------------------------------------------- alpha policy (D11)


@pytest.mark.parametrize("name", [n for n in MODELS if n not in TCN_FAMILY])
@pytest.mark.parametrize("revin", [False, True])
def test_non_tcn_models_reject_alpha(name, revin):
    m = build_model(name, L, H, revin)
    assert not m.supports_alpha
    with pytest.raises(ValueError, match="alpha"):
        m(torch.randn(2, L), alpha=0.5)
    m(torch.randn(2, L), alpha=1.0)


# ---------------------------------------------------------------- GRU


def test_gru_uses_last_hidden_state(z_windows):
    torch.manual_seed(0)
    m = GRUForecaster(L, H).double()
    with torch.no_grad():
        out, _ = m.gru(z_windows.unsqueeze(-1))
        torch.testing.assert_close(m(z_windows), m.head(out[:, -1]), rtol=1e-12, atol=1e-12)
    assert m.gru.hidden_size == 128 and m.gru.num_layers == 1 and m.gru.input_size == 1


# ---------------------------------------------------------------- ESN (D13)


def test_esn_reservoir():
    seed_everything(0)
    m = ESN(L, H, spectral_radius=0.9, input_scaling=0.5)
    assert max_abs_eigenvalue(m.w_res) == pytest.approx(0.9, rel=1e-5)
    assert m.w_in.abs().max() <= 0.5 and m.w_in.shape == (500, 2)
    # Only the readout counts as a parameter, and it is not gradient-trained.
    assert [n for n, _ in m.named_parameters()] == ["readout"] and not m.readout.requires_grad
    assert m.describe()["n_params"] == 501 * H
    # The reservoir is drawn from the global RNG, so the run seed fixes it (D13).
    seed_everything(0)
    same = ESN(L, H, spectral_radius=0.9, input_scaling=0.5)
    seed_everything(1)
    other = ESN(L, H, spectral_radius=0.9, input_scaling=0.5)
    assert torch.equal(m.w_res, same.w_res) and torch.equal(m.w_in, same.w_in)
    assert not torch.equal(m.w_res, other.w_res)


def test_esn_features_match_reference_recurrence(z_windows):
    seed_everything(0)
    m = ESN(L, H, units=50, spectral_radius=1.2, leak=0.3, input_scaling=1.0).double()
    x = z_windows[:5].numpy()
    W, Win = m.w_res.numpy(), m.w_in.numpy()
    s = np.zeros((5, 50))
    for t in range(L):  # state reset per window, leaky tanh with input bias
        s = 0.7 * s + 0.3 * np.tanh(x[:, t : t + 1] * Win[:, 0] + Win[:, 1] + s @ W.T)
    with torch.no_grad():
        got = m.features(z_windows[:5]).numpy()
    np.testing.assert_allclose(got[:, :50], s, rtol=1e-10, atol=1e-12)
    assert (got[:, 50] == 1).all()


@pytest.mark.parametrize("revin", [True, False])
@pytest.mark.parametrize("ridge", [1e-6, 1e-3])
def test_ridge_readout_minimizes_d14_loss(bundle, revin, ridge):
    """The closed-form readout is a stationary point of D14 loss + ridge * ||W[:-1]||^2, with the
    D14 loss computed by autograd through the model's own forward pass (global-z MSE)."""
    data = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", L, H, DEVICE)
    sel = torch.arange(0, len(data), 7, device=DEVICE)
    data = WindowData(data.index.subset(sel.cpu().numpy()), data.x[sel], data.y[sel], data.y64[sel])
    seed_everything(0)
    model = build_model("esn", L, H, revin, {"units": 100}).to(DEVICE).double()
    data = WindowData(data.index, data.x.double(), data.y64, data.y64)
    fit_ridge(model, data, data, RidgeConfig(ridge=ridge))
    inner = model.inner if revin else model
    W = inner.readout.detach().clone().requires_grad_(True)

    with torch.no_grad():
        z, stats = model.normalize(data.x) if revin else (data.x, None)
        phi = inner.features(z)

    def objective(W):
        pred = phi @ W
        pred = RevIN.denormalize(pred, stats) if revin else pred  # D14: MSE in global z
        return ((pred - data.y64) ** 2).mean() + ridge * (W[:-1] ** 2).sum()

    # The model's own forecast is the one the objective scores.
    with torch.no_grad():
        torch.testing.assert_close(model(data.x), RevIN.denormalize(phi @ W, stats) if revin else phi @ W)
    J = objective(W)
    (g,) = torch.autograd.grad(J, W)
    assert g.abs().max() < 1e-7 * max(1.0, J.item()), g.abs().max()
    # Nearby readouts are no better.
    gen = torch.Generator(DEVICE).manual_seed(0)
    with torch.no_grad():
        for _ in range(3):
            d = torch.randn(W.shape, generator=gen, device=DEVICE, dtype=W.dtype) * 1e-3
            assert objective(W + d) >= J


def test_ridge_window_weights_are_revin_variance(bundle):
    data = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", L, H, DEVICE)
    data = WindowData(data.index.subset(np.arange(500)), data.x[:500], data.y[:500], data.y64[:500])
    seed_everything(0)
    model = build_model("esn", L, H, True, {"units": 20}).to(DEVICE)
    G, b, count = ridge_system(model, data)
    x = data.x.double().cpu().numpy()
    w = x.var(axis=1) + REVIN_EPS
    with torch.no_grad():
        z, _ = model.normalize(data.x)
        phi = model.inner.features(z).double().cpu().numpy()
    np.testing.assert_allclose(G.cpu().numpy(), (phi * w[:, None]).T @ phi, rtol=1e-5)
    assert count == 500 * H


# ---------------------------------------------------------------- every trained model


TRAINED = [("dlinear", {}), ("tcn", {"width": 64}), ("tcn", {"width": 128}), ("tcn", {"width": 256}),
           ("gru", {}), ("esn", {})]  # fmt: skip


@pytest.mark.parametrize("name,kw", TRAINED, ids=lambda v: str(v))
def test_every_trained_model_overfits_single_batch(one_batch, name, kw):
    seed_everything(0)
    model = build_model(name, L, H, True, kw).to(DEVICE)
    initial = val_mse(model, one_batch)
    if model.fit_method == "ridge":
        res = fit_ridge(model, one_batch, one_batch, RidgeConfig(ridge=1e-12))
    else:
        cfg = TrainConfig(lr=3e-3, batch_size=32, max_epochs=3000, patience=3000)
        res = fit(model, one_batch, one_batch, cfg, seed=0)
    assert res.best_val_mse < 1e-4 * initial and res.best_val_mse < 1e-4, (initial, res.best_val_mse)


# ---------------------------------------------------------------- runner paths


def esn_config(**kw):
    return {"phase": 3, "label": "esn", "model": "esn",
            "model_kwargs": {"units": 100, "spectral_radius": 0.9, "leak": 0.3, "input_scaling": 0.5, **kw},
            "revin": True, "train_dataset": "ETTh1", "L": L, "H": H, "seed": 0, "train": {"ridge": 1e-5},
            "eval": [["ETTh1", "val"], ["ETTh2", "test"]]}  # fmt: skip


def test_esn_train_run_reloads_and_is_deterministic(tmp_path, bundle):
    rec = train_run(tmp_path / "a", esn_config(), bundle, DEVICE)
    assert rec["status"] == "completed" and rec["fit"]["epochs_run"] == 1
    assert rec["epochs"][0]["ridge"] == 1e-5 and rec["model"]["inner"]["class"] == "ESN"
    assert missing_artifacts(tmp_path / "a", rec) == []
    val = rec["evaluations"]["ETTh1_val_H24_from-ETTh1_alpha1"]["metrics"]["all"]["mse"]
    assert val == pytest.approx(rec["fit"]["best_val_mse"], rel=1e-9)
    # The checkpoint carries the reservoir, so reloading needs no regeneration.
    state = torch.load(tmp_path / "a" / CHECKPOINT_FILE, weights_only=True)["state_dict"]
    assert {"inner.w_res", "inner.w_in", "inner.readout"} <= set(state)
    rec_b = train_run(tmp_path / "b", esn_config(), bundle, DEVICE)
    assert rec_b["checkpoint"]["sha256"] == rec["checkpoint"]["sha256"]
    assert rec_b["evaluations"] == {k: {**v} for k, v in rec["evaluations"].items()}
    rec_c = train_run(tmp_path / "c", {**esn_config(), "seed": 1}, bundle, DEVICE)
    assert rec_c["checkpoint"]["sha256"] != rec["checkpoint"]["sha256"]


def test_select_esn_end_to_end(tmp_path, bundle):
    base = esn_config()
    grid = {"spectral_radius": (0.5, 1.2), "leak": (1.0,), "input_scaling": (0.5,), "ridge": (1e-7, 1e-3)}
    assert list(esn_grid_configs(base, grid)) == ["rho0.5_leak1_in0.5_ridge1e-07", "rho0.5_leak1_in0.5_ridge0.001",
                                                  "rho1.2_leak1_in0.5_ridge1e-07", "rho1.2_leak1_in0.5_ridge0.001"]
    sel = select_esn(tmp_path, base, bundle, DEVICE, grid=grid)
    vals = {n: v["best_val_mse"] for n, v in sel["runs"].items()}
    assert sel["chosen_run"] == min(vals, key=vals.get)
    for n in vals:
        rec = load_record(tmp_path / n)
        assert rec["seed"] == 0 and all(ev["split"] == "val" and ev["dataset"] == "ETTh1"
                                        for ev in rec["evaluations"].values())  # fmt: skip
    cfg = apply_selection(base, sel)
    chosen = load_record(tmp_path / sel["chosen_run"])["config"]
    assert cfg["model_kwargs"] == chosen["model_kwargs"] and cfg["train"] == chosen["train"]
    before = (tmp_path / "selection.json").read_bytes()
    assert select_esn(tmp_path, base, bundle, DEVICE, grid=grid) == sel
    assert (tmp_path / "selection.json").read_bytes() == before


def test_eval_run_for_naive_models(tmp_path, bundle):
    cfg = {"phase": 3, "label": "seasonal_naive", "model": "seasonal_naive", "model_kwargs": {}, "revin": False,
           "train_dataset": "ETTh1", "L": L, "H": H, "eval": [["ETTh1", "test"], ["ETTh2", "test"]]}  # fmt: skip
    rec = eval_run(tmp_path / "n", cfg, bundle, DEVICE)
    assert rec["seed"] is None and rec["checkpoint"] is None
    assert eval_run(tmp_path / "n", cfg, bundle, DEVICE) == rec  # resumes
    # The cross-station score of an affine-equivariant forecast does not depend on the source.
    rec2 = eval_run(tmp_path / "m", {**cfg, "train_dataset": "ETTh2"}, bundle, DEVICE)
    k1, k2 = "ETTh2_test_H24_from-ETTh1_alpha1", "ETTh2_test_H24_from-ETTh2_alpha1"
    a, b = rec["evaluations"][k1]["metrics"]["all"], rec2["evaluations"][k2]["metrics"]["all"]
    assert a["mse"] == pytest.approx(b["mse"], rel=1e-6)  # float32 model inputs
    with pytest.raises(ValueError, match="trainable"):
        eval_run(tmp_path / "d", {**cfg, "model": "dlinear"}, bundle, DEVICE)


@pytest.mark.parametrize("name,kw", [("tcn", {"width": 64}), ("gru", {})], ids=["tcn", "gru"])
def test_same_seed_training_is_bit_identical(bundle, name, kw):
    """Backward passes are deterministic too (the reload check only covers the forward pass)."""
    full = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", L, H, DEVICE)
    sub = WindowData(full.index.subset(np.arange(4096)), full.x[:4096], full.y[:4096], full.y64[:4096])
    cfg = TrainConfig(lr=1e-3, batch_size=256, max_epochs=2, patience=10)
    states = []
    for _ in range(2):
        seed_everything(0)
        m = build_model(name, L, H, True, kw).to(DEVICE)
        fit(m, sub, sub, cfg, seed=0)
        states.append(m.state_dict())
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
