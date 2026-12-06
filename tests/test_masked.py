"""Phase 4 gate: the masked layer and masked TCN (D18-D21) and the trainer's alpha fields."""

import json
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from weight_agnostic import train as train_mod
from weight_agnostic.models import masked_tcn as masked_mod
from weight_agnostic.models.masked_tcn import MaskedTCN, k_hundredths, mask_size, top_k_mask
from weight_agnostic.models.registry import build_model
from weight_agnostic.models.tcn import ALPHA_SET, TCN, kaiming_std, tcn_param_count
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import CHECKPOINT_FILE, configure_determinism, load_checkpoint, seed_everything
from weight_agnostic.runner import train_run
from weight_agnostic.train import (
    AlphaSampler,
    TrainConfig,
    WindowData,
    fit,
    val_criterion,
    val_mse,
    window_data,
)

L, H = 96, 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
D10_PARAMS = {64: 188_736, 128: 459_392, 256: 1_246_464}
CONDITIONS = {2: ("kaiming", (1.0,)), 3: ("signed_constant", (1.0,)), 4: ("signed_constant", ALPHA_SET)}
# Single-batch bound for the masked conditions: best val criterion <= 0.1 x initial, the D22 toy
# gate's ratio (the toy students reached 0.035 under condition 3 and 0.094 under condition 4; see
# results/phase4/toy.md). Dense models are held to 1e-4 x initial; a mask over fixed weights cannot
# fit as closely, and condition (4) must fit four alphas at once.
MASKED_OVERFIT_RATIO = 0.1


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


@pytest.fixture(scope="module")
def x64():
    return torch.randn(16, L, generator=torch.Generator().manual_seed(0), dtype=torch.float64)


def masked(width=16, k=0.5, weights="signed_constant", seed=0, revin=False):
    seed_everything(seed)
    return build_model("masked_tcn", L, H, revin, {"width": width, "k": k, "weights": weights})


def small_data(bundle, n=2048):
    full = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", L, H, DEVICE)
    sel = torch.arange(0, len(full), len(full) // n, device=DEVICE)[:n]
    return WindowData(full.index.subset(sel.cpu().numpy()), full.x[sel], full.y[sel], full.y64[sel])


# ---------------------------------------------------------------- masks (D18)


def test_k_is_integer_hundredths():
    assert [k_hundredths(k) for k in (0.3, 0.5, 0.7, 1.0, 0.01)] == [30, 50, 70, 100, 1]
    for bad in (0.0, 0.333, 1.01, -0.5):
        with pytest.raises(ValueError):
            k_hundredths(bad)
    with pytest.raises(ValueError):
        MaskedTCN(L, H, width=8, weights="gaussian")


@pytest.mark.parametrize("k", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("C", [64, 128, 256])
def test_every_layer_keeps_ceil_k_n(k, C):
    seed_everything(0)
    m = MaskedTCN(L, H, width=C, k=k)
    sizes = [5 * C, 5 * C * C, 5 * C * C, L * C * H]
    assert [w.numel() for w in m.weights()] == sizes
    want = [math.ceil(Fraction(round(100 * k), 100) * n) for n in sizes]
    assert list(m.mask_sizes) == want == [mask_size(round(100 * k), n) for n in sizes]
    assert [int(mk.sum()) for mk in m.masks()] == want


def test_mask_size_is_exact_ceiling():
    for pct in range(1, 101):
        for n in (1, 7, 99, 100, 101, 320, 81_920):
            assert mask_size(pct, n) == math.ceil(Fraction(pct * n, 100))


@pytest.mark.parametrize("device", sorted({"cpu", DEVICE}))
def test_top_k_ties_go_to_the_lower_index(device):
    s = torch.tensor([0.5, 0.7, 0.5, 0.5, 0.9, 0.5, 0.1], device=device)
    assert top_k_mask(s, 3).tolist() == [True, True, False, False, True, False, False]
    assert top_k_mask(s, 5).tolist() == [True, True, True, True, True, False, False]
    # A large all-tie tensor keeps exactly the first m flat indices.
    z = torch.zeros(4, 50_000, device=device)
    m = top_k_mask(z, 70_001)
    assert m.flatten().nonzero().flatten().tolist() == list(range(70_001))
    # Ranking uses raw scores, not |s| (D18): a large negative score is never kept.
    assert top_k_mask(torch.tensor([-5.0, 0.1, 0.2], device=device), 2).tolist() == [False, True, True]


def test_mask_depends_on_scores_alone():
    a = masked(width=16, weights="kaiming", seed=0)
    b = masked(width=16, weights="signed_constant", seed=1)  # different frozen weights and scores
    assert not all(torch.equal(x, y) for x, y in zip(a.masks(), b.masks()))
    with torch.no_grad():
        for sa, sb in zip(a.scores, b.scores):
            sb.copy_(sa)
        b.weight3.mul_(-3.0)  # changing the frozen weights does not move the mask
    assert all(torch.equal(x, y) for x, y in zip(a.masks(), b.masks()))


# ---------------------------------------------------------------- weights and parameters (D19)


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("C", [64, 128])
def test_frozen_weights_share_the_dense_draw(seed, C):
    seed_everything(seed)
    dense = TCN(L, H, width=C)
    scores_ref = [torch.rand(w.shape) for w in dense.weights()]  # drawn next from the same RNG (U(0, 1))
    m2 = masked(width=C, weights="kaiming", seed=seed)
    m3 = masked(width=C, weights="signed_constant", seed=seed)
    for w0, w2, w3, s_ref, s2, s3 in zip(dense.weights(), m2.weights(), m3.weights(), scores_ref, m2.scores, m3.scores):
        assert torch.equal(w2, w0.detach())
        sign = torch.where(w0.detach() >= 0, 1.0, -1.0)
        assert torch.equal(w3, kaiming_std(w0) * sign)
        assert torch.equal(w3.abs(), torch.full_like(w3, kaiming_std(w0)))
        assert torch.equal(s2.detach(), s_ref) and torch.equal(s3.detach(), s_ref)
    assert masked_mod.SCORE_INIT == (0.0, 1.0)


def test_sign_of_zero_is_plus_one(monkeypatch):
    monkeypatch.setattr(TCN, "reset_parameters", lambda self: [w.data.zero_() for w in [*self.convs, self.out]])
    m = MaskedTCN(L, H, width=8, weights="signed_constant")
    for w in m.weights():
        assert torch.equal(w, torch.full_like(w, kaiming_std(w)))


@pytest.mark.parametrize("C", sorted(D10_PARAMS))
@pytest.mark.parametrize("weights", ["kaiming", "signed_constant"])
def test_only_scores_are_trainable(C, weights):
    m = build_model("masked_tcn", L, H, True, {"width": C, "k": 0.5, "weights": weights})
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names == [f"inner.scores.{i}" for i in range(4)]
    assert sum(p.numel() for p in m.parameters()) == D10_PARAMS[C] == tcn_param_count(C, L, H)
    assert m.describe()["inner"]["n_params"] == D10_PARAMS[C]
    buffers = {n for n, _ in m.named_buffers()}
    assert buffers == {f"inner.weight{i}" for i in range(4)}
    assert set(m.state_dict()) == buffers | {f"inner.scores.{i}" for i in range(4)}  # frozen weights are saved
    assert m.supports_alpha


# ---------------------------------------------------------------- forward pass


@pytest.mark.parametrize("weights", ["kaiming", "signed_constant"])
@pytest.mark.parametrize("revin", [False, True])
def test_k1_equals_dense_forward_exactly(x64, weights, revin):
    m = masked(width=16, k=1.0, weights=weights, revin=revin).double()
    dense = build_model("tcn", L, H, revin, {"width": 16}).double()
    inner = m.inner if revin else m
    dense_inner = dense.inner if revin else dense
    with torch.no_grad():
        for w_d, w_m in zip(dense_inner.weights(), inner.weights()):
            w_d.copy_(w_m)
        assert all(bool(mk.all()) for mk in inner.masks())
        for a in (0.5, 1.0, 1.5, 2.0, 0.3):
            assert torch.equal(m(x64, alpha=a), dense(x64, alpha=a)), a
            assert torch.equal(inner.feature_map(x64, a), dense_inner.feature_map(x64, a))


@pytest.mark.parametrize("revin", [False, True])
@pytest.mark.parametrize("weights", ["kaiming", "signed_constant"])
def test_masked_odd_symmetry(x64, revin, weights):
    """Negating every frozen weight (scores, so masks, kept) leaves the output unchanged."""
    m = masked(width=32, k=0.5, weights=weights, revin=revin).double()
    neg = masked(width=32, k=0.5, weights=weights, seed=5, revin=revin).double()
    neg.load_state_dict({k: (-v if ".weight" in k or k.startswith("weight") else v) for k, v in m.state_dict().items()})
    with torch.no_grad():
        for a in (1.0, 1.5):
            assert (m(x64, alpha=a) - neg(x64, alpha=a)).abs().max() < 1e-12


def test_signed_constant_at_alpha_equals_dense_with_scaled_weights(x64):
    """A signed-constant model at alpha equals a dense TCN with weights alpha * sigma_l * s on the mask."""
    m = masked(width=16, k=0.5).double()
    dense = TCN(L, H, width=16).double()
    for a in (0.5, 1.0, 1.5, 2.0):
        with torch.no_grad():
            for w_d, w, mk in zip(dense.weights(), m.weights(), m.masks()):
                w_d.copy_(torch.where(mk, a * w, 0.0))
            torch.testing.assert_close(m(x64, alpha=a), dense(x64), rtol=1e-12, atol=1e-12)
            assert torch.equal(m(x64, alpha=a), dense(x64, alpha=1.0))


def test_score_gradient_is_straight_through(x64):
    """dL/dS = alpha * W * dL/dW_eff, with dL/dW_eff from autograd through the same forward pass."""
    m = masked(width=16, k=0.5, weights="kaiming").double()
    y = torch.randn(len(x64), H, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    for a in (1.0, 1.7):
        m.zero_grad()
        F.mse_loss(m(x64, alpha=a), y).backward()
        with torch.no_grad():
            w_eff = [torch.where(mk, a * w, 0.0) for w, mk in zip(m.weights(), m.masks())]
        leaves = [w.clone().requires_grad_(True) for w in w_eff]
        *convs, out = leaves
        F.mse_loss(F.linear(m._conv_stack(x64, convs).flatten(1), out), y).backward()
        for s, w, leaf in zip(m.scores, m.weights(), leaves):
            assert torch.equal(s.grad, a * w * leaf.grad)
            assert s.grad.abs().sum() > 0
        # Pruned entries receive gradient too (straight through the mask).
        assert (m.scores[3].grad[~m.masks()[3]] != 0).any()


# ---------------------------------------------------------------- trainer alpha fields (D21)


def test_train_config_alpha_fields():
    c = TrainConfig(lr=1e-3, batch_size=8, max_epochs=1, patience=1)
    assert c.train_alphas == (1.0,) and c.val_alphas == (1.0,)
    c = TrainConfig.from_dict({"lr": 1e-3, "batch_size": 8, "max_epochs": 1, "patience": 1,
                               "train_alphas": [0.5, 1, 1.5, 2], "val_alphas": [0.5, 1.0, 1.5, 2.0]})  # fmt: skip
    assert c.train_alphas == c.val_alphas == ALPHA_SET
    for bad in ([], [0.0], [-1.0], [1.0, 1.0], [float("nan")]):
        with pytest.raises(ValueError):
            TrainConfig(lr=1e-3, batch_size=8, max_epochs=1, patience=1, train_alphas=bad)


def test_phase2_and_phase3_configs_keep_their_defaults():
    """Existing records hold no alpha fields; they parse to the defaults, so resume and training are unchanged."""
    paths = sorted((RUNS_DIR / "phase3").glob("*/record.json")) + sorted((RUNS_DIR / "phase2").glob("*/record.json"))
    n = 0
    for p in paths:
        cfg = json.loads(p.read_text(encoding="utf-8"))["config"]
        if "lr" in cfg.get("train", {}):
            assert "train_alphas" not in cfg["train"] and "val_alphas" not in cfg["train"]
            t = TrainConfig.from_dict(cfg["train"])
            assert t.train_alphas == t.val_alphas == (1.0,)
            n += 1
    assert n >= 27


def test_alpha_sequence_is_a_function_of_the_seed():
    seq = lambda seed, n=400: _draws(seed, n)
    assert seq(0) == seq(0) and seq(0) != seq(1)
    assert set(seq(0)) == set(ALPHA_SET)
    counts = np.array([seq(0, 4000).count(a) for a in ALPHA_SET])
    assert (abs(counts - 1000) < 4 * math.sqrt(4000 * 0.25 * 0.75)).all()  # uniform over the set
    single = AlphaSampler((1.0,), 0)
    assert single.generator is None and {single() for _ in range(10)} == {1.0}


def _draws(seed, n):
    s = AlphaSampler(ALPHA_SET, seed)
    return [s() for _ in range(n)]


def test_fit_draws_alphas_from_the_sampler_and_batches_independently(bundle, monkeypatch):
    """The alphas fit trains with are AlphaSampler's sequence; conditions (3) and (4) see the same batches."""
    data = small_data(bundle)
    seen = {"alphas": [], "batches": []}
    real_batches = train_mod.batch_indices

    def spy_batches(*a, **kw):
        for idx in real_batches(*a, **kw):
            seen["batches"].append(idx.cpu())
            yield idx

    monkeypatch.setattr(train_mod, "batch_indices", spy_batches)
    runs = {}
    for cond in (3, 4):
        weights, alphas = CONDITIONS[cond]
        seen["batches"] = []
        m = masked(width=16, weights=weights).to(DEVICE)
        real_forward = m.forward

        def spy_forward(x, alpha=1.0, _real=real_forward, _m=m):
            if _m.training:
                seen["alphas"].append(alpha)
            return _real(x, alpha=alpha)

        m.forward = spy_forward
        seen["alphas"] = []
        cfg = TrainConfig(lr=1e-3, batch_size=256, max_epochs=2, patience=5, train_alphas=alphas, val_alphas=alphas)
        logs = []
        fit(m, data, data, cfg, seed=0, log=lambda **v: logs.append(v))
        runs[cond] = (list(seen["batches"]), list(seen["alphas"]), logs)
    b3, a3, _ = runs[3]
    b4, a4, logs4 = runs[4]
    assert len(b3) == len(b4) == 16 and all(torch.equal(x, y) for x, y in zip(b3, b4))
    assert a3 == [1.0] * 16
    assert a4 == _draws(0, 16) and len(set(a4)) > 1
    assert logs4[0]["alpha_counts"] == {f"{a:g}": a4[:8].count(a) for a in ALPHA_SET}
    assert set(logs4[0]["val_mse_by_alpha"]) == {"0.5", "1", "1.5", "2"}


def test_val_criterion_is_the_mean_over_alphas(bundle):
    data = small_data(bundle, 512)
    m = masked(width=16).to(DEVICE)
    crit, per = val_criterion(m, data, ALPHA_SET)
    assert per == {a: val_mse(m, data, alpha=a) for a in ALPHA_SET}
    assert crit == sum(per[a] for a in ALPHA_SET) / 4
    assert val_criterion(m, data) == (val_mse(m, data), {1.0: val_mse(m, data)})
    assert len({round(v, 9) for v in per.values()}) == 4  # alpha is not ignored


def test_same_seed_masked_training_is_bit_identical_and_freezes_weights(bundle):
    data = small_data(bundle)
    cfg = TrainConfig(lr=3e-3, batch_size=256, max_epochs=3, patience=5, train_alphas=ALPHA_SET, val_alphas=ALPHA_SET)
    out = []
    for _ in range(2):
        m = masked(width=32).to(DEVICE)
        before = [w.clone() for w in m.weights()]
        masks0 = m.masks()
        logs = []
        res = fit(m, data, data, cfg, seed=0, log=lambda **v: logs.append({k: v[k] for k in v if k != "seconds"}))
        assert all(torch.equal(a, b) for a, b in zip(before, m.weights()))  # frozen weights bit-identical
        assert any(not torch.equal(a, b) for a, b in zip(masks0, m.masks()))  # the mask moved
        out.append((m.state_dict(), logs, res.best_val_mse, res.best_val_mse_by_alpha))
    (s0, l0, v0, b0), (s1, l1, v1, b1) = out
    assert all(torch.equal(s0[k], s1[k]) for k in s0) and l0 == l1 and v0 == v1 and b0 == b1
    assert v0 == sum(b0.values()) / 4


# ---------------------------------------------------------------- runner: reload check


def masked_config(cond, **train):
    weights, alphas = CONDITIONS[cond]
    return {"phase": 4, "label": f"test_masked{cond}", "model": "masked_tcn",
            "model_kwargs": {"width": 32, "k": 0.5, "weights": weights}, "revin": True, "train_dataset": "ETTh1",
            "L": L, "H": H, "seed": 0,
            "train": {"lr": 3e-3, "batch_size": 256, "max_epochs": 2, "patience": 3, "train_alphas": list(alphas),
                      "val_alphas": list(alphas), **train},
            "eval": [["ETTh1", "val"], ["ETTh2", "test"]]}  # fmt: skip


@pytest.mark.parametrize("cond", [2, 4])
def test_reloaded_checkpoint_reproduces_masks_and_val_criterion(tmp_path, bundle, monkeypatch, cond):
    from weight_agnostic import runner

    captured = {}
    real_fit = runner.fit

    def capturing_fit(model, train, val, cfg, seed, log=None, on_best=None):
        def save(m, **meta):
            on_best(m, **meta)
            captured["masks"] = [mk.cpu() for mk in (m.inner if hasattr(m, "inner") else m).masks()]
            captured["epoch"] = meta["epoch"]

        return real_fit(model, train, val, cfg, seed, log=log, on_best=save)

    monkeypatch.setattr(runner, "fit", capturing_fit)
    rec = train_run(tmp_path / "r", masked_config(cond), bundle, DEVICE)
    assert rec["status"] == "completed" and rec["checkpoint"]["epoch"] == captured["epoch"]
    best = build_model("masked_tcn", L, H, True, rec["config"]["model_kwargs"]).to(DEVICE)
    load_checkpoint(tmp_path / "r" / CHECKPOINT_FILE, best)
    assert all(torch.equal(a, b.cpu()) for a, b in zip(captured["masks"], best.inner.masks()))
    alphas = tuple(rec["config"]["train"]["val_alphas"])
    val = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "val", L, H, DEVICE)
    crit, per = val_criterion(best, val, alphas)
    assert crit == rec["fit"]["best_val_mse"] == rec["checkpoint"]["val_mse"]
    ev = rec["evaluations"]["ETTh1_val_H24_from-ETTh1_alpha1"]["metrics"]["all"]["mse"]
    assert ev == pytest.approx(per[1.0], rel=1e-9)
    if cond == 4:
        assert rec["fit"]["best_val_mse_by_alpha"] == {f"{a:g}": per[a] for a in ALPHA_SET}
        assert ev != pytest.approx(crit, rel=1e-6)  # the alpha = 1 value is reported, not the criterion
    else:
        assert "best_val_mse_by_alpha" not in rec["fit"]


# ---------------------------------------------------------------- single-batch overfit


@pytest.mark.parametrize("cond", [2, 3, 4])
def test_every_masked_condition_overfits_single_batch(bundle, cond):
    full = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", L, H, DEVICE)
    sel = torch.arange(0, len(full), len(full) // 32, device=DEVICE)[:32]
    one = WindowData(full.index.subset(sel.cpu().numpy()), full.x[sel], full.y[sel], full.y64[sel])
    weights, alphas = CONDITIONS[cond]
    m = masked(width=64, weights=weights, revin=True).to(DEVICE)
    initial, _ = val_criterion(m, one, alphas)
    steps = 1500 if cond == 4 else 500
    cfg = TrainConfig(lr=3e-3, batch_size=32, max_epochs=steps, patience=steps, train_alphas=alphas, val_alphas=alphas)
    res = fit(m, one, one, cfg, seed=0)
    assert res.best_val_mse < MASKED_OVERFIT_RATIO * initial, (initial, res.best_val_mse)


@pytest.mark.parametrize("opt_kwargs", [{}, {"foreach": False}] + ([{"fused": True}] if DEVICE == "cuda" else []),
                         ids=lambda kw: next(iter(kw), "foreach"))  # fmt: skip
def test_no_grad_forward_follows_the_scores(opt_kwargs):
    """Val and test passes (no autograd) use the masks of the current scores, after any optimizer step."""
    x = torch.randn(16, L, generator=torch.Generator().manual_seed(0)).to(DEVICE)
    m = masked(width=16).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=0.5, **opt_kwargs)
    with torch.no_grad():
        before = m.masks()
        m(x)
    m(x).pow(2).mean().backward()
    opt.step()
    with torch.no_grad():
        after = m.masks()
        assert all(torch.equal(a, top_k_mask(s, k)) for a, s, k in zip(after, m.scores, m.mask_sizes))
        assert not all(torch.equal(a, b) for a, b in zip(before, after))  # the step moved the mask
        dense = TCN(L, H, width=16).to(DEVICE)
        for w_d, w, mk in zip(dense.weights(), m.weights(), after):
            w_d.copy_(torch.where(mk, w, 0.0))
        assert torch.equal(m(x), dense(x))
