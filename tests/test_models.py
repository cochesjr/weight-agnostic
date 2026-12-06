"""Phase 2 gate: RevIN (D6) and the DLinear port (D12)."""

import numpy as np
import pytest
import torch

from weight_agnostic.data.windows import gather, make_windows
from weight_agnostic.models.dlinear import DLinear, moving_average
from weight_agnostic.models.linear import LinearForecaster
from weight_agnostic.models.registry import REVIN_EPS, build_model
from weight_agnostic.models.revin import RevIN

L, H = 96, 24


@pytest.fixture(scope="module")
def z_windows(bundle):
    """Real ETTh1 train windows in source-z units (float64), spread over the split."""
    idx = make_windows("ETTh1", "train", L, H)
    idx = idx.subset(np.arange(len(idx)) % 97 == 0)
    x_raw, _ = gather(bundle["ETTh1"].values, idx)
    return torch.as_tensor(bundle.norms["ETTh1"].to_z(x_raw, idx.var))


# ---------------------------------------------------------------- RevIN


def test_revin_roundtrip(z_windows):
    r = RevIN(LinearForecaster(L, H), eps=REVIN_EPS)
    for x in (z_windows, z_windows.float()):
        z, stats = r.normalize(x)
        back = RevIN.denormalize(z, stats)
        tol = 1e-12 if x.dtype == torch.float64 else 1e-5
        torch.testing.assert_close(back, x, rtol=tol, atol=tol)
    # Normalized windows have zero mean and (for std >> sqrt(eps)) unit variance.
    z, _ = r.normalize(z_windows)
    assert z.mean(1).abs().max() < 1e-12
    big = z_windows.std(1, unbiased=False) > 0.1
    torch.testing.assert_close(z[big].var(1, unbiased=False), torch.ones(int(big.sum()), dtype=z.dtype),
                               rtol=1e-3, atol=0)  # fmt: skip


def test_revin_statistics_match_reference():
    """Population variance, eps added to the variance (as in the RevIN reference code)."""
    x = torch.tensor([[1.0, 2.0, 4.0, 7.0]], dtype=torch.float64)
    r = RevIN(LinearForecaster(4, 2), eps=1e-5)
    z, (mean, std) = r.normalize(x)
    m = x.numpy().mean()
    s = np.sqrt(((x.numpy() - m) ** 2).mean() + 1e-5)
    assert mean.item() == pytest.approx(m, rel=1e-15) and std.item() == pytest.approx(s, rel=1e-15)
    np.testing.assert_allclose(z.numpy(), (x.numpy() - m) / s, rtol=1e-14)


@pytest.mark.parametrize("inner", ["dlinear", "linear"])
@pytest.mark.parametrize("a,b", [(0.5, 0.0), (2.0, -1.5), (10.0, 3.0), (1.0, 7.0)])
def test_revin_affine_equivariance(z_windows, inner, a, b):
    """f(a x + b) ≈ a f(x) + b for a > 0 on windows with a * std(x) >> sqrt(eps)."""
    torch.manual_seed(0)
    model = build_model(inner, L, H, revin=True).double()
    x = z_windows[a * z_windows.std(1, unbiased=False) > 100 * REVIN_EPS**0.5]
    assert len(x) > 50
    with torch.no_grad():
        lhs = model(a * x + b)
        rhs = a * model(x) + b
    scale = a * x.std(1, unbiased=False, keepdim=True)
    # The eps term perturbs the normalized input by a relative ~eps / (2 a^2 var) <= 5e-5.
    assert ((lhs - rhs).abs() / scale).max() < 1e-3
    # And it is exact without eps.
    model.eps = 0.0
    with torch.no_grad():
        torch.testing.assert_close(model(a * x + b), a * model(x) + b, rtol=1e-10, atol=1e-10)


def test_revin_flat_input_forecasts_window_mean():
    torch.manual_seed(0)
    model = RevIN(LinearForecaster(L, H, bias=False), eps=REVIN_EPS)
    levels = torch.tensor([-2.0, 0.0, 0.37, 5.0])
    x = levels[:, None].expand(-1, L).contiguous()
    with torch.no_grad():
        y = model(x)
    assert torch.equal(y, levels[:, None].expand(-1, H))  # exactly: normalized input is all zeros


def test_revin_has_no_parameters_and_passes_alpha_policy():
    inner = DLinear(L, H)
    r = RevIN(inner)
    assert sum(p.numel() for p in r.parameters()) == sum(p.numel() for p in inner.parameters())
    assert not r.supports_alpha
    with pytest.raises(ValueError, match="alpha"):
        r(torch.zeros(2, L), alpha=0.5)
    d = r.describe()
    assert d["class"] == "RevIN" and d["affine"] is False and d["inner"]["class"] == "DLinear"


# ---------------------------------------------------------------- DLinear


def _np_moving_average(x: np.ndarray, k: int) -> np.ndarray:
    p = (k - 1) // 2
    padded = np.concatenate([np.repeat(x[:, :1], p, 1), x, np.repeat(x[:, -1:], p, 1)], axis=1)
    return np.stack([padded[:, i : i + k].mean(1) for i in range(x.shape[1])], axis=1)


def test_moving_average_matches_reference(z_windows):
    for k in (25, 3, 1):
        got = moving_average(z_windows, k).numpy()
        np.testing.assert_allclose(got, _np_moving_average(z_windows.numpy(), k), rtol=1e-12, atol=1e-12)


def test_dlinear_forward_and_size(z_windows):
    torch.manual_seed(0)
    m = DLinear(L, H).double()
    assert m.describe()["n_params"] == 2 * (L * H + H)
    x = z_windows
    trend = _np_moving_average(x.numpy(), 25)
    seasonal = x.numpy() - trend
    W_s, b_s = m.linear_seasonal.weight.detach().numpy(), m.linear_seasonal.bias.detach().numpy()
    W_t, b_t = m.linear_trend.weight.detach().numpy(), m.linear_trend.bias.detach().numpy()
    expected = seasonal @ W_s.T + b_s + trend @ W_t.T + b_t
    with torch.no_grad():
        np.testing.assert_allclose(m(x).numpy(), expected, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="alpha"):
        m(x, alpha=2.0)


def test_dlinear_matches_official_multichannel_layout():
    """The official model on (B, L, C) with shared layers equals ours on the B*C univariate windows."""
    torch.manual_seed(1)
    m = DLinear(L, H)
    x = torch.randn(5, L, 7)  # official layout: [Batch, Input length, Channel]
    # Official forward, transcribed: decompose along time with edge padding, then linear on time.
    front = x[:, 0:1, :].repeat(1, 12, 1)
    end = x[:, -1:, :].repeat(1, 12, 1)
    trend = torch.nn.AvgPool1d(25, stride=1)(torch.cat([front, x, end], 1).permute(0, 2, 1)).permute(0, 2, 1)
    seasonal = (x - trend).permute(0, 2, 1)
    with torch.no_grad():
        official = (m.linear_seasonal(seasonal) + m.linear_trend(trend.permute(0, 2, 1))).permute(0, 2, 1)
        ours = m(x.permute(0, 2, 1).reshape(-1, L)).reshape(5, 7, H).permute(0, 2, 1)
    torch.testing.assert_close(ours, official, rtol=1e-6, atol=1e-6)


def test_build_model_wraps_revin():
    assert isinstance(build_model("dlinear", L, H, revin=True), RevIN)
    assert isinstance(build_model("dlinear", L, H, revin=False), DLinear)
    with pytest.raises(ValueError, match="unknown model"):
        build_model("nope", L, H, revin=False)
