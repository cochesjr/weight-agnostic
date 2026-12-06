"""Gate: naive baseline definitions, the published-number check, and the evaluator's unit path."""

import numpy as np
import pytest
import torch

from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.windows import gather, make_windows
from weight_agnostic.evaluate import evaluate
from weight_agnostic.models.base import Forecaster
from weight_agnostic.models.naive import Persistence, SeasonalNaive
from weight_agnostic.report import PUBLISHED_REPEAT_H96

L = 96


def test_persistence_definition():
    x = torch.randn(5, L, dtype=torch.float64)
    y = Persistence(L, 24)(x)
    assert torch.equal(y, x[:, -1:].repeat(1, 24))


@pytest.mark.parametrize("H", [24, 96, 30])
def test_seasonal_naive_definition(H):
    x = torch.randn(5, L, dtype=torch.float64)
    y = SeasonalNaive(L, H)(x)
    reps = -(-H // 24)
    assert torch.equal(y, x[:, -24:].repeat(1, reps)[:, :H])
    if H == 24:
        assert torch.equal(y, x[:, -24:])


def test_non_alpha_models_reject_alpha():
    x = torch.randn(2, L)
    for m in (Persistence(L, 24), SeasonalNaive(L, 24)):
        m(x, alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            m(x, alpha=1.5)


def test_input_shape_checked():
    with pytest.raises(ValueError):
        Persistence(L, 24)(torch.randn(2, L + 1))


@pytest.mark.parametrize("name", ["ETTh1", "ETTh2"])
def test_published_repeat_numbers(bundle, name):
    """Persistence at H=96 on test is within 1% of the DLinear paper's Repeat row."""
    r = evaluate(Persistence(L, 96), bundle[name], "test", bundle.norms[name], bundle.norms[name])
    mse_pub, mae_pub = PUBLISHED_REPEAT_H96[name]
    assert r.metrics["all"]["mse"] == pytest.approx(mse_pub, rel=0.01)
    assert r.metrics["all"]["mae"] == pytest.approx(mae_pub, rel=0.01)


def _reference_naive(values, H, kind):
    """Independent implementation on the csv-module parse: loops, no library code.
    Test windows have targets in rows [11520, 14400); z-scores use train rows 0..8639, ddof=0."""
    train = values[:8640]
    sd = np.sqrt(((train - train.mean(0)) ** 2).mean(0))
    se = ae = n = 0.0
    for t in range(11520 - L, 14400 - L - H + 1):
        for j in range(values.shape[1]):
            x = values[t : t + L, j]
            y = values[t + L : t + L + H, j]
            if kind == "persistence":
                f = np.full(H, x[-1])
            else:
                f = np.array([x[L - 24 + h % 24] for h in range(H)])
            d = (f - y) / sd[j]
            se += (d * d).sum()
            ae += np.abs(d).sum()
            n += H
    return se / n, ae / n


@pytest.mark.parametrize("name", ["ETTh1", "ETTh2"])
@pytest.mark.parametrize("H", [24, 96])
def test_naive_numbers_match_independent_reference(bundle, raw_csv, name, H):
    n = bundle.norms[name]
    for kind, cls in (("persistence", Persistence), ("seasonal_naive", SeasonalNaive)):
        m = evaluate(cls(L, H), bundle[name], "test", n, n).metrics["all"]
        ref_mse, ref_mae = _reference_naive(raw_csv[name]["values"], H, kind)
        assert m["mse"] == pytest.approx(ref_mse, rel=1e-6)
        assert m["mae"] == pytest.approx(ref_mae, rel=1e-6)


def test_project_setting_reference_numbers(raw_csv):
    """PLAN D12 figures for H=24 on ETTh1 test, from the independent reference."""
    p, _ = _reference_naive(raw_csv["ETTh1"]["values"], 24, "persistence")
    s, _ = _reference_naive(raw_csv["ETTh1"]["values"], 24, "seasonal_naive")
    assert p == pytest.approx(1.222, abs=5e-4)
    assert s == pytest.approx(0.424, abs=5e-4)


def test_evaluator_matches_direct_computation(bundle):
    """Hand-build the D4 path for seasonal-naive on ETTh2 test, using ETTh1 as the source."""
    s2, n1, n2 = bundle["ETTh2"], bundle.norms["ETTh1"], bundle.norms["ETTh2"]
    r = evaluate(SeasonalNaive(L, 24), s2, "test", source_norm=n1, eval_norm=n2)
    idx = make_windows("ETTh2", "test", L, 24)
    xr, yr = gather(s2.values, idx)
    pred_raw = xr[:, -24:]  # affine-equivariant model: raw forecast is independent of source stats
    sd = n2.std[idx.var][:, None]
    # Models run in float32, so allow float32 rounding (in z-units of the evaluated dataset).
    np.testing.assert_allclose((r.pred_raw - pred_raw) / sd, 0, atol=2e-6)
    np.testing.assert_array_equal(r.target_raw, yr)
    expected_mse = np.mean(((pred_raw - yr) / sd) ** 2)
    assert r.metrics["all"]["mse"] == pytest.approx(expected_mse, rel=1e-5)
    assert r.source == "ETTh1" and r.dataset == "ETTh2"


class _Constant(Forecaster):
    """Forecasts z = c regardless of input: exposes which statistics map z to raw."""

    def __init__(self, c):
        super().__init__(L, 24)
        self.c = c

    def _forward(self, x, alpha):
        return torch.full((x.shape[0], self.H), self.c, dtype=x.dtype, device=x.device)


def test_evaluator_uses_source_stats_for_model_and_eval_stats_for_metrics(bundle):
    s2, n1, n2 = bundle["ETTh2"], bundle.norms["ETTh1"], bundle.norms["ETTh2"]
    r = evaluate(_Constant(0.5), s2, "test", source_norm=n1, eval_norm=n2)
    var = r.index.var
    np.testing.assert_allclose(r.pred_raw[:, 0], n1.mean[var] + 0.5 * n1.std[var], rtol=1e-6)
    np.testing.assert_allclose(r.pred_z, n2.to_z(r.pred_raw, var), rtol=1e-12)


def test_evaluator_rejects_non_train_normalizer(bundle):
    from weight_agnostic.data.splits import SPLITS

    leaky = Normalizer.fit(bundle["ETTh1"], SPLITS["test"])
    for src, ev in ((leaky, bundle.norms["ETTh1"]), (bundle.norms["ETTh1"], leaky)):
        with pytest.raises(ValueError, match="only train"):
            evaluate(Persistence(L, 24), bundle["ETTh1"], "test", src, ev)


def test_evaluator_rejects_wrong_eval_norm(bundle):
    with pytest.raises(ValueError, match="own train statistics"):
        evaluate(Persistence(L, 24), bundle["ETTh2"], "test", bundle.norms["ETTh1"], bundle.norms["ETTh1"])


def test_evaluator_restores_training_mode(bundle):
    m = Persistence(L, 24).train()
    evaluate(m, bundle["ETTh1"], "val", bundle.norms["ETTh1"], bundle.norms["ETTh1"])
    assert m.training


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_evaluator_cpu_gpu_agree(bundle):
    n = bundle.norms["ETTh1"]
    a = evaluate(SeasonalNaive(L, 24), bundle["ETTh1"], "test", n, n, device="cpu")
    b = evaluate(SeasonalNaive(L, 24).cuda(), bundle["ETTh1"], "test", n, n, device="cuda")
    np.testing.assert_array_equal(a.pred_raw, b.pred_raw)


def test_secondary_metric_on_etth2(bundle):
    n = bundle.norms["ETTh2"]
    r = evaluate(Persistence(L, 24), bundle["ETTh2"], "test", n, n)
    m = r.metrics
    assert m["nonflat"]["n_excluded"] == int(r.flat_input.sum()) > 0
    assert m["nonflat"]["n_windows"] + m["nonflat"]["n_excluded"] == m["all"]["n_windows"]
