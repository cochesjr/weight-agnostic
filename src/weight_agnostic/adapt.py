"""Adaptation to the target station (PLAN Phase 6, D8, D26, D27): the recovery-curve runs.

A source final (a TCN-family model trained on one ETT dataset) is adapted on the N_a D8 windows of the
other dataset's val split and scored on that dataset's test split. Each adaptation is a derived run of the
final (``runner.derived_run``) in ``<final>/derived/recovery_<option>_n<N_a>/``.

**Options (D26)** and the parameters each updates (C = 128: P = 459,392, output layer 294,912):

* ``alpha``: the shared scale alpha, 1 parameter. Grid search over G (D23) minimizing the MSE on all N_a
  windows, ties as in D23.
* ``gain``: a scalar g on the inner forecast inside RevIN, prediction mu + sigma * g * f(z); 1 parameter.
  Closed-form least squares on all N_a windows.
* ``scores``: every layer's scores of a masked model (so the masks may change), weights and alpha fixed;
  P parameters.
* ``last``: the output layer as a free dense matrix initialized at its effective weights (alpha * W * M at
  alpha = 1 for masked models, W for dense), convolutions and masks frozen; 294,912 parameters.
* ``all``: every effective weight as a free dense tensor initialized at its current value (a masked model
  becomes a dense TCN); P parameters.

``last`` and ``all`` reparameterize the model as a dense ``TCN`` holding the effective weights
(``densified``): at the start of adaptation its forecasts equal the source model's bit for bit, because a
masked layer's forward weight is ``where(mask, 1.0 * W, 0)``, the same float32 tensor.

**Protocol (D27).** Gradient options: full-batch Adam, at most ``MAX_STEPS`` steps at alpha = 1, at the D15
lr of the parameter type (passed in by the caller). The N_a windows are split chronologically: the earliest
80% are fitted, the most recent 20% are the stopping slice, checked every ``CHECK_EVERY`` steps with
patience ``PATIENCE`` checks; the state with the lowest stopping-slice MSE is kept. *(Phase 6 note)* The
initial state (step 0) is the first check, so a run whose first steps only make the stopping slice worse
returns the source model; strict improvement is required, as in ``train.EarlyStopping``. One-parameter
options fit on all N_a windows. Every loss is the D14 loss: MSE in the source dataset's z-units (the model's
own input and output units), float32 for gradients, float64 for every reported or compared value.

The adapted model (``Adapted``) is checkpointed and reloaded into a freshly built model (``build_adapted``,
from the parent config and the option alone) before target test is scored; the reloaded model must
reproduce the logged adaptation criterion exactly, as in ``runner.train_run``.

**Protocol v2 (D34, Phase 8)**, derived-run kind ``recovery2`` in ``<final>/derived/recovery2_<option>_n<N_a>/``
with its own ``VERSION2`` (the D27 runs are kept unchanged): N_a in {50, 200, 1000, 5000}, every option fits
all N_a windows, and the gradient options stop on a fixed stopping block S of earlier target-val windows
(starting at least L + H rows before every fit window, so no row is shared), at the lr of a fixed grid with the lowest best-S
MSE (``stopping_index``, ``adapt2``, ``run_recovery2``).

**Recovery without RevIN (D36, Phase 8)**: the same ``recovery2`` runs on the D30 RevIN-off finals (bare
``TCN`` / ``MaskedTCN`` parents, ``revin: False``), options alpha, gain, scores and all (``d36_pairs``). The
adapted model wraps the bare network, and the gain is a scalar on its output: prediction g * f(x; alpha = 1)
in source z-units, fitted in closed form as D27's gain. Their configs carry ``revin: False`` (and, for the
gain, ``gain_form``); every RevIN-on config is unchanged.
"""

from __future__ import annotations

import copy
import io
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from weight_agnostic.alpha_modes import ALPHA_GRID, EVAL_BATCH, choose_alpha_star, tcn_core
from weight_agnostic.data.ett import DATASETS, ETTSeries
from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.windows import WindowIndex, gather, make_windows
from weight_agnostic.evaluate import PreparedSplit
from weight_agnostic.models.base import Forecaster
from weight_agnostic.models.masked_tcn import MaskedTCN
from weight_agnostic.models.registry import build_model
from weight_agnostic.models.revin import RevIN
from weight_agnostic.models.tcn import TCN
from weight_agnostic.provenance import CHECKPOINT_FILE, sha256_bytes

OPTIONS = ("alpha", "gain", "scores", "last", "all")
GRADIENT_OPTIONS = ("scores", "last", "all")
N_A = (50, 200, 1000)  # D27; N_a = 0 is the source model at alpha = 1 and needs no run
FIT_NUM, FIT_DEN = 4, 5  # the earliest 80% of the N_a windows are fitted, the latest 20% stop
MAX_STEPS = 500
CHECK_EVERY = 10
PATIENCE = 5  # checks
KIND = "recovery"
# Part of the derived config, so resume recomputes after a change to the logic. Bump it whenever a change
# to this module could change a recorded number.
VERSION = 1
ADAPT_SPLIT = "val"  # D8: the adaptation windows come from target val
EVAL_SPLIT = "test"


def target_of(train_dataset: str) -> str:
    (tgt,) = [d for d in DATASETS if d != train_dataset]
    return tgt


def setting_of(train_dataset: str) -> str:
    """D7: ETTh1 -> ETTh2 is the main setting, ETTh2 -> ETTh1 the reverse one."""
    return {"ETTh1": "main", "ETTh2": "reverse"}[train_dataset]


SEEDS = (0, 1, 2, 3, 4)
SETTINGS = {"main": "ETTh1", "reverse": "ETTh2"}  # D7: setting -> training (source) dataset
DENSE_LABEL = "tcn_C128"
HEADLINE_MASKED = ("masked2_C128_k50", "masked3_C128_k50", "masked4_C128_k50")  # D24


def options_of(label: str) -> list[str]:
    """D26 options of a source model: gain for dense models only, scores for masked ones only."""
    masked = label.startswith("masked")
    return [o for o in OPTIONS if (o != "scores" or masked) and (o != "gain" or not masked)]


def recovery_pairs(matched: str) -> list[tuple[str, str]]:
    """The 20 (label, option) pairs of D27 in priority order: condition (4) and the dense output-gain
    controls first (its alpha-only option, the gains, then its other options), then dense C = 128, the
    matched model, and conditions (2) and (3)."""
    c4 = "masked4_C128_k50"
    out = [(c4, "alpha"), (DENSE_LABEL, "gain"), (matched, "gain"), (c4, "all"), (c4, "scores"), (c4, "last")]
    for label in (DENSE_LABEL, matched, *HEADLINE_MASKED[:2]):
        out += [(label, o) for o in options_of(label) if (label, o) not in out]
    if len(out) != len(set(out)) or len(out) != 20:
        raise AssertionError(out)
    return out


def run_name(option: str, n_a: int) -> str:
    """The derived-run directory name under <final>/derived/."""
    return f"{KIND}_{option}_n{n_a}"


# ---------------------------------------------------------------- D8 windows


def adaptation_index(target: str, n_a: int, L: int, H: int) -> WindowIndex:
    """D8: the ``n_a`` most recent target-val windows, in canonical (start, variable) order.

    ``make_windows`` returns every val window in that order, the last target ending at the val/test border,
    so the D8 windows are its last ``n_a`` entries.
    """
    idx = make_windows(target, ADAPT_SPLIT, L, H)
    if not 0 < n_a <= len(idx):
        raise ValueError(f"N_a must be in 1..{len(idx)}, got {n_a}")
    keep = np.zeros(len(idx), dtype=bool)
    keep[len(idx) - n_a :] = True
    return idx.subset(keep)


def n_fit(n_a: int) -> int:
    """How many of the N_a windows (the earliest) are fitted by the gradient options."""
    return FIT_NUM * n_a // FIT_DEN


@dataclass(frozen=True, eq=False)
class AdaptWindows:
    """Adaptation windows on the device, inputs and targets in the source dataset's z-units (the model's)."""

    index: WindowIndex
    x: torch.Tensor  # (N, L) float32
    y: torch.Tensor  # (N, H) float32: gradient targets
    y64: torch.Tensor  # (N, H) float64: every reported loss

    def __len__(self) -> int:
        return len(self.index)

    def part(self, sl: slice) -> AdaptWindows:
        sel = np.zeros(len(self), dtype=bool)
        sel[sl] = True
        return AdaptWindows(self.index.subset(sel), self.x[sl], self.y[sl], self.y64[sl])

    def split(self) -> tuple[AdaptWindows, AdaptWindows]:
        """(fitted, stopping): the earliest 80% and the most recent 20%, chronologically (D27)."""
        k = n_fit(len(self))
        if not 0 < k < len(self):
            raise ValueError(f"N_a = {len(self)} is too small to split into fitted and stopping windows")
        return self.part(slice(0, k)), self.part(slice(k, None))


def adaptation_windows(series: ETTSeries, source_norm: Normalizer, n_a: int, L: int, H: int,
                       device: torch.device | str) -> AdaptWindows:  # fmt: skip
    """The D8 windows of ``series`` (the target dataset), z-scored with the source's train statistics."""
    return z_windows(series, source_norm, adaptation_index(series.name, n_a, L, H), device)


def z_windows(series: ETTSeries, source_norm: Normalizer, index: WindowIndex, device: torch.device | str) -> AdaptWindows:
    """The windows ``index`` of ``series``, z-scored with the source's train statistics, on ``device``."""
    if source_norm.split != "train":
        raise ValueError("the source normalizer must be fitted on train")
    if index.dataset != series.name:
        raise ValueError(f"windows of {index.dataset} cannot be cut from {series.name}")
    x_raw, y_raw = gather(series.values, index)
    x = torch.as_tensor(source_norm.to_z(x_raw, index.var), dtype=torch.float32, device=device)
    y64 = torch.as_tensor(source_norm.to_z(y_raw, index.var), dtype=torch.float64, device=device)
    return AdaptWindows(index=index, x=x, y=y64.float(), y64=y64)


# ---------------------------------------------------------------- the adapted model


class Adapted(Forecaster):
    """A RevIN-wrapped TCN-family model with a fixed shared scale ``alpha`` and an output gain ``gain``
    inside RevIN: prediction = mu + sigma * gain * f(z; alpha). With alpha = gain = 1 it computes exactly
    what the wrapped model computes at alpha = 1. A bare TCN-family model (RevIN off, D30 parents of D36) is
    wrapped the same way with the gain on the network output: prediction = gain * f(x; alpha). alpha and
    gain are kept as python floats for the forward pass (no host sync) and mirrored in float64 buffers, so a
    checkpoint holds the whole adapted model; a loaded state dict sets the floats from the buffers.

    The forward pass takes no alpha (``supports_alpha`` is False): adaptation fixes it.
    """

    supports_alpha = False

    def __init__(self, base: Forecaster, option: str):
        if option not in OPTIONS:
            raise ValueError(f"option must be one of {OPTIONS}, got {option!r}")
        tcn_core(base)  # a TCN-family model, RevIN-wrapped (D6) or bare (D30, D36)
        super().__init__(base.L, base.H)
        self.base, self.option = base, option
        self.revin = isinstance(base, RevIN)
        self.register_buffer("adapt_option", torch.tensor(OPTIONS.index(option), dtype=torch.int64))
        self.register_buffer("adapt_alpha", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("adapt_gain", torch.tensor(1.0, dtype=torch.float64))
        self._alpha = self._gain = 1.0
        self.register_load_state_dict_post_hook(lambda module, _keys: module._sync())

    def _sync(self) -> None:
        if int(self.adapt_option) != OPTIONS.index(self.option):
            raise ValueError(f"state is for option {OPTIONS[int(self.adapt_option)]!r}, model is {self.option!r}")
        self._alpha, self._gain = float(self.adapt_alpha), float(self.adapt_gain)

    @property
    def alpha(self) -> float:
        return self._alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        self._alpha = float(value)
        self.adapt_alpha.fill_(self._alpha)

    @property
    def gain(self) -> float:
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        self._gain = float(value)
        self.adapt_gain.fill_(self._gain)

    def inner_forecast(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """f(z; alpha) and the RevIN statistics of ``x`` (RevIN-wrapped models only)."""
        if not self.revin:
            raise TypeError("a bare model has no inner forecast; its gain scales network_output")
        z, stats = self.base.normalize(x)
        return self.base.inner(z, alpha=self._alpha), stats

    def network_output(self, x: torch.Tensor) -> torch.Tensor:
        """f(x; alpha) of a bare model (D36): the forecast before the gain, in source z-units."""
        if self.revin:
            raise TypeError("a RevIN-wrapped model's gain sits inside RevIN; use inner_forecast")
        return self.base(x, alpha=self._alpha)

    def _forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        if not self.revin:  # D36: the gain on the bare network output
            return self.base(x, alpha=self._alpha) * self._gain  # f * 1.0 is f exactly
        z, stats = self.base.normalize(x)
        f = self.base.inner(z, alpha=self._alpha)
        return self.base.denormalize(f * self._gain, stats)  # f * 1.0 is f exactly

    def describe(self) -> dict:
        d = {"class": "Adapted", "option": self.option, "alpha": self.alpha, "gain": self.gain, "L": self.L,
             "H": self.H, "n_params": sum(p.numel() for p in self.parameters()), "base": self.base.describe()}
        if not self.revin:  # RevIN-on descriptions are unchanged
            d["revin"] = False
        return d


def _fresh_tcn(core: TCN) -> TCN:
    with torch.random.fork_rng(devices=[]):  # its random init is overwritten; leave the global RNG alone
        return TCN(core.L, core.H, width=core.width, kernel=core.kernel, dilations=core.dilations)


@torch.no_grad()
def densified(model: Forecaster) -> Forecaster:
    """A dense TCN whose weights are ``model``'s effective weights at alpha = 1 (D26), in RevIN if ``model``
    is (a bare model gives a bare dense TCN: D36)."""
    core = tcn_core(model)
    dense = _fresh_tcn(core).to(core.weights()[0].device)
    for w, e in zip(dense.weights(), core.effective_weights(1.0)):
        w.copy_(e.detach())
    return RevIN(dense, eps=model.eps) if isinstance(model, RevIN) else dense


def build_adapted(parent_config: dict, option: str) -> Adapted:
    """A fresh ``Adapted`` model of ``option``'s structure for a parent of ``parent_config``, to load an
    adapted checkpoint into: the parent's model for alpha, gain, and scores, a dense TCN of the parent's
    width for last and all (in RevIN exactly when the parent is)."""
    with torch.random.fork_rng(devices=[]):
        base = build_model(parent_config["model"], parent_config["L"], parent_config["H"],
                           revin=parent_config["revin"], model_kwargs=parent_config.get("model_kwargs"))  # fmt: skip
    if option in ("last", "all"):
        dense = _fresh_tcn(tcn_core(base))
        base = RevIN(dense, eps=base.eps) if isinstance(base, RevIN) else dense
    m = Adapted(base, option)
    set_trainable(m)
    return m


def trainable(model: Adapted) -> list[torch.nn.Parameter]:
    """The tensors gradient adaptation updates (empty for the one-parameter options)."""
    core = tcn_core(model.base)
    if model.option == "scores":
        if not isinstance(core, MaskedTCN):
            raise TypeError("the scores option needs a masked model")
        return list(core.scores)
    if model.option == "last":
        if isinstance(core, MaskedTCN):
            raise TypeError("last-layer adaptation runs on the densified model")
        return [core.out]
    if model.option == "all":
        if isinstance(core, MaskedTCN):
            raise TypeError("all-weights adaptation runs on the densified model")
        return list(core.weights())
    return []


def set_trainable(model: Adapted) -> None:
    keep = {id(p) for p in trainable(model)}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)


def n_updated(model: Adapted) -> int:
    """The number of parameters ``model.option`` can change (D26)."""
    return 1 if model.option in ("alpha", "gain") else sum(p.numel() for p in trainable(model))


def updated_names(model: Adapted) -> set[str]:
    """State-dict names of the tensors gradient adaptation may change (alpha and gain are ``adapt_*`` buffers)."""
    ids = {id(p) for p in trainable(model)}
    return {n for n, p in model.named_parameters() if id(p) in ids}


# ---------------------------------------------------------------- adaptation


@dataclass(frozen=True)
class AdaptConfig:
    lr: float | None = None  # gradient options only: the D15 lr of the parameter type
    max_steps: int = MAX_STEPS
    check_every: int = CHECK_EVERY
    patience: int = PATIENCE

    def to_dict(self) -> dict:
        return {"lr": self.lr, "max_steps": self.max_steps, "check_every": self.check_every,
                "patience": self.patience}  # fmt: skip


@torch.no_grad()
def window_mse(model: Forecaster, w: AdaptWindows, alpha: float | None = None) -> torch.Tensor:
    """float64 MSE of ``model`` on ``w`` (a 0-d device tensor, no host sync); one batch (N_a <= 5000)."""
    pred = model(w.x) if alpha is None else model(w.x, alpha=alpha)
    return ((pred.double() - w.y64) ** 2).mean()


def adaptation_criterion(model: Adapted, windows: AdaptWindows, stop: AdaptWindows | None = None) -> float:
    """The value an adapted model is chosen by: the stopping MSE for gradient options (D27: the latest 20%
    of the N_a windows; D34: the stopping block ``stop``), the MSE on all N_a windows for alpha and gain. A
    reloaded checkpoint must reproduce it exactly."""
    if model.option in GRADIENT_OPTIONS:
        w = windows.split()[1] if stop is None else stop
    else:
        w = windows
    return float(window_mse(model, w))


@torch.no_grad()
def closed_form_gain(model: Adapted, w: AdaptWindows) -> float:
    """argmin_g sum (mu + sigma * g * f - y)^2 over every window and step, in float64 (D27). For a bare model
    (D36), argmin_g sum (g * f - y)^2 with f the network output."""
    if model.revin:
        f, (mu, sigma) = model.inner_forecast(w.x)
        a = sigma.double() * f.double()
        b = w.y64 - mu.double()
    else:
        a, b = model.network_output(w.x).double(), w.y64
    den = (a * a).sum()
    if not float(den) > 0:
        raise FloatingPointError("the forecast the gain scales is zero on every adaptation window")
    return float((a * b).sum() / den)


def starting_model(model: Forecaster, option: str) -> Adapted:
    """The unadapted ``Adapted`` form of ``model`` for ``option`` (alpha = gain = 1; densified for last and
    all), in eval mode, on a copy: ``model`` is not modified."""
    base = densified(model) if option in ("last", "all") else copy.deepcopy(model)
    m = Adapted(base, option)
    set_trainable(m)
    m.eval()
    return m


def _fit_one_parameter(m: Adapted, windows: AdaptWindows) -> dict:
    """alpha: the grid argmin over G with the D23 ties; gain: closed-form least squares. Both on every window."""
    if m.option == "alpha":
        losses = torch.stack([window_mse(m.base, windows, alpha=a) for a in ALPHA_GRID]).tolist()
        by_alpha = dict(zip(ALPHA_GRID, losses))
        m.alpha = choose_alpha_star(by_alpha)
        return {"alpha": m.alpha, "grid_mse": {f"{a:g}": v for a, v in by_alpha.items()}}
    if m.option == "gain":
        m.gain = closed_form_gain(m, windows)
        return {"gain": m.gain}
    raise ValueError(f"{m.option!r} is not a one-parameter option")


def adapt(model: Forecaster, option: str, windows: AdaptWindows, cfg: AdaptConfig) -> tuple[Adapted, dict]:
    """Adapt a copy of ``model`` (a TCN-family source model, RevIN-wrapped or bare; it is not modified) with
    ``option`` on ``windows``. Returns the adapted model (eval mode) and a log."""
    m = starting_model(model, option)
    log: dict = {"option": option, "n_a": len(windows), "n_updated": n_updated(m)}
    if option in GRADIENT_OPTIONS:
        log.update(_gradient(m, windows, cfg))
    else:
        log.update(_fit_one_parameter(m, windows))
    log["criterion"] = adaptation_criterion(m, windows)
    return m, log


def _gradient(m: Adapted, windows: AdaptWindows, cfg: AdaptConfig) -> dict:
    """D27: fit the earliest 80% of the N_a windows, stop on the latest 20%."""
    fit, stop = windows.split()
    return {"n_fit": len(fit), "n_stop": len(stop), **descend(m, fit, stop, cfg)}


def descend(m: Adapted, fit: AdaptWindows, stop: AdaptWindows, cfg: AdaptConfig, record_nonfinite: bool = False) -> dict:
    """Full-batch Adam on ``fit`` at ``cfg.lr``, early-stopped on ``stop``; ``m`` ends in its best state.

    The initial state is the first check and a later one replaces it only if it strictly improves (Phase 6
    note 3). A non-finite fit loss raises, unless ``record_nonfinite`` (D34's lr grid: a diverging grid point
    keeps its best finite state and is scored by it; its non-finite values are logged as None, the step
    where they began as ``first_nonfinite_step``).
    """
    if cfg.lr is None or not cfg.lr > 0:
        raise ValueError(f"gradient adaptation needs a positive lr, got {cfg.lr}")
    params = trainable(m)
    opt = torch.optim.Adam(params, lr=cfg.lr)
    names = updated_names(m)

    def snapshot() -> dict:
        return {n: p.detach().clone() for n, p in m.named_parameters() if n in names}

    best, best_step, bad = float(window_mse(m, stop)), 0, 0
    best_state = snapshot()
    checks = [{"step": 0, "stop_mse": best}]
    train_loss = torch.empty(cfg.max_steps, dtype=torch.float64, device=fit.x.device)
    step = 0
    m.train()
    for step in range(1, cfg.max_steps + 1):
        loss = F.mse_loss(m(fit.x), fit.y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        train_loss[step - 1] = loss.detach()  # stays on the device: no host sync per step
        if step % cfg.check_every == 0:
            v = float(window_mse(m, stop))  # one sync per check
            checks.append({"step": step, "stop_mse": v})
            if v < best:  # strict, as train.EarlyStopping; False for NaN
                best, best_step, bad = v, step, 0
                best_state = snapshot()
            else:
                bad += 1
            if bad >= cfg.patience:
                break
    m.eval()
    losses = train_loss[:step].tolist()
    extra = {}
    if not all(math.isfinite(v) for v in losses) and not record_nonfinite:
        raise FloatingPointError(f"non-finite adaptation loss within {step} steps")
    bad_steps = [i + 1 for i, v in enumerate(losses) if not math.isfinite(v)] if record_nonfinite else []
    bad_steps += [c["step"] for c in checks if record_nonfinite and not math.isfinite(c["stop_mse"])]
    if bad_steps:  # null every non-finite value (records are strict JSON), e.g. a check after the last step
        extra["first_nonfinite_step"] = min(bad_steps)
        losses = [v if math.isfinite(v) else None for v in losses]
        checks = [{**c, "stop_mse": c["stop_mse"] if math.isfinite(c["stop_mse"]) else None} for c in checks]
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in names:
                p.copy_(best_state[n])
    for p in params:
        p.grad = None
    return {"steps_run": step, "best_step": best_step, "stopped_early": bad >= cfg.patience, "best_stop_mse": best,
            "checks": checks, "fit_loss_before_step": losses, **extra}  # fmt: skip


def frozen_differences(source: Forecaster, adapted: Adapted) -> list[str]:
    """State tensors outside ``adapted.option`` that differ (bitwise) from the source's (D26 gate). The
    reference is the source model itself, or its densified form for last and all."""
    ref = densified(source) if adapted.option in ("last", "all") else source
    ref_sd = ref.state_dict()
    got = {k.removeprefix("base."): v for k, v in adapted.state_dict().items() if not k.startswith("adapt_")}
    upd = {k.removeprefix("base.") for k in updated_names(adapted)}
    if set(got) != set(ref_sd):
        return sorted(set(got) ^ set(ref_sd))
    return [k for k in sorted(got) if k not in upd and not torch.equal(got[k].cpu(), ref_sd[k].cpu())]


# ---------------------------------------------------------------- the derived run


def recovery_config(parent_ref: dict, parent_config: dict, option: str, n_a: int, lr: float | None,
                    lr_source: str | None) -> dict:  # fmt: skip
    """The derived run's config: its parent (``runner.parent_reference``), option, N_a, and every D27 setting."""
    if option not in OPTIONS or n_a not in N_A:
        raise ValueError(f"option {option!r} / N_a {n_a} not in D26 / D27")
    if (option in GRADIENT_OPTIONS) != (lr is not None):
        raise ValueError(f"{option}: an lr is needed exactly for the gradient options")
    src = parent_config["train_dataset"]
    return {"phase": 6, "experiment": KIND, "kind": KIND, "version": VERSION, "parent": dict(parent_ref),
            "option": option, "n_a": n_a, "setting": setting_of(src), "source": src, "target": target_of(src),
            "windows": {"dataset": target_of(src), "split": ADAPT_SPLIT,
                        "rule": "D8: the N_a most recent target-val windows, (start, variable) order"},
            "lr": lr, "lr_source": lr_source,
            "gradient": {"max_steps": MAX_STEPS, "check_every": CHECK_EVERY, "patience": PATIENCE,
                         "fit_share": [FIT_NUM, FIT_DEN], "initial_state_is_a_check": True,
                         "full_batch": True, "optimizer": "adam"},
            "alpha_grid": list(ALPHA_GRID), "loss": "MSE in source-dataset z-units (D14)",
            "eval": [target_of(src), EVAL_SPLIT], "eval_batch": EVAL_BATCH}  # fmt: skip


def eval_key(parent_config: dict, option: str, n_a: int) -> str:
    src = parent_config["train_dataset"]
    return f"{target_of(src)}_{EVAL_SPLIT}_H{parent_config['H']}_from-{src}_{option}_n{n_a}"


def run_recovery(ctx, windows: AdaptWindows | None = None, prepared: PreparedSplit | None = None,
                 save_predictions: bool = True) -> None:  # fmt: skip
    """``runner.derived_run`` body: adapt, checkpoint, reload, check, score target test.

    ``windows`` and ``prepared`` (the target-test ``PreparedSplit``) may be passed in to share them across
    runs of one source dataset; they are built here otherwise and must match the config either way.
    """
    cfg, pcfg = ctx.config, ctx.parent["config"]
    src, tgt, L, H = pcfg["train_dataset"], cfg["target"], pcfg["L"], pcfg["H"]
    if cfg["source"] != src or tgt != target_of(src):
        raise ValueError("config's source and target do not match the parent")
    if not pcfg["revin"]:
        raise ValueError("D27 recovery runs on RevIN parents only; RevIN-off parents run recovery2 (D36)")
    bundle, device, rec = ctx.bundle, ctx.device, ctx.recorder
    if windows is None:
        windows = adaptation_windows(bundle[tgt], bundle.norms[src], cfg["n_a"], L, H, device)
    want = adaptation_index(tgt, cfg["n_a"], L, H)
    if not (np.array_equal(windows.index.start, want.start) and np.array_equal(windows.index.var, want.var)):
        raise ValueError("adaptation windows are not the config's D8 windows")
    if prepared is None:
        prepared = PreparedSplit(bundle[tgt], EVAL_SPLIT, bundle.norms[src], bundle.norms[tgt], L, H, device)
    if (prepared.dataset, prepared.split, prepared.source_norm.dataset) != (tgt, EVAL_SPLIT, src):
        raise ValueError("prepared split is not the config's target test")

    acfg = AdaptConfig(lr=cfg["lr"], max_steps=cfg["gradient"]["max_steps"],
                       check_every=cfg["gradient"]["check_every"], patience=cfg["gradient"]["patience"])  # fmt: skip
    adapted, log = adapt(ctx.model, cfg["option"], windows, acfg)
    _checkpoint_reload_score(ctx, adapted, log, lambda m: adaptation_criterion(m, windows), prepared,
                             {"windows": window_span(windows)}, save_predictions)  # fmt: skip


def _checkpoint_reload_score(ctx, adapted: Adapted, log: dict, criterion, prepared: PreparedSplit, spans: dict,
                             save_predictions: bool) -> None:  # fmt: skip
    """The end of every recovery run: check the frozen tensors bitwise, checkpoint, reload the checkpoint
    (SHA-256 verified) into a fresh ``build_adapted`` model, which must reproduce ``log["criterion"]``
    exactly (``criterion(model)``) and pass the frozen check again; only then score target test."""
    cfg, pcfg, rec = ctx.config, ctx.parent["config"], ctx.recorder
    if diff := frozen_differences(ctx.model, adapted):
        raise RuntimeError(f"tensors outside option {cfg['option']!r} changed: {diff}")
    rec.save_checkpoint(adapted, option=cfg["option"], n_a=cfg["n_a"], criterion=log["criterion"])
    del adapted  # nothing below may use the in-memory model

    data = (rec.run_dir / CHECKPOINT_FILE).read_bytes()
    if sha256_bytes(data) != rec.record["checkpoint"]["sha256"]:
        raise RuntimeError("checkpoint file does not match the SHA-256 in the record")
    fresh = build_adapted(pcfg, cfg["option"]).to(ctx.device)
    fresh.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["state_dict"])
    fresh.eval()
    if (got := criterion(fresh)) != log["criterion"]:
        raise RuntimeError(f"reloaded adapted model's criterion {got!r} != logged {log['criterion']!r}")
    if (cfg["option"] != "alpha" and fresh.alpha != 1.0) or (cfg["option"] != "gain" and fresh.gain != 1.0):
        raise RuntimeError(f"option {cfg['option']!r} changed a scale it does not own: alpha {fresh.alpha}, "
                           f"gain {fresh.gain}")  # fmt: skip
    if diff := frozen_differences(ctx.model, fresh):
        raise RuntimeError(f"reloaded tensors outside option {cfg['option']!r} differ from the source: {diff}")
    rec.set_summary("adaptation", {**log, **spans, "alpha_used": fresh.alpha, "gain_used": fresh.gain})
    r = prepared.evaluate(fresh, 1.0, EVAL_BATCH)
    rec.add_evaluation(r, save_predictions=save_predictions, key=eval_key(pcfg, cfg["option"], cfg["n_a"]),
                       extra={"option": cfg["option"], "n_a": cfg["n_a"]})  # fmt: skip


def window_span(w: AdaptWindows) -> dict:
    """First and last start, the end (exclusive row) of the last target, and the count of ``w``."""
    s = w.index.start
    return {"first_start": int(s[0]), "last_start": int(s[-1]), "last_target_end": int(s[-1] + w.index.L + w.index.H),
            "n": len(w)}  # fmt: skip


# ================================================================ recovery protocol v2 (PLAN Phase 8, D34)
#
# Fit windows: the D8 windows, N_a in N_A2, every one of them fitted by every option (no 80/20 split). The
# gradient options stop on a fixed stopping block S of target-val windows whose starts are at least L + H
# before the start of the earliest of the MAX(N_A2) most recent windows: no input or target cell of S is in any fit window
# at any N_a, and S is the same for every N_a, option, model and seed of a setting. Gradient options run the
# D27 descent (full-batch Adam at alpha = 1, S checked every CHECK_EVERY steps, patience PATIENCE checks,
# initial state a check, strict improvement, best-S state kept) at every lr of a fixed grid, at most
# MAX_STEPS2 steps each; the lr with the lowest best-S MSE is chosen, ties to the smaller lr. One-parameter
# options are D27's, on all N_a fit windows.

KIND2 = "recovery2"
VERSION2 = 1  # recovery2's own version (part of its config); bump on any change that could change its numbers
N_A2 = (50, 200, 1000, 5000)
STOP_N = 1000  # |S|
STOP_BEFORE = max(N_A2)  # S ends L + H rows before the earliest of this many most recent val windows
MAX_STEPS2 = 1000
LR_GRID2 = {"scores": (1e-4, 3e-4, 1e-3, 3e-3), "last": (1e-5, 3e-5, 1e-4, 3e-4), "all": (1e-5, 3e-5, 1e-4, 3e-4)}
SEEDS2 = tuple(range(20))
EXTRA_SEEDS = tuple(range(5, 20))  # D35's extra finals: the H2 pairs only


def h2_pairs(matched: str) -> list[tuple[str, str]]:
    """The (label, option) pairs D35's H2 statistic reads, in queue order: condition (4)'s alpha and all
    weights, the dense and matched output gains, condition (4)'s scores. The only pairs of seeds 5-19."""
    c4 = HEADLINE_MASKED[2]
    return [(c4, "alpha"), (c4, "all"), (DENSE_LABEL, "gain"), (matched, "gain"), (c4, "scores")]


def recovery2_pairs(matched: str, seed: int) -> list[tuple[str, str]]:
    """D34's (label, option) pairs of one seed: the 20 D27 pairs for seeds 0-4 (the H2 pairs first, then
    the rest in D27 order), the H2 pairs for seeds 5-19."""
    if seed not in SEEDS2:
        raise ValueError(f"D34 seeds are {SEEDS2[0]}-{SEEDS2[-1]}, got {seed}")
    h2 = h2_pairs(matched)
    return h2 if seed in EXTRA_SEEDS else h2 + [x for x in recovery_pairs(matched) if x not in h2]


# D36: recovery2 on the D30 RevIN-off finals (seeds 0-4, both settings). Labels are D30's.
NOREVIN = "_norevin"  # D30's label suffix
D36_OPTIONS = ("alpha", "gain", "scores", "all")  # alpha all four, gain dense, scores (2)-(4), all all four
D36_SEEDS = SEEDS


def d36_h2_pairs() -> list[tuple[str, str]]:
    """The D36 pairs the D35 H2 statistic reads, in queue order: condition (4)'s alpha and all weights, the
    dense C = 128 output gain, condition (4)'s scores (as ``h2_pairs`` without the matched model)."""
    c4, dense = HEADLINE_MASKED[2] + NOREVIN, DENSE_LABEL + NOREVIN
    return [(c4, "alpha"), (c4, "all"), (dense, "gain"), (c4, "scores")]


def d36_pairs() -> list[tuple[str, str]]:
    """D36's 12 (label, option) pairs: the H2 pairs first, then dense C = 128, conditions (2) and (3)."""
    out = d36_h2_pairs()
    for label in (DENSE_LABEL, *HEADLINE_MASKED):
        out += [(label + NOREVIN, o) for o in options_of(label) if o in D36_OPTIONS and (label + NOREVIN, o) not in out]
    if len(out) != len(set(out)) or len(out) != 12:
        raise AssertionError(out)
    return out


def run_name2(option: str, n_a: int) -> str:
    """The derived-run directory name under <final>/derived/."""
    return f"{KIND2}_{option}_n{n_a}"


def stopping_index(target: str, L: int, H: int) -> WindowIndex:
    """D34's stopping block S: in the target's val windows in (start, variable) order, s* is the start of the
    earliest of the ``STOP_BEFORE`` most recent windows, and S is the last ``STOP_N`` windows whose start is
    at most s* - (L + H). Every S row (input or target) is then before s*, the first input row of any fit
    window at any N_a <= STOP_BEFORE."""
    idx = make_windows(target, ADAPT_SPLIT, L, H)
    if len(idx) < STOP_BEFORE:
        raise ValueError(f"{target} val has {len(idx)} windows, fewer than {STOP_BEFORE}")
    s_star = int(idx.start[len(idx) - STOP_BEFORE])
    eligible = np.flatnonzero(idx.start <= s_star - (L + H))  # a prefix: starts are sorted
    if len(eligible) < STOP_N:
        raise ValueError(f"only {len(eligible)} {target} val windows precede s* = {s_star} by L + H")
    keep = np.zeros(len(idx), dtype=bool)
    keep[eligible[-STOP_N:]] = True
    return idx.subset(keep)


def stopping_windows(series: ETTSeries, source_norm: Normalizer, L: int, H: int,
                     device: torch.device | str) -> AdaptWindows:  # fmt: skip
    """S of ``series`` (the target dataset), z-scored with the source's train statistics like the fit windows."""
    return z_windows(series, source_norm, stopping_index(series.name, L, H), device)


@dataclass(frozen=True)
class Adapt2Config:
    lrs: tuple[float, ...] = ()  # gradient options only: D34's grid, ascending
    max_steps: int = MAX_STEPS2
    check_every: int = CHECK_EVERY
    patience: int = PATIENCE


def adapt2(model: Forecaster, option: str, windows: AdaptWindows, stop: AdaptWindows,
           cfg: Adapt2Config) -> tuple[Adapted, dict]:  # fmt: skip
    """D34: adapt a copy of ``model`` (not modified) with ``option`` on all of ``windows`` (the N_a fit
    windows); gradient options stop on ``stop`` (S) and choose their lr from ``cfg.lrs``. Returns the
    adapted model (eval mode) and a log; for gradient options the log holds every grid point's log
    (``lr_grid``) and the chosen lr's, and the criterion is the chosen lr's best-S MSE."""
    log: dict = {"option": option, "n_a": len(windows)}
    if option not in GRADIENT_OPTIONS:
        m = starting_model(model, option)
        log.update(n_updated=n_updated(m), **_fit_one_parameter(m, windows))
        log["criterion"] = adaptation_criterion(m, windows, stop)
        return m, log
    lrs = tuple(float(lr) for lr in cfg.lrs)
    if not lrs or list(lrs) != sorted(set(lrs)) or not lrs[0] > 0:
        raise ValueError(f"the lr grid must be positive, distinct and ascending, got {cfg.lrs}")
    best, grid = None, []
    for lr in lrs:  # ascending, and a later lr must strictly improve: ties go to the smaller lr
        m = starting_model(model, option)
        g = descend(m, windows, stop, AdaptConfig(lr=lr, max_steps=cfg.max_steps, check_every=cfg.check_every,
                                                  patience=cfg.patience), record_nonfinite=True)  # fmt: skip
        grid.append({"lr": lr, **g})
        if best is None or g["best_stop_mse"] < best[1]["best_stop_mse"]:
            best = (m, grid[-1])
        del m
    m, g = best
    log.update(n_updated=n_updated(m), n_fit=len(windows), n_stop=len(stop), lr=g["lr"], best_step=g["best_step"],
               steps_run=g["steps_run"], best_stop_mse=g["best_stop_mse"], lr_grid=grid)  # fmt: skip
    log["criterion"] = adaptation_criterion(m, windows, stop)
    return m, log


def recovery2_config(parent_ref: dict, parent_config: dict, option: str, n_a: int) -> dict:
    """The ``recovery2`` derived run's config: its parent (``runner.parent_reference``), option, N_a, and
    every D34 setting (for gradient options, the lr grid; there is no single lr). A RevIN-off parent (D36)
    adds ``revin: False``, and for the gain its form, ``gain_form``."""
    if option not in OPTIONS or n_a not in N_A2:
        raise ValueError(f"option {option!r} / N_a {n_a} not in D26 / D34")
    src = parent_config["train_dataset"]
    gradient = option in GRADIENT_OPTIONS
    cfg = {"phase": 8, "experiment": KIND2, "kind": KIND2, "version": VERSION2, "parent": dict(parent_ref),
           "option": option, "n_a": n_a, "setting": setting_of(src), "source": src, "target": target_of(src),
           "windows": {"dataset": target_of(src), "split": ADAPT_SPLIT,
                       "rule": "D8: the N_a most recent target-val windows, (start, variable) order; all fitted"},
           "stop": {"dataset": target_of(src), "split": ADAPT_SPLIT, "n": STOP_N, "before": STOP_BEFORE,
                    "gap": "L + H",
                    "rule": "D34: s* = start of the earliest of the `before` most recent target-val windows; "
                            "S = the last n windows with start <= s* - (L + H)"} if gradient else None,
           "lr_grid": list(LR_GRID2[option]) if gradient else None,
           "lr_choice": "lowest best-S MSE, ties to the smaller lr" if gradient else None,
           "gradient": {"max_steps": MAX_STEPS2, "check_every": CHECK_EVERY, "patience": PATIENCE,
                        "fit": "all N_a windows", "initial_state_is_a_check": True, "strict_improvement": True,
                        "full_batch": True, "optimizer": "adam", "alpha": 1.0} if gradient else None,
           "alpha_grid": list(ALPHA_GRID), "loss": "MSE in source-dataset z-units (D14)",
           "eval": [target_of(src), EVAL_SPLIT], "eval_batch": EVAL_BATCH}  # fmt: skip
    if not parent_config["revin"]:  # D36: a RevIN-off (D30) parent; RevIN-on (D34) configs are unchanged
        cfg["revin"] = False
        if option == "gain":
            cfg["gain_form"] = "prediction g * f(x): a scalar on the bare network output, source z-units (D36)"
    return cfg


def _same_windows(w: AdaptWindows, want: WindowIndex) -> bool:
    return (w.index.dataset == want.dataset and np.array_equal(w.index.start, want.start)
            and np.array_equal(w.index.var, want.var))  # fmt: skip


def run_recovery2(ctx, windows: AdaptWindows | None = None, stop: AdaptWindows | None = None,
                  prepared: PreparedSplit | None = None, save_predictions: bool = True) -> None:  # fmt: skip
    """``runner.derived_run`` body of a ``recovery2`` run (D34): adapt, checkpoint, reload, check, score
    target test. ``windows`` (the N_a fit windows), ``stop`` (S) and ``prepared`` (the target-test
    ``PreparedSplit``) may be passed in to share them across runs of one source dataset; they are built
    here otherwise and must match the config either way."""
    cfg, pcfg = ctx.config, ctx.parent["config"]
    src, tgt, L, H = pcfg["train_dataset"], cfg["target"], pcfg["L"], pcfg["H"]
    if cfg["kind"] != KIND2 or cfg["source"] != src or tgt != target_of(src) or cfg.get("revin", True) != pcfg["revin"]:
        raise ValueError("config is not a recovery2 config of this parent")
    bundle, device = ctx.bundle, ctx.device
    if windows is None:
        windows = adaptation_windows(bundle[tgt], bundle.norms[src], cfg["n_a"], L, H, device)
    if stop is None:
        stop = stopping_windows(bundle[tgt], bundle.norms[src], L, H, device)
    if not _same_windows(windows, adaptation_index(tgt, cfg["n_a"], L, H)):
        raise ValueError("fit windows are not the config's D8 windows")
    if not _same_windows(stop, stopping_index(tgt, L, H)):
        raise ValueError("stopping windows are not D34's S")
    if not int(stop.index.target_rows().max()) < int(windows.index.input_rows().min()):
        raise AssertionError("S shares rows with the fit windows")  # guaranteed by stopping_index
    if prepared is None:
        prepared = PreparedSplit(bundle[tgt], EVAL_SPLIT, bundle.norms[src], bundle.norms[tgt], L, H, device)
    if (prepared.dataset, prepared.split, prepared.source_norm.dataset) != (tgt, EVAL_SPLIT, src):
        raise ValueError("prepared split is not the config's target test")

    g = cfg["gradient"] or {}
    acfg = Adapt2Config(lrs=tuple(cfg["lr_grid"] or ()), max_steps=g.get("max_steps", MAX_STEPS2),
                        check_every=g.get("check_every", CHECK_EVERY), patience=g.get("patience", PATIENCE))  # fmt: skip
    adapted, log = adapt2(ctx.model, cfg["option"], windows, stop, acfg)
    spans = {"windows": window_span(windows)}
    if cfg["option"] in GRADIENT_OPTIONS:
        spans["stop_windows"] = window_span(stop)
    _checkpoint_reload_score(ctx, adapted, log, lambda m: adaptation_criterion(m, windows, stop), prepared, spans,
                             save_predictions)  # fmt: skip
