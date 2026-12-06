"""Training loop (PLAN D14): MSE in global z-space, Adam, early stopping on source val.

The loss is the MSE between the model's forecast and the target, both in global
z-units of the training dataset (source-z). A RevIN-wrapped model returns
de-normalized (global-z) forecasts, so the loss never reweights windows by their
own variance.

All windows live on the training device as tensors (PLAN "Compute"); batches
index them directly, with no DataLoader. Batch order comes from a dedicated
generator seeded with the run seed, independent of the model-initialization draws.

Validation MSE is computed over every window of the val split in float64, the
same quantity ``evaluate()`` reports as the val split's all-variable MSE, so the
logged value can be checked against a reloaded checkpoint.

Shared-weight scale (PLAN D21): each batch is trained at an alpha drawn uniformly from
``TrainConfig.train_alphas``, using a dedicated CPU generator seeded from the run seed
(separate from the batch-order generator, so runs that differ only in their alphas see
the same batches). The early-stopping criterion is the mean val MSE over
``val_alphas``, one exact val pass per alpha. Both default to (1.0,), which trains and
stops exactly as before the fields existed and draws nothing.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from weight_agnostic.data.ett import ETTSeries
from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.windows import WindowIndex, gather, make_windows
from weight_agnostic.models.base import Forecaster
from weight_agnostic.provenance import make_generator

LR_SCHEDULES = ("constant", "ltsf_type1")
EVAL_BATCH = 8192  # same as evaluate()'s default, so val forecasts are computed identically


@dataclass(frozen=True)
class TrainConfig:
    """Optimization settings shared by every gradient-trained model (PLAN D14, D15).

    ``batch_size`` counts samples. With ``group_by_time`` a sample is one timestamp
    with all of its variables (the multivariate batching of the DLinear/Informer
    code); otherwise a sample is one univariate window.
    """

    lr: float
    batch_size: int
    max_epochs: int
    patience: int
    lr_schedule: str = "constant"
    group_by_time: bool = False
    drop_last: bool = False
    train_alphas: tuple[float, ...] = (1.0,)  # sampled uniformly per batch (D21)
    val_alphas: tuple[float, ...] = (1.0,)  # early stopping on the mean val MSE over these (D21)

    def __post_init__(self):
        for name in ("train_alphas", "val_alphas"):
            v = tuple(float(a) for a in getattr(self, name))  # JSON configs hold lists
            if not v or not all(math.isfinite(a) and a > 0 for a in v) or len(set(v)) != len(v):
                raise ValueError(f"{name} must be distinct positive finite values, got {getattr(self, name)!r}")
            object.__setattr__(self, name, v)
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {self.lr_schedule!r}")
        if not (self.lr > 0 and self.batch_size > 0 and self.max_epochs > 0 and self.patience > 0):
            raise ValueError(f"lr, batch_size, max_epochs, patience must be positive: {self}")

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    def lr_at(self, epoch: int) -> float:
        """Learning rate for 1-indexed ``epoch``.

        ``ltsf_type1`` reproduces LTSF-Linear's ``lradj='type1'``: after epoch e the
        rate is set to lr * 0.5 ** (e - 1), so epochs 1 and 2 run at lr and the rate
        halves every epoch after that.
        """
        if self.lr_schedule == "constant":
            return self.lr
        return self.lr * 0.5 ** max(0, epoch - 2)


@dataclass(eq=False)
class WindowData:
    """One split's windows as device tensors, in source-z units."""

    index: WindowIndex
    x: torch.Tensor  # (N, L) float32
    y: torch.Tensor  # (N, H) float32, training targets
    y64: torch.Tensor  # (N, H) float64, validation targets

    def __len__(self) -> int:
        return len(self.index)


def window_data(series: ETTSeries, norm: Normalizer, split: str, L: int, H: int,
                device: torch.device | str) -> WindowData:  # fmt: skip
    """Windows of ``series``/``split``, z-scored with the training dataset's own train statistics."""
    if norm.split != "train" or norm.dataset != series.name:
        raise ValueError(f"training data must use {series.name}'s train statistics, "
                         f"got {norm.dataset}/{norm.split}")  # fmt: skip
    index = make_windows(series.name, split, L, H)
    x_raw, y_raw = gather(series.values, index)
    x = torch.as_tensor(norm.to_z(x_raw, index.var), dtype=torch.float32, device=device)
    y64 = torch.as_tensor(norm.to_z(y_raw, index.var), dtype=torch.float64, device=device)
    return WindowData(index=index, x=x, y=y64.float(), y64=y64)


def batch_indices(index: WindowIndex, cfg: TrainConfig, generator: torch.Generator,
                  device: torch.device | str) -> Iterator[torch.Tensor]:  # fmt: skip
    """One epoch of shuffled batches, as index tensors into the split's windows."""
    n = len(index)
    group = 1
    if cfg.group_by_time:
        group = int(index.var.max()) + 1
        # Canonical order is time-major, variable-minor: each block of `group` rows is one timestamp.
        if n % group or not (index.var.reshape(-1, group) == np.arange(group)).all():
            raise ValueError("group_by_time needs every timestamp to have all variables in order")
    n_groups = n // group
    perm = torch.randperm(n_groups, generator=generator, device=device)
    offsets = torch.arange(group, device=device)
    for i in range(0, n_groups, cfg.batch_size):
        sel = perm[i : i + cfg.batch_size]
        if cfg.drop_last and len(sel) < cfg.batch_size:
            return
        yield (sel[:, None] * group + offsets).reshape(-1)


class AlphaSampler:
    """The per-batch training alphas (D21): uniform over ``alphas``, a function of the seed alone.

    The generator is a dedicated CPU stream, derived from the run seed so that it differs
    from the batch-order generator even when both live on the CPU. A single alpha draws nothing.
    """

    STREAM = 0xA1F4  # SeedSequence key that separates this stream from the run seed's others

    def __init__(self, alphas: tuple[float, ...], seed: int):
        self.alphas = tuple(alphas)
        self.generator = None
        if len(self.alphas) > 1:
            state = np.random.SeedSequence([seed, self.STREAM]).generate_state(1, dtype=np.uint64)[0]
            self.generator = make_generator(int(state) & ((1 << 63) - 1), "cpu")

    def __call__(self) -> float:
        if self.generator is None:
            return self.alphas[0]
        return self.alphas[int(torch.randint(len(self.alphas), (), generator=self.generator))]


@torch.no_grad()
def val_mse(model: Forecaster, data: WindowData, batch_size: int = EVAL_BATCH, alpha: float = 1.0) -> float:
    """MSE over every window, in float64 (equal to evaluate()'s all-variable MSE on the same split)."""
    was_training = model.training
    model.eval()
    try:
        total = torch.zeros((), dtype=torch.float64, device=data.x.device)
        for i in range(0, len(data), batch_size):
            pred = model(data.x[i : i + batch_size], alpha=alpha).double()
            total += ((pred - data.y64[i : i + batch_size]) ** 2).sum()
        return float(total / data.y64.numel())
    finally:
        model.train(was_training)


def val_criterion(model: Forecaster, data: WindowData, alphas: tuple[float, ...] = (1.0,)) -> tuple[float, dict]:
    """The early-stopping criterion (D21): mean val MSE over ``alphas``, and the per-alpha values.

    With one alpha the criterion is that alpha's val MSE itself.
    """
    per_alpha = {a: val_mse(model, data, alpha=a) for a in alphas}
    values = [per_alpha[a] for a in alphas]
    return (values[0] if len(values) == 1 else sum(values) / len(values)), per_alpha


class EarlyStopping:
    """Stop after ``patience`` consecutive epochs without a strictly lower val loss.

    LTSF-Linear's EarlyStopping (delta = 0) differs only on an exact tie, which it
    counts as an improvement; float64 val losses do not tie in practice.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best = math.inf
        self.best_epoch: int | None = None
        self.bad_epochs = 0

    def step(self, epoch: int, loss: float) -> bool:
        """Record an epoch's val loss; return True if it is a new best."""
        if loss < self.best:  # False for NaN
            self.best, self.best_epoch, self.bad_epochs = loss, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


@dataclass
class FitResult:
    best_epoch: int
    best_val_mse: float
    epochs_run: int
    stopped_early: bool
    seconds: float
    best_val_mse_by_alpha: dict | None = None  # only when the criterion averages several alphas

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["best_val_mse_by_alpha"] is None:
            del d["best_val_mse_by_alpha"]
        else:
            d["best_val_mse_by_alpha"] = {f"{a:g}": v for a, v in d["best_val_mse_by_alpha"].items()}
        return d


def fit(
    model: Forecaster,
    train: WindowData,
    val: WindowData,
    cfg: TrainConfig,
    seed: int,
    log: Callable[..., None] | None = None,
    on_best: Callable[..., None] | None = None,
) -> FitResult:
    """Train ``model`` in place; on return it holds the best-val weights.

    ``log(**epoch_values)`` is called once per epoch. The best-val state is kept in memory;
    ``on_best(model, epoch=, val_mse=)`` is called once at the end with the model holding it
    (the run recorder writes the checkpoint there, one file write per run). ``val_mse`` is
    the D21 criterion: the mean over ``cfg.val_alphas``.
    """
    device = train.x.device
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = make_generator(seed, device)
    draw_alpha = AlphaSampler(cfg.train_alphas, seed)
    multi_train, multi_val = len(cfg.train_alphas) > 1, len(cfg.val_alphas) > 1
    stopper = EarlyStopping(cfg.patience)
    best_state = best_by_alpha = None
    t_start = time.perf_counter()
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.perf_counter()
        lr = cfg.lr_at(epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        n_seen = 0
        alpha_counts = dict.fromkeys(cfg.train_alphas, 0)
        for idx in batch_indices(train.index, cfg, gen, device):
            alpha = draw_alpha()
            alpha_counts[alpha] += 1
            loss = F.mse_loss(model(train.x[idx], alpha=alpha), train.y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach().double() * len(idx)  # stays on device: no sync per step
            n_seen += len(idx)
        if n_seen == 0:
            raise ValueError("no training batches: batch_size exceeds the data with drop_last")
        train_loss = float(loss_sum / n_seen)
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}: {train_loss}")
        vloss, by_alpha = val_criterion(model, val, cfg.val_alphas)
        improved = stopper.step(epoch, vloss)
        if improved:
            best_state, best_by_alpha = copy.deepcopy(model.state_dict()), by_alpha
        if log is not None:
            extra = {}
            if multi_train:
                extra["alpha_counts"] = {f"{a:g}": n for a, n in alpha_counts.items()}
            if multi_val:
                extra["val_mse_by_alpha"] = {f"{a:g}": v for a, v in by_alpha.items()}
            log(epoch=epoch, lr=lr, train_loss=train_loss, val_mse=vloss, improved=improved,
                seconds=round(time.perf_counter() - t0, 3), **extra)  # fmt: skip
        if stopper.should_stop:
            break
    if best_state is None:
        raise FloatingPointError("validation loss was never finite")
    model.load_state_dict(best_state)
    if on_best is not None:
        on_best(model, epoch=stopper.best_epoch, val_mse=stopper.best)
    return FitResult(
        best_epoch=stopper.best_epoch,
        best_val_mse=stopper.best,
        epochs_run=epoch,
        stopped_early=stopper.should_stop,
        seconds=round(time.perf_counter() - t_start, 3),
        best_val_mse_by_alpha=best_by_alpha if multi_val else None,
    )


# ---------------------------------------------------------------- closed-form readout (ESN, D13)


@dataclass(frozen=True)
class RidgeConfig:
    """Readout fit for ``fit_method == "ridge"`` models: ``ridge`` is the penalty lambda."""

    ridge: float

    def __post_init__(self):
        if not self.ridge >= 0:
            raise ValueError(f"ridge must be non-negative, got {self.ridge}")

    @classmethod
    def from_dict(cls, d: dict) -> RidgeConfig:
        return cls(**d)


def _ridge_parts(model: Forecaster):
    """(inner model with ``features``/``readout``, RevIN wrapper or None)."""
    from weight_agnostic.models.revin import RevIN

    if isinstance(model, RevIN):
        return model.inner, model
    return model, None


@torch.no_grad()
def ridge_system(model: Forecaster, data: WindowData, batch_size: int = EVAL_BATCH):
    """Normal-equation pieces of the D14 loss for a linear readout over fixed features.

    With features phi_n (inner model, on the RevIN-normalized window), RevIN statistics
    (mu_n, sigma_n) and readout W, the forecast in global z is sigma_n * phi_n W + mu_n, so
    the D14 loss is (1 / (N H)) * sum_n sigma_n^2 * ||phi_n W - t_n||^2 with
    t_n = (y_n - mu_n) / sigma_n: a weighted least-squares problem with window weights
    sigma_n^2 = var_n + eps (D13). Without RevIN the weights are 1 and t_n = y_n.
    Returns (G, b, count) with G = sum w phi phi^T, b = sum w phi t^T (float64) and
    count = N * H.
    """
    inner, revin = _ridge_parts(model)
    G = b = None
    for i in range(0, len(data), batch_size):
        x, y = data.x[i : i + batch_size], data.y64[i : i + batch_size]
        if revin is not None:
            z, (mean, std) = revin.normalize(x)
            mean, std = mean.double(), std.double()
            t, w = (y - mean) / std, std**2
        else:
            z, t, w = x, y, torch.ones_like(y[:, :1])
        phi = inner.features(z).double()
        wphi = w * phi
        g, bb = wphi.T @ phi, wphi.T @ t
        G, b = (g, bb) if G is None else (G + g, b + bb)
    return G, b, data.y64.numel()


def solve_readout(G: torch.Tensor, b: torch.Tensor, count: int, ridge: float) -> torch.Tensor:
    """argmin_W  (1 / count) * sum w ||phi W - t||^2 + ridge * ||W[:-1]||_F^2.

    The last feature is the constant 1 (readout bias), which is not penalized. Solved in
    float64 on the CPU (a (units + 1)^2 system), which is deterministic.
    """
    G, b = G.detach().double().cpu(), b.detach().double().cpu()
    penalty = torch.full((G.shape[0],), count * ridge, dtype=torch.float64)
    penalty[-1] = 0.0
    W = torch.linalg.solve(G + torch.diag(penalty), b)
    if not torch.isfinite(W).all():
        raise FloatingPointError("ridge readout is not finite")
    return W


def fit_ridge(
    model: Forecaster,
    train: WindowData,
    val: WindowData,
    cfg: RidgeConfig,
    log: Callable[..., None] | None = None,
    on_best: Callable[..., None] | None = None,
) -> FitResult:
    """Fit a ``fit_method == "ridge"`` model's readout in closed form (one "epoch").

    The fitted model is checkpointed through ``on_best`` exactly like a gradient run, so
    the runner's reload check applies unchanged.
    """
    t0 = time.perf_counter()
    inner, _ = _ridge_parts(model)
    G, b, count = ridge_system(model, train)
    W = solve_readout(G, b, count, cfg.ridge)
    with torch.no_grad():
        inner.readout.copy_(W.to(inner.readout))
    train_loss = val_mse(model, train)
    vloss = val_mse(model, val)
    if not math.isfinite(vloss):
        raise FloatingPointError(f"non-finite val MSE {vloss}")
    if on_best is not None:
        on_best(model, epoch=1, val_mse=vloss)
    seconds = round(time.perf_counter() - t0, 3)
    if log is not None:
        log(epoch=1, ridge=cfg.ridge, train_loss=train_loss, val_mse=vloss, improved=True, seconds=seconds)
    return FitResult(best_epoch=1, best_val_mse=vloss, epochs_run=1, stopped_early=False, seconds=seconds)
