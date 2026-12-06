"""Alpha evaluation modes (PLAN D23) for TCN-family finals, dense and masked.

Every mode is computed from a final run's reloaded checkpoint, as a derived run
(``runner.derived_run``), on three splits: source val, source test, and target test (the
source is the training dataset, the target the other ETT dataset). Mackey-Glass finals (D29)
have one role per target instead: the tau = 17 source model is scored on each target regime's
test split (roles ``target_test_MG20`` etc.), and a tau'-trained model, which is only the D17
denominator, on its own val and test splits. Every forecast goes
through ``evaluate.PreparedSplit``, the arithmetic of ``evaluate(..., alpha)``:

* **Nominal**: alpha = 1. It must equal the parent's ``train_run`` evaluation exactly
  (metrics and predictions); the derived run refuses otherwise.
* **alpha-curve and (b)**: alpha over G = {0.2, 0.3, ..., 3.0} (i / 10) on all three splits.
  alpha* = argmin of source-val MSE over G; ties go to the value closest to 1, then the
  smaller one. Only source val enters the choice; test is reported at alpha*.
* **(a)**: 10 draws alpha ~ U(0.5, 2) from a generator seeded by the run seed alone, so every
  model at that seed sees the same draws. Reported: the mean over draws and the worst draw.
* **(c)**: every |w| replaced by sigma_l * u, u ~ U(0.5, 2) i.i.d., signs and mask kept, alpha = 1.
  The weights are the frozen ones of a masked model and the trained ones of the dense TCN.
* **(d)**: every sign replaced by an i.i.d. Rademacher sign, magnitudes and mask kept, alpha = 1.
  (c) and (d) use 5 draws each, seeded by the run seed and drawn layer by layer, so models of
  the same width at that seed get identical draws.
* **(e)**: the equal-weight mean of the source-z forecasts at the four alphas of ALPHA_SET.

(a), (c), and (d) are computed on the two test splits only: 29 forecasts on val and 49 per
test split (D23). Predictions are saved for alpha*, and (e); the alpha = 1 predictions are
the parent's (verified identical) and are referenced, not copied. Everything else is kept as
metrics only.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import numpy as np
import torch

from weight_agnostic.data import mackey_glass
from weight_agnostic.data.datasets import is_mackey_glass
from weight_agnostic.data.ett import DATASETS
from weight_agnostic.evaluate import PreparedSplit
from weight_agnostic.models.revin import RevIN
from weight_agnostic.models.tcn import ALPHA_SET, TCN, kaiming_std
from weight_agnostic.provenance import to_jsonable

ALPHA_GRID = tuple(i / 10 for i in range(2, 31))  # G (D23): 0.2, 0.3, ..., 3.0, computed as i / 10
DRAW_RANGE = (0.5, 2.0)  # (a): alpha ~ U(0.5, 2); (c): u ~ U(0.5, 2)
N_ALPHA_DRAWS = 10  # (a)
N_WEIGHT_DRAWS = 5  # (c) and (d), each
# SeedSequence keys that separate each mode's draws from every other stream of the run seed.
STREAMS = {"a": 0xA1FA, "c": 0xA1FC, "d": 0xA1FD}
EVAL_BATCH = 8192  # evaluate()'s batch size: forecasts must match the parent's bit for bit
ROLES = ("source_val", "source_test", "target_test")
TEST_ROLES = ("source_test", "target_test")
KIND = "alpha_modes"
# Part of the derived config, so resume recomputes after a change to the logic. Bump it whenever a
# change to this module could change a recorded number.
VERSION = 1


def _rng(seed: int, mode: str, *extra: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), STREAMS[mode], *extra]))


def alpha_draws(seed: int, n: int = N_ALPHA_DRAWS) -> tuple[float, ...]:
    """Mode (a)'s alphas: a function of the run seed alone."""
    return tuple(float(a) for a in _rng(seed, "a").uniform(*DRAW_RANGE, size=n))


def choose_alpha_star(val_mse: dict[float, float]) -> float:
    """Mode (b): the alpha with the lowest source-val MSE; ties to the alpha closest to 1, then the smaller."""
    if not all(math.isfinite(v) for v in val_mse.values()):
        raise FloatingPointError(f"non-finite source-val MSE on the alpha grid: {val_mse}")
    # Distance to 1 in exact tenths (every grid point is i / 10): in floats |1.4 - 1| < |0.6 - 1|.
    return min(val_mse, key=lambda a: (val_mse[a], abs(round(10 * a) - 10), a))


def tcn_core(model: torch.nn.Module) -> TCN:
    """The TCN (dense or masked) inside an optional RevIN wrapper."""
    core = model.inner if isinstance(model, RevIN) else model
    if not isinstance(core, TCN):
        raise TypeError(f"alpha modes need a TCN-family model, got {type(core).__name__}")
    return core


def _signs(w: torch.Tensor) -> torch.Tensor:
    return torch.where(w >= 0, 1.0, -1.0).to(w.dtype)  # sign(0) = +1, as in D19


def magnitude_draws(model: torch.nn.Module, seed: int, n: int = N_WEIGHT_DRAWS) -> list[list[np.ndarray]]:
    """Mode (c)'s u ~ U(0.5, 2) (float64): one array per weight tensor, input layer first, per draw.

    They depend only on the seed and the weight shapes, so models of one width share them.
    """
    shapes = [tuple(w.shape) for w in tcn_core(model).weights()]
    out = []
    for i in range(n):
        rng = _rng(seed, "c", i)
        out.append([rng.uniform(*DRAW_RANGE, size=s) for s in shapes])
    return out


def sign_draws(model: torch.nn.Module, seed: int, n: int = N_WEIGHT_DRAWS) -> list[list[np.ndarray]]:
    """Mode (d)'s i.i.d. Rademacher signs (float64 +-1), per weight tensor and draw, as for (c)."""
    shapes = [tuple(w.shape) for w in tcn_core(model).weights()]
    out = []
    for i in range(n):
        rng = _rng(seed, "d", i)
        out.append([np.where(rng.random(size=s) < 0.5, -1.0, 1.0) for s in shapes])
    return out


@torch.no_grad()
def perturbed(model: torch.nn.Module, mode: str, draw: list[np.ndarray]) -> torch.nn.Module:
    """A copy of ``model`` with its weights perturbed by one (c) or (d) draw; ``model`` is untouched.

    (c): w -> sign(w) * sigma_l * u. (d): w -> |w| * r. The masked model's scores (hence its
    masks) and every other tensor are copied unchanged. The new weights are computed in float64
    and rounded once to the weights' dtype.
    """
    out = copy.deepcopy(model)
    weights = tcn_core(out).weights()
    if len(draw) != len(weights):
        raise ValueError(f"draw has {len(draw)} tensors for {len(weights)} weights")
    for w, d in zip(weights, draw):
        if tuple(d.shape) != tuple(w.shape):
            raise ValueError(f"draw shape {d.shape} != weight shape {tuple(w.shape)}")
        d64 = torch.as_tensor(d, dtype=torch.float64, device=w.device)
        w64 = w.detach().double()
        if mode == "c":
            new = _signs(w64) * kaiming_std(w) * d64
        elif mode == "d":
            new = w64.abs() * d64
        else:
            raise ValueError(f"mode must be 'c' or 'd', got {mode!r}")
        w.copy_(new.to(w.dtype))
    return out


def ensemble_forecast(forecasts: dict[float, np.ndarray], alphas: tuple[float, ...] = ALPHA_SET) -> np.ndarray:
    """Mode (e): the equal-weight mean of the source-z forecasts at ``alphas``."""
    return np.mean(np.stack([forecasts[a] for a in alphas]), axis=0)


def compact(metrics: dict) -> dict:
    """All-variable and non-flat MSE / MAE: the per-point record of curves and draws."""
    return {"mse": metrics["all"]["mse"], "mae": metrics["all"]["mae"],
            "nonflat_mse": metrics["nonflat"]["mse"], "nonflat_mae": metrics["nonflat"]["mae"]}  # fmt: skip


def mean_metrics(metrics: list[dict]) -> dict:
    """Leaf-wise mean of several ``summarize`` dicts over the same windows (counts must agree)."""
    first = metrics[0]
    if isinstance(first, dict):
        if any(set(m) != set(first) for m in metrics):
            raise ValueError("metric dicts have different keys")
        return {k: mean_metrics([m[k] for m in metrics]) for k in first}
    if isinstance(first, int) and not isinstance(first, bool):
        if any(m != first for m in metrics):
            raise ValueError(f"window counts differ: {metrics}")
        return first
    return float(np.mean(np.asarray(metrics, dtype=np.float64)))


def worst_draw(metrics: list[dict]) -> int:
    """Index of the draw with the highest all-variable MSE (the first of exact ties)."""
    return max(range(len(metrics)), key=lambda i: (metrics[i]["all"]["mse"], -i))


def alpha_mode_config(parent_ref: dict, phase: int = 5) -> dict:
    """The derived run's config: its parent (``runner.parent_reference``) and every D23 setting."""
    return {"phase": phase, "experiment": KIND, "kind": KIND, "version": VERSION, "parent": dict(parent_ref),
            "grid": list(ALPHA_GRID), "alpha_set": list(ALPHA_SET),
            "a": {"draws": N_ALPHA_DRAWS, "range": list(DRAW_RANGE), "stream": STREAMS["a"]},
            "c": {"draws": N_WEIGHT_DRAWS, "range": list(DRAW_RANGE), "stream": STREAMS["c"]},
            "d": {"draws": N_WEIGHT_DRAWS, "stream": STREAMS["d"]},
            "eval_batch": EVAL_BATCH,
            "tie_rule": "lowest source-val MSE; ties to |alpha - 1| (in exact tenths), then the smaller"}  # fmt: skip


def splits_of(parent_config: dict) -> dict[str, tuple[str, str]]:
    """role -> (dataset, split) for a final trained on ``parent_config['train_dataset']``."""
    src = parent_config["train_dataset"]
    if is_mackey_glass(src):
        targets = mackey_glass.TARGETS if src == mackey_glass.SOURCE else ()
        return {"source_val": (src, "val"), "source_test": (src, "test"),
                **{f"target_test_{t}": (t, "test") for t in targets}}  # fmt: skip
    (tgt,) = [d for d in DATASETS if d != src]
    return {"source_val": (src, "val"), "source_test": (src, "test"), "target_test": (tgt, "test")}


def eval_key(ds: str, split: str, src: str, H: int, mode: str) -> str:
    return f"{ds}_{split}_H{H}_from-{src}_{mode}"


def compute_alpha_modes(model: torch.nn.Module, prepared: dict[str, PreparedSplit], seed: int,
                        on_nominal=None) -> dict:  # fmt: skip
    """Every D23 mode on the prepared splits (keys: ROLES for ETT, in that order; ``splits_of`` gives the
    Mackey-Glass roles). Returns results and forecasts in memory:

    {"alpha_star", "a_alphas", "curve": {role: {alpha: EvalResult}}, "nominal" / "b" / "e": {role: EvalResult},
     "a" / "c" / "d": {role: [EvalResult per draw]}} (a, c, d for the test roles only: every role but source val).
    Curve results keep their forecasts only for alpha = 1, alpha*, and ALPHA_SET.
    ``on_nominal(role, result)`` is called with each split's alpha = 1 result as soon as it exists
    (the derived run checks it against the parent there, before the remaining forecasts).
    """
    tcn_core(model)  # type check
    model.eval()
    roles = tuple(prepared)
    if not roles or roles[0] != "source_val":
        raise ValueError(f"roles must start with source_val, got {list(roles)}")
    test_roles = roles[1:]  # ETT: TEST_ROLES
    keep = set(ALPHA_SET) | {1.0}
    out: dict = {"curve": {}, "nominal": {}, "b": {}, "e": {}, "a": {}, "c": {}, "d": {}}
    forecasts: dict[str, dict[float, np.ndarray]] = {}

    def curve(role: str, keep_also: set) -> None:
        ps, res, fc = prepared[role], {}, {}
        for a in ALPHA_GRID:
            pred = ps.forecast(model, a, EVAL_BATCH)
            r = ps.result(pred, a)
            res[a] = r
            if a == 1.0 and on_nominal is not None:
                on_nominal(role, r)
            if a in keep | keep_also:
                fc[a] = pred
            else:
                r.pred_raw = r.pred_z = None  # metrics only
        out["curve"][role], forecasts[role] = res, fc

    curve("source_val", set(ALPHA_GRID))  # alpha* is not known yet: keep every val forecast for now
    a_star = choose_alpha_star({a: r.metrics["all"]["mse"] for a, r in out["curve"]["source_val"].items()})
    for a in list(forecasts["source_val"]):
        if a not in keep | {a_star}:
            del forecasts["source_val"][a]
            r = out["curve"]["source_val"][a]
            r.pred_raw = r.pred_z = None
    out["alpha_star"] = a_star
    for role in test_roles:
        curve(role, {a_star})
    for role in roles:
        out["nominal"][role] = out["curve"][role][1.0]
        out["b"][role] = out["curve"][role][a_star]
        out["e"][role] = prepared[role].result(ensemble_forecast(forecasts[role]), alpha=None)

    a_alphas = alpha_draws(seed)
    out["a_alphas"] = a_alphas
    for role in test_roles:
        out["a"][role] = [prepared[role].evaluate(model, a, EVAL_BATCH) for a in a_alphas]
    for mode, draws in (("c", magnitude_draws(model, seed)), ("d", sign_draws(model, seed))):
        for role in test_roles:
            out[mode][role] = []
        for draw in draws:
            m = perturbed(model, mode, draw)
            for role in test_roles:
                out[mode][role].append(prepared[role].evaluate(m, 1.0, EVAL_BATCH))
            del m
    return out


def _parent_eval_key(parent_config: dict, ds: str, split: str) -> str:
    return f"{ds}_{split}_H{parent_config['H']}_from-{parent_config['train_dataset']}_alpha1"


def _parent_eval(parent: dict, parent_config: dict, ds: str, split: str) -> dict:
    key = _parent_eval_key(parent_config, ds, split)
    if key not in parent["evaluations"]:
        raise RuntimeError(f"parent has no evaluation {key}")
    return parent["evaluations"][key]


def check_against_parent(parent_dir, parent: dict, result) -> None:
    """Raise unless ``result`` (an alpha = 1 EvalResult of the parent's model) equals the parent's own
    ``train_run`` evaluation of that split exactly: metrics and saved predictions. Phase 6 uses the same
    check for its N_a = 0 point."""
    pcfg = parent["config"]
    if result.alpha != 1.0 or result.source != pcfg["train_dataset"]:
        raise ValueError(f"expected an alpha = 1 result from {pcfg['train_dataset']}, got alpha {result.alpha} "
                         f"from {result.source}")  # fmt: skip
    pev = _parent_eval(parent, pcfg, result.dataset, result.split)
    if to_jsonable(result.metrics) != pev["metrics"]:
        raise RuntimeError(f"alpha = 1 metrics on {result.dataset} {result.split} differ from the parent's")
    with np.load(Path(parent_dir) / pev["predictions_file"]) as f:
        if not (np.array_equal(f["pred_z"], result.pred_z) and np.array_equal(f["pred_raw"], result.pred_raw)):
            raise RuntimeError(f"alpha = 1 predictions on {result.dataset} {result.split} differ from the parent's")


def _parent_file(ctx, ds: str, split: str) -> str:
    """The parent's prediction file for (ds, split), relative to the derived run directory."""
    f = Path(ctx.parent_dir) / _parent_eval(ctx.parent, ctx.parent["config"], ds, split)["predictions_file"]
    return Path(os.path.relpath(f.resolve(), Path(ctx.recorder.run_dir).resolve())).as_posix()


def run_alpha_modes(ctx) -> None:
    """``runner.derived_run`` body: compute every D23 mode and write it into the derived record.

    Record layout: ``evaluations`` holds full D16 metrics for alpha = 1 (``..._alpha1``, predictions
    referenced from the parent), alpha* (``..._alphastar``) and (e) (``..._ensemble``), each saved
    with predictions. The ``alpha_modes`` summary holds alpha*, the (a) alphas, the full curve on
    every split, every draw (compact metrics), and per mode the mean over draws and the worst draw
    (full metrics).
    """
    pcfg = ctx.parent["config"]
    src, H, seed = pcfg["train_dataset"], pcfg["H"], pcfg["seed"]
    bundle, device, rec = ctx.bundle, ctx.device, ctx.recorder
    roles = splits_of(pcfg)
    prepared = {role: PreparedSplit(bundle[ds], split, bundle.norms[src], bundle.norms[ds], pcfg["L"], H, device)
                for role, (ds, split) in roles.items()}  # fmt: skip
    # Nominal must reproduce the parent's train_run evaluation exactly; checked as soon as it exists.
    res = compute_alpha_modes(ctx.model, prepared, seed,
                              on_nominal=lambda role, r: check_against_parent(ctx.parent_dir, ctx.parent, r))
    for role, (ds, split) in roles.items():
        r = res["nominal"][role]
        rec.add_evaluation(r, save_predictions=False, key=eval_key(ds, split, src, H, "alpha1"),
                           extra={"mode": "nominal", "role": role,
                                  "parent_predictions_file": _parent_file(ctx, ds, split)})  # fmt: skip
    a_star = res["alpha_star"]
    for role, (ds, split) in roles.items():
        extra = {"mode": "b", "role": role}
        if a_star == 1.0:  # the alpha = 1 forecasts: reference the parent's file, as for nominal
            extra["parent_predictions_file"] = _parent_file(ctx, ds, split)
        rec.add_evaluation(res["b"][role], save_predictions=a_star != 1.0,
                           key=eval_key(ds, split, src, H, "alphastar"), extra=extra)  # fmt: skip
        rec.add_evaluation(res["e"][role], key=eval_key(ds, split, src, H, "ensemble"),
                           extra={"mode": "e", "role": role, "alphas": list(ALPHA_SET)})  # fmt: skip

    summary: dict = {"alpha_star": a_star, "a_alphas": list(res["a_alphas"]), "roles": {}}
    for role, (ds, split) in roles.items():
        entry = {"dataset": ds, "split": split,
                 "curve": {f"{a:g}": compact(r.metrics) for a, r in res["curve"][role].items()}}  # fmt: skip
        if role != "source_val":  # the test roles
            for mode in ("a", "c", "d"):
                runs = res[mode][role]
                w = worst_draw([r.metrics for r in runs])
                entry[mode] = {"draws": [compact(r.metrics) for r in runs],
                               "mean": mean_metrics([r.metrics for r in runs]),
                               "worst": {"draw": w, "metrics": runs[w].metrics}}  # fmt: skip
                if mode == "a":
                    entry[mode]["worst"]["alpha"] = res["a_alphas"][w]
        summary["roles"][role] = entry
    rec.set_summary(KIND, summary)

