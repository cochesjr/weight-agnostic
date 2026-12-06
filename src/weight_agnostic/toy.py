"""Planted-mask toy regression (PLAN D22): validates the masked layer before any ETT run.

Inputs are sums of three sinusoids (period U(8, 48), phase U(0, 2 pi), amplitude
U(0.5, 1.5)) plus N(0, 0.1^2) noise, 16,384 train and 4,096 val windows at L = 96, from
a fixed numpy seed. Targets (H = 24) are the forecasts of a teacher: a signed-constant
masked TCN (C = 16, k = 0.5) whose weights come from the student's run seed and whose
scores (so its mask) come from a separate generator. The student is the same model at
the same seed, so it has the teacher's signs and fresh scores: a zero-loss mask exists.
Targets are computed in float64 on the CPU, so the data do not depend on the device.

There is no RevIN (D22). Students train with the real trainer (``train.fit``) under
conditions (3) and (4), each on the TCN-family lr grid. The run records follow
``runner.train_run``: checkpoint, reload, and an exact check of the logged val criterion.
Cap and patience are scaled to the toy's 64 batches per epoch, so a toy run gets about
the same number of optimizer steps as an ETT run (233 batches per epoch, cap 50, patience 10).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from weight_agnostic.models.registry import build_model
from weight_agnostic.models.tcn import ALPHA_SET
from weight_agnostic.data.windows import WindowIndex
from weight_agnostic.provenance import (
    CHECKPOINT_FILE,
    RunRecorder,
    load_checkpoint,
    load_record,
    seed_everything,
    sha256_bytes,
    should_skip,
)
from weight_agnostic.train import TrainConfig, WindowData, fit, val_criterion, val_mse

L, H = 96, 24
DATA = {"n_train": 16_384, "n_val": 4_096, "n_sinusoids": 3, "period": [8.0, 48.0], "amplitude": [0.5, 1.5],
        "noise_std": 0.1, "data_seed": 0, "teacher_score_seed": 1}  # fmt: skip
MODEL_KWARGS = {"width": 16, "k": 0.5, "weights": "signed_constant"}
SEED = 0  # student run seed = teacher weight seed (same signs)
TRAIN = {"batch_size": 256, "max_epochs": 180, "patience": 36, "lr_schedule": "constant",
         "group_by_time": False, "drop_last": False}  # fmt: skip
CONDITIONS = {3: (1.0,), 4: ALPHA_SET}  # condition -> train and val alphas (D21)


def toy_inputs(n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, L) float64 sums of sinusoids plus noise."""
    k = DATA["n_sinusoids"]
    period = rng.uniform(*DATA["period"], size=(n, k, 1))
    phase = rng.uniform(0.0, 2 * np.pi, size=(n, k, 1))
    amp = rng.uniform(*DATA["amplitude"], size=(n, k, 1))
    t = np.arange(L, dtype=np.float64)
    x = (amp * np.sin(2 * np.pi * t / period + phase)).sum(axis=1)
    return x + rng.normal(0.0, DATA["noise_std"], size=(n, L))


def teacher() -> torch.nn.Module:
    """The planted model: the student's weights at SEED, with an independent random mask."""
    seed_everything(SEED)
    t = build_model("masked_tcn", L, H, revin=False, model_kwargs=MODEL_KWARGS)
    g = torch.Generator().manual_seed(DATA["teacher_score_seed"])
    with torch.no_grad():
        for s in t.scores:
            s.copy_(torch.rand(s.shape, generator=g, dtype=s.dtype))
    return t


def toy_data(device: torch.device | str) -> tuple[WindowData, WindowData, dict]:
    """(train, val, provenance) for the toy task."""
    rng = np.random.default_rng(DATA["data_seed"])
    x_train = toy_inputs(DATA["n_train"], rng)
    x_val = toy_inputs(DATA["n_val"], rng)
    t = teacher().double()
    with torch.no_grad():
        y_train, y_val = (t(torch.as_tensor(x)).numpy() for x in (x_train, x_val))
    out, prov = [], {"toy": DATA, "teacher": MODEL_KWARGS, "teacher_weight_seed": SEED}
    for split, x, y in (("train", x_train, y_train), ("val", x_val, y_val)):
        index = WindowIndex("toy", split, L, H, np.arange(len(x), dtype=np.int64), np.zeros(len(x), dtype=np.int64))
        y64 = torch.as_tensor(y, dtype=torch.float64, device=device)
        out.append(WindowData(index, torch.as_tensor(x, dtype=torch.float32, device=device), y64.float(), y64))
        prov[f"{split}_sha256"] = sha256_bytes(np.ascontiguousarray(x).tobytes() + np.ascontiguousarray(y).tobytes())
        prov[f"{split}_target_std"] = float(y.std())
    prov["teacher_masks_sha256"] = sha256_bytes(b"".join(m.numpy().tobytes() for m in t.masks()))
    return out[0], out[1], prov


def toy_config(condition: int, lr: float) -> dict:
    alphas = list(CONDITIONS[condition])
    return {"phase": 4, "experiment": "toy", "label": f"toy_cond{condition}", "condition": condition,
            "model": "masked_tcn", "model_kwargs": dict(MODEL_KWARGS), "revin": False, "L": L, "H": H,
            "seed": SEED, "train": {**TRAIN, "lr": lr, "train_alphas": alphas, "val_alphas": alphas}}  # fmt: skip


def _masks(model) -> list[torch.Tensor]:
    return [m.cpu() for m in model.masks()]


def toy_run(run_dir: Path, config: dict, data: tuple[WindowData, WindowData, dict], device: torch.device | str,
            overwrite: bool = False) -> dict:  # fmt: skip
    """Train one toy student; record initial and best val criterion and how the masks moved."""
    run_dir = Path(run_dir)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("call provenance.configure_determinism() before training")
    if not overwrite and should_skip(run_dir, config):
        return load_record(run_dir)
    train, val, prov = data
    cfg = TrainConfig.from_dict(config["train"])
    build = lambda: build_model(config["model"], L, H, revin=config["revin"], model_kwargs=config["model_kwargs"])
    teacher_masks = teacher().masks()
    seed_everything(config["seed"])
    model = build().to(device)
    frozen = [w.detach().cpu().clone() for w in model.weights()]
    init_masks = _masks(model)
    init_crit, init_by_alpha = val_criterion(model, val, cfg.val_alphas)
    with RunRecorder(run_dir, config, prov, seed=config["seed"], overwrite=overwrite) as rec:
        rec.set_model({**model.describe(), "device": str(device)})
        result = fit(model, train, val, cfg, config["seed"], log=rec.log_epoch, on_best=rec.save_checkpoint)
        rec.set_summary("fit", result.to_dict())
        if not all(torch.equal(a, w.cpu()) for a, w in zip(frozen, model.weights())):
            raise RuntimeError("frozen weights changed during training")
        best = build().to(device)
        meta = load_checkpoint(run_dir / CHECKPOINT_FILE, best)
        if meta["epoch"] != result.best_epoch:
            raise RuntimeError(f"checkpoint is from epoch {meta['epoch']}, best was {result.best_epoch}")
        masks = _masks(best)
        if not all(torch.equal(a, b) for a, b in zip(masks, _masks(model))):
            raise RuntimeError("reloaded masks differ from the trained model's")
        del model
        reloaded, by_alpha = val_criterion(best, val, cfg.val_alphas)
        if reloaded != result.best_val_mse:
            raise RuntimeError(f"reloaded val criterion {reloaded!r} != logged {result.best_val_mse!r}")
        changed = [int((a != b).sum()) for a, b in zip(masks, init_masks)]
        agree = [int((a & b).sum()) for a, b in zip(masks, teacher_masks)]
        init_agree = [int((a & b).sum()) for a, b in zip(init_masks, teacher_masks)]
        kept = [int(m.sum()) for m in masks]
        rec.set_summary("toy", {
            "initial_val_criterion": init_crit,
            "initial_val_mse_by_alpha": {f"{a:g}": v for a, v in init_by_alpha.items()},
            "best_val_criterion": reloaded,
            "best_val_mse_by_alpha": {f"{a:g}": v for a, v in by_alpha.items()},
            "best_val_mse_alpha1": by_alpha.get(1.0, val_mse(best, val)),
            "ratio": reloaded / init_crit,
            "mask_entries_changed": changed,
            "mask_entries_changed_fraction": sum(changed) / sum(m.numel() for m in masks),
            "teacher_overlap": [a / k for a, k in zip(agree, kept)],
            "initial_teacher_overlap": [a / k for a, k in zip(init_agree, kept)],
        })  # fmt: skip
        return rec.record
