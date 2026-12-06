"""One training run end to end, and the D15 learning-rate selection built on it.

A run config is a JSON-able dict:

    {"phase": 2, "model": "dlinear", "model_kwargs": {}, "revin": True,
     "train_dataset": "ETTh1", "L": 96, "H": 24, "seed": 0,
     "train": {<TrainConfig fields>},
     "eval": [["ETTh1", "val"], ["ETTh1", "test"], ...]}

It holds nothing machine-specific (the device goes into the model description), so
``should_skip`` can compare it when a sweep resumes.

Every reported number comes from the saved checkpoint: after training, the best
weights are reloaded from disk into a fresh model (after checking the file's
SHA-256 against the record), and the reloaded model's val criterion (the val MSE, or
for several ``val_alphas`` their mean, D21) must reproduce the logged best value
exactly before anything is evaluated. The check runs whether or not source val is in
the evaluation list.

A completed run is skipped on resume only if its checkpoint and prediction files
are still present and match the record; otherwise ``train_run`` refuses, rather
than report a run whose weights are gone (rerun it with ``overwrite=True``).
"""

from __future__ import annotations

import copy
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from weight_agnostic.data.bundle import ETTBundle
from weight_agnostic.data.datasets import selection_dataset
from weight_agnostic.data.ett import DATASETS
from weight_agnostic.evaluate import evaluate
from weight_agnostic.models.base import Forecaster
from weight_agnostic.models.registry import build_model
from weight_agnostic.paths import REPO_ROOT, TCN_CAP, TCN_CAPS
from weight_agnostic.provenance import (
    CHECKPOINT_FILE,
    RunExistsError,
    RunRecorder,
    is_complete,
    load_checkpoint,
    load_record,
    seed_everything,
    sha256_bytes,
    should_skip,
    write_json,
)
from weight_agnostic.train import RidgeConfig, TrainConfig, fit, fit_ridge, val_criterion, val_mse, window_data

# Reloaded-checkpoint val MSE (via evaluate()) vs logged val MSE. Both use identical float32
# forecasts; only float64 post-processing differs (evaluate() round-trips through raw units).
# The trainer's own val_mse on the reloaded weights must match exactly.
CHECKPOINT_RTOL = 1e-9

LR_GRID = (3e-4, 1e-3, 3e-3)  # PLAN D15: DLinear and the GRU
TCN_LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3)  # PLAN D15: the TCN family, dense and masked (decided 2026-11-05)
SELECTION_DATASET = "ETTh1"  # Mackey-Glass selections use tau = 17 instead (D29; datasets.selection_dataset)
SELECTION_SEED = 0
SELECTION_FILE = "selection.json"


def _model_from_config(config: dict):
    return build_model(config["model"], config["L"], config["H"], revin=config["revin"],
                       model_kwargs=config.get("model_kwargs"))  # fmt: skip


def _checkpoint_sha(run_dir: Path) -> str | None:
    path = run_dir / CHECKPOINT_FILE
    return sha256_bytes(path.read_bytes()) if path.exists() else None


def missing_artifacts(run_dir: Path, record: dict) -> list[str]:
    """Files a completed training record refers to that are absent or do not match it."""
    run_dir = Path(run_dir)
    out = []
    ckpt = record.get("checkpoint") or {}
    if _checkpoint_sha(run_dir) != ckpt.get("sha256"):
        out.append(CHECKPOINT_FILE)
    for ev in record["evaluations"].values():
        f = ev.get("predictions_file")
        if f and not (run_dir / f).exists():
            out.append(f)
    return out


def train_run(run_dir: Path, config: dict, bundle: ETTBundle, device: torch.device | str,
              overwrite: bool = False, save_predictions: bool = True) -> dict:  # fmt: skip
    """Train, checkpoint, reload, and evaluate one configuration; return its record.

    A completed run of the same config is skipped (its record is returned) unless
    ``overwrite``, provided its checkpoint and predictions are intact.
    """
    run_dir = Path(run_dir)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("call provenance.configure_determinism() before training")
    if not overwrite and should_skip(run_dir, config):
        rec = load_record(run_dir)
        if missing := missing_artifacts(run_dir, rec):
            raise RunExistsError(f"{run_dir} is recorded as completed but {missing} are missing or "
                                 f"do not match the record; rerun with overwrite=True")  # fmt: skip
        return rec
    seed = config["seed"]
    src, L, H = config["train_dataset"], config["L"], config["H"]
    norm = bundle.norms[src]

    seed_everything(seed)
    model = _model_from_config(config).to(device)  # init (or reservoir) draws from the seeded global RNG
    if model.fit_method == "ridge":
        cfg = RidgeConfig.from_dict(config["train"])
    elif model.fit_method == "gradient":
        cfg = TrainConfig.from_dict(config["train"])
    else:
        raise ValueError(f"{config['model']} has fit_method {model.fit_method!r}; train_run cannot fit it")
    train = window_data(bundle[src], norm, "train", L, H, device)
    val = window_data(bundle[src], norm, "val", L, H, device)

    with RunRecorder(run_dir, config, bundle.provenance(), seed=seed, overwrite=overwrite) as rec:
        rec.set_model({**model.describe(), "device": str(device)})
        if isinstance(cfg, RidgeConfig):
            result = fit_ridge(model, train, val, cfg, log=rec.log_epoch, on_best=rec.save_checkpoint)
        else:
            result = fit(model, train, val, cfg, seed, log=rec.log_epoch, on_best=rec.save_checkpoint)
        rec.set_summary("fit", result.to_dict())

        if _checkpoint_sha(run_dir) != rec.record["checkpoint"]["sha256"]:
            raise RuntimeError("checkpoint file does not match the SHA-256 in the record")
        best = _model_from_config(config).to(device)
        meta = load_checkpoint(run_dir / CHECKPOINT_FILE, best)
        if meta["epoch"] != result.best_epoch:
            raise RuntimeError(f"checkpoint is from epoch {meta['epoch']}, best was {result.best_epoch}")
        del model  # nothing below may use the in-memory weights
        reloaded, by_alpha = val_criterion(best, val, getattr(cfg, "val_alphas", (1.0,)))
        if reloaded != result.best_val_mse:
            raise RuntimeError(f"reloaded checkpoint val MSE criterion {reloaded!r} != logged {result.best_val_mse!r}")
        val_alpha1 = by_alpha[1.0] if 1.0 in by_alpha else val_mse(best, val)
        for ds, split in config["eval"]:
            r = evaluate(best, bundle[ds], split, norm, bundle.norms[ds], device=device)
            if (ds, split) == (src, "val"):  # evaluate() runs at alpha = 1
                got = r.metrics["all"]["mse"]
                if not np.isclose(got, val_alpha1, rtol=CHECKPOINT_RTOL, atol=0):
                    raise RuntimeError(f"reloaded checkpoint val MSE {got!r} != trainer's {val_alpha1!r}")
            rec.add_evaluation(r, save_predictions=save_predictions)
        return rec.record


# ---------------------------------------------------------------- D15


def _selection_config(base: dict, model_kwargs: dict | None = None, train: dict | None = None) -> dict:
    """One D15 grid point: seed 0, trained and validated on ETTh1 only (Mackey-Glass: tau = 17, D29)."""
    sel_ds = selection_dataset(base["train_dataset"])
    if base["train_dataset"] != sel_ds:
        raise ValueError(f"D15 selects hyperparameters on {sel_ds} val only")
    c = copy.deepcopy(base)
    c["seed"] = SELECTION_SEED
    c["model_kwargs"] = {**c.get("model_kwargs", {}), **(model_kwargs or {})}
    c["train"] = {**c["train"], **(train or {})}
    c["eval"] = [[sel_ds, "val"]]  # selection never touches a test split
    return c


def _run_grid(root: Path, configs: dict[str, dict], bundle: ETTBundle, device, overwrite: bool) -> dict:
    """Run (or resume) every named grid config under ``root/<name>``; one summary per run."""
    runs = {}
    for name, config in configs.items():
        rec = train_run(root / name, config, bundle, device, overwrite=overwrite)
        runs[name] = {"run": name, "best_val_mse": rec["fit"]["best_val_mse"],
                      "best_epoch": rec["fit"]["best_epoch"], "commit": rec["git"].get("commit"),
                      "dirty": rec["git"].get("dirty")}  # fmt: skip
    commits = {(v["commit"], v["dirty"]) for v in runs.values()}
    if len(commits) != 1:
        raise RuntimeError(f"D15 grid runs under {root} come from different code states {commits}; "
                           f"rerun the grid with overwrite=True")  # fmt: skip
    return runs


def lr_grid_configs(base: dict, grid: tuple[float, ...] = LR_GRID) -> dict[float, dict]:
    """The D15 learning-rate grid for one gradient-trained configuration."""
    return {lr: _selection_config(base, train={"lr": lr}) for lr in grid}


def choose_lr(val_by_lr: dict[float, float]) -> float:
    """Lowest best-val MSE; an exact tie goes to the smaller learning rate."""
    return min(sorted(val_by_lr), key=lambda lr: val_by_lr[lr])


def select_lr(root: Path, base: dict, bundle: ETTBundle, device: torch.device | str,
              grid: tuple[float, ...] = LR_GRID, overwrite: bool = False) -> dict:  # fmt: skip
    """Run (or resume) the D15 grid under ``root`` and write ``root/selection.json``.

    The selection is derived only from the grid's run records, so rerunning it
    reproduces the same file.
    """
    root = Path(root)
    by_name = {f"lr{lr:g}": (lr, c) for lr, c in lr_grid_configs(base, grid).items()}
    summaries = _run_grid(root, {n: c for n, (_, c) in by_name.items()}, bundle, device, overwrite)
    runs = {f"{lr:g}": summaries[n] for n, (lr, _) in by_name.items()}
    chosen = choose_lr({lr: summaries[n]["best_val_mse"] for n, (lr, _) in by_name.items()})
    selection = {"rule": f"PLAN D15: lowest {selection_dataset(base['train_dataset'])} val MSE at seed 0; "
                         "ties to the smaller lr",
                 "grid": list(grid), "chosen_lr": chosen, "runs": runs,
                 "base_config": {k: v for k, v in base.items() if k not in ("seed", "eval")}}  # fmt: skip
    selection["base_config"]["train"] = {k: v for k, v in base["train"].items() if k != "lr"}
    write_json(root / SELECTION_FILE, selection)
    return selection


# ESN (D13, D15): every combination, in this order; ties go to the earliest combination.
# Ranges follow Lukoševičius (2012): spectral radius around 1, leak rate from slow to none,
# input scaling from near-linear to saturating. The ridge penalty is relative to the D14
# loss (train.solve_readout); the largest eigenvalue of the loss's Gram matrix is 0.05-2
# across this grid on ETTh1 train, so 1e-9 is nearly unregularized and 1e-3 shrinks all
# but the leading directions (see PLAN D15).
ESN_GRID = {
    "spectral_radius": (0.5, 0.9, 1.2),
    "leak": (0.1, 0.3, 1.0),
    "input_scaling": (0.1, 0.5, 1.0),
    "ridge": (1e-9, 1e-7, 1e-5, 1e-3),
}


def esn_grid_configs(base: dict, grid: dict = ESN_GRID) -> dict[str, dict]:
    """Named D15 grid points for the ESN, in canonical (itertools.product) order."""
    import itertools

    out = {}
    for rho, leak, scale, ridge in itertools.product(grid["spectral_radius"], grid["leak"],
                                                     grid["input_scaling"], grid["ridge"]):  # fmt: skip
        name = f"rho{rho:g}_leak{leak:g}_in{scale:g}_ridge{ridge:g}"
        out[name] = _selection_config(base, model_kwargs={"spectral_radius": rho, "leak": leak,
                                                          "input_scaling": scale},
                                      train={"ridge": ridge})  # fmt: skip
    return out


def select_esn(root: Path, base: dict, bundle: ETTBundle, device: torch.device | str,
               grid: dict = ESN_GRID, overwrite: bool = False) -> dict:  # fmt: skip
    """The ESN's D15 selection: lowest ETTh1 val MSE at seed 0 over the full ``grid``."""
    root = Path(root)
    configs = esn_grid_configs(base, grid)
    runs = _run_grid(root, configs, bundle, device, overwrite)
    best = min(configs, key=lambda n: runs[n]["best_val_mse"])  # min keeps the first of exact ties
    c = configs[best]
    chosen = {"model_kwargs": {k: c["model_kwargs"][k] for k in ("spectral_radius", "leak", "input_scaling")},
              "train": {"ridge": c["train"]["ridge"]}}  # fmt: skip
    selection = {"rule": f"PLAN D15: lowest {selection_dataset(base['train_dataset'])} val MSE at seed 0; "
                         "ties to the earliest grid point",
                 "grid": {k: list(v) for k, v in grid.items()}, "chosen": chosen, "chosen_run": best,
                 "runs": runs, "base_config": {k: v for k, v in base.items() if k not in ("seed", "eval")}}  # fmt: skip
    write_json(root / SELECTION_FILE, selection)
    return selection


def apply_selection(base: dict, selection: dict) -> dict:
    """``base`` with the D15-selected values filled in (learning rate, or ESN hyperparameters)."""
    c = copy.deepcopy(base)
    if "chosen_lr" in selection:
        c["train"] = {**c["train"], "lr": selection["chosen_lr"]}
    else:
        c["model_kwargs"] = {**c.get("model_kwargs", {}), **selection["chosen"]["model_kwargs"]}
        c["train"] = {**c["train"], **selection["chosen"]["train"]}
    return c


# ---------------------------------------------------------------- training-free models


def eval_run(run_dir: Path, config: dict, bundle: ETTBundle, device: torch.device | str,
             overwrite: bool = False) -> dict:  # fmt: skip
    """Evaluate a training-free model (persistence, seasonal-naive) on ``config["eval"]``.

    ``train_dataset`` names whose train statistics normalize the inputs (the naive
    forecasts are affine-equivariant, so it does not change their raw forecasts).
    """
    run_dir = Path(run_dir)
    if not overwrite and should_skip(run_dir, config):
        rec = load_record(run_dir)
        if missing := missing_artifacts(run_dir, rec):  # no checkpoint: both hashes are None
            raise RunExistsError(f"{run_dir} is recorded as completed but {missing} are missing; "
                                 f"rerun with overwrite=True")  # fmt: skip
        return rec
    model = _model_from_config(config).to(device)
    if any(True for _ in model.parameters()):
        raise ValueError(f"{config['model']} has trainable parameters; use train_run")
    norm = bundle.norms[config["train_dataset"]]
    with RunRecorder(run_dir, config, bundle.provenance(), seed=None, overwrite=overwrite) as rec:
        rec.set_model({**model.describe(), "device": str(device)})
        for ds, split in config["eval"]:
            rec.add_evaluation(evaluate(model, bundle[ds], split, norm, bundle.norms[ds], device=device))
        return rec.record


# ---------------------------------------------------------------- sweeps (Phase 3 baselines, TCN family)

SWEEP_L, SWEEP_H = 96, 24  # the project setting (D2)
# Shared D14 settings (PLAN "Compute", decided 2026-11-04).
D14_TRAIN = {"batch_size": 256, "max_epochs": 50, "patience": 10, "lr_schedule": "constant",
             "group_by_time": False, "drop_last": False}  # fmt: skip
SWEEP_EVAL = [[d, s] for d in DATASETS for s in ("val", "test")]  # every final, on both datasets


def tcn_train(cap: int = TCN_CAP) -> dict:
    """The D14 settings of the TCN family at epoch cap ``cap`` (100).
    Only ``max_epochs`` differs from D14_TRAIN, which DLinear and the GRU keep."""
    if cap not in TCN_CAPS:
        raise ValueError(f"TCN epoch cap {cap} is not one of {TCN_CAPS}")
    return {**D14_TRAIN, "max_epochs": cap}


def run_finals(root: Path, label: str, config_for, selection: dict, seeds: tuple[int, ...], bundle: ETTBundle,
               device: torch.device | str, overwrite: bool = False, t_start: float | None = None,
               datasets: tuple[str, ...] = DATASETS) -> list[dict]:  # fmt: skip
    """Train ``label``'s D15-selected configuration on each of ``datasets`` and each seed.

    ``config_for(train_dataset, seed)`` gives the configuration before selection. Runs land
    in ``root/<label>_<train dataset>_seed<s>/``; one progress line is printed per run, with the test MSE
    on each of ``datasets``.
    """
    t_start = time.perf_counter() if t_start is None else t_start
    out = []
    for ds in datasets:
        for seed in seeds:
            run_dir = Path(root) / f"{label}_{ds}_seed{seed}"
            rec = train_run(run_dir, apply_selection(config_for(ds, seed), selection), bundle, device,
                            overwrite=overwrite)  # fmt: skip
            f, H = rec["fit"], rec["config"]["H"]
            ev = rec["evaluations"]
            tests = "  ".join(f"{d} test {ev[f'{d}_test_H{H}_from-{ds}_alpha1']['metrics']['all']['mse']:.4f}"
                              for d in datasets)  # fmt: skip
            print(f"{run_dir.name:28s} best epoch {f['best_epoch']:2d}/{f['epochs_run']:2d}  "
                  f"val {f['best_val_mse']:.4f}  {tests}  [{time.perf_counter() - t_start:.0f}s]", flush=True)
            out.append(rec)
    return out


# ---------------------------------------------------------------- derived runs (Phase 5 alpha modes, Phase 6)

DERIVED_DIR = "derived"  # derived runs of a parent live in <parent>/derived/<name>/


def repo_relative(path: Path) -> str:
    """``path`` relative to the repository root, as a POSIX string (how configs name run directories).
    A path outside the repository (a test's temporary directory) is given in full.

    A path that reaches another checkout through a directory junction (a sweep worktree whose ``runs/cap100``
    links to the main checkout's) resolves outside this repository; it is then taken relative to the
    repository as written, unresolved, so both checkouts name a run directory the same way."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return Path(path).absolute().relative_to(REPO_ROOT.absolute()).as_posix()
    except ValueError:
        return p.as_posix()


def derived_dir(parent_dir: Path, name: str) -> Path:
    return Path(parent_dir) / DERIVED_DIR / name


def parent_reference(parent_dir: Path) -> dict:
    """The ``parent`` entry of a derived config: the parent's repo-relative run directory and the
    checkpoint SHA-256 its (completed) record names. Raises if the parent is unusable."""
    parent_dir = Path(parent_dir)
    rec = _usable_parent(parent_dir)
    return {"run_dir": repo_relative(parent_dir), "checkpoint_sha256": rec["checkpoint"]["sha256"]}


def _usable_parent(parent_dir: Path) -> dict:
    if not is_complete(parent_dir):
        raise ParentError(f"{parent_dir} is not a completed run")
    rec = load_record(parent_dir)
    if not (rec.get("checkpoint") or {}).get("sha256"):
        raise ParentError(f"{parent_dir} has no checkpoint in its record")
    if missing := missing_artifacts(parent_dir, rec):
        raise ParentError(f"parent {parent_dir}: {missing} are missing or do not match its record")
    return rec


class ParentError(RuntimeError):
    """A derived run's parent is missing, incomplete, or does not match the derived config."""


@dataclass(eq=False)
class DerivedContext:
    """What a derived run's ``fn`` receives. ``model`` is a fresh model holding the parent's
    checkpoint (verified against the parent record's SHA-256), on ``device``, in eval mode."""

    model: Forecaster
    parent_dir: Path
    parent: dict  # the parent's record
    config: dict  # the derived run's own config
    recorder: RunRecorder
    bundle: ETTBundle
    device: torch.device | str


def derived_run(run_dir: Path, parent_dir: Path, config: dict, fn, bundle: ETTBundle,
                device: torch.device | str, overwrite: bool = False) -> dict:  # fmt: skip
    """Run ``fn(ctx: DerivedContext)`` on a completed parent run's reloaded checkpoint; return the record.

    ``config`` is the derived run's own JSON-able config. Its ``parent`` entry must equal
    ``parent_reference(parent_dir)``: the parent's repo-relative run directory and checkpoint
    SHA-256. The parent must be a completed run whose checkpoint file is present and matches its
    record, and whose record still names that SHA-256; otherwise the run refuses (``ParentError``),
    on resume as well. Because the SHA-256 is part of the config, a retrained parent also fails
    ``should_skip``'s full-config comparison against a stored derived record.

    The derived run has its own ``RunRecorder`` record and provenance in ``run_dir`` (normally
    ``derived_dir(parent_dir, name)``). ``fn`` writes evaluations, summaries, and (Phase 6) a
    checkpoint through ``ctx.recorder``. A completed run of the same config is skipped (its record
    is returned) unless ``overwrite``, provided its own artifacts are intact.
    """
    run_dir, parent_dir = Path(run_dir), Path(parent_dir)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("call provenance.configure_determinism() before a derived run")
    parent = _usable_parent(parent_dir)
    want = {"run_dir": repo_relative(parent_dir), "checkpoint_sha256": parent["checkpoint"]["sha256"]}
    if config.get("parent") != want:
        raise ParentError(f"derived config names parent {config.get('parent')}, but {parent_dir} is {want}")
    if not overwrite and should_skip(run_dir, config):
        rec = load_record(run_dir)
        if missing := missing_artifacts(run_dir, rec):
            raise RunExistsError(f"{run_dir} is recorded as completed but {missing} are missing or "
                                 f"do not match the record; rerun with overwrite=True")  # fmt: skip
        return rec
    pcfg = parent["config"]
    with RunRecorder(run_dir, config, bundle.provenance(), seed=pcfg.get("seed"), overwrite=overwrite) as rec:
        model = _model_from_config(pcfg).to(device)
        data = (parent_dir / CHECKPOINT_FILE).read_bytes()  # load exactly the bytes whose hash is checked
        if sha256_bytes(data) != want["checkpoint_sha256"]:
            raise ParentError(f"{parent_dir / CHECKPOINT_FILE} changed while the derived run started")
        model.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["state_dict"])
        model.eval()
        rec.set_model({**model.describe(), "device": str(device)})
        rec.set_summary("parent_config", pcfg)
        fn(DerivedContext(model=model, parent_dir=parent_dir, parent=parent, config=config, recorder=rec,
                          bundle=bundle, device=device))  # fmt: skip
        return rec.record


def current_derived(run_dir: Path, parent_dir: Path) -> dict | None:
    """The completed derived record in ``run_dir`` if it belongs to ``parent_dir`` as it is now, else None.

    A derived record goes stale when its parent is retrained (``train_run(..., overwrite=True)`` keeps
    ``<parent>/derived/``): the record then names a checkpoint SHA-256 the parent no longer has. Reports
    and listings read derived records only through this check. It compares records only; ``derived_run``
    additionally verifies the parent's checkpoint file.
    """
    run_dir, parent_dir = Path(run_dir), Path(parent_dir)
    if not (is_complete(run_dir) and is_complete(parent_dir)):
        return None
    rec, parent = load_record(run_dir), load_record(parent_dir)
    want = {"run_dir": repo_relative(parent_dir), "checkpoint_sha256": (parent.get("checkpoint") or {}).get("sha256")}
    return rec if rec["config"].get("parent") == want else None
