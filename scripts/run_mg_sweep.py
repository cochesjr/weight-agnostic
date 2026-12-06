"""Phase 7 Mackey-Glass sweep (PLAN D28, D29), with alpha modes (D23) for the TCN family.

    python scripts/run_mg_sweep.py [--only LABEL ...] [--no-alpha-modes] [--list] [--force] [--allow-dirty]
                                   [--device cuda]

Regimes MG17, MG20, MG26, MG30 (weight_agnostic.data.mackey_glass): source tau = 17, targets
tau' in {20, 26, 30}. Every run lands in runs/phase7/mackey_glass/:
  1. persistence: no training, one run per regime as the normalizing "source" (persistence_<regime>/),
     evaluated on val and test of every regime, as in the Phase 3 sweep.
  2. For each trained label, the D15 selection on MG17 val at seed 0 (select/<label>/<grid point>/,
     the choice in select/<label>/selection.json): the TCN-family grid {1e-4, 3e-4, 1e-3, 3e-3} for
     the dense TCN and conditions (2)-(4); {3e-4, 1e-3, 3e-3} for DLinear; the 108-point ESN grid.
  3. The selected configuration trained on each regime (the tau'-trained models are the D17
     denominators): seeds 0-4 for the TCN family, 0-2 for DLinear and the ESN, each evaluated at
     alpha = 1 on val and test of every regime: <label>_<regime>_seed<s>/.
  4. Alpha modes for every TCN-family final (<final>/derived/alpha_modes/, as scripts/run_alpha_modes.py
     does for ETT): the MG17-trained finals on MG17 val and test and on each target's test split; the
     tau'-trained finals on their own val and test. --no-alpha-modes skips this step.

Labels: tcn_C128 (condition 1), masked2_C128_k50, masked3_C128_k50, masked4_C128_k50 (D24's headline
configuration), dlinear, esn, persistence. The model, its kwargs, and the training settings (D14,
including the TCN family's epoch cap) are those of the ETT sweeps, read from their base configs:
scripts/run_tcn_sweep.py for the TCN family, scripts/run_sweep.py for DLinear and the ESN. Only
phase, experiment, training dataset, and evaluation list differ. RevIN on (D6). The sweep resumes:
completed runs are skipped. --list prints every run with its status and the totals.
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import torch

from weight_agnostic.alpha_modes import KIND, alpha_mode_config, run_alpha_modes
from weight_agnostic.data import mackey_glass as mg
from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, is_complete, require_clean_tree
from weight_agnostic.runner import (
    LR_GRID,
    SELECTION_FILE,
    TCN_LR_GRID,
    current_derived,
    derived_dir,
    derived_run,
    esn_grid_configs,
    eval_run,
    parent_reference,
    run_finals,
    select_esn,
    select_lr,
)

SCRIPTS = Path(__file__).resolve().parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tcn_sweep = _script("run_tcn_sweep")  # the TCN family's labels and D14 settings
baseline_sweep = _script("run_sweep")  # DLinear, the ESN, and the naive configs

PHASE, EXPERIMENT = 7, "mackey_glass"
ROOT = RUNS_DIR / "phase7" / "mackey_glass"
DATASETS = mg.DATASETS
EVAL = [[d, s] for d in DATASETS for s in ("val", "test")]  # every final, on every regime
TCN_LABELS = ("tcn_C128", "masked2_C128_k50", "masked3_C128_k50", "masked4_C128_k50")  # D29, at D24's (C, k)
BASELINE_LABELS = ("dlinear", "esn")
NAIVE = ("persistence",)  # seasonal-naive is omitted: no daily season (D29)
LABELS = (*NAIVE, *TCN_LABELS, *BASELINE_LABELS)  # run order
SEEDS = {**{x: tcn_sweep.SEEDS for x in TCN_LABELS}, **{x: baseline_sweep.SEEDS for x in BASELINE_LABELS}}  # D14


def base_config(label: str, train_dataset: str = mg.SOURCE, seed: int = 0) -> dict:
    """The configuration before D15 selection: the ETT sweep's, retargeted to the Mackey-Glass regimes."""
    if label in TCN_LABELS:
        c = tcn_sweep.base_config(label, "ETTh1", seed)
    elif label in BASELINE_LABELS:
        c = baseline_sweep.base_config(label, "ETTh1", seed)
    else:
        raise ValueError(f"{label!r} is not a trained Mackey-Glass label")
    return {**c, "phase": PHASE, "experiment": EXPERIMENT, "train_dataset": train_dataset, "eval": EVAL}


def naive_config(label: str, train_dataset: str) -> dict:
    return {**baseline_sweep.naive_config(label, train_dataset), "phase": PHASE, "experiment": EXPERIMENT,
            "eval": EVAL}  # fmt: skip


def select(label: str, bundle, device, overwrite: bool) -> dict:
    root = ROOT / "select" / label
    if label == "esn":
        return select_esn(root, base_config(label), bundle, device, overwrite=overwrite)
    grid = TCN_LR_GRID if label in TCN_LABELS else LR_GRID
    return select_lr(root, base_config(label), bundle, device, grid=grid, overwrite=overwrite)


def final_dir(label: str, ds: str, seed: int) -> Path:
    return ROOT / f"{label}_{ds}_seed{seed}"  # runner.run_finals' layout


def plan(labels=LABELS, alpha_modes: bool = True) -> list[tuple[str, str, Path]]:
    """Every run, in order: (kind, label, run dir); kind is naive, select, final, or alpha_modes."""
    out = []
    for label in labels:
        if label in NAIVE:
            out += [("naive", label, ROOT / f"{label}_{ds}") for ds in DATASETS]
            continue
        if label == "esn":
            grid = list(esn_grid_configs(base_config(label)))
        else:
            grid = [f"lr{lr:g}" for lr in (TCN_LR_GRID if label in TCN_LABELS else LR_GRID)]
        out += [("select", label, ROOT / "select" / label / g) for g in grid]
        finals = [final_dir(label, ds, s) for ds in DATASETS for s in SEEDS[label]]
        out += [("final", label, d) for d in finals]
        if alpha_modes and label in TCN_LABELS:
            out += [("alpha_modes", label, derived_dir(d, KIND)) for d in finals]
    return out


def _done(kind: str, run_dir: Path) -> bool:
    if kind == "alpha_modes":
        return current_derived(run_dir, run_dir.parent.parent) is not None
    return is_complete(run_dir)


def run_alpha_modes_for(final_dirs, bundle, device, overwrite: bool, t_start: float, phase: int = PHASE) -> None:
    """The D23 derived run of each final in ``final_dirs`` (resumable), one progress line each."""
    for d in final_dirs:
        t0 = time.perf_counter()
        rec = derived_run(derived_dir(d, KIND), d, alpha_mode_config(parent_reference(d), phase=phase),
                          run_alpha_modes, bundle, device, overwrite=overwrite)  # fmt: skip
        s = rec[KIND]
        tests = "  ".join(f"{e['dataset']} {e['curve']['1']['mse']:.4f}" for r, e in s["roles"].items()
                          if r != "source_val")  # fmt: skip
        print(f"{d.name:32s} alpha* {s['alpha_star']:.1f}  test MSE at alpha = 1: {tests}  "
              f"[{time.perf_counter() - t0:.0f}s, total {time.perf_counter() - t_start:.0f}s]", flush=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=LABELS, help="run only these labels")
    ap.add_argument("--no-alpha-modes", action="store_true", help="skip the alpha-mode derived runs")
    ap.add_argument("--list", action="store_true", help="list every run and its status, then exit")
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    labels = [x for x in LABELS if x in (args.only or LABELS)]

    if args.list:
        runs = plan(labels, not args.no_alpha_modes)
        for kind, label, d in runs:
            print(f"{kind:12s} {d.relative_to(RUNS_DIR).as_posix():70s} {'done' if _done(kind, d) else 'todo'}")
        for kind in ("naive", "select", "final", "alpha_modes"):
            n = [d for k, _, d in runs if k == kind]
            print(f"{kind}: {len(n)} runs, {sum(not _done(kind, d) for d in n)} to do")
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle(DATASETS)
    t_start = time.perf_counter()
    for label in labels:
        if label in NAIVE:
            for ds in DATASETS:
                run_dir = ROOT / f"{label}_{ds}"
                rec = eval_run(run_dir, naive_config(label, ds), bundle, args.device, overwrite=args.force)
                m = rec["evaluations"][f"{mg.SOURCE}_val_H{rec['config']['H']}_from-{ds}_alpha1"]["metrics"]["all"]
                print(f"{run_dir.name:28s} {mg.SOURCE} val MSE {m['mse']:.4f}", flush=True)
            continue
        sel = select(label, bundle, args.device, args.force)
        print(f"{label}: D15 selection {sel.get('chosen_lr', sel.get('chosen'))} "
              f"({(ROOT / 'select' / label / SELECTION_FILE).relative_to(RUNS_DIR).as_posix()})", flush=True)  # fmt: skip
        run_finals(ROOT, label, lambda ds, seed: base_config(label, ds, seed), sel, SEEDS[label], bundle,
                   args.device, overwrite=args.force, t_start=t_start, datasets=DATASETS)  # fmt: skip
        if label in TCN_LABELS and not args.no_alpha_modes:
            run_alpha_modes_for([final_dir(label, ds, s) for ds in DATASETS for s in SEEDS[label]], bundle,
                                args.device, args.force, t_start)  # fmt: skip


if __name__ == "__main__":
    main()
