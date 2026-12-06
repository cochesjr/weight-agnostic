"""Phase 7 condition (4) alpha-set experiment (PLAN D33, analysis note 7).

    python scripts/run_alpha_sets.py [--only LABEL ...] [--list] [--force] [--allow-dirty] [--device cuda]

Condition (4) at the headline configuration (D24), trained and early-stopped on a different alpha set:
masked4_C128_k50_aplus on {1, 1.5, 2} (dropping alpha = 0.5) and, as the control, masked4_C128_k50_aminus
on {0.5, 1, 1.5} (dropping alpha = 2). Each label is the ETT sweep's masked4_C128_k50 configuration
(scripts/run_tcn_sweep.py base_config: model, kwargs, D14 settings including the TCN family's epoch cap,
evaluation list) with its own train and val alphas, phase 7, and its own label. Each gets its own D15
selection on ETTh1 val at seed 0 over the TCN-family grid (the equal-budget rule), then ETTh1-trained
finals with seeds 0-4. No ETTh2-trained finals and no alpha modes: the read-out is the alpha = 1 ETTh1
val and test MSE against conditions (3) and (4), paired by seed. Runs land in runs/phase7/alpha_sets/.
The sweep resumes: completed runs are skipped.

Learning-rate check (added 2026-11-06 after the results, descriptive): 𝒜₋'s D15 selection chose lr 1e-3
while (4) and 𝒜₊ use 3e-4, so 𝒜₋ differs from (4) in two things. masked4_C128_k50_aminus_lr3e-4 trains
𝒜₋ at (4)'s lr 3e-4 with no selection of its own (ETTh1-trained finals, seeds 0-4), so its comparison
with (4) changes the alpha set alone. It is a check on the confound, not a D15-selected configuration.
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import torch

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, is_complete, require_clean_tree
from weight_agnostic.runner import TCN_LR_GRID, run_finals, select_lr

SCRIPTS = Path(__file__).resolve().parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tcn_sweep = _script("run_tcn_sweep")

PHASE, EXPERIMENT = 7, "alpha_sets"
ROOT = RUNS_DIR / "phase7" / "alpha_sets"
PARENT = "masked4_C128_k50"
LABELS = {f"{PARENT}_aplus": (1.0, 1.5, 2.0), f"{PARENT}_aminus": (0.5, 1.0, 1.5)}  # label -> train/val alphas
SEEDS = tcn_sweep.SEEDS  # D14: the TCN family
DATASETS = ("ETTh1",)  # analysis note 7: ETTh1-trained finals only
FIXED_LR = {f"{PARENT}_aminus_lr3e-4": ((0.5, 1.0, 1.5), 3e-4)}  # label -> (alphas, lr): the learning-rate check


def base_config(label: str, train_dataset: str = "ETTh1", seed: int = 0) -> dict:
    """The ETT sweep's condition (4) headline configuration with ``label``'s alpha set."""
    c = tcn_sweep.base_config(PARENT, train_dataset, seed)
    alphas = list(LABELS[label] if label in LABELS else FIXED_LR[label][0])
    return {**c, "phase": PHASE, "experiment": EXPERIMENT, "label": label,
            "train": {**c["train"], "train_alphas": alphas, "val_alphas": alphas}}  # fmt: skip


def final_dirs(label: str) -> list[Path]:
    return [ROOT / f"{label}_{ds}_seed{s}" for ds in DATASETS for s in SEEDS]  # runner.run_finals' layout


def plan(labels=tuple(LABELS) + tuple(FIXED_LR)) -> list[tuple[str, str, Path]]:
    out = []
    for label in labels:
        if label in LABELS:
            out += [("select", label, ROOT / "select" / label / f"lr{lr:g}") for lr in TCN_LR_GRID]
        out += [("final", label, d) for d in final_dirs(label)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=[*LABELS, *FIXED_LR], help="run only these labels")
    ap.add_argument("--list", action="store_true", help="list every run and its status, then exit")
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    labels = [x for x in (*LABELS, *FIXED_LR) if x in (args.only or (*LABELS, *FIXED_LR))]

    if args.list:
        runs = plan(labels)
        for kind, label, d in runs:
            print(f"{kind:8s} {d.relative_to(RUNS_DIR).as_posix():60s} {'done' if is_complete(d) else 'todo'}")
        for kind in ("select", "final"):
            n = [d for k, _, d in runs if k == kind]
            print(f"{kind}: {len(n)} runs, {sum(not is_complete(d) for d in n)} to do")
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    t_start = time.perf_counter()
    for label in labels:
        if label in FIXED_LR:  # the learning-rate check: (4)'s lr, no selection of its own
            sel = {"chosen_lr": FIXED_LR[label][1]}
            print(f"{label}: fixed lr {sel['chosen_lr']:g} (no D15 selection)", flush=True)
        else:
            sel = select_lr(ROOT / "select" / label, base_config(label), bundle, args.device, grid=TCN_LR_GRID,
                            overwrite=args.force)  # fmt: skip
            print(f"{label}: D15 selection lr {sel['chosen_lr']:g}", flush=True)
        run_finals(ROOT, label, lambda ds, seed: base_config(label, ds, seed), sel, SEEDS, bundle, args.device,
                   overwrite=args.force, t_start=t_start, datasets=DATASETS)  # fmt: skip


if __name__ == "__main__":
    main()
