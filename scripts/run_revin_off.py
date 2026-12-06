"""Phase 7 RevIN-off ablation (PLAN D30), with alpha modes (D23).

    python scripts/run_revin_off.py [--only LABEL ...] [--no-alpha-modes] [--list] [--force] [--allow-dirty]
                                    [--device cuda]

ETT, both settings, the headline configuration (D24) with RevIN off: the dense TCN C = 128 and
conditions (2)-(4) at C = 128, k = 0.5 (labels tcn_C128_norevin, masked<condition>_C128_k50_norevin).
Each label is the ETT sweep's configuration (scripts/run_tcn_sweep.py base_config: model, kwargs, D14
settings including the TCN family's epoch cap, train and val alphas, evaluation list) with
``revin: False``, phase 7, and its own label. Each gets its own D15 selection on ETTh1 val at seed 0
over the TCN-family grid, then finals on ETTh1 and ETTh2 with seeds 0-4, then the alpha-mode derived
run of every final (as scripts/run_alpha_modes.py). Runs land in runs/phase7/revin_off/. The sweep
resumes: completed runs are skipped.

With RevIN off, the model is the bare network: ``build_model(..., revin=False)`` returns the TCN or
MaskedTCN itself, with no wrapper and no affine parameters; inputs and outputs are in global z-units (D3).
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import torch

from weight_agnostic.alpha_modes import KIND
from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.data.ett import DATASETS
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, require_clean_tree
from weight_agnostic.runner import TCN_LR_GRID, derived_dir, run_finals, select_lr

SCRIPTS = Path(__file__).resolve().parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tcn_sweep = _script("run_tcn_sweep")
mg_sweep = _script("run_mg_sweep")  # plan / status helpers and the alpha-mode loop

PHASE, EXPERIMENT = 7, "revin_off"
ROOT = RUNS_DIR / "phase7" / "revin_off"
LABELS = {f"{x}_norevin": x for x in ("tcn_C128", "masked2_C128_k50", "masked3_C128_k50", "masked4_C128_k50")}
SEEDS = tcn_sweep.SEEDS  # D14: the TCN family


def base_config(label: str, train_dataset: str = "ETTh1", seed: int = 0) -> dict:
    """The ETT sweep's configuration of the RevIN-on label, with RevIN off."""
    c = tcn_sweep.base_config(LABELS[label], train_dataset, seed)
    return {**c, "phase": PHASE, "experiment": EXPERIMENT, "label": label, "revin": False}


def final_dirs(label: str) -> list[Path]:
    return [ROOT / f"{label}_{ds}_seed{s}" for ds in DATASETS for s in SEEDS]  # runner.run_finals' layout


def plan(labels=tuple(LABELS), alpha_modes: bool = True) -> list[tuple[str, str, Path]]:
    out = []
    for label in labels:
        out += [("select", label, ROOT / "select" / label / f"lr{lr:g}") for lr in TCN_LR_GRID]
        out += [("final", label, d) for d in final_dirs(label)]
        if alpha_modes:
            out += [("alpha_modes", label, derived_dir(d, KIND)) for d in final_dirs(label)]
    return out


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
            print(f"{kind:12s} {d.relative_to(RUNS_DIR).as_posix():70s} {'done' if mg_sweep._done(kind, d) else 'todo'}")
        for kind in ("select", "final", "alpha_modes"):
            n = [d for k, _, d in runs if k == kind]
            print(f"{kind}: {len(n)} runs, {sum(not mg_sweep._done(kind, d) for d in n)} to do")
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    t_start = time.perf_counter()
    for label in labels:
        sel = select_lr(ROOT / "select" / label, base_config(label), bundle, args.device, grid=TCN_LR_GRID,
                        overwrite=args.force)  # fmt: skip
        print(f"{label}: D15 selection lr {sel['chosen_lr']:g}", flush=True)
        run_finals(ROOT, label, lambda ds, seed: base_config(label, ds, seed), sel, SEEDS, bundle, args.device,
                   overwrite=args.force, t_start=t_start)  # fmt: skip
        if not args.no_alpha_modes:
            mg_sweep.run_alpha_modes_for(final_dirs(label), bundle, args.device, args.force, t_start, phase=PHASE)


if __name__ == "__main__":
    main()
