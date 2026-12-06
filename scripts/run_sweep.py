"""Phase 3 sweep: every baseline at L=96, H=24, trained on ETTh1 and on ETTh2, 3 seeds.

    python scripts/run_sweep.py [--force] [--allow-dirty] [--device cuda] [--only LABEL ...]

For each trained configuration (PLAN D12-D15):
  1. D15 selection on ETTh1 val at seed 0: the learning rate {3e-4, 1e-3, 3e-3} for gradient
     models, the ESN_GRID hyperparameters for the ESN. Runs land in
     runs/phase3/select/<label>/<grid point>/, the choice in runs/phase3/select/<label>/selection.json.
  2. The selected configuration trained on ETTh1 and on ETTh2 with seeds 0, 1, 2, each
     evaluated on the val and test splits of both datasets: runs/phase3/<label>_<train>_seed<s>/.
Persistence and seasonal-naive need no training; they are evaluated the same way with each
dataset's statistics as the "source": runs/phase3/<label>_<train>/.

Shared D14 settings (PLAN "Compute"): batch 256 univariate windows, at most 50 epochs, patience
10, constant learning rate, RevIN on (D6). The sweep resumes: completed runs are skipped.
Then run scripts/make_tables.py and scripts/plot_forecasts.py.
"""

from __future__ import annotations

import argparse
import time

import torch

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.data.ett import DATASETS
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, require_clean_tree
from weight_agnostic.runner import D14_TRAIN, SWEEP_EVAL, SWEEP_H, SWEEP_L, eval_run, run_finals, select_esn, select_lr

L, H = SWEEP_L, SWEEP_H
SEEDS = (0, 1, 2)
SHARED_TRAIN = D14_TRAIN
EVAL = SWEEP_EVAL
ROOT = RUNS_DIR / "phase3"

# label -> (registry name, model_kwargs). Order is the run order.
TRAINED = {
    "dlinear": ("dlinear", {}),
    "tcn_C64": ("tcn", {"width": 64}),
    "tcn_C128": ("tcn", {"width": 128}),
    "tcn_C256": ("tcn", {"width": 256}),
    "gru": ("gru", {"hidden": 128}),
    "esn": ("esn", {"units": 500}),
}
NAIVE = ("persistence", "seasonal_naive")


def base_config(label: str, train_dataset: str = "ETTh1", seed: int = 0) -> dict:
    """The configuration before D15 selection (no learning rate / ESN hyperparameters yet)."""
    model, kwargs = TRAINED[label]
    return {"phase": 3, "experiment": "baselines", "label": label, "model": model,
            "model_kwargs": dict(kwargs), "revin": True, "train_dataset": train_dataset, "L": L, "H": H,
            "seed": seed, "train": {} if model == "esn" else dict(SHARED_TRAIN), "eval": EVAL}  # fmt: skip


def naive_config(label: str, train_dataset: str) -> dict:
    return {"phase": 3, "experiment": "baselines", "label": label, "model": label, "model_kwargs": {},
            "revin": False, "train_dataset": train_dataset, "L": L, "H": H, "eval": EVAL}  # fmt: skip


def select(label: str, bundle, device, overwrite: bool) -> dict:
    root = ROOT / "select" / label
    fn = select_esn if TRAINED[label][0] == "esn" else select_lr
    return fn(root, base_config(label), bundle, device, overwrite=overwrite)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only", nargs="+", choices=[*NAIVE, *TRAINED], help="run only these labels")
    args = ap.parse_args()

    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    labels = args.only or [*NAIVE, *TRAINED]
    t_start = time.perf_counter()

    for label in [x for x in labels if x in NAIVE]:
        for ds in DATASETS:
            run_dir = ROOT / f"{label}_{ds}"
            rec = eval_run(run_dir, naive_config(label, ds), bundle, args.device, overwrite=args.force)
            m = rec["evaluations"][f"ETTh1_val_H{H}_from-{ds}_alpha1"]["metrics"]["all"]
            print(f"{run_dir.name:28s} ETTh1 val MSE {m['mse']:.4f}", flush=True)

    for label in [x for x in labels if x in TRAINED]:
        sel = select(label, bundle, args.device, args.force)
        chosen = sel.get("chosen_lr", sel.get("chosen"))
        print(f"{label}: D15 selection {chosen}", flush=True)
        run_finals(ROOT, label, lambda ds, seed: base_config(label, ds, seed), sel, SEEDS, bundle, args.device,
                   overwrite=args.force, t_start=t_start)  # fmt: skip


if __name__ == "__main__":
    main()
