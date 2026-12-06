"""Phase 2 protocol check: DLinear, RevIN off, official LTSF-Linear ETTh1 recipe at L=96, H=96.

    python scripts/run_protocol_check.py [--force] [--allow-dirty] [--device cuda] [--seeds 0 1 2]

Recipe (cure-lab/LTSF-Linear: scripts/EXP-LongForecasting/Linear/etth1.sh, run_longExp.py,
utils/tools.py, data_provider/data_factory.py): Adam, MSE, learning rate 0.005, batch 32
multivariate samples (one timestamp, all 7 variables), train batches shuffled with the last
incomplete one dropped, 10 epochs, early stopping with patience 3 on val, lradj 'type1'.
The official script uses seq_len 336; PLAN runs the same recipe at L=96, the look-back of
the reference figures. Two harness differences remain: val and test use every window
(LTSF-Linear drops the last incomplete val batch and shuffles val), and seeds are 0..2
(LTSF-Linear fixes 2021).

Runs land in runs/phase2/protocol_dlinear_ETTh1_H96_seed<s>/. Then run scripts/make_tables.py.
"""

from __future__ import annotations

import argparse

import torch

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, require_clean_tree
from weight_agnostic.runner import train_run

PROTOCOL_TRAIN = {"lr": 0.005, "batch_size": 32, "max_epochs": 10, "patience": 3,
                  "lr_schedule": "ltsf_type1", "group_by_time": True, "drop_last": True}  # fmt: skip


def protocol_config(seed: int) -> dict:
    return {"phase": 2, "experiment": "protocol_check", "model": "dlinear", "model_kwargs": {},
            "revin": False, "train_dataset": "ETTh1", "L": 96, "H": 96, "seed": seed,
            "train": dict(PROTOCOL_TRAIN), "eval": [["ETTh1", "val"], ["ETTh1", "test"]]}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    for seed in args.seeds:
        run_dir = RUNS_DIR / "phase2" / f"protocol_dlinear_ETTh1_H96_seed{seed}"
        rec = train_run(run_dir, protocol_config(seed), bundle, args.device, overwrite=args.force)
        m = rec["evaluations"]["ETTh1_test_H96_from-ETTh1_alpha1"]["metrics"]["all"]
        f = rec["fit"]
        print(f"{run_dir.name}: best epoch {f['best_epoch']}/{f['epochs_run']}  "
              f"val MSE {f['best_val_mse']:.4f}  test MSE {m['mse']:.4f} MAE {m['mae']:.4f}")


if __name__ == "__main__":
    main()
