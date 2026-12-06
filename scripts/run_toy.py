"""Phase 4 toy validation of the masked layer (PLAN D22): planted-mask regression.

    python scripts/run_toy.py [--force] [--allow-dirty] [--device cuda]

Trains the masked-TCN student under condition (3) (alpha = 1) and condition (4) (alpha drawn
from {0.5, 1, 1.5, 2} per batch, D21), each at every lr of the TCN-family grid (D15, D20).
Runs land in runs/phase4/toy/cond<c>_lr<lr>/. Takes a few minutes on the local GPU and resumes.
Then run scripts/make_tables.py (results/phase4/toy.md).
"""

from __future__ import annotations

import argparse
import time

import torch

from weight_agnostic import toy
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, require_clean_tree
from weight_agnostic.runner import TCN_LR_GRID

ROOT = RUNS_DIR / "phase4" / "toy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    data = toy.toy_data(args.device)
    t_start = time.perf_counter()
    for cond in toy.CONDITIONS:
        for lr in TCN_LR_GRID:
            run_dir = ROOT / f"cond{cond}_lr{lr:g}"
            rec = toy.toy_run(run_dir, toy.toy_config(cond, lr), data, args.device, overwrite=args.force)
            t, f = rec["toy"], rec["fit"]
            print(f"{run_dir.name:18s} criterion {t['initial_val_criterion']:.5f} -> {t['best_val_criterion']:.5f} "
                  f"(ratio {t['ratio']:.4f})  best epoch {f['best_epoch']}/{f['epochs_run']}  "
                  f"mask changed {t['mask_entries_changed_fraction']:.3f}  [{time.perf_counter() - t_start:.0f}s]",
                  flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
