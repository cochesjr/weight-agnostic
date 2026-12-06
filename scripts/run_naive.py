"""Phase 1: evaluate persistence and seasonal-naive, writing one run record per configuration.

    python scripts/run_naive.py [--force] [--allow-dirty] [--device cuda]

Runs land in runs/phase1/<model>_<dataset>_H<H>/. Completed runs are skipped unless --force.
"""

from __future__ import annotations

import argparse

import torch

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.data.ett import DATASETS
from weight_agnostic.evaluate import evaluate
from weight_agnostic.models.naive import NAIVE_MODELS
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import RunRecorder, configure_determinism, require_clean_tree, should_skip

L = 96
HORIZONS = (24, 96)  # 24: project setting; 96: published-number check


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    root = RUNS_DIR / "phase1"

    for model_name, cls in NAIVE_MODELS.items():
        for dataset in DATASETS:
            for H in HORIZONS:
                run_dir = root / f"{model_name}_{dataset}_H{H}"
                # Naive models have no training data; "train_dataset" names whose
                # statistics normalize their inputs (irrelevant: they are affine-equivariant).
                config = {"phase": 1, "model": model_name, "train_dataset": dataset, "L": L, "H": H,
                          "eval": [[dataset, "val"], [dataset, "test"]]}  # fmt: skip
                if not args.force and should_skip(run_dir, config):
                    print(f"skip  {run_dir.name} (completed)")
                    continue
                model = cls(L, H).to(args.device)
                with RunRecorder(run_dir, config, bundle.provenance(), seed=None, overwrite=args.force) as rec:
                    rec.set_model({**model.describe(), "device": args.device})
                    for ds, split in config["eval"]:
                        r = evaluate(model, bundle[ds], split, bundle.norms[dataset], bundle.norms[ds],
                                     device=args.device)  # fmt: skip
                        rec.add_evaluation(r)
                        m = r.metrics["all"]
                        print(f"done  {run_dir.name:32s} {ds} {split:5s} MSE {m['mse']:.4f} MAE {m['mae']:.4f}")


if __name__ == "__main__":
    main()
