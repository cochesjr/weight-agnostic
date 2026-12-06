"""Phase 8 extra finals (PLAN D35 inputs, D37): more seeds of the headline models at frozen D15 lrs.

    python scripts/run_phase8_seeds.py [--group headline|aminus ...] [--seeds 5 6 ...] [--list] [--force]
                                       [--allow-dirty] [--device cuda]

Groups (run in this order):
  headline  D35: seeds 5-19 of tcn_C128, matched_C32 and masked{2,3,4}_C128_k50, each trained on ETTh1
            and on ETTh2. Seed by seed: every label and dataset of seed 5, then seed 6, and so on, so a
            stopped queue leaves complete seeds. 150 finals.
  aminus    D37: masked4_C128_k50_aminus (alpha set {0.5, 1, 1.5}) at its D15 lr, on ETTh2 seeds 0-19 and
            ETTh1 seeds 5-19 (ETTh1 seeds 0-4 exist in runs/phase7/alpha_sets/). 35 finals, seed by seed.

Every config is the original sweep's (scripts/run_tcn_sweep.py base_config, or run_alpha_sets.py for
aminus) with only the seed changed. The learning rate is the label's committed D15 selection, read from its
selection.json and never re-selected. Runs land in runs/phase8/seeds/<label>_<train>_seed<s>/, so the
committed cap-100 and Phase 7 tables stay byte-identical. The sweep resumes: completed runs are skipped.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.paths import RUNS_DIR
from weight_agnostic.provenance import configure_determinism, is_complete, require_clean_tree
from weight_agnostic.runner import apply_selection, train_run

SCRIPTS = Path(__file__).resolve().parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tcn_sweep = _script("run_tcn_sweep")
alpha_sets = _script("run_alpha_sets")

ROOT = RUNS_DIR / "phase8" / "seeds"
HEADLINE = ("tcn_C128", "matched_C32", "masked2_C128_k50", "masked3_C128_k50", "masked4_C128_k50")
AMINUS = "masked4_C128_k50_aminus"
DATASETS = ("ETTh1", "ETTh2")
NEW_SEEDS = tuple(range(5, 20))  # D35: seeds 0-4 are the cap-100 finals
ALL_SEEDS = tuple(range(20))
GROUPS = ("headline", "aminus")


def selection_path(label: str) -> Path:
    if label == AMINUS:
        return alpha_sets.ROOT / "select" / label / "selection.json"
    return tcn_sweep.root(label) / "select" / label / "selection.json"


def selection(label: str) -> dict:
    """The committed D15 selection (read only)."""
    return json.loads(selection_path(label).read_text(encoding="utf-8"))


def base_config(label: str, train_dataset: str, seed: int) -> dict:
    if label == AMINUS:
        return alpha_sets.base_config(label, train_dataset, seed)
    return tcn_sweep.base_config(label, train_dataset, seed)


def final_config(label: str, train_dataset: str, seed: int) -> dict:
    return apply_selection(base_config(label, train_dataset, seed), selection(label))


def plan(groups=GROUPS, seeds=None) -> list[tuple[str, str, int, Path]]:
    """(label, train dataset, seed, run dir) in run order."""
    out = []
    if "headline" in groups:
        for s in NEW_SEEDS:
            out += [(lab, ds, s, ROOT / f"{lab}_{ds}_seed{s}") for lab in HEADLINE for ds in DATASETS]
    if "aminus" in groups:
        for s in ALL_SEEDS:
            dss = ("ETTh2",) if s < 5 else DATASETS
            out += [(AMINUS, ds, s, ROOT / f"{AMINUS}_{ds}_seed{s}") for ds in dss]
    if seeds is not None:
        out = [r for r in out if r[2] in seeds]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--seeds", nargs="+", type=int, help="only these seeds")
    ap.add_argument("--list", action="store_true", help="list every run and its status, then exit")
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    runs = plan([g for g in GROUPS if g in args.group], args.seeds)

    if args.list:
        for lab, ds, s, d in runs:
            print(f"{d.relative_to(RUNS_DIR).as_posix():60s} lr {selection(lab)['chosen_lr']:g}  "
                  f"{'done' if is_complete(d) else 'todo'}")
        print(f"{len(runs)} finals, {sum(not is_complete(d) for *_, d in runs)} to do")
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    t0 = time.perf_counter()
    for lab, ds, s, d in runs:
        rec = train_run(d, final_config(lab, ds, s), bundle, args.device, overwrite=args.force)
        f, H, ev = rec["fit"], rec["config"]["H"], rec["evaluations"]
        tests = "  ".join(f"{t} test {ev[f'{t}_test_H{H}_from-{ds}_alpha1']['metrics']['all']['mse']:.4f}"
                          for t in DATASETS)  # fmt: skip
        print(f"{d.name:40s} best epoch {f['best_epoch']:3d}/{f['epochs_run']:3d}  val {f['best_val_mse']:.4f}  "
              f"{tests}  [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
