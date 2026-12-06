"""Phase 6 recovery-curve adaptation runs (PLAN D26, D27), resumable.

    python scripts/run_recovery.py [--setting main reverse] [--limit N] [--workers N] [--list] [--force]
                                   [--allow-dirty] [--device cuda]

Source finals (D27), at the TCN family's D14 epoch cap of 100 (runs/cap100/, the root ROOT below): the headline
masked configurations (masked{2,3,4}_C128_k50, ROOT/phase5/), dense C = 128 (tcn_C128, ROOT/phase4/), and the
capacity-matched dense model (ROOT/phase5/select/matched/match.json),
seeds 0-4, trained on ETTh1 (main setting, adapted on and scored against ETTh2) and on ETTh2 (reverse
setting). Each (final, option, N_a) is a derived run in <final>/derived/recovery_<option>_n<N_a>/
(weight_agnostic.adapt). N_a = 0 is the final itself and needs no run.

Options per model: alpha only and last layer and all weights for every model; output gain for the dense
ones (dense C = 128 and the matched model); scores only for the masked ones: 20 (model, option) pairs x
N_a in {50, 200, 1000} x 5 seeds x 2 settings = 600 runs.

Order (D27 priority): the main setting, then the reverse. Within a setting: condition (4) and the dense
output-gain controls first, then dense C = 128, the matched model, and conditions (2) and (3); within a
pair, N_a ascending, then seeds. Learning rates come from the D15 selection files: scores at the masked
configuration's lr (ROOT/phase5/select/<label>/selection.json), weights at the dense TCN's lr of the
model's width (ROOT/phase4/select/tcn_C<w>/ or ROOT/phase5/select/matched_C<w>/). --list prints the
plan with each run's status and exits. --workers N runs N processes at once, each taking a disjoint shard of
the runs (results are identical, about 1.4-1.7x more runs per hour at N = 2-3). The plan is static, so shard i
takes every N-th run of it; --limit then applies to each worker.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weight_agnostic import adapt as ad  # noqa: E402
from weight_agnostic.data.bundle import load_bundle  # noqa: E402
from weight_agnostic.evaluate import PreparedSplit  # noqa: E402
from weight_agnostic.paths import RUNS_DIR, cap_root  # noqa: E402
from weight_agnostic.provenance import configure_determinism, is_complete, load_record, require_clean_tree  # noqa: E402
from weight_agnostic.runner import current_derived, derived_dir, derived_run, parent_reference, repo_relative  # noqa: E402
from weight_agnostic.shard import parse_shard, spawn_workers  # noqa: E402

SEEDS, SETTINGS = ad.SEEDS, ad.SETTINGS
ROOT = cap_root(RUNS_DIR)  # the TCN family at the D14 cap (runs/cap100)


def matched_label() -> str:
    path = ROOT / "phase5" / "select" / "matched" / "match.json"
    label = json.loads(path.read_text(encoding="utf-8"))["chosen_label"] if path.exists() else None
    if not label:
        raise SystemExit(f"no capacity-matched model chosen ({path}); D27 needs it")
    return label


pairs = ad.recovery_pairs


def parent_dir(label: str, train: str, seed: int) -> Path:
    phase = 4 if label.startswith("tcn_") else 5
    return ROOT / f"phase{phase}" / f"{label}_{train}_seed{seed}"


def selection_path(label: str) -> Path:
    phase = 4 if label.startswith("tcn_") else 5
    return ROOT / f"phase{phase}" / "select" / label / "selection.json"


def weight_lr_source(width: int) -> Path:
    """D27: weights adapt at the dense TCN's D15 lr of the model's width."""
    for p in (selection_path(f"tcn_C{width}"), selection_path(f"matched_C{width}")):
        if p.exists():
            return p
    raise SystemExit(f"no dense D15 selection at width {width}")


def lr_for(label: str, option: str, parent_config: dict) -> tuple[float | None, str | None]:
    if option not in ad.GRADIENT_OPTIONS:
        return None, None
    path = selection_path(label) if option == "scores" else weight_lr_source(parent_config["model_kwargs"]["width"])
    return float(json.loads(path.read_text(encoding="utf-8"))["chosen_lr"]), repo_relative(path)


def plan(settings: list[str]) -> list[tuple[str, str, str, int, int]]:
    """(setting, label, option, N_a, seed) of every run, in priority order."""
    matched = matched_label()
    return [(s, label, option, n_a, seed) for s in settings for label, option in pairs(matched)
            for n_a in ad.N_A for seed in SEEDS]  # fmt: skip


run_name = ad.run_name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    ap.add_argument("--limit", type=int, help="stop after this many runs (completed ones are not counted; per worker)")
    ap.add_argument("--workers", type=int, default=1, help="run this many shard processes at once")
    ap.add_argument("--shard", help="i/N: only this shard of the runs (set by --workers)")
    ap.add_argument("--list", action="store_true", help="list the runs and their status, then exit")
    ap.add_argument("--force", action="store_true", help="redo completed derived runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--no-predictions", action="store_true", help="do not save target-test predictions")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    shard = parse_shard(args.shard)
    if args.workers > 1 and shard is None and not args.list:
        sys.exit(spawn_workers(__file__, sys.argv[1:], args.workers))

    runs = plan(args.setting)
    if shard is not None:
        runs = runs[shard[0] :: shard[1]]  # the plan is static: shards are disjoint and balanced
    if args.list:
        todo = 0
        for s, label, option, n_a, seed in runs:
            p = parent_dir(label, SETTINGS[s], seed)
            dd = derived_dir(p, run_name(option, n_a))
            if not is_complete(p):
                state = "NO PARENT"
            else:
                state = "done" if current_derived(dd, p) else ("STALE" if is_complete(dd) else "todo")
            todo += state != "done"
            print(f"{s:8s} {p.name:32s} {option:7s} N_a={n_a:<5d} {state}")
        print(f"{len(runs)} runs, {todo} to do")
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    cache: dict = {}  # shared per source dataset: the target-test PreparedSplit and the D8 windows

    def shared(src: str, n_a: int, L: int, H: int):
        tgt = ad.target_of(src)
        if ("test", src) not in cache:
            cache[("test", src)] = PreparedSplit(bundle[tgt], ad.EVAL_SPLIT, bundle.norms[src], bundle.norms[tgt], L,
                                                 H, args.device)  # fmt: skip
        if ("win", src, n_a) not in cache:
            cache[("win", src, n_a)] = ad.adaptation_windows(bundle[tgt], bundle.norms[src], n_a, L, H, args.device)
        return cache[("win", src, n_a)], cache[("test", src)]

    t_start, done = time.perf_counter(), 0
    for s, label, option, n_a, seed in runs:
        p = parent_dir(label, SETTINGS[s], seed)
        dd = derived_dir(p, run_name(option, n_a))
        if not args.force and current_derived(dd, p):
            continue
        if args.limit is not None and done >= args.limit:
            break
        pcfg = load_record(p)["config"]
        lr, lr_src = lr_for(label, option, pcfg)
        cfg = ad.recovery_config(parent_reference(p), pcfg, option, n_a, lr, lr_src)
        windows, prepared = shared(pcfg["train_dataset"], n_a, pcfg["L"], pcfg["H"])
        t0 = time.perf_counter()
        rec = derived_run(dd, p, cfg,
                          lambda ctx: ad.run_recovery(ctx, windows=windows, prepared=prepared,
                                                      save_predictions=not args.no_predictions),
                          bundle, args.device, overwrite=args.force)  # fmt: skip
        done += 1
        a = rec["adaptation"]
        (ev,) = rec["evaluations"].values()
        extra = {"alpha": f"alpha {a.get('alpha')}", "gain": f"gain {a.get('gain', 0):.4f}"}.get(
            option, f"best step {a.get('best_step')}/{a.get('steps_run')}")
        print(f"{s:8s} {p.name:32s} {option:7s} N_a={n_a:<5d} target test {ev['metrics']['all']['mse']:.4f}  {extra}  "
              f"[{time.perf_counter() - t0:.1f}s, total {time.perf_counter() - t_start:.0f}s]", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
