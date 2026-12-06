"""Phase 8 recovery protocol v2 (PLAN D34; D36 with --family revin_off): the recovery2 derived runs, resumable.

    python scripts/run_recovery2.py [--family revin|revin_off] [--seeds 0-4] [--setting main reverse]
                                    [--pairs all|h2|rest] [--n-a 50 200 1000 5000] [--limit N] [--workers N]
                                    [--list] [--force] [--allow-dirty] [--device cuda]

Source finals: seeds 0-4 are the D27 source finals at the TCN cap of 100 (runs/cap100/, as
scripts/run_recovery.py: phase4/ for tcn_C128, phase5/ for the masked and matched models); seeds 5-19 are
D35's extra finals in runs/phase8/seeds/<label>_<train>_seed<s>/ (``parent_root``). Each (final, option, N_a)
is a derived run in <final>/derived/recovery2_<option>_n<N_a>/ (weight_agnostic.adapt.run_recovery2).

Runs: seeds 0-4, all 20 D27 (model, option) pairs, N_a in {50, 200, 1000, 5000}, both settings (800 runs);
seeds 5-19, the five H2 pairs ((4) alpha, (4) all, dense C = 128 gain, matched gain, (4) scores; 600 runs).
Gradient options try every lr of D34's grid in one derived run.

Order: the H2 pairs first (in the order above), then the rest of the 20 pairs (D27 order); within each group
the main setting, then the reverse; within a setting, pair, then N_a ascending, then seed. --pairs h2 / rest
runs one group only; --seeds, --setting, --n-a select subsets. --list prints the plan with each run's
status; a parent that is not a completed run (seeds 5-19 until they are trained) is listed as NO PARENT,
and skipped (and counted) when running. --workers N runs N processes at once on disjoint shards of the plan
(every N-th run; --limit applies per worker), as in scripts/run_recovery.py.

--family revin_off (D36): the same recovery2 runs on the D30 RevIN-off finals in
runs/phase7/revin_off/<label>_<train>_seed<s>/ (labels tcn_C128_norevin, masked{2,3,4}_C128_k50_norevin),
seeds 0-4, both settings: 12 (model, option) pairs (alpha for all four, the gain for dense, scores for
(2)-(4), all weights for all four) x N_a in {50, 200, 1000, 5000} x 5 seeds x 2 settings = 480 runs. The
adapted model is the bare network, and the gain scales its output. --pairs h2 is the four pairs D35's H2
statistic reads ((4) alpha, (4) all, dense gain, (4) scores), rest the other eight; the order is as above.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_recovery as rr  # noqa: E402  (the D27 script: source finals and the matched label)

from weight_agnostic import adapt as ad  # noqa: E402
from weight_agnostic.data.bundle import load_bundle  # noqa: E402
from weight_agnostic.evaluate import PreparedSplit  # noqa: E402
from weight_agnostic.paths import RUNS_DIR  # noqa: E402
from weight_agnostic.provenance import configure_determinism, is_complete, load_record, require_clean_tree, to_jsonable  # noqa: E402
from weight_agnostic.runner import current_derived, derived_dir, derived_run, parent_reference  # noqa: E402
from weight_agnostic.shard import parse_shard, spawn_workers  # noqa: E402

SETTINGS = ad.SETTINGS
EXTRA_ROOT = RUNS_DIR / "phase8" / "seeds"  # D35's extra finals (seeds 5-19)
REVIN_OFF_ROOT = RUNS_DIR / "phase7" / "revin_off"  # D30's finals, the D36 parents
FAMILIES = ("revin", "revin_off")


def parent_dir(label: str, train: str, seed: int, extra_root: Path = EXTRA_ROOT) -> Path:
    """Seeds 0-4: the cap-100 finals; seeds 5-19: ``extra_root/<label>_<train>_seed<s>``."""
    return extra_root / f"{label}_{train}_seed{seed}" if seed in ad.EXTRA_SEEDS else rr.parent_dir(label, train, seed)


def parse_seeds(text: list[str], family: str = "revin") -> list[int]:
    out = []
    for t in text:
        lo, _, hi = t.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    allowed = ad.D36_SEEDS if family == "revin_off" else ad.SEEDS2
    if bad := [s for s in out if s not in allowed]:
        raise SystemExit(f"seeds {bad} are not {'D36' if family == 'revin_off' else 'D34'} seeds")
    return sorted(set(out))


def plan(settings: list[str], seeds=None, pairs: str = "all", n_as=ad.N_A2, matched: str | None = None,
         extra_root: Path = EXTRA_ROOT, family: str = "revin",
         revin_off_root: Path = REVIN_OFF_ROOT) -> list[tuple[str, str, str, int, int, Path]]:  # fmt: skip
    """(setting, label, option, N_a, seed, parent dir) of every run, in queue order (module docstring).
    ``seeds`` defaults to every seed of the family (D34: 0-19, D36: 0-4)."""
    if family == "revin_off":
        seeds = ad.D36_SEEDS if seeds is None else seeds
        if bad := [s for s in seeds if s not in ad.D36_SEEDS]:
            raise ValueError(f"seeds {bad} are not D36 seeds")
        h2 = ad.d36_h2_pairs()
        groups = {"h2": h2, "rest": [x for x in ad.d36_pairs() if x not in h2]}
        runs_of = lambda label, option, seed: True  # noqa: E731
        where = lambda label, train, seed: revin_off_root / f"{label}_{train}_seed{seed}"  # noqa: E731
    elif family == "revin":
        seeds = ad.SEEDS2 if seeds is None else seeds
        matched = matched or rr.matched_label()
        h2 = ad.h2_pairs(matched)
        groups = {"h2": h2, "rest": [x for x in ad.recovery2_pairs(matched, 0) if x not in h2]}
        runs_of = lambda label, option, seed: (label, option) in ad.recovery2_pairs(matched, seed)  # noqa: E731
        where = lambda label, train, seed: parent_dir(label, train, seed, extra_root)  # noqa: E731
    else:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    out = []
    for group in (["h2", "rest"] if pairs == "all" else [pairs]):
        for s in settings:
            for label, option in groups[group]:
                for n_a in sorted(n_as):
                    for seed in seeds:
                        if runs_of(label, option, seed):
                            out.append((s, label, option, n_a, seed, where(label, SETTINGS[s], seed)))
    return out


def config_for(p: Path, option: str, n_a: int) -> dict:
    return ad.recovery2_config(parent_reference(p), load_record(p)["config"], option, n_a)


def status(p: Path, option: str, n_a: int) -> str:
    """NO PARENT, done, OLD CONFIG (a current record of another config, e.g. an earlier VERSION2: running it
    refuses unless --force), STALE (a record of a retrained parent), or todo."""
    if not is_complete(p):
        return "NO PARENT"
    dd = derived_dir(p, ad.run_name2(option, n_a))
    if cur := current_derived(dd, p):
        return "done" if cur["config"] == to_jsonable(config_for(p, option, n_a)) else "OLD CONFIG"
    return "STALE" if is_complete(dd) else "todo"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=FAMILIES, default="revin",
                    help="revin: D34 on the RevIN finals (default); revin_off: D36 on the D30 RevIN-off finals")
    ap.add_argument("--seeds", nargs="+", help="seeds or ranges, e.g. 0-4 or 5 6 7 (default: all of the family's: "
                                               "0-19, or 0-4 for revin_off)")
    ap.add_argument("--setting", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    ap.add_argument("--pairs", choices=["all", "h2", "rest"], default="all",
                    help="h2: the five H2 pairs (revin_off: four); rest: the other 15 (seeds 0-4; revin_off: "
                         "eight); all: h2 first, then rest")
    ap.add_argument("--n-a", nargs="+", type=int, choices=list(ad.N_A2), default=list(ad.N_A2))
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

    seeds = parse_seeds(args.seeds, args.family) if args.seeds else None
    runs = plan(args.setting, seeds, args.pairs, args.n_a, family=args.family)
    if shard is not None:
        runs = runs[shard[0] :: shard[1]]  # the plan is static: shards are disjoint and balanced
    if args.list:
        counts: dict[str, int] = {}
        for s, label, option, n_a, seed, p in runs:
            state = status(p, option, n_a)
            counts[state] = counts.get(state, 0) + 1
            print(f"{s:8s} {p.name:40s} {option:7s} N_a={n_a:<5d} {state}")
        print(f"{len(runs)} runs: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    cache: dict = {}  # shared per source dataset: the target-test PreparedSplit, S, and the fit windows per N_a

    def shared(src: str, n_a: int, L: int, H: int):
        tgt = ad.target_of(src)
        if ("test", src) not in cache:
            cache[("test", src)] = PreparedSplit(bundle[tgt], ad.EVAL_SPLIT, bundle.norms[src], bundle.norms[tgt], L,
                                                 H, args.device)  # fmt: skip
            cache[("stop", src)] = ad.stopping_windows(bundle[tgt], bundle.norms[src], L, H, args.device)
        if ("win", src, n_a) not in cache:
            cache[("win", src, n_a)] = ad.adaptation_windows(bundle[tgt], bundle.norms[src], n_a, L, H, args.device)
        return cache[("win", src, n_a)], cache[("stop", src)], cache[("test", src)]

    t_start, done, no_parent = time.perf_counter(), 0, 0
    for s, label, option, n_a, seed, p in runs:
        if not is_complete(p):
            no_parent += 1
            continue
        dd = derived_dir(p, ad.run_name2(option, n_a))
        cfg = config_for(p, option, n_a)
        cur = current_derived(dd, p)
        if not args.force and cur and cur["config"] == to_jsonable(cfg):
            continue  # a current record of another config falls through: derived_run refuses it without --force
        if args.limit is not None and done >= args.limit:
            break
        pcfg = load_record(p)["config"]
        windows, stop, prepared = shared(pcfg["train_dataset"], n_a, pcfg["L"], pcfg["H"])
        t0 = time.perf_counter()
        rec = derived_run(dd, p, cfg,
                          lambda ctx: ad.run_recovery2(ctx, windows=windows, stop=stop, prepared=prepared,
                                                       save_predictions=not args.no_predictions),
                          bundle, args.device, overwrite=args.force)  # fmt: skip
        done += 1
        a = rec["adaptation"]
        (ev,) = rec["evaluations"].values()
        if option == "alpha":
            extra = f"alpha {a.get('alpha')}"
        elif option == "gain":
            extra = f"gain {a.get('gain', 0):.4f}"
        else:
            extra = f"lr {a.get('lr')} best step {a.get('best_step')}/{a.get('steps_run')}"
        print(f"{s:8s} {p.name:40s} {option:7s} N_a={n_a:<5d} target test {ev['metrics']['all']['mse']:.4f}  {extra}  "
              f"[{time.perf_counter() - t0:.1f}s, total {time.perf_counter() - t_start:.0f}s]", flush=True)  # fmt: skip
    if no_parent:
        print(f"skipped {no_parent} runs whose parent is not a completed run (NO PARENT in --list)", flush=True)


if __name__ == "__main__":
    main()
