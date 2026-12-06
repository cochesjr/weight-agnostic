"""Alpha-mode derived runs (PLAN D23) for every completed TCN-family final.

    python scripts/run_alpha_modes.py [--only LABEL ...] [--phases 4 5] [--workers N] [--list]
                                      [--force] [--allow-dirty] [--device cuda]
    python scripts/run_alpha_modes.py --phase8 [--only LABEL ...] [--workers N] [--list] [--force] ...

Scans <root>/phase4/ (the dense TCN) and <root>/phase5/ (the masked grid and the capacity-matched dense TCN)
for completed final runs of the TCN family and gives each a derived run in
<final>/derived/alpha_modes/ (runner.derived_run): nominal alpha = 1, the alpha-curve and mode (b),
and modes (a), (c), (d), (e), on source val, source test, and target test (weight_agnostic.alpha_modes).

Selection runs (runs/phase<p>/select/) are not finals and get no alpha modes. Runs still in progress
are not complete and are left for a later invocation: the script resumes, skipping completed derived
runs, so it can be rerun as more masked labels finish. Headline-related finals (C = 128, k = 0.5,
dense C = 128, the capacity-matched model) go first. --list prints what would run and exits.

<root> is runs/cap100, the TCN family at the D14 epoch cap of 100. --workers N runs N processes at once, each taking a disjoint shard of the finals
(weight_agnostic.shard; results are identical, about 1.5x more runs per hour at N = 3).

--phase8 (PLAN Phase 8, "Extra finals"): instead of the cap-100 roots, the D35 extra finals in
runs/phase8/seeds/: seeds 5-19 of the headline labels (tcn_C128, matched_C32, masked{2,3,4}_C128_k50) on
ETTh1 and ETTh2, the 150 finals of scripts/run_phase8_seeds.py's headline group, in its order (seed by
seed). Each gets the same derived config as a cap-100 final's alpha modes, apart from its parent. A final
not yet trained is listed as NO PARENT and skipped (counted), so the command can run while training goes on
and be rerun to finish. The D37 aminus finals get no alpha modes: mode (e) averages over ALPHA_SET =
{0.5, 1, 1.5, 2}, which holds alpha = 2, outside their training set, the D33 alpha-set finals had none, and
D37 reads only the alpha = 1 shift gap.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import torch

from weight_agnostic.alpha_modes import KIND, alpha_mode_config, run_alpha_modes
from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.models.registry import TCN_FAMILY
from weight_agnostic.paths import RUNS_DIR, TCN_CAP, cap_root
from weight_agnostic.provenance import configure_determinism, is_complete, load_record, require_clean_tree, to_jsonable
from weight_agnostic.runner import current_derived, derived_dir, derived_run, parent_reference, repo_relative
from weight_agnostic.shard import in_shard, parse_shard, spawn_workers

FINAL_EXPERIMENTS = ("dense_tcn", "masked_tcn", "matched_tcn")
SCRIPTS = Path(__file__).resolve().parent


def _phase8_seeds():
    spec = importlib.util.spec_from_file_location("_run_phase8_seeds", SCRIPTS / "run_phase8_seeds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def phase8_finals(only=None) -> list:
    """(label, train dataset, seed, run dir) of every Phase 8 extra final that gets alpha modes: the headline
    group of scripts/run_phase8_seeds.py (D35, seeds 5-19; not the D37 aminus finals), in its order, trained
    or not."""
    return [(lab, ds, s, d) for lab, ds, s, d in _phase8_seeds().plan(["headline"]) if not only or lab in only]


def config_for(d: Path) -> dict:
    """The derived config of a final's alpha modes: the cap-100 finals' (phase 5, D23), with ``d`` as parent."""
    return alpha_mode_config(parent_reference(d))


def phase8_status(d: Path) -> str:
    """NO PARENT (not trained yet), done, OLD CONFIG (a current record of another config: running refuses
    unless --force), STALE (a record of a retrained final), or todo."""
    if not is_complete(d):
        return "NO PARENT"
    dd = derived_dir(d, KIND)
    if cur := current_derived(dd, d):
        return "done" if cur["config"] == to_jsonable(config_for(d)) else "OLD CONFIG"
    return "STALE" if is_complete(dd) else "todo"


def _headline(label: str) -> bool:
    return label.endswith("_C128_k50") or label == "tcn_C128" or label.startswith("matched_")


def matched_label(cap: int = TCN_CAP) -> str | None:
    """The capacity-matched label chosen by D25, if the choice has been made."""
    import json

    path = cap_root(RUNS_DIR, cap) / "phase5" / "select" / "matched" / "match.json"
    return json.loads(path.read_text(encoding="utf-8"))["chosen_label"] if path.exists() else None


def tcn_finals(phases=(4, 5), only=None, cap: int = TCN_CAP) -> list:
    """(label, train dataset, seed, run dir) of every completed TCN-family final at ``cap``, headline first."""
    out = []
    matched = matched_label(cap)
    for phase in phases:
        for path in sorted((cap_root(RUNS_DIR, cap) / f"phase{phase}").glob("*/record.json")):
            d = path.parent
            if not is_complete(d):
                continue
            cfg = load_record(d)["config"]
            if cfg.get("experiment") not in FINAL_EXPERIMENTS or cfg.get("model") not in TCN_FAMILY:
                continue
            if only and cfg["label"] not in only:
                continue
            if cfg["experiment"] == "matched_tcn" and cfg["label"] != matched:
                continue  # finals of a width D25 did not choose (<root>/phase5/select/matched/match.json)
            out.append((cfg["label"], cfg["train_dataset"], cfg["seed"], d))
    return sorted(out, key=lambda t: (not _headline(t[0]), t[0], t[1], t[2]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", help="only finals of these labels")
    ap.add_argument("--phases", nargs="+", type=int, help="cap-root phases (default 4 5)")
    ap.add_argument("--phase8", action="store_true",
                    help="the Phase 8 extra finals in runs/phase8/seeds/ (D35 headline, seeds 5-19) instead")
    ap.add_argument("--workers", type=int, default=1, help="run this many shard processes at once")
    ap.add_argument("--shard", help="i/N: only this shard of the finals (set by --workers)")
    ap.add_argument("--list", action="store_true", help="list the finals and their alpha-mode status, then exit")
    ap.add_argument("--force", action="store_true", help="redo completed derived runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    shard = parse_shard(args.shard)
    if args.phase8 and args.phases is not None:
        ap.error("--phase8 takes no --phases")
    if args.phase8 and args.only and (bad := sorted(set(args.only) - {f[0] for f in phase8_finals()})):
        ap.error(f"--phase8: {bad} are not D35 headline labels (the aminus finals get no alpha modes)")
    if args.workers > 1 and shard is None and not args.list:
        sys.exit(spawn_workers(__file__, sys.argv[1:], args.workers))

    if args.phase8:
        finals = [f for f in phase8_finals(args.only) if in_shard(repo_relative(f[3]), shard)]
        if args.list:
            counts: dict[str, int] = {}
            for *_, d in finals:
                state = phase8_status(d)
                counts[state] = counts.get(state, 0) + 1
                print(f"{d.relative_to(RUNS_DIR).as_posix():45s} {state}")
            print(f"{len(finals)} finals: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
            return
        trained = [f for f in finals if is_complete(f[3])]
        no_parent, finals = len(finals) - len(trained), trained
    else:
        finals = [f for f in tcn_finals(tuple(args.phases or (4, 5)), args.only)
                  if in_shard(repo_relative(f[3]), shard)]  # fmt: skip
        no_parent = 0
    if args.list:
        for label, ds, seed, d in finals:
            dd = derived_dir(d, KIND)
            state = "done" if current_derived(dd, d) else ("STALE" if is_complete(dd) else "todo")
            print(f"{d.relative_to(RUNS_DIR).as_posix():45s} {state}")
        print(f"{len(finals)} finals, {sum(not current_derived(derived_dir(d, KIND), d) for *_, d in finals)} to do")
        return
    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    t_start = time.perf_counter()
    for label, ds, seed, d in finals:
        t0 = time.perf_counter()
        rec = derived_run(derived_dir(d, KIND), d, config_for(d), run_alpha_modes, bundle, args.device,
                          overwrite=args.force)  # fmt: skip
        s = rec[KIND]
        tt = s["roles"]["target_test"]
        e_key = next(k for k in rec["evaluations"] if k.startswith(f"{tt['dataset']}_test") and k.endswith("_ensemble"))
        print(f"{d.name:32s} alpha* {s['alpha_star']:.1f}  target test: alpha=1 "
              f"{tt['curve']['1']['mse']:.4f}  alpha* {tt['curve'][f'{s['alpha_star']:g}']['mse']:.4f}  "
              f"(e) {rec['evaluations'][e_key]['metrics']['all']['mse']:.4f}  "
              f"[{time.perf_counter() - t0:.0f}s, total {time.perf_counter() - t_start:.0f}s]", flush=True)  # fmt: skip
    if no_parent:
        print(f"skipped {no_parent} finals that are not trained yet (NO PARENT in --list)", flush=True)


if __name__ == "__main__":
    main()
