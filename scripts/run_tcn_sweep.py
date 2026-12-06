"""TCN-family sweep: the dense TCN rerun (PLAN Phase 4) and the masked grid (Phase 5).

    python scripts/run_tcn_sweep.py [--group dense|masked|matched] [--only LABEL ...] [--force]
                                    [--allow-dirty] [--device cuda]

Epoch cap (D14): the TCN family trains for at most 100 epochs. Runs go under <root> = runs/cap100/
(runs/cap100/phase4/, runs/cap100/phase5/).

For each label (PLAN D14, D15, D21):
  1. D15 selection over the TCN-family grid {1e-4, 3e-4, 1e-3, 3e-3} on ETTh1 val at seed 0:
     <root>/phase<p>/select/<label>/lr<lr>/, the choice in <root>/phase<p>/select/<label>/selection.json.
  2. The selected configuration trained on ETTh1 and on ETTh2 with seeds 0-4, each evaluated at
     alpha = 1 on the val and test splits of both datasets: <root>/phase<p>/<label>_<train>_seed<s>/.

Groups:
  dense   Phase 4, <root>/phase4: the dense TCN at C = 64, 128, 256 (labels tcn_C<width>).
  masked  Phase 5, <root>/phase5: conditions (2)-(4) x (C, k) (labels masked<condition>_C<width>_k<100k>),
          with C in {64, 128} x k in {0.3, 0.5, 0.7} plus C = 256 at k = 0.5 only (cut 2, decided
          2026-11-05): 21 configurations. Condition (2) masks frozen Kaiming weights, (3) and (4) signed
          constants; (4) trains and early-stops over ALPHA_SET (D21). The headline configuration (C = 128,
          k = 0.5, D24) runs first and C = 256 last.
  matched Phase 5, <root>/phase5: the capacity-matched dense TCN (D25). Every candidate width
          {1, 2, 4, 8, 16, 32} (labels matched_C<width>) gets its D15 selection; the width whose selected
          ETTh1 val MSE is closest to v* (the seed-mean ETTh1 val MSE at alpha = 1 of the condition-(4)
          headline finals, seeds 0-4) wins, ties to the smaller width, and only it gets finals. If v* is at
          or below dense C = 64's seed-mean ETTh1 val MSE (<root>/phase4), no matched model is trained.
          The choice is written to <root>/phase5/select/matched/match.json. Needs the condition-(4)
          headline finals on ETTh1 and the dense C = 64 finals at the same cap (it refuses otherwise).

Every configuration records its condition (proposal §3: 1 dense, 2 random mask, 3 fixed alpha,
4 weight-agnostic) and writes its train and val alphas into the config, so resume compares them.
Shared D14 settings and RevIN as in the Phase 3 sweep (scripts/run_sweep.py). The sweep resumes:
completed runs are skipped. Then run scripts/make_tables.py.
"""

from __future__ import annotations

import argparse
import itertools
import time

import torch

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.models.tcn import ALPHA_SET
from weight_agnostic.paths import RUNS_DIR, TCN_CAP, cap_root
from weight_agnostic.provenance import configure_determinism, require_clean_tree
from weight_agnostic.runner import SWEEP_EVAL, SWEEP_H, SWEEP_L, TCN_LR_GRID, run_finals, select_lr, tcn_train

SEEDS = (0, 1, 2, 3, 4)  # D14: the TCN family
WIDTHS = (64, 128, 256)
KS = (0.3, 0.5, 0.7)
CUT = {(256, 0.3), (256, 0.7)}  # cut 2 (decided 2026-11-05): C = 256 only at k = 0.5
HEADLINE = (128, 0.5)  # D24
GROUPS = {"dense": (4, "dense_tcn"), "masked": (5, "masked_tcn"), "matched": (5, "matched_tcn")}  # -> (phase, experiment)
MATCHED_WIDTHS = (1, 2, 4, 8, 16, 32)  # D25 candidates
MATCH_TARGET = "masked4_C128_k50"  # D25: condition (4) at the headline configuration
NO_MATCH_REFERENCE = "tcn_C64"  # D25: if v* <= this dense width's seed-mean val MSE, no matched model
CONDITIONS = {2: ("kaiming", (1.0,)), 3: ("signed_constant", (1.0,)), 4: ("signed_constant", ALPHA_SET)}


def _labels() -> dict[str, tuple[str, int, str, dict, tuple[float, ...]]]:
    """label -> (group, condition, registry name, model_kwargs, train/val alphas). Order is the run order."""
    out = {f"tcn_C{c}": ("dense", 1, "tcn", {"width": c}, (1.0,)) for c in WIDTHS}
    grid = sorted((ck for ck in itertools.product(WIDTHS, KS) if ck not in CUT),
                  key=lambda ck: ck != HEADLINE)  # stable: headline first, C = 256 last
    for (c, k), cond in itertools.product(grid, CONDITIONS):
        weights, alphas = CONDITIONS[cond]
        out[f"masked{cond}_C{c}_k{round(100 * k)}"] = ("masked", cond, "masked_tcn",
                                                       {"width": c, "k": k, "weights": weights}, alphas)  # fmt: skip
    for c in MATCHED_WIDTHS:
        out[f"matched_C{c}"] = ("matched", 1, "tcn", {"width": c}, (1.0,))
    return out


LABELS = _labels()


def root(label: str, cap: int = TCN_CAP):
    return cap_root(RUNS_DIR, cap) / f"phase{GROUPS[LABELS[label][0]][0]}"


def base_config(label: str, train_dataset: str = "ETTh1", seed: int = 0, cap: int = TCN_CAP) -> dict:
    """The configuration before D15 selection (no learning rate yet). Configs at the two caps differ only in
    ``train.max_epochs``."""
    group, condition, model, kwargs, alphas = LABELS[label]
    phase, experiment = GROUPS[group]
    return {"phase": phase, "experiment": experiment, "label": label, "condition": condition, "model": model,
            "model_kwargs": dict(kwargs), "revin": True, "train_dataset": train_dataset, "L": SWEEP_L,
            "H": SWEEP_H, "seed": seed,
            "train": {**tcn_train(cap), "train_alphas": list(alphas), "val_alphas": list(alphas)},
            "eval": SWEEP_EVAL}  # fmt: skip


def select(label: str, bundle, device, overwrite: bool, cap: int = TCN_CAP) -> dict:
    return select_lr(root(label, cap) / "select" / label, base_config(label, cap=cap), bundle, device,
                     grid=TCN_LR_GRID, overwrite=overwrite)  # fmt: skip


VAL_KEY = f"ETTh1_val_H{SWEEP_H}_from-ETTh1_alpha1"


def _val_alpha1(label: str, seeds=SEEDS, cap: int = TCN_CAP) -> tuple[list[float], dict]:
    """ETTh1 val MSE at alpha = 1 (the evaluate() record) of ``label``'s ETTh1-trained finals, one per
    seed, and their checkpoint SHA-256s; refuses if any final is missing."""
    from weight_agnostic.provenance import is_complete, load_record

    vals, shas = [], {}
    for s in seeds:
        d = root(label, cap) / f"{label}_ETTh1_seed{s}"
        if not is_complete(d):
            raise SystemExit(f"D25 needs {d.name}, which is not complete yet")
        rec = load_record(d)
        vals.append(rec["evaluations"][VAL_KEY]["metrics"]["all"]["mse"])
        shas[d.name] = rec["checkpoint"]["sha256"]
    return vals, shas


def choose_match(v_star: float, reference: float, selected: dict[int, float]) -> int | None:
    """D25: the width whose selected val MSE is closest to v*, ties to the smaller width; None if
    v* <= the reference (dense C = 64) seed-mean val MSE, i.e. the masked model is not less accurate."""
    if v_star <= reference:
        return None
    return min(sorted(selected), key=lambda c: abs(selected[c] - v_star))


def match_file(cap: int = TCN_CAP):
    return cap_root(RUNS_DIR, cap) / "phase5" / "select" / "matched" / "match.json"


def run_matched(bundle, device, overwrite: bool, t_start: float, cap: int = TCN_CAP) -> None:
    """D25 end to end. v* and the no-match rule are checked before anything is trained. Candidate
    val MSEs come from the same evaluate() records as v* (the selected grid run's ETTh1 val at alpha = 1)."""
    import json

    from weight_agnostic.provenance import git_info, load_record, write_json

    target, target_shas = _val_alpha1(MATCH_TARGET, cap=cap)
    ref, ref_shas = _val_alpha1(NO_MATCH_REFERENCE, cap=cap)
    match_path = match_file(cap)
    v_star, v_ref = sum(target) / len(target), sum(ref) / len(ref)
    match = {"rule": "PLAN D25: the candidate width whose D15-selected ETTh1 val MSE (seed 0, alpha = 1) is closest "
                     "to v*, ties to the smaller width; no matched model if v* <= dense C = 64's seed-mean ETTh1 val MSE",
             "target_label": MATCH_TARGET, "target_val_mse_by_seed": target, "target_checkpoints": target_shas,
             "v_star": v_star, "reference_label": NO_MATCH_REFERENCE, "reference_val_mse_by_seed": ref,
             "reference_checkpoints": ref_shas, "reference_mean": v_ref,
             "commit": git_info().get("commit")}  # fmt: skip
    if v_star <= v_ref:
        match.update(candidates={}, chosen_width=None, chosen_label=None)
        width = None
    else:
        sels = {c: select(f"matched_C{c}", bundle, device, overwrite, cap) for c in MATCHED_WIDTHS}
        selected = {}
        for c, sel in sels.items():
            run = root(f"matched_C{c}", cap) / "select" / f"matched_C{c}" / f"lr{sel['chosen_lr']:g}"
            selected[c] = load_record(run)["evaluations"][VAL_KEY]["metrics"]["all"]["mse"]
            print(f"matched_C{c}: D15 selection lr {sel['chosen_lr']:g}, val MSE {selected[c]:.4f}", flush=True)
        width = choose_match(v_star, v_ref, selected)
        match.update(candidates={f"{c}": {"label": f"matched_C{c}", "chosen_lr": sels[c]["chosen_lr"],
                                          "selected_val_mse": selected[c], "distance": abs(selected[c] - v_star)}
                                 for c in MATCHED_WIDTHS},
                     chosen_width=width, chosen_label=None if width is None else f"matched_C{width}")  # fmt: skip
    if match_path.exists() and not overwrite:
        old = json.loads(match_path.read_text(encoding="utf-8"))
        if old["chosen_label"] != match["chosen_label"] or old["v_star"] != v_star:
            raise SystemExit(f"{match_path} chose {old['chosen_label']} (v* {old['v_star']}), now "
                             f"{match['chosen_label']} (v* {v_star}); the inputs changed. Rerun with --force.")  # fmt: skip
        match["commit"] = old.get("commit")  # the choice is unchanged: keep the file byte-identical
    match_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(match_path, match)
    if width is None:
        print(f"v* = {v_star:.4f} <= dense C = 64's {v_ref:.4f}: no capacity-matched model (D25)", flush=True)
        return
    label = f"matched_C{width}"
    print(f"v* = {v_star:.4f}: capacity-matched width {width} (val MSE {selected[width]:.4f})", flush=True)
    run_finals(root(label, cap), label, lambda ds, seed: base_config(label, ds, seed, cap), sels[width], SEEDS,
               bundle, device, overwrite=overwrite, t_start=t_start)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=GROUPS, default="dense", help="labels to run (default: dense)")
    ap.add_argument("--only", nargs="+", choices=LABELS, help="run only these labels (overrides --group)")
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (diff is saved)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.only and any(LABELS[x][0] == "matched" for x in args.only):
        ap.error("matched labels run only through --group matched, which applies the D25 rule")

    configure_determinism()
    require_clean_tree(allow_dirty=args.allow_dirty)
    bundle = load_bundle()
    t_start = time.perf_counter()
    if args.group == "matched" and not args.only:
        run_matched(bundle, args.device, args.force, t_start)
        return
    labels = args.only or [x for x, v in LABELS.items() if v[0] == args.group]
    for label in labels:
        sel = select(label, bundle, args.device, args.force)
        print(f"{label}: D15 selection lr {sel['chosen_lr']:g}", flush=True)
        run_finals(root(label), label, lambda ds, seed: base_config(label, ds, seed), sel,
                   SEEDS, bundle, args.device, overwrite=args.force, t_start=t_start)  # fmt: skip


if __name__ == "__main__":
    main()
