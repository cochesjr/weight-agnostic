"""Regenerate results tables from run records (deterministic).

    python scripts/make_tables.py

Phase 1: runs/phase1/*/record.json -> results/phase1/naive_baselines.{md,csv}.
Phase 2: runs/phase2/*/record.json -> results/phase2/protocol_check.{md,csv} (if any runs exist).
Phase 3: runs/phase3/*/record.json and runs/phase3/select/*/selection.json
         -> results/phase3/baselines.{md,csv} (if any runs exist).
Phase 4: runs/phase4/toy/*/record.json -> results/phase4/toy.md; the dense TCN rerun
         (<root>/phase4/*/record.json, <root>/phase4/select/*/selection.json) with the Phase 3 baselines
         -> <results>/phase4/dense_tcn.{md,csv} (each if its runs exist).
Phase 5: the masked grid and the capacity-matched model (<root>/phase5/), the dense TCN (<root>/phase4/), and
         their alpha-mode derived runs (<final>/derived/alpha_modes/) -> <results>/phase5/masked.{md,csv} and
         <results>/phase5/alpha_modes.{md,csv}. Only complete configurations (selection, all 10 finals, alpha
         modes) are reported, and the grid status is listed; skipped while no masked configuration is complete.
Phase 6: the recovery derived runs (<final>/derived/recovery_<option>_n<N_a>/) of the D27 source finals (cap 100)
         -> results/phase6/recovery.{md,csv}. Only complete (setting, model, option) combinations are reported,
         and the status of each is listed; skipped while no recovery run exists. Figures:
         scripts/plot_recovery.py.
Phase 7: the D31 verdicts from the cap-100 Phase 5 records and the Phase 6 recovery runs
         -> results/phase7/verdicts.{md,csv}; the seed-paired comparison (addition) -> results/phase7/paired.{md,csv};
         the condition (4) alpha diagnostic (addition) -> results/phase7/alpha_diagnostic.{md,csv}. Skipped while
         no recovery run exists. The Mackey-Glass models (D29; runs/phase7/mackey_glass/) ->
         results/phase7/mackey_glass_models.{md,csv}, and the RevIN-off ablation (D30; runs/phase7/revin_off/)
         -> results/phase7/revin_off.{md,csv}: only complete configurations are reported (their run counts are
         printed); each is skipped while its sweep has no final. Figure: scripts/plot_mg_gaps.py. The D33
         alpha-set experiment (addition, analysis note 7; runs/phase7/alpha_sets/) with the cap-100 conditions (3)
         and (4) -> results/phase7/alpha_sets.{md,csv}; "pending" until both alpha sets and both comparators are
         complete, and skipped while the experiment has no final.
Phase 8: the D35 verdicts at 20 seeds (a pre-registered follow-up; D31 at 5 seeds stays the primary verdict) from the
         cap-100 finals, D35's extra finals (runs/phase8/seeds/) and the D34 recovery2 runs
         (<final>/derived/recovery2_<option>_n<N_a>/) -> results/phase8/verdicts.{md,csv}; the recovery2 table (D34)
         -> results/phase8/recovery2.{md,csv}; D36 on the RevIN-off finals (descriptive; never pooled with D34)
         -> results/phase8/revin_off_recovery.{md,csv} and revin_off_recovery_runs.csv; D37's aminus shift gaps
         (descriptive) -> results/phase8/aminus_gap.{md,csv}. Inputs that are not complete show as "pending"; each
         file is skipped while it has no Phase 8 record at all (run counts are printed). Figures:
         scripts/plot_recovery.py --recovery2.

The TCN-family tables (Phases 4-5) are at the D14 epoch cap of 100: from <root> = runs/cap100 into
<results> = results/cap100.
"""

from __future__ import annotations

from weight_agnostic.paths import RESULTS_DIR, RUNS_DIR, TCN_CAP, TCN_CAPS, cap_root
from weight_agnostic.report import (
    collect_records,
    dense_tcn_markdown,
    dense_tcn_missing,
    dense_tcn_records,
    MG_CSV_FIELDS,
    AlphaSetsData,
    AMINUS_LABEL,
    MGData,
    Phase5Data,
    Phase6Data,
    Phase8Finals,
    Recovery2Data,
    RevinOffData,
    aminus_markdown,
    aminus_to_csv,
    d35_markdown,
    d35_to_csv,
    d35_verdicts,
    d36_statistic,
    d36_to_csv,
    d37_aminus,
    recovery2_markdown,
    recovery2_rows,
    recovery2_rows_to_csv,
    revin_off_recovery_markdown,
    alpha_diagnostic,
    alpha_diagnostic_markdown,
    alpha_diagnostic_to_csv,
    alpha_rows_to_csv,
    alpha_sets,
    alpha_sets_markdown,
    alpha_sets_to_csv,
    d31_verdicts,
    load_selections,
    metric_rows,
    mg_markdown,
    mg_rows,
    naive_markdown,
    paired_comparison,
    paired_markdown,
    paired_to_csv,
    phase3_markdown,
    phase5_alpha_markdown,
    phase5_alpha_rows,
    phase5_masked_markdown,
    phase6_markdown,
    phase6_rows,
    protocol_markdown,
    recovery_rows_to_csv,
    revin_off_markdown,
    revin_off_rows,
    rows_to_csv,
    sweep_rows_to_csv,
    toy_markdown,
    verdicts_markdown,
    verdicts_to_csv,
)


def write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    print(f"wrote {path}")


def main() -> None:
    records = collect_records(RUNS_DIR / "phase1")
    if not records:
        raise SystemExit("no completed runs in runs/phase1; run scripts/run_naive.py first")
    write(RESULTS_DIR / "phase1" / "naive_baselines.csv", rows_to_csv(metric_rows(records)))
    write(RESULTS_DIR / "phase1" / "naive_baselines.md", naive_markdown(records))

    records = collect_records(RUNS_DIR / "phase2")
    protocol = [r for r in records if r["config"].get("experiment") == "protocol_check"]
    if protocol:
        write(RESULTS_DIR / "phase2" / "protocol_check.csv", rows_to_csv(metric_rows(protocol)))
        write(RESULTS_DIR / "phase2" / "protocol_check.md", protocol_markdown(protocol))

    phase3 = [r for r in collect_records(RUNS_DIR / "phase3") if r["config"].get("experiment") == "baselines"]
    selections3 = load_selections(RUNS_DIR / "phase3" / "select")
    if phase3:
        write(RESULTS_DIR / "phase3" / "baselines.csv", rows_to_csv(metric_rows(phase3)))
        write(RESULTS_DIR / "phase3" / "baselines.md", phase3_markdown(phase3, selections3))

    toy = collect_records(RUNS_DIR / "phase4" / "toy")
    if toy:
        try:
            write(RESULTS_DIR / "phase4" / "toy.md", toy_markdown(toy))
        except ValueError as e:  # an incomplete toy grid is skipped, like an incomplete dense rerun
            print(f"skipping results/phase4/toy.md: {e}")
    for cap in TCN_CAPS:
        root, out = cap_root(RUNS_DIR, cap), cap_root(RESULTS_DIR, cap)
        phase4 = [r for r in collect_records(root / "phase4") if r["config"].get("experiment") == "dense_tcn"]
        selections4 = load_selections(root / "phase4" / "select")
        if phase4 and (missing := dense_tcn_missing(phase4, selections4)):
            print(f"skipping {out / 'phase4'}/dense_tcn: {len(missing)} runs or selections missing, e.g. {missing[:3]}")
        elif phase4:
            write(out / "phase4" / "dense_tcn.csv", rows_to_csv(metric_rows(dense_tcn_records(phase4, phase3))))
            write(out / "phase4" / "dense_tcn.md", dense_tcn_markdown(phase4, phase3, selections4, selections3,
                                                                      cap=cap))  # fmt: skip

        if (root / "phase5").exists():
            d5 = Phase5Data(RUNS_DIR, cap=cap)
            if not any(x.startswith("masked") for x in d5.complete):
                print(f"skipping {out / 'phase5'}: no masked configuration is complete yet")
            else:
                write(out / "phase5" / "masked.csv", rows_to_csv(metric_rows(d5.p.records)))
                write(out / "phase5" / "masked.md", phase5_masked_markdown(d5))
                write(out / "phase5" / "alpha_modes.csv", alpha_rows_to_csv(phase5_alpha_rows(d5)))
                write(out / "phase5" / "alpha_modes.md", phase5_alpha_markdown(d5))

    d6 = Phase6Data(cap_root(RUNS_DIR))
    if not d6.runs:
        print("skipping results/phase6: no recovery runs yet (scripts/run_recovery.py)")
    else:
        write(RESULTS_DIR / "phase6" / "recovery.csv", recovery_rows_to_csv(phase6_rows(d6)))
        write(RESULTS_DIR / "phase6" / "recovery.md", phase6_markdown(d6))

    if d6.runs and (cap_root(RUNS_DIR) / "phase5").exists():
        d5 = Phase5Data(RUNS_DIR, cap=TCN_CAP)
        verdicts = d31_verdicts(d5, d6)
        write(RESULTS_DIR / "phase7" / "verdicts.csv", verdicts_to_csv(verdicts))
        write(RESULTS_DIR / "phase7" / "verdicts.md", verdicts_markdown(verdicts, d5, d6))
        pc = paired_comparison(d5)
        write(RESULTS_DIR / "phase7" / "paired.csv", paired_to_csv(pc))
        write(RESULTS_DIR / "phase7" / "paired.md", paired_markdown(pc))
        diag = alpha_diagnostic(d5)
        write(RESULTS_DIR / "phase7" / "alpha_diagnostic.csv", alpha_diagnostic_to_csv(diag))
        write(RESULTS_DIR / "phase7" / "alpha_diagnostic.md", alpha_diagnostic_markdown(diag))

    dmg = MGData(RUNS_DIR / "phase7" / "mackey_glass")
    print("\n  ".join(["Mackey-Glass sweep:", *dmg.progress_lines()]))
    if not dmg.finals:
        print("skipping results/phase7/mackey_glass_models: no Mackey-Glass final yet (scripts/run_mg_sweep.py)")
    else:
        write(RESULTS_DIR / "phase7" / "mackey_glass_models.csv", sweep_rows_to_csv(mg_rows(dmg), MG_CSV_FIELDS))
        write(RESULTS_DIR / "phase7" / "mackey_glass_models.md", mg_markdown(dmg))
    dro = RevinOffData(RUNS_DIR / "phase7" / "revin_off")
    print("\n  ".join(["RevIN-off sweep:", *dro.progress_lines()]))
    if not dro.finals:
        print("skipping results/phase7/revin_off: no RevIN-off final yet (scripts/run_revin_off.py)")
    else:
        write(RESULTS_DIR / "phase7" / "revin_off.csv", rows_to_csv(revin_off_rows(dro)))
        write(RESULTS_DIR / "phase7" / "revin_off.md", revin_off_markdown(dro, Phase5Data(RUNS_DIR, cap=TCN_CAP)))
    das = AlphaSetsData(RUNS_DIR / "phase7" / "alpha_sets")
    print("\n  ".join(["Alpha-set experiment:", *das.progress_lines()]))
    if not das.finals or not (cap_root(RUNS_DIR) / "phase5").exists():
        print("skipping results/phase7/alpha_sets: no alpha-set final yet (scripts/run_alpha_sets.py)")
    else:
        r = alpha_sets(das, Phase5Data(RUNS_DIR, cap=TCN_CAP))
        write(RESULTS_DIR / "phase7" / "alpha_sets.csv", alpha_sets_to_csv(r))
        write(RESULTS_DIR / "phase7" / "alpha_sets.md", alpha_sets_markdown(r))

    phase8(RESULTS_DIR / "phase8")


def phase8(out) -> None:
    """D34-D37 (PLAN Phase 8): each file is written once it has any Phase 8 record; incomplete inputs are pending."""
    f8, r8, r36 = Phase8Finals(RUNS_DIR), Recovery2Data(RUNS_DIR), Recovery2Data(RUNS_DIR, family="revin_off")
    print("\n  ".join(["Phase 8 finals (seeds 0-19):", *f8.progress_lines()]))
    print("\n  ".join(["recovery2 (D34):", *r8.progress_lines()]))
    print("\n  ".join(["recovery2 on the RevIN-off finals (D36):", *r36.progress_lines()]))
    if not (f8.has_extra(f8.headline) or r8.runs):
        print(f"skipping {out}/verdicts: no extra final or recovery2 run yet")
    else:
        v = d35_verdicts(f8, r8)
        write(out / "verdicts.csv", d35_to_csv(v))
        write(out / "verdicts.md", d35_markdown(v, f8, r8))
    if not r8.runs:
        print(f"skipping {out}/recovery2: no recovery2 run yet (scripts/run_recovery2.py)")
    else:
        write(out / "recovery2.csv", recovery2_rows_to_csv(recovery2_rows(r8)))
        write(out / "recovery2.md", recovery2_markdown(r8))
    if not r36.runs:
        print(f"skipping {out}/revin_off_recovery: no D36 run yet (scripts/run_recovery2.py --family revin_off)")
    else:
        st = d36_statistic(r36)
        write(out / "revin_off_recovery.csv", d36_to_csv(st))
        write(out / "revin_off_recovery_runs.csv", recovery2_rows_to_csv(recovery2_rows(r36)))
        write(out / "revin_off_recovery.md", revin_off_recovery_markdown(r36, st))
    if not f8.has_extra([AMINUS_LABEL]):
        print(f"skipping {out}/aminus_gap: no D37 final yet (scripts/run_phase8_seeds.py --group aminus)")
    else:
        r = d37_aminus(f8)
        write(out / "aminus_gap.csv", aminus_to_csv(r))
        write(out / "aminus_gap.md", aminus_markdown(r, f8))


if __name__ == "__main__":
    main()
