# Project summary: weight-agnostic masks for forecasting under distribution shift

*Final state, after Phase 8 (2026-11-22). `PLAN.md` is the full spec: design decisions D1–D37, the gate for each phase, and the findings. Every number here comes from run records in `runs/` and generated tables in `results/`.*

## The question

Can a forecasting network keep its knowledge in its wiring rather than in its weight values, and is such a network more robust to distribution shift? Following the WANN paper, we train only a binary mask over frozen weights, using edge-popup with a straight-through estimator. The weights are ±constants that share one scale α, and we ask whether the model stays accurate when α changes and when the data shifts.

Setup:
- **Data:** ETTh1 and ETTh2, two electricity-transformer stations. Standard 12/4/4-month train/val/test splits.
- **Task:** each of the 7 variables is its own univariate series; 96 hours in, 24 hours forecast.
- **Normalization:** RevIN, applied to every model.
- **Shift gap:** the error on the new station of a model trained on the old one, divided by the error of the same kind of model trained on the new station itself. 1.0 means no penalty.
- **Settings:** the main setting is ETTh1→ETTh2. ETTh2→ETTh1 is a second setting, because the main direction turned out to be a very mild shift.

## What has been built and verified

1. **Data pipeline and evaluator (Phase 1).** Standard splits, window counts, and leakage checks.
   - Persistence matches the DLinear paper's "Repeat" row within 0.1% (ETTh1 1.2944 vs 1.295 MSE).
   - Sensor outages and other data artifacts are documented and kept, as in the literature.
2. **Training harness (Phase 2).**
   - Training is deterministic: the same seed gives bit-identical runs.
   - Every run checkpoints and must reproduce its logged validation score exactly on reload.
   - Our DLinear reproduces the published 0.386 / 0.400 MSE/MAE (ours: 0.3858 / 0.3992).
3. **Baselines (Phase 3).** Persistence, seasonal-naive, DLinear, GRU, an echo state network, and a dense bias-free TCN at widths 64/128/256.
   - Each model gets the same small learning-rate grid, chosen on validation data only.
4. **Masked TCN (Phase 4).** The proposal's four conditions on the same TCN:
   - (1) **dense**, all weights trained;
   - (2) **random mask**, a mask over frozen random (Kaiming-normal) weights;
   - (3) **fixed-α mask**, a mask over ±constant weights at α = 1;
   - (4) **weight-agnostic mask (ours)**, the same ±constant weights, with α drawn from {0.5, 1, 1.5, 2} for every batch.

   The masked layer was first validated on a toy task with a known answer: training cut the validation error by 29× for condition (3) and 11× for condition (4).
5. **α evaluation modes (Phase 5)**, mirroring the WANN evaluation: a random α, an α tuned on validation, random weight magnitudes, random signs, and an ensemble over α.
   - Also a "capacity-matched" dense model, meant to separate robustness from low accuracy.
6. **Recovery experiment (Phase 6).** Adapt each source-trained model on N_a ∈ {50, 200, 1000} target windows by retuning only α, only the mask, only the last layer, or all weights. A dense model retuning a single output gain is the control.
   - All 600 official runs are done, in both settings.
7. **Mackey–Glass synthetic data (Phase 7).** A chaotic series in which the delay τ changes the dynamics themselves, a shift normalization can't remove. Train at τ = 17, test at τ ∈ {20, 26, 30}.
   - A deterministic generator with a pinned checksum, its own data tests, and persistence references.
   - The Mackey–Glass sweep and the RevIN-off ablation (D30), with their report tables.
8. **Analysis (Phase 7).**
   - The D31 verdict table, generated from run records.
   - A seed-paired comparison (D32).
   - A diagnostic of condition (4)'s accuracy deficit (D33).
9. **Sharpening H1 and H2 (Phase 8, pre-registered 2026-11-22 before any of its runs).**
   - 15 more seeds (5–19) of the five headline models, 150 finals, identical to the cap-100 finals apart from the seed.
   - D35: paired 95% t-interval verdict rules at 20 seeds.
   - D34: a recovery protocol v2 with a stopping block disjoint from every fit window, a per-run lr grid, and N_a up to 5000 (1,400 runs).
   - Descriptive additions: D36, recovery without RevIN (480 runs), and D37, the shift gap of the 𝒜₋ = {0.5, 1, 1.5} variant (35 finals).

About 590 automated tests guard all of this. They run on every change, so later work that breaks an earlier guarantee fails loudly.

## Results

Test MSE, mean over seeds (5 for the TCN family, 3 for the other baselines; the 20-seed numbers are under the verdicts), headline configuration (width 128, half the weights kept), epoch cap 100:

| Model | ETTh1 test | Shift gap ETTh1→ETTh2 | Shift gap ETTh2→ETTh1 |
|---|---|---|---|
| Seasonal-naive | 0.424 | | |
| ESN / DLinear / GRU | 0.310 / 0.313 / 0.319 | 1.09 / 1.06 / 1.09 | 1.54 / 1.20 / 1.75 |
| Dense TCN, width 64 | 0.312 | 1.043 | 1.279 |
| Dense TCN, width 128 | 0.325 | 1.053 | 1.307 |
| Capacity-matched dense TCN, width 32 | 0.310 | 1.053 | 1.289 |
| (2) Random mask | 0.311 | 1.070 | 1.236 |
| (3) Fixed-α mask | 0.311 | 1.059 | 1.240 |
| (4) Weight-agnostic mask | 0.333 | 1.074 | 1.273 |

**Verdicts.** D31 at 5 seeds is the primary pre-registered verdict (`results/phase7/verdicts.md`). D35 at 20 seeds is the pre-registered Phase 8 follow-up (`results/phase8/verdicts.md`), reported beside it, not in its place.

| Hypothesis | Main, ETTh1→ETTh2 | Reverse, ETTh2→ETTh1 |
|---|---|---|
| H1: smaller shift gap (D31, 5 seeds) | not supported | inconclusive |
| H1: smaller shift gap (D35, 20 seeds) | not supported | **supported** |
| H2: recovery by retuning α (D31, D27 protocol) | not testable (no headroom) | not testable (no headroom) |
| H2: recovery by retuning α (D35, D34 protocol) | not testable (no headroom) | not supported |
| H3: robust to α, sensitive to signs | **supported** | **supported** |

What this means:

- **Masks over untrained weights forecast as well as trained networks.** Conditions (2) and (3) beat the dense TCN at the same width and tie the best baselines. Supermasks work for forecasting, and that is a clean, reportable result in its own right.
- **H3 is supported in both settings, on source and target test.** It reproduces the WANN paper's central finding on a new task. On ETTh1 test:
  - Across α ∈ {0.5, 1, 1.5, 2}, condition (4)'s error varies by at most 1.23×, against 7.8× for the fixed-α mask and 15.9× for dense.
  - Averaging condition (4)'s forecasts over α leaves its error unchanged (0.332 vs 0.333 at α = 1), while it multiplies the error of models trained at α = 1 by 1.6–2.7×.
  - Random weight magnitudes hurt condition (4) far less than random signs: 1.38× vs 2.28× its error.
  - The seed-paired comparison agrees: every H3 difference favours condition (4) on 5 of 5 seeds.
- **H1, at 5 seeds (D31): not supported in main, inconclusive in reverse.**
  - Main setting: every model loses only 4–9%, and condition (4)'s gap (1.074) is above dense's (1.053) and the matched model's (1.053). Seed-paired, condition (4)'s gap is higher than the matched model's on 5 of 5 seeds and higher than dense's on 4 of 5.
  - Reverse setting: condition (4)'s gap (1.273) is below dense's (1.307) and the matched model's (1.289), but the seed ranges overlap, so the verdict is inconclusive. The plain masks (2) and (3) have smaller gaps than ours on 4–5 of 5 seeds. Training over α is not what helps.
  - Condition (4) is also about 7% less accurate in-distribution than the plain masks and the best dense TCN. It is worse on 5 of 5 seeds in the main setting.
- **H1, at 20 seeds (D35): not supported in main, supported in reverse.** Paired per-seed gap differences, (4) minus the comparison, with 95% t-intervals:
  - Main: (4) − dense +0.032 [+0.022, +0.042], 3/20 seeds below 0. (4) − matched +0.022 [+0.013, +0.032], 2/20. Condition (4)'s gap is reliably *larger*.
  - Reverse: (4) − dense −0.048 [−0.071, −0.024], 15/20 seeds below 0. (4) − matched −0.026 [−0.037, −0.014], 17/20. Both separate below 0.
  - The support comes from masking, not from training over α. The plain masks (2) and (3) have smaller reverse gaps than (4) on 19 of 20 seeds ((4) − (2): +0.036 [+0.027, +0.045]).
  - Mean gaps at 20 seeds, reverse: dense 1.324, matched 1.302, (2) 1.240, (3) 1.243, (4) 1.276. Main: 1.042, 1.051, 1.067, 1.064, 1.074.
  - D31's min–max rule at 20 seeds still gives inconclusive in reverse. Its ranges widen with seeds, which is why D35 was pre-registered.
- **H2 cannot be decided as specified under the D27 protocol (D31).**
  - D31 reports a recovery share only where fine-tuning all weights beats no adaptation by more than seed noise, and it never does here. In the reverse setting at N_a = 1000 it makes condition (4) worse (0.424 → 0.582).
  - The likely cause is the documented early-stopping caveat: the stopping slice shares most of its target values with the fitted windows, so overfitting goes undetected.
  - Retuning α alone gives almost nothing either: +0.0006 MSE at best, below dense's output-gain control (+0.0038), and negative in the reverse setting.
  - **Observed afterward, not a pre-registered test:** retuning only the mask is the one option that recovers. In the reverse setting at N_a = 1000 it cuts target error by 6–8% for every masked condition (condition (4): 0.424 → 0.392; conditions (2) and (3): about 0.385 → 0.357).
- **H2 under the D34 protocol (D35, 20 seeds): not supported in reverse, still not testable in main.**
  - Fixing the stopping slice gives fine-tuning headroom in reverse. Condition (4) at N_a = 1000 goes 0.423 → 0.386, and at 5000 to 0.351.
  - Retuning α recovers none of it at N_a = 1000 (R = −0.17) and 6% at 5000 (R = 0.06), against the 50% H2 needs.
  - α's improvement is also below dense's output-gain control on 16/20 and 19/20 seeds. N_a = 200 has no headroom: fine-tuning makes it worse.
  - In main, fine-tuning still never beats N_a = 0. The stopping-block MSE rises within 10 steps at every lr, dense included. The improvement clause fails there at every N_a anyway.
  - Fine-tuning chose 1e-5, the bottom of its lr grid, in most runs. A smaller lr might give main some headroom, but it would not rescue H2 there.
  - **Mask-only adaptation (descriptive)** matches or beats all-weights fine-tuning in reverse: condition (4) 0.377 at N_a = 1000 and 0.351 at 5000 (R_scores 1.25, 1.01), improving on 20/20 seeds.
- **Without RevIN (D36, descriptive, 5 seeds),** where the shift costs 2–5×, there is large headroom.
  - Fine-tuning takes condition (4) from 0.90 to 0.21 (main, N_a = 5000) and from 1.07 to 0.33 (reverse).
  - α recovers at most 19% of that (2–3% in main). Under D35's rule H2 is not supported at every N_a.
  - In main, dense's output gain recovers far more than α on 5/5 seeds. Mask-only recovers 67–100% in main.
- **Where condition (4)'s deficit comes from** (D33):
  - It is not the evaluation α: at its own best α it is still worse than condition (3) on every seed.
  - It is hardly the stopping rule: picking a different checkpoint would close at most 16% of the gap.
  - The error over α is U-shaped, with α = 2 the worst point on 8 of 10 finals, so it is not concentrated at small α. The deficit sits in the learned masks.
  - Follow-up runs (ETTh1, 5 seeds, each with its own lr selection) do not implicate small α. Training without α = 0.5, over {1, 1.5, 2}, closes 3% of the test gap to condition (3), and on val it is worse than (4). Training without α = 2, over {0.5, 1, 1.5}, closes 50% on test and 19% on val at its own selected lr (1e-3). A check at (4)'s lr (3e-4) gives 53% on test and 37% on val, better than (4) on 5/5 seeds on test, so the improvement comes from dropping α = 2, not from the lr. Both stay behind (3) on every seed. Neither outcome PLAN anticipated holds. Descriptive, not a D31 verdict (`results/phase7/alpha_sets.md`).
  - D37 (descriptive, 20 seeds): the {0.5, 1, 1.5} variant's shift gap is level with condition (4)'s (main 1.080 vs 1.074; reverse 1.265 vs 1.276, paired difference not separated). Under D35's H1 rule it, too, is not supported in main and supported in reverse (`results/phase8/aminus_gap.md`).

**The story after Phase 8.**
- Structure-only learning works for forecasting, and it is robust to the shared weight.
- In the harder shift direction, masking reliably shrinks the shift gap relative to dense models. But plain masks do it better than training over α.
- In the mild direction it does not help.
- Retuning the shared weight does not recover from shift, even without RevIN. Rewiring does: mask-only adaptation matches full fine-tuning. The proposal anticipated this kind of outcome ("the same measurements show where structure-only learning breaks down").

## What changed along the way

Decisions made since the original plan, recorded in `PLAN.md`:

- **5 seeds for the TCN family** (dense and masked), up from 3, because 3 seeds understated noise.
- **The learning-rate grid gained 1e-4** for the TCN family, because the dense TCN kept choosing the smallest value.
- **Both shift directions are reported.** ETTh1→ETTh2 stays the main result.
- **Condition (4) early-stops on its mean validation error over the four α values**, the objective it is trained on.
- **The epoch cap was raised from 50 to 100** for the TCN family, because many condition-(4) runs reached 50.
  - The dense and masked (2)/(3) runs reproduced their cap-50 results bit for bit: none of them had reached the old cap.
  - Condition (4) trained longer at a lower learning rate: its best epochs ran from 57 to 100, and 3 of its 14 runs used all 100 epochs, under the 25% rule. It improved slightly on its training criterion, but its accuracy at α = 1 and its shift gaps did not improve. So its deficit is not undertraining.
- **Grid cut:** width 256 runs only at keep-fraction 0.5. That gives 21 masked configurations instead of 27, saving the most expensive runs.
- **Recovery protocol defaults accepted.**
  - Adaptation is fitted in source units, so no target data is used beyond the N_a windows.
  - Each adaptation set is split chronologically 80/20 for early stopping.
- **Compute:** code optimizations were limited to ones that keep results bit-identical. Evaluation and adaptation runs can be sharded over worker processes; training runs one job at a time.
- **Line endings:** generated tables are pinned to LF, so the tests pass on fresh Windows clones.

## Caveats and open issues

1. **The capacity-matched control does not work as intended.** Even a dense TCN with 2,319 parameters is more accurate than condition (4), so no dense width is "as weak" as our model. We keep the rule and state this caveat, and revisit only if H1 ends up supported (the control matters only then).
2. **Learning-rate grid edges.** Dense widths 64 and 256 chose the new lowest value, 1e-4. The grid stays fixed under the equal-budget rule.
3. **Reverse-setting caveat.** In the ETTh2→ETTh1 setting, learning rates were chosen on ETTh1 validation data, which is the target station there. That's one discrete choice and never test data, but the writeup should say so.
4. **Mackey–Glass data checks.**
   - One gate check is too strict for a chaotic series: the series minimum moves by more than 1% when the integration step is halved, at τ = 26 and 30. That variation comes from the chaos itself, not from integration error; the data otherwise passes every check.
   - Models trained on τ′ (the shift-gap denominators) normalize with their own statistics. Under RevIN this makes almost no difference.
5. **How to report H2.** D31 defines no outcome when there is no headroom.
   - The table reports a fourth state, "not testable".
   - The stricter reading treats H2 as a conjunction whose improvement clause fails, which makes it "not supported" in both settings.
   - Phase 8's D34 protocol (the disjoint stopping block) settles reverse as "not supported". Main remains not testable: fine-tuning cannot improve it.
6. **How to present Phase 8.**
   - D35 and D34 were pre-registered before any Phase 8 run. But Phase 8 itself was run after the 5-seed results, to sharpen H1 and H2.
   - Report D31 as primary and D35 beside it, labelled as a follow-up.
   - The reverse-setting H1 support should carry the reverse-setting and matched-control caveats (items 1 and 3).

## What was run

**Phases 5–7 (completed 2026-11-06):**
- cap-100 dense, matched and all 21 masked-grid configurations, with α modes for every final;
- all 600 recovery runs;
- the Mackey–Glass sweep and the RevIN-off ablation;
- the condition (4) α-set follow-up;
- the verdict, paired-comparison, diagnostic, Mackey–Glass, RevIN-off and α-set tables.

**Across the grid** (widths 64/128/256 × keep fractions 0.3/0.5/0.7), the headline pattern holds in every configuration:
- condition (4) is 6–8% less accurate in-distribution than the plain masks (2) and (3);
- its reverse-setting shift gap is larger (1.27–1.30 vs 1.22–1.25);
- main-setting gaps are close for all three (1.05–1.09).

**Phase 8 (completed 2026-11-22):**
- 185 extra finals (D35 seeds 5–19; D37 𝒜₋), all from one clean commit;
- 2,030 derived runs from one clean commit: 1,400 `recovery2` (D34), 480 RevIN-off `recovery2` (D36), and 150 α-mode runs;
- the D35 verdicts, the D34 recovery tables and figures, and the D36 and D37 tables in `results/phase8/`.

