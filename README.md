# Weight-agnostic masks for forecasting under distribution shift

CS4644/7643 group project. See `PLAN.md` for the plan and design decisions (D1–D37), `SUMMARY.md`
for the results, and `reports/` for the proposal, milestone and final reports and the presentation slides.

## Setup

The environment is pinned in `uv.lock` (Python 3.14, PyTorch 2.11 + CUDA 12.8):

```sh
uv sync          # creates/updates .venv from the lock file
uv run pytest    # gate tests
```

ETT CSVs are checked out with LF line endings (`.gitattributes`), so their pinned SHA-256
checksums match on every platform. `load_ett` refuses a file whose checksum differs.

## Layout

```
src/weight_agnostic/
  data/ett.py        load + validate ETTh1/ETTh2 (columns, rows, hourly timestamps, checksums)
  data/splits.py     Informer borders (D1)
  data/normalize.py  train-split z-scoring (D3)
  data/windows.py    channel-independent windows (D2), zero-variance detection (D5)
  data/outages.py    constant-run report (D5)
  data/bundle.py     load both datasets + normalizers + provenance in one call
  models/base.py     Forecaster interface: (B, L) -> (B, H), alpha handling (D11)
  models/naive.py    persistence, seasonal-naive (D12)
  models/dlinear.py  DLinear port, individual=False (D12)
  models/linear.py   minimal linear model (trainer gate tests)
  models/revin.py    non-affine RevIN wrapper, eps 1e-5 (D6)
  models/tcn.py      dense bias-free dilated TCN with shared-weight scale alpha (D9-D11)
  models/masked_tcn.py  masked TCN, conditions (2)-(4): frozen weights, top-k score masks,
                     straight-through estimator (D18-D20)
  models/gru.py      GRU baseline, hidden 128 (D12)
  models/esn.py      echo state network, ridge readout (D13)
  models/registry.py build_model(name, L, H, revin)
  evaluate.py        score any model on any dataset/split (D4 unit path); PreparedSplit reuses one split
  train.py           D14 trainer: GPU-resident windows, Adam, early stopping on source val;
                     per-batch training alphas and the mean-over-alpha val criterion (D21);
                     closed-form ridge readout for the ESN (fit_ridge)
  runner.py          one training run end to end (checkpoint, reload, evaluate); D15 selection
                     (select_lr, select_esn); shared sweep settings and run_finals; eval_run;
                     derived runs on a parent's checkpoint (derived_run, Phase 5-6)
  alpha_modes.py     D23 alpha evaluation modes: nominal, alpha-curve and (b), (a), (c), (d), (e)
  adapt.py           Phase 6 adaptation: D8 windows, D26 options, D27 protocol, recovery derived runs
  toy.py             D22 planted-mask toy task for the masked layer
  metrics.py         D16 metrics, seed stats, D17 shift gap
  provenance.py      determinism, seeding, git/env capture, run records
  report.py          deterministic tables from run records
  shard.py           exact sharding of derived runs over worker processes (--workers N)
scripts/             run_naive.py, run_protocol_check.py, run_sweep.py, run_toy.py,
                     run_tcn_sweep.py, run_alpha_modes.py, make_tables.py, plot_forecasts.py,
                     plot_alpha_curves.py, run_recovery.py, plot_recovery.py, outage_report.py,
                     plot_windows.py
tests/               gate checks (permanent)
results/phase*/      generated tables and figures (committed; regenerate, never hand-edit)
results/cap100/      the TCN family's tables at the D14 epoch cap of 100 (primary; see below)
runs/                run records (committed); predictions and checkpoints (git-ignored)
runs/cap100/         the TCN family's runs at epoch cap 100 (phase4/ dense, phase5/ masked and matched)
```

## TCN epoch cap 100 (D14)

The TCN family (dense, capacity-matched, masked) trains for at most 100 epochs; DLinear and the GRU keep 50.
Its runs live in `runs/cap100/phase4/` and `runs/cap100/phase5/` (derived runs under their parents), its tables
in `results/cap100/phase4/` and `results/cap100/phase5/`; Phase 6 recovery stays in `results/phase6/`.
`paths.cap_root(base)` maps to that root. The masked grid is C in {64, 128} x k in {0.3, 0.5, 0.7} plus
C = 256 at k = 0.5, 21 configurations.

`run_alpha_modes.py --workers N` and `run_recovery.py --workers N` run N processes over disjoint shards of the
derived runs (identical results).

## Phase 1 artifacts

```sh
uv run python scripts/run_naive.py      # add --allow-dirty on an uncommitted tree
uv run python scripts/make_tables.py
uv run python scripts/outage_report.py
uv run python scripts/plot_windows.py
```

Conventions every model must follow:

- Models take source-z inputs `(B, 96)` and return `(B, H)` in the same units. `evaluate()`
  handles raw → source-z → model → raw → evaluated-z, so metrics are always in the evaluated
  dataset's own train z-units.
- Window order is time-major, variable-minor (start time, then variable index), which D8 relies on.
- Call `configure_determinism()` at process start; record every run through `RunRecorder`.

## Phase 2 artifacts

```sh
uv run python scripts/run_protocol_check.py   # DLinear, RevIN off, LTSF-Linear ETTh1 recipe, 3 seeds
uv run python scripts/make_tables.py          # writes results/phase2/protocol_check.{md,csv} too
```

Training runs go through `runner.train_run(run_dir, config, bundle, device)`. The config holds
the model, RevIN flag, training dataset, L, H, seed, `TrainConfig` fields, and the evaluation
list. It holds nothing machine-specific, so interrupted sweeps resume. After training, the best
checkpoint is reloaded from disk and its val MSE must reproduce the logged value before anything
is evaluated. A completed run is skipped on resume only if its checkpoint and predictions are intact.
`runner.select_lr` runs the D15 grid ({3e-4, 1e-3, 3e-3}, seed 0, ETTh1 val only)
and writes `selection.json`.

## Phase 3 artifacts

```sh
uv run python scripts/run_sweep.py       # D15 selection, then every baseline x {ETTh1, ETTh2} x 3 seeds
uv run python scripts/make_tables.py     # writes results/phase3/baselines.{md,csv} too
uv run python scripts/plot_forecasts.py  # results/phase3/forecasts_<model>.png (needs predictions on disk)
```

The sweep resumes after an interruption.
Shared D14 settings: batch 256 univariate windows, at most 50 epochs, patience 10, constant lr.
D15 grid runs land in `runs/phase3/select/<model>/` with `selection.json`; final runs in
`runs/phase3/<model>_<train dataset>_seed<s>/`. A model's `fit_method` picks its training
path: "gradient" (`train.fit`) or "ridge" (`train.fit_ridge`, the ESN). Both checkpoint and
reload the same way. See PLAN.md "Phase 3" for the gate status and findings.

## Phase 4 artifacts

```sh
uv run python scripts/run_toy.py          # D22 toy: conditions (3) and (4) x the TCN-family lr grid
uv run python scripts/run_tcn_sweep.py    # dense TCN rerun: D15 on {1e-4, 3e-4, 1e-3, 3e-3}, seeds 0-4, cap 100
uv run python scripts/make_tables.py      # results/phase4/toy.md, results/cap100/phase4/dense_tcn.{md,csv}
```

`MaskedTCN` (registry name `masked_tcn`, kwargs `width`, `k`, `weights` in {`kaiming`,
`signed_constant`}) reuses the TCN's forward pass: it overrides only `weights()` (the frozen
buffers) and `effective_weights(alpha)` (alpha * W * M(S)). Scores are its only parameters.
`TrainConfig.train_alphas` / `val_alphas` (default `(1.0,)`) give condition (4) its per-batch
alpha and its mean-over-alpha stopping criterion; masked configs write both explicitly, and
existing records without them parse to the defaults.

Toy runs land in `runs/phase4/toy/cond<c>_lr<lr>/`. `run_tcn_sweep.py` runs the dense TCN
(`--group dense`, Phase 4, `runs/cap100/phase4/`) and the masked grid (`--group masked`, Phase 5,
`runs/cap100/phase5/`), with D15 grids under `<root>/select/<label>/`. The combined table
`results/cap100/phase4/dense_tcn.md` uses the dense TCN runs and the Phase 3 records of
every other model, in both shift settings (ETTh1→ETTh2 and ETTh2→ETTh1). See PLAN.md
"Phase 4" for the gate status and findings.

## Phase 5 artifacts

```sh
uv run python scripts/run_tcn_sweep.py --group masked   # 21 masked configurations, headline (C=128, k=0.5) first
uv run python scripts/run_tcn_sweep.py --group matched  # capacity-matched dense TCN (D25); needs the
                                                        # condition-(4) headline finals on ETTh1
uv run python scripts/run_alpha_modes.py --workers 3    # alpha modes (D23) for every completed TCN-family final
uv run python scripts/run_alpha_modes.py --list         # which finals have current alpha-mode records
uv run python scripts/make_tables.py                    # results/cap100/phase5/masked.{md,csv}, alpha_modes.{md,csv}
uv run python scripts/plot_alpha_curves.py              # results/cap100/phase5/alpha_curves_<train>.png, shift_gaps.png
```

All of these resume. The masked sweep takes many hours; rerun `run_alpha_modes.py` and `make_tables.py` as more configurations complete, and the
tables list which configurations are present.

**Derived runs** (`runner.derived_run(run_dir, parent_dir, config, fn, bundle, device)`) run
`fn(ctx)` on a completed parent run's reloaded checkpoint. `config["parent"]` must equal
`runner.parent_reference(parent_dir)`: the parent's repo-relative run directory and checkpoint
SHA-256. The run refuses (`ParentError`) if the parent is incomplete, its checkpoint is missing or
does not match its record, or the config names another checkpoint; a retrained parent no longer
matches a stored derived config, so `should_skip` refuses too. Derived runs live in
`<parent>/derived/<name>/` with their own `RunRecorder` record and provenance; `ctx` carries the
model, the parent record, the recorder, the bundle and the device. `runner.current_derived` tells a
current derived record from a stale one (reports use it). Alpha modes are the derived run
`alpha_modes` (`alpha_modes.run_alpha_modes`, config `alpha_modes.alpha_mode_config`, versioned);
their alpha = 1 result must equal the parent's evaluation exactly (`alpha_modes.check_against_parent`,
also meant for Phase 6's N_a = 0 point). `evaluate.PreparedSplit` prepares one split once and
scores many forecasts with `evaluate()`'s exact arithmetic.

Gate tests check only **complete** configurations (selection, 10 finals, alpha modes for every final,
and listed as complete in the committed `results/cap100/phase5/masked.md`); a configuration the sweep has
finished but that lacks alpha modes or committed tables is reported as pending (a pytest warning), so
sweep progress never fails the suite.

## Phase 6 artifacts

```sh
uv run python scripts/run_recovery.py --list   # the 600 adaptation runs (D27) and their status
uv run python scripts/run_recovery.py --workers 3   # run them, resumable, in D27 priority order
uv run python scripts/make_tables.py           # results/phase6/recovery.{md,csv} (skipped while no run exists)
uv run python scripts/plot_recovery.py         # results/phase6/recovery_{main,reverse}.png
```

`adapt.py` implements the D26 options (`alpha`, `gain`, `scores`, `last`, `all`) and the D27 protocol;
each (source final, option, N_a) is a derived run in `<final>/derived/recovery_<option>_n<N_a>/`
(`adapt.run_recovery`, config `adapt.recovery_config`, versioned). The adapted model is checkpointed,
reloaded from the parent config and option alone (`adapt.build_adapted`), and must reproduce its
logged criterion exactly before target test is scored; tensors outside the option are checked
bit-identical. N_a = 0 is the source final's own evaluation. Reports read records through
`report.Phase6Data` and report only complete (setting, model, option) combinations.

## Phase 7 artifacts (Mackey-Glass data, sweep scripts)

```sh
uv run python scripts/run_mg_sweep.py --only persistence   # persistence reference on every regime (no training)
uv run python scripts/mg_report.py                         # results/phase7/mackey_glass.{md,png}
uv run python scripts/run_mg_sweep.py --list               # every Mackey-Glass run (D29) and its status
uv run python scripts/run_mg_sweep.py                      # the sweep: D15 on MG17 val, finals, alpha modes
uv run python scripts/run_revin_off.py --list              # RevIN-off ablation (D30) on ETT
uv run python scripts/run_revin_off.py
```

`data/mackey_glass.py` generates the regimes MG17, MG20, MG26, MG30 (D28: RK4 at h = 0.1, float64,
in about 0.1 s each) and checks them against pinned SHA-256 checksums; `data/datasets.py` maps a
dataset name to its splits (D1 or D29) and variables, so `make_windows`, `Normalizer`, `evaluate`,
`train_run` and the alpha modes take Mackey-Glass names unchanged. `load_bundle(mackey_glass.DATASETS)`
returns the regimes as an `MGBundle`. Both sweep scripts read their models and D14 settings from
`run_tcn_sweep.py` / `run_sweep.py` base configs.
