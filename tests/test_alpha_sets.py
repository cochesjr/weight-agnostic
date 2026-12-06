"""The D33 alpha-set experiment's configurations (scripts/run_alpha_sets.py, PLAN analysis note 7)."""

import importlib.util

from weight_agnostic.models.tcn import ALPHA_SET
from weight_agnostic.paths import REPO_ROOT, RUNS_DIR
from weight_agnostic.runner import TCN_LR_GRID, apply_selection, lr_grid_configs
from weight_agnostic.train import TrainConfig


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sets, tcn = _script("run_alpha_sets"), _script("run_tcn_sweep")
SKIP = ("phase", "experiment", "label", "train")


def test_labels_drop_one_end_of_the_alpha_set():
    assert set(ALPHA_SET) == {0.5, 1.0, 1.5, 2.0}
    assert sets.LABELS == {"masked4_C128_k50_aplus": (1.0, 1.5, 2.0), "masked4_C128_k50_aminus": (0.5, 1.0, 1.5)}
    for alphas in sets.LABELS.values():
        assert 1.0 in alphas and set(alphas) < set(ALPHA_SET) and len(alphas) == 3


def test_configs_differ_from_condition_4_only_in_the_alpha_set():
    for label, alphas in sets.LABELS.items():
        for seed in sets.SEEDS:
            c, parent = sets.base_config(label, "ETTh1", seed), tcn.base_config("masked4_C128_k50", "ETTh1", seed)
            assert (c["phase"], c["experiment"], c["label"]) == (7, "alpha_sets", label)
            assert {k: v for k, v in c.items() if k not in SKIP} == {k: v for k, v in parent.items() if k not in SKIP}
            assert c["condition"] == 4 and c["model_kwargs"] == {"width": 128, "k": 0.5, "weights": "signed_constant"}
            assert c["train"]["train_alphas"] == c["train"]["val_alphas"] == list(alphas)
            rest = lambda t: {k: v for k, v in t.items() if k not in ("train_alphas", "val_alphas")}  # noqa: E731
            assert rest(c["train"]) == rest(parent["train"]) and c["train"]["max_epochs"] == 100
            assert TrainConfig(**{**c["train"], "lr": 3e-4}).val_alphas == alphas


def test_selection_grid_and_finals_follow_d15():
    for label in sets.LABELS:
        grid = lr_grid_configs(sets.base_config(label), TCN_LR_GRID)
        assert sorted(grid) == sorted(TCN_LR_GRID)
        for lr, c in grid.items():
            assert c["train"]["lr"] == lr and c["seed"] == 0 and c["train"]["val_alphas"] == list(sets.LABELS[label])
        final = apply_selection(sets.base_config(label, "ETTh1", 3), {"chosen_lr": 3e-4})
        assert final["train"]["lr"] == 3e-4 and final["seed"] == 3 and final["train_dataset"] == "ETTh1"


def test_plan_is_23_runs_in_their_own_root():
    plan = sets.plan()
    assert len(plan) == 23 and sum(k == "select" for k, _, _ in plan) == 8 and sum(k == "final" for k, _, _ in plan) == 15
    assert sets.ROOT == RUNS_DIR / "phase7" / "alpha_sets"
    assert all(d.is_relative_to(sets.ROOT) for _, _, d in plan)
    labels = [*sets.LABELS, *sets.FIXED_LR]
    assert {d.name for k, _, d in plan if k == "final"} == {f"{x}_ETTh1_seed{s}" for x in labels for s in range(5)}
    assert not any(label in sets.FIXED_LR for k, label, _ in plan if k == "select")  # the check has no selection


def test_lr_check_is_aminus_at_condition_4s_lr():
    """The learning-rate check differs from the D15-selected aminus finals only in its label and its lr, which is
    condition (4)'s selected lr, so its comparison with (4) changes the alpha set alone."""
    import json

    (label, (alphas, lr)), = sets.FIXED_LR.items()
    assert label == "masked4_C128_k50_aminus_lr3e-4" and alphas == sets.LABELS["masked4_C128_k50_aminus"]
    sel4 = json.loads((tcn.root("masked4_C128_k50") / "select" / "masked4_C128_k50" / "selection.json").read_text())
    assert lr == sel4["chosen_lr"] == 3e-4
    for seed in sets.SEEDS:
        c = apply_selection(sets.base_config(label, "ETTh1", seed), {"chosen_lr": lr})
        ref = apply_selection(sets.base_config("masked4_C128_k50_aminus", "ETTh1", seed), {"chosen_lr": lr})
        assert c["label"] == label and {k: v for k, v in c.items() if k != "label"} ==             {k: v for k, v in ref.items() if k != "label"}
        assert c["train"]["lr"] == 3e-4 and c["train"]["train_alphas"] == c["train"]["val_alphas"] == list(alphas)
