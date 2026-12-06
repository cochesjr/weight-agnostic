"""Phase 2 gate: the trainer (D14), checkpoints, determinism, and D15 selection."""

import copy
import json

import numpy as np
import pytest
import torch

from weight_agnostic.evaluate import evaluate
from weight_agnostic.models.registry import build_model
from weight_agnostic.provenance import (
    CHECKPOINT_FILE,
    RunExistsError,
    configure_determinism,
    load_checkpoint,
    load_record,
    seed_everything,
    sha256_bytes,
    should_skip,
)
from weight_agnostic import runner
from weight_agnostic.runner import SELECTION_FILE, choose_lr, lr_grid_configs, select_lr, train_run
from weight_agnostic.train import EarlyStopping, TrainConfig, WindowData, batch_indices, fit, val_mse, window_data

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True, scope="module")
def _determinism():
    configure_determinism()


def base_config(**train):
    return {"phase": 2, "model": "dlinear", "model_kwargs": {}, "revin": True, "train_dataset": "ETTh1",
            "L": 96, "H": 24, "seed": 0,
            "train": {"lr": 1e-3, "batch_size": 256, "max_epochs": 2, "patience": 3, **train},
            "eval": [["ETTh1", "val"], ["ETTh1", "test"]]}  # fmt: skip


@pytest.fixture(scope="module")
def trained(tmp_path_factory, bundle):
    run = tmp_path_factory.mktemp("runs") / "a"
    return run, train_run(run, base_config(), bundle, DEVICE)


def peaked_config():
    """Val MSE peaks at epoch 1 and early stopping ends the run at epoch 3, so the best
    weights differ from the last ones. Source val is deliberately not in the eval list."""
    cfg = base_config(lr=3e-2, max_epochs=10, patience=2)
    cfg["eval"] = [["ETTh1", "test"]]
    return cfg


@pytest.fixture(scope="module")
def peaked(tmp_path_factory, bundle):
    run = tmp_path_factory.mktemp("runs") / "peaked"
    return run, train_run(run, peaked_config(), bundle, DEVICE)


# ---------------------------------------------------------------- loop pieces


def test_lr_schedules():
    c = TrainConfig(lr=0.005, batch_size=32, max_epochs=10, patience=3, lr_schedule="ltsf_type1")
    assert [c.lr_at(e) for e in range(1, 6)] == [0.005, 0.005, 0.0025, 0.00125, 0.000625]
    c = TrainConfig(lr=1e-3, batch_size=32, max_epochs=10, patience=3)
    assert {c.lr_at(e) for e in range(1, 20)} == {1e-3}
    with pytest.raises(ValueError):
        TrainConfig(lr=1e-3, batch_size=32, max_epochs=10, patience=3, lr_schedule="cosine")


def test_early_stopping_rule():
    s = EarlyStopping(patience=2)
    seq = [1.0, 0.8, 0.8, 0.9, 0.7, 0.75, float("nan")]  # equal loss is not an improvement
    flags = [s.step(e, v) for e, v in enumerate(seq, 1)]
    assert flags == [True, True, False, False, True, False, False]
    assert s.best == 0.7 and s.best_epoch == 5 and s.should_stop


@pytest.mark.parametrize("group,drop_last", [(False, False), (True, False), (True, True)])
def test_batches_cover_split(bundle, group, drop_last):
    data = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", 96, 24, "cpu")
    cfg = TrainConfig(lr=1e-3, batch_size=100, max_epochs=1, patience=1, group_by_time=group, drop_last=drop_last)
    g = torch.Generator().manual_seed(0)
    batches = list(batch_indices(data.index, cfg, g, "cpu"))
    allidx = torch.cat(batches).numpy()
    assert len(np.unique(allidx)) == len(allidx)  # no window twice
    n_starts = len(data) // 7
    if group:
        assert all(len(b) == 700 for b in batches[:-1])
        for b in batches:  # whole timestamps: one start, all 7 variables in order
            st, var = data.index.start[b.numpy()].reshape(-1, 7), data.index.var[b.numpy()].reshape(-1, 7)
            assert (st == st[:, :1]).all() and (var == np.arange(7)).all()
        expected = (n_starts // 100) * 700 if drop_last else len(data)
    else:
        assert all(len(b) == 100 for b in batches[:-1])
        expected = len(data)
    assert len(allidx) == expected


def test_window_data_units(bundle):
    d = window_data(bundle["ETTh2"], bundle.norms["ETTh2"], "val", 96, 24, "cpu")
    assert d.x.dtype == torch.float32 and d.y64.dtype == torch.float64
    assert len(d) == 19_999
    with pytest.raises(ValueError, match="train statistics"):
        window_data(bundle["ETTh2"], bundle.norms["ETTh1"], "train", 96, 24, "cpu")


# ---------------------------------------------------------------- gate


@pytest.mark.parametrize("revin", [False, True])
def test_overfit_single_batch(bundle, revin):
    """A minimal model drives the D14 loss on one batch to near zero."""
    full = window_data(bundle["ETTh1"], bundle.norms["ETTh1"], "train", 96, 24, DEVICE)
    sel = torch.arange(0, len(full), len(full) // 32, device=DEVICE)[:32]  # 32 windows across the split
    one = WindowData(full.index.subset(sel.cpu().numpy()), full.x[sel], full.y[sel], full.y64[sel])
    seed_everything(0)
    model = build_model("linear", 96, 24, revin=revin).to(DEVICE)
    initial = val_mse(model, one)
    cfg = TrainConfig(lr=1e-2, batch_size=32, max_epochs=3000, patience=3000)
    res = fit(model, one, one, cfg, seed=0)
    assert res.epochs_run == 3000
    assert res.best_val_mse < 1e-4 * initial and res.best_val_mse < 1e-4, (initial, res.best_val_mse)


def test_same_seed_identical_metrics(tmp_path, bundle, trained):
    """Two runs with the same seed on the same machine: identical logs, weights, and metrics."""
    run_a, rec_a = trained
    rec_b = train_run(tmp_path / "b", base_config(), bundle, DEVICE)
    strip = lambda eps: [{k: v for k, v in e.items() if k != "seconds"} for e in eps]
    assert strip(rec_a["epochs"]) == strip(rec_b["epochs"])
    assert rec_a["evaluations"].keys() == rec_b["evaluations"].keys()
    for k in rec_a["evaluations"]:
        assert rec_a["evaluations"][k]["metrics"] == rec_b["evaluations"][k]["metrics"]
    assert rec_a["checkpoint"]["sha256"] == rec_b["checkpoint"]["sha256"]
    # A different seed gives a different run (the seed reaches init and batch order).
    rec_c = train_run(tmp_path / "c", {**base_config(), "seed": 1}, bundle, DEVICE)
    assert strip(rec_c["epochs"]) != strip(rec_a["epochs"])


def test_checkpoint_reproduces_logged_val(bundle, peaked):
    """The checkpoint holds the best epoch's weights, not the last epoch's."""
    run, rec = peaked
    fit_ = rec["fit"]
    assert fit_["best_epoch"] == 1 and fit_["epochs_run"] == 3 and fit_["stopped_early"]
    vals = {e["epoch"]: e["val_mse"] for e in rec["epochs"]}
    logged = vals[fit_["best_epoch"]]
    assert all(v > logged for e, v in vals.items() if e != fit_["best_epoch"])
    assert [e["improved"] for e in rec["epochs"]] == [True, False, False]
    assert fit_["best_val_mse"] == logged
    assert rec["checkpoint"]["epoch"] == 1 and rec["checkpoint"]["val_mse"] == logged
    assert sha256_bytes((run / CHECKPOINT_FILE).read_bytes()) == rec["checkpoint"]["sha256"]
    model = build_model("dlinear", 96, 24, revin=True).to(DEVICE)
    load_checkpoint(run / CHECKPOINT_FILE, model)
    n = bundle.norms["ETTh1"]
    r = evaluate(model, bundle["ETTh1"], "val", n, n, device=DEVICE)
    assert r.metrics["all"]["mse"] == pytest.approx(logged, rel=1e-9)
    assert abs(r.metrics["all"]["mse"] - vals[fit_["epochs_run"]]) > 1e-3  # last weights would fail
    # The recorded test metrics are the checkpoint's.
    t = evaluate(model, bundle["ETTh1"], "test", n, n, device=DEVICE)
    assert rec["evaluations"]["ETTh1_test_H24_from-ETTh1_alpha1"]["metrics"] == t.metrics


def test_runner_rejects_checkpoint_of_wrong_weights(tmp_path, bundle, monkeypatch):
    """A trainer that checkpoints the latest weights under the best epoch's label is caught,
    even though source val is not in the eval list."""
    real_fit = runner.fit

    def last_weights_fit(model, train, val, cfg, seed, log=None, on_best=None):
        best = {}

        def log_and_save(**v):
            log(**v)
            if v["improved"]:
                best.update(epoch=v["epoch"], val_mse=v["val_mse"])
            on_best(model, **best)  # current (latest) weights, labeled as the best epoch

        return real_fit(model, train, val, cfg, seed, log=log_and_save, on_best=None)

    monkeypatch.setattr(runner, "fit", last_weights_fit)
    with pytest.raises(RuntimeError, match="reloaded checkpoint val MSE"):
        train_run(tmp_path / "bad", peaked_config(), bundle, DEVICE)
    assert load_record(tmp_path / "bad")["status"] == "failed"


def test_run_record_contents(bundle, trained):
    run, rec = trained
    assert rec["status"] == "completed" and rec["config"] == base_config() and rec["seed"] == 0
    assert rec["model"]["class"] == "RevIN" and rec["model"]["device"] == DEVICE
    assert [e["epoch"] for e in rec["epochs"]] == [1, 2]
    assert {"lr", "train_loss", "val_mse", "improved", "seconds"} <= rec["epochs"][0].keys()
    assert set(rec["evaluations"]) == {"ETTh1_val_H24_from-ETTh1_alpha1", "ETTh1_test_H24_from-ETTh1_alpha1"}
    for ev in rec["evaluations"].values():
        assert (run / ev["predictions_file"]).exists()
    assert load_record(run) == rec


def test_resume_and_overwrite(tmp_path, bundle, trained):
    run, rec = trained
    assert should_skip(run, base_config())
    assert train_run(run, base_config(), bundle, DEVICE) == rec  # skipped: returns stored record
    with pytest.raises(RunExistsError):
        train_run(run, {**base_config(), "seed": 5}, bundle, DEVICE)


def test_resume_refuses_missing_or_altered_artifacts(tmp_path, bundle):
    cfg = base_config(max_epochs=1)
    run = tmp_path / "r"
    rec = train_run(run, cfg, bundle, DEVICE)
    assert runner.missing_artifacts(run, rec) == []
    pred = run / rec["evaluations"]["ETTh1_test_H24_from-ETTh1_alpha1"]["predictions_file"]
    pred.unlink()
    with pytest.raises(RunExistsError, match="missing"):
        train_run(run, cfg, bundle, DEVICE)
    ckpt = run / CHECKPOINT_FILE
    ckpt.write_bytes(ckpt.read_bytes() + b"x")
    assert CHECKPOINT_FILE in runner.missing_artifacts(run, rec)
    rec2 = train_run(run, cfg, bundle, DEVICE, overwrite=True)  # overwrite repairs the run
    assert runner.missing_artifacts(run, rec2) == [] and rec2["evaluations"] == rec["evaluations"]


def test_training_requires_determinism(tmp_path, bundle):
    torch.use_deterministic_algorithms(False)
    try:
        with pytest.raises(RuntimeError, match="configure_determinism"):
            train_run(tmp_path / "nd", base_config(), bundle, DEVICE)
    finally:
        configure_determinism()
    assert not (tmp_path / "nd").exists()


def test_failed_run_leaves_no_completed_record(tmp_path, bundle):
    cfg = base_config()
    cfg["eval"] = [["ETTh1", "nosuchsplit"]]
    with pytest.raises(ValueError):
        train_run(tmp_path / "f", cfg, bundle, DEVICE)
    r = load_record(tmp_path / "f")
    assert r["status"] == "failed" and r["checkpoint"] is not None


# ---------------------------------------------------------------- D15


def test_lr_grid_configs_rules():
    grid = lr_grid_configs({**base_config(), "seed": 2})
    assert sorted(grid) == [3e-4, 1e-3, 3e-3]
    for lr, c in grid.items():
        assert c["seed"] == 0 and c["train"]["lr"] == lr and c["eval"] == [["ETTh1", "val"]]
    with pytest.raises(ValueError, match="ETTh1"):
        lr_grid_configs({**base_config(), "train_dataset": "ETTh2"})
    assert choose_lr({3e-3: 0.5, 1e-3: 0.4, 3e-4: 0.4}) == 3e-4
    assert choose_lr({3e-3: 0.3, 1e-3: 0.4, 3e-4: 0.5}) == 3e-3


def test_select_lr_end_to_end(tmp_path, bundle):
    base = base_config(max_epochs=1)
    sel = select_lr(tmp_path, base, bundle, DEVICE)
    vals = {float(k): v["best_val_mse"] for k, v in sel["runs"].items()}
    assert sel["chosen_lr"] == min(vals, key=vals.get)
    for k, v in sel["runs"].items():
        rec = load_record(tmp_path / v["run"])
        assert rec["config"]["train"]["lr"] == float(k)
        assert all(ev["split"] == "val" for ev in rec["evaluations"].values())
    before = (tmp_path / SELECTION_FILE).read_bytes()
    assert select_lr(tmp_path, copy.deepcopy(base), bundle, DEVICE) == sel  # resumes from records
    assert (tmp_path / SELECTION_FILE).read_bytes() == before
    # A grid whose runs come from different code states is refused.
    rec_path = tmp_path / sel["runs"]["0.001"]["run"] / "record.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["git"]["commit"] = "0" * 40
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different code states"):
        select_lr(tmp_path, copy.deepcopy(base), bundle, DEVICE)
