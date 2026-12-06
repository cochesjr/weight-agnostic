"""Run records carry everything PLAN "Environment and traceability" requires."""

import hashlib
import json
import subprocess

import pytest

from weight_agnostic import provenance
from weight_agnostic.evaluate import evaluate
from weight_agnostic.models.naive import Persistence
from weight_agnostic.paths import RESULTS_DIR, RUNS_DIR
from weight_agnostic.provenance import (
    RunExistsError,
    RunRecorder,
    configure_determinism,
    environment_info,
    git_info,
    is_complete,
    load_record,
    should_skip,
    to_jsonable,
)


def test_run_record_contents(tmp_path, bundle):
    configure_determinism()
    run = tmp_path / "run"
    config = {"model": "persistence", "L": 96, "H": 24}
    n = bundle.norms["ETTh1"]
    with RunRecorder(run, config, bundle.provenance(), seed=0) as rec:
        model = Persistence(96, 24)
        rec.set_model(model.describe())
        rec.log_epoch(epoch=0, train_loss=1.0, val_loss=float("nan"))
        rec.add_evaluation(evaluate(model, bundle["ETTh1"], "test", n, n))
    r = load_record(run)
    assert r["status"] == "completed" and r["finished_at"]
    assert r["config"] == config and r["seed"] == 0
    assert r["git"]["available"] and len(r["git"]["commit"]) == 40
    if r["git"]["diff_sha256"]:
        assert (run / "diff.patch").exists()
    env = r["environment"]
    for key in ("python", "packages", "torch_cuda", "gpu", "lock_file_sha256", "cublas_workspace_config"):
        assert key in env
    assert env["deterministic_algorithms"] is True
    assert set(r["data"]["files"]) == {"ETTh1", "ETTh2"}
    assert r["data"]["splits"]["val"]["rows"] == [8640, 11520]
    assert set(r["data"]["normalization"]["ETTh2"]["std"]) >= {"OT"}
    assert r["epochs"][0]["val_loss"] is None  # NaN serialized as null
    ev = r["evaluations"]["ETTh1_test_H24_from-ETTh1_alpha1"]
    assert ev["metrics"]["all"]["n_windows"] == 19_999
    assert (run / ev["predictions_file"]).exists()
    assert is_complete(run)
    with pytest.raises(RunExistsError):
        RunRecorder(run, config, bundle.provenance())


def test_failed_run_marked(tmp_path, bundle):
    run = tmp_path / "run"
    with pytest.raises(ZeroDivisionError):
        with RunRecorder(run, {}, bundle.provenance()):
            1 / 0
    r = load_record(run)
    assert r["status"] == "failed" and "ZeroDivisionError" in r["error"]
    assert not is_complete(run)
    (run / "diff.patch").write_text("stale")
    (run / "predictions_X_test.npz").write_bytes(b"stale")
    RunRecorder(run, {}, bundle.provenance()).finish()  # failed runs may be redone
    assert not (run / "predictions_X_test.npz").exists()
    if not load_record(run)["git"].get("diff_file"):
        assert not (run / "diff.patch").exists()


def test_environment_info_serializable():
    json.dumps(to_jsonable(environment_info()), allow_nan=False)


def test_committed_tables_match_committed_records():
    """results/phase1 tables are exactly what the committed run records produce."""
    from weight_agnostic.report import collect_records, metric_rows, naive_markdown, rows_to_csv

    records = collect_records(RUNS_DIR / "phase1")
    if not records:
        pytest.skip("no run records in runs/phase1")
    out = RESULTS_DIR / "phase1"
    assert (out / "naive_baselines.md").read_bytes() == naive_markdown(records).encode("utf-8")
    assert (out / "naive_baselines.csv").read_bytes() == rows_to_csv(metric_rows(records)).encode("utf-8")
    assert all(not r["git"]["dirty"] for r in records), "committed records must come from a clean tree"


def test_table_generation_independent_of_record_order(tmp_path, bundle):
    from weight_agnostic.report import metric_rows, rows_to_csv

    records = []
    for seed in (0, 1, 2):  # three seeds of one configuration must stay distinguishable
        run = tmp_path / f"seed{seed}"
        with RunRecorder(run, {"model": "persistence", "train_dataset": "ETTh1"}, bundle.provenance(),
                         seed=seed) as rec:
            n = bundle.norms["ETTh1"]
            rec.add_evaluation(evaluate(Persistence(96, 24), bundle["ETTh1"], "val", n, n),
                               save_predictions=False)
        records.append({**load_record(run), "_run_dir": run.name})
    a = rows_to_csv(metric_rows(records))
    assert a == rows_to_csv(metric_rows(records[::-1]))
    assert len({line.split(",")[2] for line in a.splitlines()[1:]}) == 3  # seed column


def test_duplicate_evaluation_key_rejected(tmp_path, bundle):
    n = bundle.norms["ETTh1"]
    with RunRecorder(tmp_path / "run", {}, bundle.provenance()) as rec:
        r = evaluate(Persistence(96, 24), bundle["ETTh1"], "val", n, n)
        rec.add_evaluation(r, save_predictions=False)
        with pytest.raises(ValueError, match="already recorded"):
            rec.add_evaluation(r, save_predictions=False)
    keys = {evaluate(Persistence(96, H), bundle["ETTh1"], "val", n, n).key for H in (24, 96)}
    assert len(keys) == 2


def _scratch_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a):
        subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("config", "core.autocrlf", "true")  # the Windows setting that used to corrupt diffs
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (repo / "m.py").write_bytes(b"a = 1\nb = 2\n")
    git("add", "m.py")
    git("commit", "-q", "-m", "init")
    (repo / "m.py").write_bytes(b"a = 1\nb = 3\n")
    (repo / "new.py").write_bytes(b"x = 1\n")
    (repo / "runs").mkdir()
    (repo / "runs" / "out.json").write_bytes(b"{}")
    return repo, git


def test_git_info_diff_is_exact_bytes(tmp_path):
    repo, _ = _scratch_repo(tmp_path)
    info = git_info(repo)
    assert info["dirty"] and isinstance(info["diff"], bytes)
    assert b"\r\n" not in info["diff"]
    assert info["diff_sha256"] == hashlib.sha256(info["diff"]).hexdigest()
    assert set(info["untracked"]) == {"new.py"}  # generated output dirs are excluded


def test_recorded_patch_applies_and_untracked_saved(tmp_path, bundle, monkeypatch):
    repo, git = _scratch_repo(tmp_path)
    monkeypatch.setattr(provenance, "REPO_ROOT", repo)
    monkeypatch.setattr(provenance, "git_info", lambda: git_info(repo))
    run = tmp_path / "run"
    RunRecorder(run, {}, bundle.provenance()).finish()
    r = load_record(run)
    patch = run / "diff.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == r["git"]["diff_sha256"]
    assert r["git"]["untracked"]["new.py"]["saved"]
    assert (run / "untracked" / "new.py").read_bytes() == b"x = 1\n"
    assert b"\r\n" not in (run / "record.json").read_bytes()
    # Restore the committed LF content (a Linux checkout) and re-apply the recorded patch.
    (repo / "m.py").write_bytes(b"a = 1\nb = 2\n")
    git("-c", "core.autocrlf=false", "apply", str(patch))
    assert (repo / "m.py").read_bytes() == b"a = 1\nb = 3\n"


def test_overwrite_crash_does_not_leave_completed_run(tmp_path, bundle, monkeypatch):
    run = tmp_path / "run"
    n = bundle.norms["ETTh1"]
    with RunRecorder(run, {}, bundle.provenance()) as rec:
        rec.add_evaluation(evaluate(Persistence(96, 24), bundle["ETTh1"], "val", n, n))
    assert is_complete(run)

    def boom():
        raise RuntimeError("environment capture failed")

    monkeypatch.setattr(provenance, "environment_info", boom)
    with pytest.raises(RuntimeError):
        RunRecorder(run, {}, bundle.provenance(), overwrite=True)
    assert not is_complete(run)  # predictions are gone, so the run must be redone


def test_should_skip(tmp_path, bundle):
    run = tmp_path / "run"
    assert not should_skip(run, {"a": 1})
    RunRecorder(run, {"a": 1}, bundle.provenance()).finish()
    assert should_skip(run, {"a": 1})
    with pytest.raises(RunExistsError, match="different config"):
        should_skip(run, {"a": 2})


def test_atomic_replace_retries_transient_permission_errors(tmp_path, monkeypatch):
    """Windows refuses os.replace while another process holds the target open; retry briefly."""
    import os

    from weight_agnostic import provenance

    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access is denied")
        real(src, dst)

    monkeypatch.setattr(provenance.os, "replace", flaky)
    provenance.write_json(tmp_path / "r.json", {"a": 1})
    assert len(calls) == 3 and (tmp_path / "r.json").read_text() == '{\n  "a": 1\n}\n'
    monkeypatch.setattr(provenance.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("x")))
    monkeypatch.setattr(provenance.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        provenance.write_json(tmp_path / "q.json", {"a": 1})
