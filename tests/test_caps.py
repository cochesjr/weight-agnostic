"""The TCN epoch cap (D14): run roots, junction-safe run names, and exact sharding of derived runs."""

import subprocess
import sys

import pytest

from weight_agnostic.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR, TCN_CAP, cap_root
from weight_agnostic.runner import D14_TRAIN, repo_relative, tcn_train
from weight_agnostic.shard import in_shard, parse_shard


def test_cap_roots_and_settings():
    assert TCN_CAP == 100
    assert cap_root(RUNS_DIR) == RUNS_DIR / "cap100"
    assert cap_root(RESULTS_DIR, 100) == RESULTS_DIR / "cap100"
    for bad in (50, 75):
        with pytest.raises(ValueError):
            cap_root(RUNS_DIR, bad)
    assert D14_TRAIN["max_epochs"] == 50  # DLinear and the GRU keep the shared cap
    assert tcn_train() == {**D14_TRAIN, "max_epochs": 100}


# ---------------------------------------------------------------- repo_relative through a junction


def test_repo_relative_through_a_directory_junction(tmp_path):
    """A sweep worktree links runs/cap100 to the main checkout's; a run directory reached through the link must
    be named as in the main checkout, so derived records written by either checkout match the other's."""
    if sys.platform != "win32":
        pytest.skip("directory junctions are a Windows feature")
    target = tmp_path / "elsewhere"
    (target / "run").mkdir(parents=True)
    link = REPO_ROOT / "runs" / f"_junction_test_{tmp_path.name}"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if r.returncode:
        pytest.skip(f"mklink /J failed: {r.stderr!r}")
    try:
        assert (link / "run").resolve() == (target / "run").resolve()  # resolve() follows the junction
        assert repo_relative(link / "run") == f"runs/{link.name}/run"
        assert repo_relative(RUNS_DIR / "phase4") == "runs/phase4"
        assert repo_relative(tmp_path / "x") == (tmp_path / "x").resolve().as_posix()  # outside: in full
    finally:
        subprocess.run(["cmd", "/c", "rmdir", str(link)], check=True)  # removes the link only
    assert (target / "run").exists()


# ---------------------------------------------------------------- shards


def test_shards_partition_the_work():
    assert parse_shard(None) is None and parse_shard("1/3") == (1, 3)
    for bad in ("3/3", "-1/2", "0/0"):
        with pytest.raises(ValueError):
            parse_shard(bad)
    keys = [f"runs/cap100/phase5/masked4_C128_k50_ETTh{d}_seed{s}/derived/recovery_all_n{n}"
            for d in (1, 2) for s in range(5) for n in (50, 200, 1000)]  # fmt: skip
    for n in (1, 2, 3):
        claimed = [[k for k in keys if in_shard(k, (i, n))] for i in range(n)]
        assert sorted(sum(claimed, [])) == sorted(keys)  # every unit claimed exactly once
        assert all(claimed) or n == 1
    assert all(in_shard(k, None) for k in keys)
