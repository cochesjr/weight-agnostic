"""Phase 8 extra finals (PLAN D35 inputs, D37): config identity and run plan of scripts/run_phase8_seeds.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from weight_agnostic.provenance import is_complete, load_record

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_phase8_seeds.py"


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("_run_phase8_seeds", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _committed_dir(m, label: str, ds: str, seed: int) -> Path:
    root = m.alpha_sets.ROOT if label == m.AMINUS else m.tcn_sweep.root(label)
    return root / f"{label}_{ds}_seed{seed}"


def test_configs_reproduce_the_committed_finals(m):
    """At seeds 0-4 the script's config is exactly the committed final's config (cap-100 sweep or Phase 7
    alpha sets), so the extra seeds differ from them in the seed alone."""
    checked = 0
    for label in (*m.HEADLINE, m.AMINUS):
        for ds in m.DATASETS:
            for s in range(5):
                d = _committed_dir(m, label, ds, s)
                if label == m.AMINUS and ds == "ETTh2":
                    assert not (d / "record.json").exists()  # D37 trains these in runs/phase8/seeds/
                    continue
                assert is_complete(d), d
                assert m.final_config(label, ds, s) == load_record(d)["config"], d.name
                checked += 1
    assert checked == 5 * 2 * 5 + 5


def test_new_seeds_differ_only_in_seed(m):
    for label in (*m.HEADLINE, m.AMINUS):
        for ds in m.DATASETS:
            ref = m.final_config(label, ds, 0)
            for s in (5, 19):
                c = m.final_config(label, ds, s)
                assert c["seed"] == s and {**c, "seed": 0} == ref


def test_lrs_are_the_committed_selections(m):
    want = {"tcn_C128": 3e-4, "matched_C32": 1e-4, "masked2_C128_k50": 3e-4, "masked3_C128_k50": 3e-4,
            "masked4_C128_k50": 3e-4, m.AMINUS: 1e-3}  # fmt: skip
    for label, lr in want.items():
        assert m.final_config(label, "ETTh2", 7)["train"]["lr"] == lr


def test_plan(m):
    runs = m.plan()
    assert len(runs) == 185 and len({d for *_, d in runs}) == 185
    head = m.plan(["headline"])
    assert len(head) == 150 and all(5 <= s <= 19 for _, _, s, _ in head)
    seeds = [s for _, _, s, _ in head]
    assert seeds == sorted(seeds)  # seed by seed, so a stopped queue leaves complete seeds
    assert head[:10] == [(lab, ds, 5, m.ROOT / f"{lab}_{ds}_seed5") for lab in m.HEADLINE for ds in m.DATASETS]
    am = m.plan(["aminus"])
    assert len(am) == 35
    assert {(ds, s) for _, ds, s, _ in am} == {("ETTh2", s) for s in range(20)} | {("ETTh1", s) for s in range(5, 20)}
    assert all(d.parent == m.ROOT for *_, d in runs)
    assert m.plan(seeds=[5]) == [r for r in runs if r[2] == 5]


# ---------------------------------------------------------------- alpha modes of the extra finals


@pytest.fixture(scope="module")
def am_script():
    spec = importlib.util.spec_from_file_location("_run_alpha_modes", SCRIPT.parent / "run_alpha_modes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_alpha_mode_plan(m, am_script, tmp_path):
    """scripts/run_alpha_modes.py --phase8: every D35 headline final (seeds 5-19), in the training order, and
    no D37 aminus final (PLAN Phase 8, item 2 notes)."""
    finals = am_script.phase8_finals()
    assert finals == m.plan(["headline"]) and len(finals) == 150
    assert {lab for lab, *_ in finals} == set(m.HEADLINE) and m.AMINUS not in {lab for lab, *_ in finals}
    assert {s for _, _, s, _ in finals} == set(range(5, 20)) and all(d.parent == m.ROOT for *_, d in finals)
    only = am_script.phase8_finals(["masked4_C128_k50"])
    assert len(only) == 30 and only == [f for f in finals if f[0] == "masked4_C128_k50"]
    assert am_script.phase8_status(tmp_path / "missing") == "NO PARENT"


@pytest.mark.parametrize("argv", [["--phases", "4"], ["--only", "masked4_C128_k50_aminus"],
                                  ["--only", "tcn_C64"]])  # fmt: skip
def test_alpha_mode_phase8_argument_errors(argv):
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(SCRIPT.parent / "run_alpha_modes.py"), "--phase8", "--list", *argv],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 2 and "--phase8" in r.stderr, r.stderr


@pytest.mark.parametrize("label", ["tcn_C128", "matched_C32", "masked2_C128_k50", "masked3_C128_k50",
                                   "masked4_C128_k50"])
@pytest.mark.parametrize("ds", ["ETTh1", "ETTh2"])
def test_alpha_mode_config_equals_cap100_apart_from_the_parent(m, am_script, monkeypatch, label, ds):
    """The extra finals' alpha-mode config is the committed cap-100 alpha-mode record's config with only the
    parent changed."""
    committed = load_record(m.tcn_sweep.root(label) / f"{label}_{ds}_seed0" / "derived" / "alpha_modes")["config"]
    fake = {"run_dir": f"runs/phase8/seeds/{label}_{ds}_seed7", "checkpoint_sha256": "0" * 64}
    monkeypatch.setattr(am_script, "parent_reference", lambda d: fake)
    got = am_script.config_for(Path(fake["run_dir"]))
    assert got["parent"] == fake and {**got, "parent": committed["parent"]} == committed
