"""Phase 6 report builders on synthetic run records: the recovery table, recovery shares (D31), the CSV,
the committed-set restriction, and the figures, all regenerating identically."""

import importlib.util
import json

import numpy as np
import pytest

from weight_agnostic import adapt as ad
from weight_agnostic.data.ett import VARIABLES
from weight_agnostic.paths import REPO_ROOT
from weight_agnostic.report import (
    Phase6Data,
    committed_recovery_pairs,
    phase6_markdown,
    phase6_rows,
    recovery_rows_to_csv,
)
from weight_agnostic.runner import repo_relative

MATCHED = "matched_C32"


def _metrics(mse: float) -> dict:
    leaf = lambda x: {"mse": x, "mae": x / 2, "n_windows": 100}  # noqa: E731
    return {"all": leaf(mse), "nonflat": leaf(mse * 1.01), "per_variable": {v: leaf(mse + i / 100)
            for i, v in enumerate(VARIABLES)}}  # fmt: skip


def _write(path, obj):
    path.mkdir(parents=True, exist_ok=True)
    (path / "record.json").write_text(json.dumps(obj), encoding="utf-8")


def mse_of(setting, label, option, n_a, seed):
    """A deterministic synthetic target-test MSE: every option improves with N_a, all weights the most."""
    base = 0.30 + 0.01 * seed + (0.05 if setting == "reverse" else 0) + 0.001 * len(label)
    gain = {"alpha": 0.3, "gain": 0.2, "scores": 0.5, "last": 0.6, "all": 0.9}[option]
    return base - (0.0 if n_a == 0 else gain * 0.05 * np.log10(n_a) / 3)


def fake_runs(root, drop=()):
    match = root / "phase5" / "select" / "matched"
    match.mkdir(parents=True)
    (match / "match.json").write_text(json.dumps({"chosen_label": MATCHED}), encoding="utf-8")
    for setting, train in ad.SETTINGS.items():
        tgt = ad.target_of(train)
        for label in dict.fromkeys(x for x, _ in ad.recovery_pairs(MATCHED)):
            phase = 4 if label.startswith("tcn_") else 5
            for seed in ad.SEEDS:
                pdir = root / f"phase{phase}" / f"{label}_{train}_seed{seed}"
                key = f"{tgt}_test_H24_from-{train}_alpha1"
                _write(pdir, {"status": "completed", "config": {"H": 24, "train_dataset": train, "seed": seed},
                              "checkpoint": {"sha256": f"sha-{label}-{train}-{seed}"},
                              "evaluations": {key: {"metrics": _metrics(mse_of(setting, label, "x", 0, seed)
                                                                        if False else mse_of(setting, label, "alpha", 0, seed))}}})  # fmt: skip
                for option in ad.options_of(label):
                    for n_a in ad.N_A:
                        if (setting, label, option, n_a, seed) in drop:
                            continue
                        dd = pdir / "derived" / ad.run_name(option, n_a)
                        _write(dd, {"status": "completed",
                                    "config": {"parent": {"run_dir": repo_relative(pdir),
                                                          "checkpoint_sha256": f"sha-{label}-{train}-{seed}"}},
                                    "adaptation": {"n_updated": 1 if option in ("alpha", "gain") else 1000,
                                                   "alpha_used": 1.0, "gain_used": 1.0, "best_step": 10,
                                                   "steps_run": 60},
                                    "evaluations": {f"k_{option}_{n_a}": {"metrics": _metrics(
                                        mse_of(setting, label, option, n_a, seed))}}})  # fmt: skip
    return root


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return fake_runs(tmp_path_factory.mktemp("runs6"))


def test_all_combinations_complete(full):
    d = Phase6Data(full)
    assert len(d.complete) == 40 and not d.pending and not d.stale
    assert len(d.runs) == 600


def test_tables_regenerate_identically_and_round_trip(full):
    d = Phase6Data(full)
    md, csv = phase6_markdown(d), recovery_rows_to_csv(phase6_rows(d))
    assert md == phase6_markdown(Phase6Data(full)) and csv == recovery_rows_to_csv(phase6_rows(Phase6Data(full)))
    committed = committed_recovery_pairs(md)
    assert committed == d.complete
    e = Phase6Data(full, pairs_only=committed)
    assert phase6_markdown(e) == md and recovery_rows_to_csv(phase6_rows(e)) == csv
    assert "| (4) C=128, k=0.50 | α only | 1 |" in md
    assert md.count("| complete |") == 40
    # CSV: N_a = 0 rows plus 3 N_a, 5 seeds, (all, nonflat, 7 variables) per combination
    assert len(csv.strip().splitlines()) == 1 + 40 * 4 * 5 * 9


def test_recovery_share_follows_d31(full):
    d = Phase6Data(full)
    s, label, n = "main", "masked4_C128_k50", 200
    m0 = np.mean(d.values(s, label, "alpha", 0))
    mo = np.mean(d.values(s, label, "alpha", n))
    ma = np.mean(d.values(s, label, "all", n))
    sh = d.share(s, label, "alpha", n)
    assert sh["status"] == "ok" and sh["R"] == pytest.approx((m0 - mo) / (m0 - ma), rel=1e-12)
    assert sh["R"] == pytest.approx(0.3 / 0.9, rel=1e-9)
    imp = d.improvements(s, label, "alpha", n)
    assert imp == [a - b for a, b in zip(d.values(s, label, "alpha", 0), d.values(s, label, "alpha", n))]
    # 50 windows: the synthetic all-weights gain (0.9 * 0.05 * log10(50) / 3 = 0.025) exceeds the seed std (0.0079)
    assert d.share(s, label, "alpha", 50)["status"] == "ok"


def test_no_headroom_is_not_reported(tmp_path):
    root = fake_runs(tmp_path)
    # make all-weights at N_a = 50 no better than N_a = 0 for condition (4), main setting
    for seed in ad.SEEDS:
        p = root / "phase5" / f"masked4_C128_k50_ETTh1_seed{seed}" / "derived" / "recovery_all_n50" / "record.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        (k,) = r["evaluations"]
        r["evaluations"][k]["metrics"] = _metrics(mse_of("main", "masked4_C128_k50", "alpha", 0, seed))
        p.write_text(json.dumps(r), encoding="utf-8")
    d = Phase6Data(root)
    assert d.share("main", "masked4_C128_k50", "alpha", 50)["status"] == "no headroom"
    assert "no headroom" in phase6_markdown(d)


def test_incomplete_combination_is_pending_not_reported(tmp_path):
    root = fake_runs(tmp_path, drop={("reverse", "tcn_C128", "gain", 1000, 3)})
    d = Phase6Data(root)
    assert ("reverse", "tcn_C128", "gain") not in d.complete and d.pending == [("reverse", "tcn_C128", "gain")]
    assert "| reverse | tcn_C128 | gain | not complete |" in phase6_markdown(d)
    with pytest.raises(ValueError, match="not complete"):
        Phase6Data(root, pairs_only=[("reverse", "tcn_C128", "gain")])


def test_stale_records_are_ignored(tmp_path):
    root = fake_runs(tmp_path)
    p = root / "phase4" / "tcn_C128_ETTh1_seed0" / "record.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["checkpoint"]["sha256"] = "retrained"
    p.write_text(json.dumps(r), encoding="utf-8")
    d = Phase6Data(root)
    assert not any(c[1] == "tcn_C128" and c[0] == "main" for c in d.complete)
    assert len([x for x in d.stale if x.startswith("tcn_C128_ETTh1_seed0/")]) == 12  # 4 options x 3 N_a


def _plot_module():
    spec = importlib.util.spec_from_file_location("plot_recovery", REPO_ROOT / "scripts" / "plot_recovery.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_figures_regenerate_identically(full, tmp_path):
    mod = _plot_module()
    d = Phase6Data(full)
    for setting in d.settings:
        a, b = tmp_path / f"a_{setting}.png", tmp_path / f"b_{setting}.png"
        assert mod.plot(d, setting, a) and mod.plot(Phase6Data(full), setting, b)
        assert a.read_bytes() == b.read_bytes() and a.stat().st_size > 10_000
    empty = tmp_path / "none"
    (empty / "phase5" / "select" / "matched").mkdir(parents=True)
    (empty / "phase5" / "select" / "matched" / "match.json").write_text(json.dumps({"chosen_label": MATCHED}))
    assert not mod.plot(Phase6Data(empty), "main", tmp_path / "x.png")
