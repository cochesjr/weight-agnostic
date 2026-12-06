"""Phase 7 sweep report builders on synthetic run records: the Mackey-Glass report (D29) and the RevIN-off
comparison (D30). Both sweeps may still be running when the tables are built, so these check partial data
(pending configurations, stale alpha-mode records) as well as complete data, and that tables and the figure
regenerate identically. Independent of the official sweeps' progress."""

import importlib.util
import json

import pytest

from weight_agnostic.data import mackey_glass as mg
from weight_agnostic.data.ett import VARIABLES
from weight_agnostic.paths import REPO_ROOT
from weight_agnostic.report import (
    FINAL_SEEDS,
    MG_CSV_FIELDS,
    MGData,
    Phase3Records,
    RevinOffData,
    bare_network_check,
    committed_sweep_labels,
    eval_key,
    mg_markdown,
    mg_plan,
    mg_rows,
    revin_off_markdown,
    revin_off_plan,
    revin_off_rows,
    rows_to_csv,
    sweep_rows_to_csv,
)
from weight_agnostic.runner import repo_relative

GIT = {"commit": "abc1234def", "dirty": False}
ROLES_ETT = ("source_val", "source_test", "target_test")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _metrics(mse, variables=VARIABLES):
    leaf = lambda x: {"mse": x, "mae": x / 2, "n_windows": 100}  # noqa: E731
    return {"all": leaf(mse), "nonflat": {**leaf(mse), "n_excluded": 0}, "OT": leaf(mse) if "OT" in variables else None,
            "per_variable": {v: leaf(mse) for v in variables}, "nonflat_per_variable": {v: leaf(mse) for v in variables}}


def _write(path, obj):
    path.mkdir(parents=True, exist_ok=True)
    (path / "record.json").write_text(json.dumps(obj), encoding="utf-8")


def _final(root, label, experiment, train, seed, evals, variables, model=None, revin=True):
    run = root / f"{label}_{train}_seed{seed}"
    cfg = {"experiment": experiment, "label": label, "model": "tcn", "train_dataset": train, "H": 24, "L": 96,
           "model_kwargs": {"width": 128}, "revin": revin}  # fmt: skip
    evs = {eval_key(train, ds, split, 24): {"dataset": ds, "split": split, "L": 96, "H": 24, "source": train,
                                            "alpha": 1.0, "metrics": _metrics(v, variables)}
           for (ds, split), v in evals.items()}  # fmt: skip
    _write(run, {"status": "completed", "config": cfg, "seed": seed, "git": GIT, "evaluations": evs,
                 "checkpoint": {"sha256": f"sha-{label}-{train}-{seed}"},
                 "model": model or {"class": "RevIN", "affine": False, "inner": {"class": "TCN"}, "n_params": 459392}})  # fmt: skip
    return run


def _alpha_modes(run, roles: dict, variables, scale: float = 1.0):
    """A current alpha-mode record: nominal MSE = roles[role]; alpha* = 1 (mode b equals nominal); (e) 1.01x;
    (c) 1.2x and (d) 1.8x the nominal; the curve over the alpha set is nominal * {0.5: 1.3, 1: 1, 1.5: 1.1, 2: 1.2}."""
    rec = json.loads((run / "record.json").read_text(encoding="utf-8"))
    out = {"roles": {}, "alpha_star": 1.0}
    evs = {}
    for role, (ds, split, v) in roles.items():
        curve = {f"{a:g}": {"mse": v * f, "mae": v} for a, f in ((0.5, 1.3), (1.0, 1.0), (1.5, 1.1), (2.0, 1.2 * scale))}
        entry = {"dataset": ds, "split": split, "curve": curve}
        if role != "source_val":
            entry.update({k: {"mean": _metrics(v * f, variables), "worst": {"metrics": _metrics(v * f * 1.1, variables)}}
                          for k, f in (("a", 1.05), ("c", 1.2), ("d", 1.8))})  # fmt: skip
        out["roles"][role] = entry
        for mode, f in (("nominal", 1.0), ("b", 1.0), ("e", 1.01)):
            evs[f"{role}_{mode}"] = {"mode": mode, "role": role, "metrics": _metrics(v * f, variables)}
    _write(run / "derived" / "alpha_modes", {"status": "completed", "git": GIT, "evaluations": evs, "alpha_modes": out,
           "config": {"parent": {"run_dir": repo_relative(run), "checkpoint_sha256": rec["checkpoint"]["sha256"]}}})  # fmt: skip


# ---------------------------------------------------------------- Mackey-Glass

PERS = {"MG17": 1.98, "MG20": 1.67, "MG26": 1.28, "MG30": 1.04}
GAP = {"MG20": 1.1, "MG26": 1.3, "MG30": 1.5}  # tau = 17-trained over tau'-trained, per seed


def own_mse(label, ds, seed):
    return 0.05 + 0.001 * seed + 0.0001 * len(label) + 0.01 * mg.DATASETS.index(ds)


def fake_mg(root, drop=(), no_modes=()):
    for name in mg.DATASETS:
        evals = {eval_key(name, ds, split, 24): {"dataset": ds, "split": split,
                                                 "metrics": _metrics((PERS[ds] - (0.001 if split == "val" else 0))
                                                                     * (1.0 if name == ds else 1.02), ("x",))}
                 for ds in mg.DATASETS for split in ("val", "test")}  # fmt: skip
        _write(root / f"persistence_{name}", {"status": "completed", "config": {"experiment": "mackey_glass",
               "model": "persistence", "train_dataset": name, "H": 24}, "seed": None, "git": GIT, "evaluations": evals})  # fmt: skip
    for label, (datasets, seeds, modes) in mg_plan().items():
        (root / "select" / label).mkdir(parents=True, exist_ok=True)
        (root / "select" / label / "selection.json").write_text(json.dumps({"chosen_lr": 1e-3}), encoding="utf-8")
        for train in datasets:
            for s in seeds:
                if (label, train, s) in drop:
                    continue
                o = own_mse(label, train, s)
                evals = {(ds, sp): 0.5 for ds in mg.DATASETS for sp in ("val", "test")}
                evals[(train, "test")] = o
                if train == mg.SOURCE:
                    evals.update({(t, "test"): GAP[t] * own_mse(label, t, s) for t in mg.TARGETS})
                run = _final(root, label, "mackey_glass", train, s, evals, ("x",))
                if modes and (label, train, s) not in no_modes:
                    roles = {"source_val": (train, "val", 0.5), "source_test": (train, "test", o)}
                    if train == mg.SOURCE:
                        roles.update({f"target_test_{t}": (t, "test", evals[(t, "test")]) for t in mg.TARGETS})
                    _alpha_modes(run, roles, ("x",))
    return root


@pytest.fixture(scope="module")
def mg_full(tmp_path_factory):
    return fake_mg(tmp_path_factory.mktemp("mg"))


def test_mg_plan_matches_the_sweep_script():
    sweep = _script("run_mg_sweep")
    runs = sweep.plan()
    finals = {d for k, _, d in runs if k == "final"}
    modes = {d for k, _, d in runs if k == "alpha_modes"}
    plan = mg_plan()
    assert finals == {sweep.ROOT / f"{x}_{ds}_seed{s}" for x, (dss, ss, _) in plan.items() for ds in dss for s in ss}
    assert modes == {sweep.ROOT / f"{x}_{ds}_seed{s}" / "derived" / "alpha_modes"
                     for x, (dss, ss, m) in plan.items() if m for ds in dss for s in ss}  # fmt: skip


def test_mg_report_complete(mg_full, tmp_path):
    d = MGData(mg_full)
    assert d.complete == list(mg_plan()) and not d.pending and not d.stale
    g = d.gap("masked4_C128_k50", "MG26")
    assert g["ratio"] == pytest.approx(1.3 * 0.25 / 0.25, rel=1e-2) and g["n_pairs"] == 25
    assert d.gap("esn", "MG30")["n_pairs"] == 9
    md = mg_markdown(d)
    assert md == mg_markdown(MGData(mg_full))
    assert "| masked4_C128_k50 | 0.5 / 0.5 / 0.5 / 0.5 / 0.5 | 0.5 | yes |" in md
    # persistence: the tau = 17-normalized run's MSE (1.02x in this fake) over the tau'-normalized run's
    assert "| MG26 | 1.3056 | 1.0200 |" in md
    assert md.count("| complete |") == 6 and "\r" not in md
    assert "## α modes (D23), TCN family" in md and "## Brittleness read-outs" in md
    assert committed_sweep_labels(md) == list(mg_plan())
    csv = sweep_rows_to_csv(mg_rows(d), MG_CSV_FIELDS)
    n_finals = sum(len(dss) * len(ss) for dss, ss, _ in mg_plan().values())
    assert len(csv.strip().splitlines()) == 1 + 8 * (n_finals + 4)  # 8 evaluations per final and per persistence run
    # the alpha-mode gap at alpha = 1 equals D17 (the nominal mode equals the final's own evaluation here)
    assert d.mode_gap("tcn_C128", "nominal", mg.SOURCE, "MG20", "target_test_MG20")["ratio"] == \
        pytest.approx(d.gap("tcn_C128", "MG20")["ratio"])


def test_mg_report_partial(tmp_path):
    root = fake_mg(tmp_path, drop={("masked4_C128_k50", "MG30", 2)}, no_modes={("tcn_C128", "MG17", 0)})
    d = MGData(root)
    assert d.pending == ["tcn_C128", "masked4_C128_k50"]
    md = mg_markdown(d)
    assert "| masked4_C128_k50 | not complete |" in md and "| tcn_C128 | not complete |" in md
    assert "masked4_C128_k50: selection done, finals 19/20, alpha modes 19/20 (not reported)" in d.progress_lines()
    assert "tcn_C128: selection done, finals 20/20, alpha modes 19/20 (not reported)" in d.progress_lines()
    # restricting to a committed set reproduces a table, and refuses a configuration that is not complete
    full = [x for x in mg_plan() if x not in d.pending]
    assert mg_markdown(MGData(root, only=full)) == md
    with pytest.raises(ValueError, match="not complete"):
        MGData(root, only=["tcn_C128"])
    assert "| dlinear | complete |" not in mg_markdown(MGData(root, only=["esn"]))
    assert "| tcn_C128 | — | — | pending |" in md  # the persistence gate
    assert "masked4_C128_k50 | MG17 test" not in md and committed_sweep_labels(md) == [x for x in mg_plan() if x not in d.pending]


def test_mg_stale_alpha_modes_are_pending(tmp_path):
    root = fake_mg(tmp_path)
    p = root / "masked2_C128_k50_MG20_seed1" / "record.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["checkpoint"]["sha256"] = "retrained"
    p.write_text(json.dumps(r), encoding="utf-8")
    d = MGData(root)
    assert "masked2_C128_k50" in d.pending and d.stale == ["masked2_C128_k50_MG20_seed1/derived/alpha_modes"]


def test_mg_nothing_complete(tmp_path):
    root = fake_mg(tmp_path, drop={(x, "MG17", 0) for x in mg_plan()})
    d = MGData(root)
    assert not d.complete and "(no complete configuration yet)" in mg_markdown(d)
    assert not _script("plot_mg_gaps").plot(d, tmp_path / "x.png")


def test_mg_figure_regenerates_identically(mg_full, tmp_path):
    mod = _script("plot_mg_gaps")
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    assert mod.plot(MGData(mg_full), a) and mod.plot(MGData(mg_full), b)
    assert a.read_bytes() == b.read_bytes() and a.stat().st_size > 10_000


# ---------------------------------------------------------------- RevIN off

BARE = {"tcn_C128_norevin": {"class": "TCN", "n_params": 459392, "width": 128, "bias": False},
        "masked2_C128_k50_norevin": {"class": "MaskedTCN", "n_params": 459392, "k": 0.5},
        "masked3_C128_k50_norevin": {"class": "MaskedTCN", "n_params": 459392, "k": 0.5},
        "masked4_C128_k50_norevin": {"class": "MaskedTCN", "n_params": 459392, "k": 0.5}}  # fmt: skip


def ett_mse(label, train, ds, seed, off):
    """Cross-dataset MSE is 1.2x the target-trained one with RevIN and 1.3x without, so the gaps are 1.2 and 1.3."""
    base = {"ETTh1": 0.32, "ETTh2": 0.18}[ds] * (1.5 if off else 1.0) + 0.001 * seed
    return base * ((1.3 if off else 1.2) if train != ds else 1.0)


def fake_revin_off(root, drop=(), wrapped=()):
    for label, (datasets, seeds, _) in revin_off_plan().items():
        (root / "select" / label).mkdir(parents=True, exist_ok=True)
        (root / "select" / label / "selection.json").write_text(json.dumps({"chosen_lr": 3e-4}), encoding="utf-8")
        for train in datasets:
            for s in seeds:
                if (label, train, s) in drop:
                    continue
                evals = {(ds, sp): ett_mse(label, train, ds, s, True) for ds in datasets for sp in ("val", "test")}
                model = {"class": "RevIN", "affine": False, "inner": BARE[label], "n_params": 459392} \
                    if (label, train, s) in wrapped else BARE[label]
                run = _final(root, label, "revin_off", train, s, evals, VARIABLES, model=model, revin=False)
                tgt = "ETTh2" if train == "ETTh1" else "ETTh1"
                _alpha_modes(run, {"source_val": (train, "val", evals[(train, "val")]),
                                   "source_test": (train, "test", evals[(train, "test")]),
                                   "target_test": (tgt, "test", evals[(tgt, "test")])}, VARIABLES)  # fmt: skip
    return root


class FakeOn:
    """The RevIN-on side (Phase5Data's ``p``, ``complete``, ``selections``)."""

    def __init__(self):
        recs = [{"config": {"experiment": "x", "H": 24, "model": "tcn", "label": x.removesuffix("_norevin"),
                            "train_dataset": train},
                 "seed": s, "evaluations": {eval_key(train, ds, "test", 24): {"metrics": _metrics(ett_mse(x, train, ds, s, False))}
                                            for ds in ("ETTh1", "ETTh2")}}
                for x in BARE for train in ("ETTh1", "ETTh2") for s in FINAL_SEEDS]  # fmt: skip
        self.p = Phase3Records(recs, ("x",))
        self.complete = [x.removesuffix("_norevin") for x in BARE]
        self.selections = {x: {"chosen_lr": 1e-3} for x in self.complete}


def test_revin_off_plan_matches_the_sweep_script():
    sweep = _script("run_revin_off")
    finals = {d for k, _, d in sweep.plan() if k == "final"}
    assert finals == {sweep.ROOT / f"{x}_{ds}_seed{s}" for x, (dss, ss, _) in revin_off_plan().items()
                      for ds in dss for s in ss}  # fmt: skip


def test_revin_off_report(tmp_path):
    d = RevinOffData(fake_revin_off(tmp_path))
    assert d.complete == list(revin_off_plan())
    md = revin_off_markdown(d, FakeOn())
    assert md == revin_off_markdown(RevinOffData(tmp_path), FakeOn())
    assert "| tcn_C128_norevin | 10 | TCN | 459,392 (459,392) | yes |" in md
    assert "| masked4_C128_k50_norevin | 10 | MaskedTCN | 459,392 (459,392) | yes |" in md
    row = next(x for x in md.splitlines() if x.startswith("| masked4_C128_k50 | ETTh1→ETTh2 | "))
    assert row.split(" | ")[2].startswith("1.200 [") and row.split(" | ")[3].startswith("1.300 [")  # on, off
    assert row.endswith("| 1.083 |")
    assert "| masked4_C128_k50 | 0.001 | 0.0003 |" in md  # D15 lr with RevIN, without
    csv = rows_to_csv(revin_off_rows(d))
    assert len(csv.strip().splitlines()) == 1 + 40 * 4 * (2 + 2 * len(VARIABLES))


def test_revin_off_wrapped_model_fails_the_gate_and_partial_is_pending(tmp_path):
    root = fake_revin_off(tmp_path, drop={("masked3_C128_k50_norevin", "ETTh2", 4)},
                          wrapped={("tcn_C128_norevin", "ETTh1", 2)})  # fmt: skip
    d = RevinOffData(root)
    assert d.pending == ["masked3_C128_k50_norevin"]
    md = revin_off_markdown(d, FakeOn())
    assert "| tcn_C128_norevin | 10 | RevIN, TCN |" in md and "| **no** |" in md
    assert "| masked3_C128_k50_norevin | — | — | — | pending |" in md
    assert committed_sweep_labels(md) == [x for x in revin_off_plan() if x != "masked3_C128_k50_norevin"]
    rec = json.loads((root / "tcn_C128_norevin_ETTh1_seed2" / "record.json").read_text(encoding="utf-8"))
    c = bare_network_check(rec)
    assert not c["ok"] and not c["class"] and not c["no_wrapper"] and c["revin_off"]
