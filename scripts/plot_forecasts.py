"""Phase 3 figures: forecast vs ground truth for every model on held-out (test) windows.

    python scripts/plot_forecasts.py

For each model, the seed-0 run trained on ETTh1 is plotted on fixed test windows of
ETTh1 (in-distribution) and ETTh2 (cross-station), in raw units: the 96-step input and
the 24-step target as one actual series, and the model's forecast. Windows are fixed in
advance (a variable and a position in the test split), not chosen by error. Reads the
predictions saved next to each run record (git-ignored), so it needs the runs on disk.
Writes results/phase3/forecasts_<label>.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from weight_agnostic.data.bundle import load_bundle  # noqa: E402
from weight_agnostic.data.ett import VARIABLES  # noqa: E402
from weight_agnostic.paths import RESULTS_DIR, RUNS_DIR  # noqa: E402
from weight_agnostic.provenance import load_record  # noqa: E402
from weight_agnostic.report import PHASE3_ORDER  # noqa: E402

H = 24
SOURCE = "ETTh1"
# (variable, fraction of the way through the test split): fixed before looking at any forecast.
WINDOWS = (("OT", 0.25), ("HUFL", 0.5), ("LULL", 0.75))
INK, INK_MUTED, GRID, SURFACE, FORECAST = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6"


def run_dir(label: str):
    if label in ("persistence", "seasonal_naive"):
        return RUNS_DIR / "phase3" / f"{label}_{SOURCE}"
    return RUNS_DIR / "phase3" / f"{label}_{SOURCE}_seed0"


def pick(pred: np.lib.npyio.NpzFile, variable: str, frac: float) -> int:
    """Row of the window of ``variable`` whose start is ``frac`` of the way through the split."""
    rows = np.flatnonzero(pred["var"] == VARIABLES.index(variable))
    return int(rows[int(round(frac * (len(rows) - 1)))])


def plot(label: str, bundle) -> None:
    d = run_dir(label)
    rec = load_record(d)
    fig, axes = plt.subplots(2, len(WINDOWS), figsize=(12, 5.6), facecolor=SURFACE, layout="constrained")
    for i, ds in enumerate(("ETTh1", "ETTh2")):
        ev = rec["evaluations"][f"{ds}_test_H{H}_from-{SOURCE}_alpha1"]
        pred = np.load(d / ev["predictions_file"])
        values = bundle[ds].values
        for j, (variable, frac) in enumerate(WINDOWS):
            ax = axes[i, j]
            k = pick(pred, variable, frac)
            start, var = int(pred["start"][k]), int(pred["var"][k])
            L = rec["config"]["L"]
            actual = values[start : start + L + H, var]
            np.testing.assert_allclose(actual[L:], pred["target_raw"][k], rtol=0, atol=0)
            t = np.arange(-L, H)
            ax.set_facecolor(SURFACE)
            ax.plot(t, actual, color=INK_MUTED, lw=1.5, solid_capstyle="round", label="actual")
            ax.plot(np.arange(H), pred["pred_raw"][k], color=FORECAST, lw=2, solid_capstyle="round",
                    solid_joinstyle="round", label="forecast")  # fmt: skip
            ax.axvline(-0.5, color=GRID, lw=1)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=INK_MUTED, labelsize=8)
            ts = bundle[ds].timestamps[start + L]
            ax.set_title(f"{ds} test · {variable} · forecast from {ts:%Y-%m-%d %H:%M}", fontsize=9, color=INK,
                         loc="left")  # fmt: skip
            if j == 0:
                ax.set_ylabel("raw units", fontsize=8, color=INK_MUTED)
            if i == 1:
                ax.set_xlabel("hours relative to forecast start", fontsize=8, color=INK_MUTED)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", frameon=False, fontsize=9, ncols=2, labelcolor=INK)
    seed = "" if rec["seed"] is None else f", seed {rec['seed']}"
    fig.suptitle(f"{label}: trained on {SOURCE}{seed}; ETTh2 row is cross-station", fontsize=11, color=INK,
                 x=0.01, ha="left")  # fmt: skip
    out = RESULTS_DIR / "phase3" / f"forecasts_{label}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    bundle = load_bundle()
    for label in PHASE3_ORDER:
        if (run_dir(label) / "record.json").exists():
            plot(label, bundle)
        else:
            raise SystemExit(f"missing {run_dir(label)}; run scripts/run_sweep.py first")


if __name__ == "__main__":
    main()
