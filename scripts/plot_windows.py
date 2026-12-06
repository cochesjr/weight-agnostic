"""Phase 1: plot sample windows over the raw series.

    python scripts/plot_windows.py [--seed 0]

For each dataset and split, one random window: the raw series around it (gray)
with the window's input (blue) and target (orange) drawn from the *windowed,
normalized, then de-normalized* arrays. Agreement with the raw series is a visual
check of the pipeline; the dashed line marks the split border.
Writes results/phase1/sample_windows.png.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.data.ett import DATASETS, VARIABLES
from weight_agnostic.data.splits import SPLITS
from weight_agnostic.data.windows import gather, make_windows
from weight_agnostic.paths import RESULTS_DIR

L, H, CONTEXT = 96, 24, 120
INPUT, TARGET = "#2a78d6", "#eb6834"  # reference palette slots 1-2
RAW, BORDER, MUTED = "#b5b4ae", "#52514e", "#52514e"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    bundle = load_bundle()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})  # fmt: skip
    fig, axes = plt.subplots(len(SPLITS), len(DATASETS), figsize=(11, 7.5), constrained_layout=True)
    for c, d in enumerate(DATASETS):
        s, norm = bundle[d], bundle.norms[d]
        for r, split in enumerate(SPLITS):
            ax = axes[r, c]
            idx = make_windows(d, split, L, H)
            xr, yr = gather(s.values, idx)
            n = int(rng.integers(len(idx)))
            t, j = int(idx.start[n]), int(idx.var[n])
            vsel = idx.var[n : n + 1]
            x_back = norm.from_z(norm.to_z(xr[n : n + 1], vsel), vsel)[0]
            y_back = norm.from_z(norm.to_z(yr[n : n + 1], vsel), vsel)[0]
            lo, hi = max(0, t - CONTEXT), min(s.n_rows, t + L + H + CONTEXT // 2)
            hours = np.arange(lo, hi)
            ax.plot(hours, s.values[lo:hi, j], color=RAW, lw=2, label="raw series")
            ax.plot(np.arange(t, t + L), x_back, color=INPUT, lw=2, label=f"input (L={L})")
            ax.plot(np.arange(t + L, t + L + H), y_back, color=TARGET, lw=2, label=f"target (H={H})")
            border = SPLITS[split].start
            if lo < border < hi:
                ax.axvline(border, color=BORDER, lw=1, ls="--")
                ax.annotate(f"{split} starts", (border, 1), xycoords=("data", "axes fraction"),
                            xytext=(3, -3), textcoords="offset points", va="top", color=MUTED, fontsize=8)  # fmt: skip
            ax.set_title(f"{d} {split}: {VARIABLES[j]}, input starts {s.timestamps[t]:%Y-%m-%d %H:%M}",
                         loc="left", fontsize=9)  # fmt: skip
            ax.set_xlabel("row (hours since 2016-07-01 00:00)")
            ax.set_ylabel("raw value")
            ax.grid(axis="y", color="#e6e5e0", lw=0.8)
            ax.set_axisbelow(True)
    axes[0, 0].legend(loc="upper left", frameon=False, ncols=3, fontsize=8, bbox_to_anchor=(0, 1.0))
    fig.suptitle("Sample windows (de-normalized) over the raw series", x=0.01, ha="left")
    out = RESULTS_DIR / "phase1"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "sample_windows.png", dpi=150)
    print(f"wrote {out / 'sample_windows.png'}")


if __name__ == "__main__":
    main()
