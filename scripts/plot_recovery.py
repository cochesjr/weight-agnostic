"""Phase 6 figures: recovery curves (PLAN D26, D27).

    python scripts/plot_recovery.py

Target-test MSE against the number of adaptation windows N_a in {0, 50, 200, 1000} (D8), one figure per
setting (main ETTh1->ETTh2, reverse ETTh2->ETTh1), one panel per source model, one line per option (D26).
Points are seed means over seeds 0-4; bars span the seeds' min and max. N_a = 0 is the source final itself.
Only complete (setting, model, option) combinations are drawn (``report.Phase6Data``), so the figures change
only when one completes. Reads only run records, so it regenerates identically.
Writes results/phase6/recovery_<setting>.png; skipped while a setting has no complete combination.

    python scripts/plot_recovery.py --recovery2

The same figures for D34's recovery2 runs (PLAN Phase 8; ``report.Recovery2Data``): N_a in {0, 50, 200, 1000,
5000}, seeds 0-4, every (setting, model, option) complete at seeds 0-4. Writes results/phase8/recovery2_<setting>.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from weight_agnostic import adapt as ad  # noqa: E402
from weight_agnostic.paths import RESULTS_DIR, RUNS_DIR, cap_root  # noqa: E402
from weight_agnostic.report import (  # noqa: E402
    OPTION_NAMES,
    RECOVERY2_N_A,
    RECOVERY_N_A,
    Phase6Data,
    Recovery2Data,
    recovery_model_name,
)

INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# Categorical slots 1-5 in fixed order, one per option (the palette of scripts/plot_alpha_curves.py).
COLORS = dict(zip(ad.OPTIONS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))
MARKERS = dict(zip(ad.OPTIONS, ("o", "s", "^", "D", "v")))  # secondary encoding: never color alone


def plot(d: Phase6Data | Recovery2Data, setting: str, out: Path, n_as=RECOVERY_N_A,
         title: str = "Recovery curves") -> bool:  # fmt: skip
    """Draw one setting's recovery curves into ``out``; False (nothing written) if nothing is complete. ``d`` is
    ``Phase6Data`` (D27, ``n_as`` = ``RECOVERY_N_A``) or ``Recovery2Data`` (D34, ``RECOVERY2_N_A``): values at
    seeds 0-4."""
    labels = [x for x in d.labels if any(d.is_complete(setting, x, o) for o in ad.OPTIONS)]
    if not labels:
        return False
    src = d.source_of[setting]
    xs = np.arange(len(n_as))
    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels) + 0.6, 3.8), facecolor=SURFACE,
                             squeeze=False)  # fmt: skip
    for ax, label in zip(axes[0], labels):
        ax.set_facecolor(SURFACE)
        for i, o in enumerate(ad.OPTIONS):
            if not d.is_complete(setting, label, o):
                continue
            vals = [d.values(setting, label, o, n) for n in n_as]
            y = np.array([np.mean(v) for v in vals])
            lo = y - np.array([min(v) for v in vals])
            hi = np.array([max(v) for v in vals]) - y
            off = (i - 2) * 0.06  # small horizontal offsets keep overlapping bars readable
            ax.errorbar(xs + off, y, yerr=[lo, hi], color=COLORS[o], marker=MARKERS[o], ms=4, lw=2, capsize=2,
                        elinewidth=1, label=OPTION_NAMES[o], zorder=2 + i)  # fmt: skip
        ax.set_xticks(xs, [str(n) for n in n_as])
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.set_title(recovery_model_name(label), fontsize=9, color=INK, loc="left")
        ax.set_xlabel("N_a (adaptation windows)", fontsize=8, color=INK_MUTED)
    axes[0][0].set_ylabel(f"{ad.target_of(src)} test MSE, mean over seeds 0-4", fontsize=8, color=INK_MUTED)
    handles, names = {}, []
    for ax in axes[0]:
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in handles:
                handles[n] = h
    order = [OPTION_NAMES[o] for o in ad.OPTIONS if OPTION_NAMES[o] in handles]
    fig.legend([handles[n] for n in order], order, loc="lower center", frameon=False, fontsize=9, ncols=len(order),
               labelcolor=INK)  # fmt: skip
    fig.suptitle(f"{title}, {setting} setting: trained on {src}, adapted to {ad.target_of(src)} "
                 "(bars: min-max over seeds)", fontsize=11, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return True


def figure_path(setting: str, root: Path = RESULTS_DIR) -> Path:
    return root / "phase6" / f"recovery_{setting}.png"


def figure_path2(setting: str, root: Path = RESULTS_DIR) -> Path:
    return root / "phase8" / f"recovery2_{setting}.png"


RECOVERY2_TITLE = "Recovery curves v2 (D34)"


def plot2(d: Recovery2Data, setting: str, out: Path) -> bool:
    """D34's recovery2 curves (seeds 0-4)."""
    if d.family != "revin":
        raise ValueError("the recovery2 figures are D34's (RevIN finals)")
    return plot(d, setting, out, RECOVERY2_N_A, RECOVERY2_TITLE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recovery2", action="store_true", help="D34's recovery2 figures (results/phase8/)")
    args = ap.parse_args()
    if args.recovery2:
        d, draw, path = Recovery2Data(RUNS_DIR), plot2, figure_path2
    else:
        d, draw, path = Phase6Data(cap_root(RUNS_DIR)), plot, figure_path
    for setting in d.settings:
        out = path(setting)
        if draw(d, setting, out):
            print(f"wrote {out}")
        else:
            print(f"skipping {out}: no complete recovery combination in the {setting} setting")


if __name__ == "__main__":
    main()
