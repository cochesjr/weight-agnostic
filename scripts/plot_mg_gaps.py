"""Phase 7 figure: Mackey-Glass shift gap vs tau' (PLAN D29).

    python scripts/plot_mg_gaps.py

The D17 shift gap of each tau = 17-trained model on tau' in {20, 26, 30}: points are the ratio of seed means
(log scale), bars span the min and max over seed pairs. Persistence, the untrained reference, is the dashed line (its gap is
1 up to rounding). Only complete configurations are drawn (``report.MGData``), so the figure changes only when
one completes. Reads only run records, so it regenerates identically. The numbers are in
results/phase7/mackey_glass_models.md (the table view). Writes results/phase7/mackey_glass_gaps.png; skipped while
no configuration is complete.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from weight_agnostic.data import mackey_glass as mg  # noqa: E402
from weight_agnostic.paths import RESULTS_DIR, RUNS_DIR  # noqa: E402
from weight_agnostic.report import MGData  # noqa: E402

INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# Categorical slots 1-6 in fixed order, one per model (validated adjacent-pair with scripts/validate_palette.js
# in the dataviz skill, light mode). Three slots sit below 3:1 on the surface, so identity also rides on the
# marker shape and the legend, and the markdown table is the table view.
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
MARKERS = ("o", "s", "^", "D", "v", "P")
NAMES = {"tcn_C128": "dense TCN C=128", "masked2_C128_k50": "(2) random mask", "masked3_C128_k50": "(3) fixed-α mask",
         "masked4_C128_k50": "(4) weight-agnostic mask", "dlinear": "DLinear", "esn": "ESN"}  # fmt: skip
ROOT = RUNS_DIR / "phase7" / "mackey_glass"
OUT = RESULTS_DIR / "phase7" / "mackey_glass_gaps.png"


def plot(d: MGData, out: Path = OUT) -> bool:
    """Draw the figure into ``out``; False (nothing written) if no configuration is complete."""
    labels = [x for x in d.plan if x in d.complete]
    if not labels:
        return False
    taus = [int(t[2:]) for t in mg.TARGETS]
    xs = np.arange(len(taus))
    fig, ax = plt.subplots(figsize=(8.4, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    pers = [d.persistence_mse(t, "test") / d.persistence_mse(t, "test", t) for t in mg.TARGETS
            if d.persistence_mse(t, "test") is not None and d.persistence_mse(t, "test", t) is not None]  # fmt: skip
    if len(pers) == len(taus):
        ax.plot(xs, pers, color=INK_MUTED, lw=1.2, ls="--", label="persistence (reference)", zorder=1)
    for i, x in enumerate(d.plan):  # fixed slot per model, never re-assigned when one is still pending
        if x not in d.complete:
            continue
        g = [d.gap(x, t) for t in mg.TARGETS]
        y = np.array([v["ratio"] for v in g])
        err = [y - np.array([v["pair_min"] for v in g]), np.array([v["pair_max"] for v in g]) - y]
        off = (i - (len(d.plan) - 1) / 2) * 0.05  # small offsets keep overlapping bars readable
        ax.errorbar(xs + off, y, yerr=err, color=COLORS[i], marker=MARKERS[i], ms=6, lw=2, capsize=2, elinewidth=1,
                    label=NAMES.get(x, x), zorder=2 + i)  # fmt: skip
    ax.set_yscale("log")  # gaps are ratios, and Mackey-Glass gaps span 1 to the thousands
    ax.set_xticks(xs, [f"τ′ = {t}" for t in taus])
    ax.grid(True, axis="y", which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.set_ylabel("shift gap, log scale (τ = 17-trained / τ′-trained, τ′ test MSE)", fontsize=8, color=INK_MUTED)
    ax.set_xlabel("target regime (source τ = 17)", fontsize=8, color=INK_MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Mackey–Glass shift gap vs τ′ (bars: min-max over seed pairs)", fontsize=10, color=INK, x=0.01,
                 ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return True


def main() -> None:
    """Draws the configurations the current results/phase7/mackey_glass_models.md reports (all complete ones if it
    does not exist), so the figure always matches the table."""
    from weight_agnostic.report import committed_sweep_labels

    table = RESULTS_DIR / "phase7" / "mackey_glass_models.md"
    only = committed_sweep_labels(table.read_text(encoding="utf-8")) if table.exists() else None
    if plot(MGData(ROOT, only=only)):
        print(f"wrote {OUT}")
    else:
        print(f"skipping {OUT}: no complete Mackey-Glass configuration yet")


if __name__ == "__main__":
    main()
