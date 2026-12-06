"""Phase 5 figures: alpha-curves (PLAN D23) of the headline configuration, and shift gap vs width x k.

    python scripts/plot_alpha_curves.py

MSE against the shared-weight scale alpha over G = {0.2, ..., 3.0}, seed mean over seeds 0-4, on source
val, source test, and target test, for one training dataset per figure. Models: dense TCN C = 128, the
capacity-matched dense TCN (if D25 chose one), and conditions (2)-(4) at C = 128, k = 0.5 (D24). The shaded
band is the training range of condition (4), [0.5, 2]. Reads only run records (the alpha-mode derived
runs), so it regenerates identically. Writes <results>/phase5/alpha_curves_<train dataset>.png, where <results>
is results/cap100 (the TCN family at the D14 epoch cap of 100).

The shift-gap figure (<results>/phase5/shift_gaps.png) plots the D17 gap at alpha = 1 of every complete masked
configuration, by width and k, in both settings, with the seed-pair range as a bar and the dense TCN of the
same width as a reference. Configurations still running are absent; rerun as the grid completes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

from weight_agnostic.alpha_modes import ALPHA_GRID  # noqa: E402
from weight_agnostic.paths import RESULTS_DIR, RUNS_DIR, cap_root  # noqa: E402
from weight_agnostic.report import FINAL_SEEDS, HEADLINE_LABELS, Phase5Data  # noqa: E402

_MASKED = re.compile(r"masked(\d)_C(\d+)_k(\d+)$")

INK, INK_MUTED, GRID, SURFACE, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f0efec"
# Categorical slots 1-5 in fixed order (validated: scripts/validate_palette.js in the dataviz skill).
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
MARKERS = ("o", "s", "^", "D", "v")  # secondary encoding: identity is never color alone
NAMES_BY_COND = {2: "(2) random weights", 3: "(3) signed, α=1", 4: "(4) signed, α ∈ {0.5, 1, 1.5, 2}"}
NAMES = {"tcn_C128": "dense C=128", "masked2_C128_k50": "(2) random weights", "masked3_C128_k50": "(3) signed, α=1",
         "masked4_C128_k50": "(4) signed, α ∈ {0.5, 1, 1.5, 2}"}  # fmt: skip


def plot(d: Phase5Data, train: str, labels: list[str]) -> None:
    (tgt,) = [x for x in ("ETTh1", "ETTh2") if x != train]
    roles = (("source_val", f"{train} val (source)"), ("source_test", f"{train} test (source)"),
             ("target_test", f"{tgt} test (target)"))  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE)
    for ax, (role, title) in zip(axes, roles):
        ax.set_facecolor(SURFACE)
        ax.axvspan(0.5, 2.0, color=BAND, lw=0, zorder=0)
        ax.axvline(1.0, color=GRID, lw=1, zorder=1)
        for i, label in enumerate(labels):
            curves = [d.curve(label, train, role, s) for s in FINAL_SEEDS]
            y = [float(np.mean([c[a] for c in curves])) for a in ALPHA_GRID]
            name = NAMES.get(label, f"matched dense C={label.split('C')[-1]}" if label.startswith("matched") else label)
            ax.plot(ALPHA_GRID, y, color=COLORS[i], lw=2, marker=MARKERS[i], ms=4, markevery=5,
                    solid_capstyle="round", solid_joinstyle="round", label=name, zorder=2 + i)  # fmt: skip
        ax.set_yscale("log")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=8, which="both")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("α (shared weight scale)", fontsize=8, color=INK_MUTED)
    axes[0].set_ylabel("MSE, mean over seeds 0-4 (log scale)", fontsize=8, color=INK_MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", frameon=False, fontsize=9, ncols=len(labels), labelcolor=INK)
    fig.suptitle(f"α-curves, trained on {train} (C = 128, k = 0.5; band: α ∈ [0.5, 2]; epoch cap {d.cap})",
                 fontsize=11, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out = cap_root(RESULTS_DIR, d.cap) / "phase5" / f"alpha_curves_{train}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    d = Phase5Data(RUNS_DIR)
    matched = [x for x in d.with_modes if x.startswith("matched_")]
    chosen = [d.match["chosen_label"]] if d.match and d.match.get("chosen_label") else []
    labels = [x for x in ("tcn_C128", *matched, *HEADLINE_LABELS) if x in d.with_modes]
    missing = [x for x in ("tcn_C128", *chosen, *HEADLINE_LABELS) if x not in d.with_modes]
    if missing:
        raise SystemExit(f"alpha-mode records missing for {missing}; run scripts/run_alpha_modes.py first")
    for train in ("ETTh1", "ETTh2"):
        plot(d, train, labels)
    plot_gaps(d)


def plot_gaps(d: Phase5Data) -> None:
    from weight_agnostic.report import MAIN_SHIFT, REVERSE_SHIFT, shift_gap_of

    configs = sorted({(int(m[2]), int(m[3])) for x in d.complete if (m := _MASKED.match(x))})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), facecolor=SURFACE)
    for ax, setting in zip(axes, (MAIN_SHIFT, REVERSE_SHIFT)):
        ax.set_facecolor(SURFACE)
        for j, (c, k) in enumerate(configs):
            dense = shift_gap_of(d.p, f"tcn_C{c}", setting=setting) if f"tcn_C{c}" in d.complete else None
            if dense:
                ax.hlines(dense["ratio"], j - 0.35, j + 0.35, color=INK_MUTED, lw=1.5, zorder=1,
                          label="dense TCN, same width" if j == 0 else None)  # fmt: skip
            for i, cond in enumerate((2, 3, 4)):
                label = f"masked{cond}_C{c}_k{k}"
                if label not in d.complete:
                    continue
                g = shift_gap_of(d.p, label, setting=setting)
                x = j + (i - 1) * 0.2
                ax.vlines(x, g["pair_min"], g["pair_max"], color=COLORS[2 + i], lw=2, zorder=2)
                ax.plot([x], [g["ratio"]], marker=MARKERS[2 + i], ms=10, color=COLORS[2 + i], mec=SURFACE, mew=1.5,
                        ls="none", zorder=3, label=NAMES_BY_COND[cond] if j == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(configs)), [f"C={c}\nk={k / 100:g}" for c, k in configs])
        ax.set_xlim(-0.6, len(configs) - 0.4)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.set_title(f"{setting[0]}→{setting[1]}", fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("shift gap at α = 1 (D17); bar: seed-pair range", fontsize=8, color=INK_MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", frameon=False, fontsize=9, ncols=len(names), labelcolor=INK)
    fig.suptitle(f"Shift gap by width and k (complete masked configurations; epoch cap {d.cap})", fontsize=11,
                 color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out = cap_root(RESULTS_DIR, d.cap) / "phase5" / "shift_gaps.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
