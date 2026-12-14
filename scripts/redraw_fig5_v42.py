#!/usr/bin/env python3
"""Redraw Appendix Figure 5 (`fig5_pareto_alpha_v9.pdf/png`) with crisp >=6.5pt printed fonts
(eliminating the 3.4pt legend text flagged on Page 22) directly from Table app_tab_pareto_alpha."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path("paper/figures")
INK = "#1E293B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.75,
})

ALPHAS = np.array([5, 10, 15, 25, 35], dtype=float)
DATA = {
    "LORD++ (Shared)":  {"fwer": [0.0, 0.0, 2.5, 5.0, 5.0],  "ifdp": [0.7, 0.0, 0.0, 2.8, 6.2],  "wh6": [0.7928, 0.7910, 0.7905, 0.7980, 0.7947], "c": "#64748B", "m": "s", "ls": ":"},
    "Batch BH (Paired)":{"fwer": [0.0, 2.5, 7.5, 7.5, 15.0], "ifdp": [2.0, 1.0, 3.2, 10.1, 11.6],"wh6": [0.7643, 0.7540, 0.7769, 0.7667, 0.7929], "c": "#DC2626", "m": "^", "ls": "--"},
    "Valid-Rand-Bonf":  {"fwer": [0.0, 2.5, 10.0, 7.5, 12.5],"ifdp": [0.0, 0.7, 1.4, 5.6, 9.5],  "wh6": [0.7656, 0.7763, 0.7796, 0.7875, 0.7804], "c": "#D97706", "m": "D", "ls": "-."},
    "Online e-LOND":    {"fwer": [0.0, 0.0, 0.0, 0.0, 0.0],  "ifdp": [0.0, 0.0, 0.0, 0.0, 0.0],  "wh6": [0.7585, 0.7711, 0.7501, 0.7693, 0.7616], "c": "#2563EB", "m": "v", "ls": "--"},
    "CHRONO-RSI (Ours)":{"fwer": [0.0, 0.0, 0.0, 0.0, 0.0],  "ifdp": [0.0, 0.0, 1.0, 1.2, 2.6],  "wh6": [0.7616, 0.7526, 0.7853, 0.7806, 0.7844], "c": "#0D9488", "m": "o", "ls": "-"},
}


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.55), dpi=300, gridspec_kw={"wspace": 0.30})

    # (a) All-Null FWER vs alpha
    ax = axes[0]
    ax.plot([0, 38], [0, 38], color=INK, ls=":", lw=1.0, alpha=0.6, label=r"Nominal $\alpha$")
    for lbl, d in DATA.items():
        lw = 2.1 if "CHRONO" in lbl else 1.4
        ms = 5.5 if "CHRONO" in lbl else 4.5
        ax.plot(ALPHAS, d["fwer"], color=d["c"], marker=d["m"], ls=d["ls"], lw=lw, ms=ms, label=lbl)
    ax.set_xlim(2, 38); ax.set_ylim(-1.2, 37)
    ax.set_xticks(ALPHAS)
    ax.set_xlabel(r"Nominal Target $\alpha$ (%)", fontsize=8.8, color=INK)
    ax.set_ylabel("All-Null FWER (%)", fontsize=8.8, color=INK)
    ax.set_title(r"(a) Null Calibration Across $\alpha$", fontsize=9.2, fontweight="bold", color=INK)
    ax.tick_params(labelsize=8.4)
    ax.grid(alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (b) Mixed iFDP vs alpha
    ax = axes[1]
    for lbl, d in DATA.items():
        lw = 2.1 if "CHRONO" in lbl else 1.4
        ms = 5.5 if "CHRONO" in lbl else 4.5
        ax.plot(ALPHAS, d["ifdp"], color=d["c"], marker=d["m"], ls=d["ls"], lw=lw, ms=ms, label=lbl)
    ax.set_xlim(2, 38); ax.set_ylim(-0.6, 13.5)
    ax.set_xticks(ALPHAS)
    ax.set_xlabel(r"Nominal Target $\alpha$ (%)", fontsize=8.8, color=INK)
    ax.set_ylabel("Mixed iFDP (%)", fontsize=8.8, color=INK)
    ax.set_title(r"(b) Mixed-Signal iFDP Across $\alpha$", fontsize=9.2, fontweight="bold", color=INK)
    ax.tick_params(labelsize=8.4)
    ax.grid(alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (c) Warehouse AUC-6 vs Mixed iFDP Pareto
    ax = axes[2]
    for lbl, d in DATA.items():
        lw = 2.1 if "CHRONO" in lbl else 1.4
        ms = 5.5 if "CHRONO" in lbl else 4.5
        ax.plot(d["ifdp"], d["wh6"], color=d["c"], marker=d["m"], ls=d["ls"], lw=lw, ms=ms, label=lbl)
    ax.set_xlim(-0.6, 12.6); ax.set_ylim(0.745, 0.803)
    ax.set_xlabel("Mixed iFDP (%)", fontsize=8.8, color=INK)
    ax.set_ylabel("Warehouse AUC-6", fontsize=8.8, color=INK)
    ax.set_title("(c) Safety–Utility Pareto", fontsize=9.2, fontweight="bold", color=INK)
    ax.tick_params(labelsize=8.4)
    ax.grid(alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.07),
        ncol=6, frameon=False, fontsize=8.0, handlelength=1.4, columnspacing=0.9, handletextpad=0.35,
    )
    plt.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.19, wspace=0.30)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_pareto_alpha_v9.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Redrew high-legibility fig5_pareto_alpha_v9.pdf/png")


if __name__ == "__main__":
    main()
