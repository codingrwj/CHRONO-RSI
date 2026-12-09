#!/usr/bin/env python3
"""
Draw publication-grade Motivation (Fig 1) and Architecture Overview (Fig 2)
for CHRONO-RSI (KDD 2027), following a crisp, clean editorial visual language:
- White canvas, subtle rounded container cards, numbered circular badges
- Harmonious steel-blue / coral / teal / plum / amber editorial palette
- Inline mini-data visuals (sparklines, bar comparisons, convex curves, ER icons)
- Strict geometry margins ensuring zero text/border/arrow collisions.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

# Cohesive Editorial Palette (inspired by top-tier KDD/ICML/CVPR papers)
INK = "#1E293B"
MUTED = "#475569"
SUBTLE = "#64748B"
BORDER = "#CBD5E1"
BG_CARD = "#F8FAFC"

BLUE = "#3B7DDD"
BLUE_LIGHT = "#EAF2FD"
BLUE_DARK = "#1D4ED8"

CORAL = "#D65A47"
CORAL_LIGHT = "#FDF0ED"

TEAL = "#249682"
TEAL_LIGHT = "#E8F6F3"

PLUM = "#7A5BA6"
PLUM_LIGHT = "#F2EEF8"

AMBER = "#D48823"
AMBER_LIGHT = "#FEF6E9"

SLATE_LIGHT = "#F1F5F9"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=BORDER, lw=1.1, ls="-", r=0.14, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def badge(ax, cx, cy, num, fc=BLUE, r=0.16, fs=8.5, z=6):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor="white", linewidth=1.0, zorder=z)
    ax.add_patch(c)
    ax.text(cx, cy - 0.005, str(num), ha="center", va="center",
            fontsize=fs, fontweight="bold", color="white", zorder=z + 1)


def pill(ax, cx, cy, w, h, text, fc, tc, ec=None, fs=7.8, bold=True, z=5, icon=None):
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec or fc, lw=0.85, r=h * 0.46, z=z)
    if icon in ("check", "cross"):
        ir = h * 0.34
        ix = cx - w / 2 + h * 0.56
        ic_col = TEAL if icon == "check" else CORAL
        ax.add_patch(Circle((ix, cy), ir, facecolor=ic_col, edgecolor="none", zorder=z + 1))
        if icon == "check":
            ax.plot([ix - ir * 0.45, ix - ir * 0.08, ix + ir * 0.50],
                    [cy - ir * 0.02, cy - ir * 0.38, cy + ir * 0.38],
                    color="white", lw=1.35, solid_capstyle="round", zorder=z + 2)
        else:
            d = ir * 0.38
            ax.plot([ix - d, ix + d], [cy - d, cy + d], color="white", lw=1.35,
                    solid_capstyle="round", zorder=z + 2)
            ax.plot([ix - d, ix + d], [cy + d, cy - d], color="white", lw=1.35,
                    solid_capstyle="round", zorder=z + 2)
        ax.text(cx + h * 0.32, cy, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc, zorder=z + 1)
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc, zorder=z + 1)


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.25, style="-|>", rad=0.0, ls="-", z=4):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=10.5,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2,
        zorder=z,
    )
    ax.add_patch(a)
    return a


def draw_db_icon(ax, cx, cy, scale=1.0, color=BLUE):
    """Draw a tiny clean database cylinder icon."""
    w = 0.42 * scale
    h = 0.46 * scale
    eh = 0.12 * scale
    # Body
    rect = patches.Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=BLUE_LIGHT,
                             edgecolor=color, linewidth=1.0, zorder=4)
    ax.add_patch(rect)
    # Bottom ellipse
    eb = patches.Ellipse((cx, cy - h / 2), w, eh, facecolor=BLUE_LIGHT,
                         edgecolor=color, linewidth=1.0, zorder=4)
    ax.add_patch(eb)
    # Middle ridge
    ax.plot([cx - w / 2, cx + w / 2], [cy - 0.02 * scale, cy - 0.02 * scale],
            color=color, lw=0.7, alpha=0.6, zorder=5)
    # Top ellipse
    et = patches.Ellipse((cx, cy + h / 2), w, eh, facecolor="#D6E6FC",
                         edgecolor=color, linewidth=1.0, zorder=5)
    ax.add_patch(et)


def draw_motivation_fig(out_dir):
    """
    Figure 1: 2x2 Paradigm Comparison & Motivation (inspired by BaseRSI Fig. 2).
    Panels:
      (a) Exhaustive Multi-Hop DFS       — Bloated & Undirected
      (b) Ungated LLM Discovery          — Overfits & Leaks Future Data
      (c) Firewall + Full Retraining     — Retraining Regularization Artifact
      (d) CHRONO-RSI (Ours)              — Provably Safe, Compact & Reusable
    """
    fig, ax = plt.subplots(figsize=(13.6, 5.15), dpi=300)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.15)
    ax.axis("off")

    pw, ph = 6.62, 2.40
    positions = [
        (0.08, 2.66),  # (a) top-left
        (6.90, 2.66),  # (b) top-right
        (0.08, 0.08),  # (c) bottom-left
        (6.90, 0.08),  # (d) bottom-right
    ]

    # ---------- PANEL (a): Exhaustive Multi-Hop DFS ----------
    x0, y0 = positions[0]
    rbox(ax, x0, y0, pw, ph, fc="#FFFFFF", ec=BORDER, lw=1.15, ls="--", r=0.14, z=1)
    ax.text(x0 + 0.18, y0 + ph - 0.24, "(a) Exhaustive Multi-Hop Synthesis (DFS)",
            fontsize=9.2, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(x0 + pw - 0.18, y0 + ph - 0.24, "Undirected Combinatorial Explosion",
            fontsize=8.0, color=SUBTLE, ha="right", va="center", style="italic", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.44, y0 + ph - 0.44],
            color="#E2E8F0", lw=0.8, zorder=2)

    # DB icon -> brute-force fan -> bloated table -> verdict
    draw_db_icon(ax, x0 + 0.60, y0 + 1.18, scale=1.05, color=MUTED)
    ax.text(x0 + 0.60, y0 + 0.62, "Multi-Table\nSchema", fontsize=7.3,
            color=MUTED, ha="center", va="center", zorder=4)

    rbox(ax, x0 + 1.25, y0 + 0.78, 1.55, 0.84, fc=SLATE_LIGHT, ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 2.025, y0 + 1.32, "Enumerate All", fontsize=7.8, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(x0 + 2.025, y0 + 1.00, "1-Hop & 2-Hop\nAggregations", fontsize=7.1,
            color=MUTED, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 0.88, y0 + 1.20, x0 + 1.23, y0 + 1.20, color=MUTED)

    # Mini feature stack visualization (many noisy bars)
    rbox(ax, x0 + 3.16, y0 + 0.72, 1.52, 0.96, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 3.92, y0 + 1.50, "42.8 Cols / Task", fontsize=7.4, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rng = np.random.default_rng(7)
    for k in range(10):
        bx = x0 + 3.28 + k * 0.13
        bh = 0.15 + 0.42 * (0.85 if k in (2, 7) else rng.uniform(0.15, 0.45))
        bc = TEAL if k in (2, 7) else "#CBD5E1"
        ax.add_patch(patches.Rectangle((bx, y0 + 0.84), 0.085, bh, facecolor=bc, zorder=4))
    ax.text(x0 + 3.92, y0 + 0.50, "Mostly Redundant Noise", fontsize=7.0,
            color=SUBTLE, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 2.82, y0 + 1.20, x0 + 3.14, y0 + 1.20, color=MUTED)

    # Right outcome mini-box
    rbox(ax, x0 + 5.02, y0 + 0.78, 1.42, 0.84, fc=CORAL_LIGHT, ec=CORAL, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 5.73, y0 + 1.32, "9.5x–12x", fontsize=8.0, fontweight="bold",
            color=CORAL, ha="center", va="center", zorder=4)
    ax.text(x0 + 5.73, y0 + 1.00, "Bloat & Drift\nSensitivity", fontsize=7.1,
            color=INK, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 4.70, y0 + 1.20, x0 + 5.00, y0 + 1.20, color=CORAL)

    pill(ax, x0 + 5.26, y0 + 0.28, 2.38, 0.32, "Bloated, Static Features",
         fc=CORAL_LIGHT, tc=CORAL, ec="#F1B8AE", fs=7.4, icon="cross")
    ax.text(x0 + 0.22, y0 + 0.28, "No residual feedback or temporal selection",
            fontsize=7.3, color=SUBTLE, va="center", zorder=4)

    # ---------- PANEL (b): Ungated LLM Discovery ----------
    x0, y0 = positions[1]
    rbox(ax, x0, y0, pw, ph, fc="#FFFFFF", ec=BORDER, lw=1.15, ls="--", r=0.14, z=1)
    ax.text(x0 + 0.18, y0 + ph - 0.24, "(b) Ungated LLM Discovery (CAAFE / FreeForm-SQL)",
            fontsize=9.2, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(x0 + pw - 0.18, y0 + ph - 0.24, "Validation Reuse & Look-Ahead",
            fontsize=8.0, color=SUBTLE, ha="right", va="center", style="italic", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.44, y0 + ph - 0.44],
            color="#E2E8F0", lw=0.8, zorder=2)

    rbox(ax, x0 + 0.22, y0 + 0.84, 1.32, 0.78, fc=AMBER_LIGHT, ec=AMBER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 0.88, y0 + 1.35, "LLM Mutator", fontsize=7.9, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(x0 + 0.88, y0 + 1.04, "Free SQL / Code", fontsize=7.1,
            color=MUTED, ha="center", va="center", zorder=4)

    rbox(ax, x0 + 1.94, y0 + 0.84, 1.56, 0.78, fc=CORAL_LIGHT, ec=CORAL, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 2.72, y0 + 1.35, "Shared Val Split", fontsize=7.9, fontweight="bold",
            color=CORAL, ha="center", va="center", zorder=4)
    ax.text(x0 + 2.72, y0 + 1.04, "Greedy Keep if Δ>0", fontsize=7.0,
            color=INK, ha="center", va="center", zorder=4)

    arrow(ax, x0 + 1.56, y0 + 1.34, x0 + 1.92, y0 + 1.34, color=MUTED)
    arrow(ax, x0 + 1.92, y0 + 1.02, x0 + 1.56, y0 + 1.02, color=CORAL, ls="--")
    ax.text(x0 + 1.74, y0 + 0.66, "Label Reuse", fontsize=6.7, color=CORAL,
            ha="center", va="center", fontweight="bold", zorder=4)

    # Mini bar chart: empirical failure rates
    rbox(ax, x0 + 3.84, y0 + 0.64, 2.58, 1.12, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 5.13, y0 + 1.58, "Observed Failure Rates", fontsize=7.4, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    bars_b = [
        ("CAAFE All-Null FWER", 0.938, "93.8%", CORAL),
        ("FreeForm SQL Crash", 0.269, "26.9%", AMBER),
        ("Silent PIT Leakage", 0.137, "13.7%", PLUM),
    ]
    for i, (lbl, frac, val_s, col) in enumerate(bars_b):
        by = y0 + 1.30 - i * 0.26
        ax.text(x0 + 3.94, by, lbl, fontsize=6.5, color=MUTED, va="center", zorder=4)
        bx0 = x0 + 5.20
        bw_max = 0.80
        ax.add_patch(patches.Rectangle((bx0, by - 0.065), bw_max * frac, 0.13,
                                       facecolor=col, alpha=0.88, zorder=4))
        ax.text(bx0 + bw_max * frac + 0.05, by, val_s, fontsize=6.6,
                fontweight="bold", color=col, va="center", zorder=4)
    arrow(ax, x0 + 3.52, y0 + 1.22, x0 + 3.82, y0 + 1.22, color=CORAL)

    pill(ax, x0 + 5.06, y0 + 0.28, 2.76, 0.32, "Validation Overfit & PIT Leaks",
         fc=CORAL_LIGHT, tc=CORAL, ec="#F1B8AE", fs=7.4, icon="cross")
    ax.text(x0 + 0.22, y0 + 0.28, "Adaptive reuse invalidates standard validation",
            fontsize=7.3, color=SUBTLE, va="center", zorder=4)

    # ---------- PANEL (c): Firewall + Full Retraining ----------
    x0, y0 = positions[2]
    rbox(ax, x0, y0, pw, ph, fc="#FFFFFF", ec=BORDER, lw=1.15, ls="--", r=0.14, z=1)
    ax.text(x0 + 0.18, y0 + ph - 0.24, "(c) Fresh Cohort + Full GBDT Retraining",
            fontsize=9.2, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(x0 + pw - 0.18, y0 + ph - 0.24, "Retraining Regularization Artifact",
            fontsize=8.0, color=SUBTLE, ha="right", va="center", style="italic", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.44, y0 + ph - 0.44],
            color="#E2E8F0", lw=0.8, zorder=2)

    # Fresh cohort block
    rbox(ax, x0 + 0.22, y0 + 0.80, 1.38, 0.86, fc=BLUE_LIGHT, ec=BLUE, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 0.91, y0 + 1.36, "Fresh Cohort", fontsize=7.8, fontweight="bold",
            color=BLUE_DARK, ha="center", va="center", zorder=4)
    ax.text(x0 + 0.91, y0 + 1.04, r"$\mathcal{E}_r$ (Unseen)", fontsize=7.5,
            color=INK, ha="center", va="center", zorder=4)

    # Full retrain block
    rbox(ax, x0 + 1.96, y0 + 0.80, 2.02, 0.86, fc=CORAL_LIGHT, ec=CORAL, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 2.97, y0 + 1.38, r"Retrain GBDT on $[X, f_{\mathrm{null}}]$",
            fontsize=7.6, fontweight="bold", color=CORAL, ha="center", va="center", zorder=4)
    ax.text(x0 + 2.97, y0 + 1.03, "Alters Subsampling &\nEarly Stopping Shrinkage",
            fontsize=6.9, color=INK, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 1.62, y0 + 1.23, x0 + 1.94, y0 + 1.23, color=MUTED)

    # Mini gauge comparing 22.5% (p=0.048) vs alpha=15%
    rbox(ax, x0 + 4.34, y0 + 0.68, 2.10, 1.08, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 5.39, y0 + 1.56, r"Null Breaches $\alpha=15\%$ ($p=.048$)", fontsize=7.1,
            fontweight="bold", color=CORAL, ha="center", va="center", zorder=4)
    # Bar for 22.5% vs dashed line 15%
    bx0 = x0 + 4.54
    ax.add_patch(patches.Rectangle((bx0, y0 + 1.00), 1.35, 0.24, facecolor=CORAL, alpha=0.85, zorder=4))
    ax.plot([bx0 + 0.90, bx0 + 0.90], [y0 + 0.88, y0 + 1.34], color=INK, ls="--", lw=1.0, zorder=5)
    ax.text(bx0 + 0.90, y0 + 0.80, r"$\alpha=15\%$", fontsize=6.6, color=INK, ha="center", va="center", zorder=5)
    ax.text(bx0 + 1.40, y0 + 1.12, "22.5%", fontsize=7.4, fontweight="bold", color=CORAL, va="center", zorder=5)
    arrow(ax, x0 + 4.00, y0 + 1.23, x0 + 4.32, y0 + 1.23, color=CORAL)

    pill(ax, x0 + 5.08, y0 + 0.28, 2.72, 0.32, "Data Split Alone Is Not Enough",
         fc=CORAL_LIGHT, tc=CORAL, ec="#F1B8AE", fs=7.4, icon="cross")
    ax.text(x0 + 0.22, y0 + 0.28, "Null column still changes base predictor risk",
            fontsize=7.3, color=SUBTLE, va="center", zorder=4)

    # ---------- PANEL (d): CHRONO-RSI (Ours) ----------
    x0, y0 = positions[3]
    rbox(ax, x0, y0, pw, ph, fc="#FAFCFF", ec=BLUE, lw=1.6, ls="-", r=0.14, z=1)
    ax.text(x0 + 0.18, y0 + ph - 0.24, "(d) CHRONO-RSI (Ours)",
            fontsize=9.4, fontweight="bold", color=BLUE_DARK, va="center", zorder=4)
    ax.text(x0 + pw - 0.18, y0 + ph - 0.24, "LLM-Training-Free, Audited & Reusable",
            fontsize=8.0, color=TEAL, ha="right", va="center", fontweight="bold", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.44, y0 + ph - 0.44],
            color="#BFDBFE", lw=0.9, zorder=2)

    # 4 crisp pipeline stages
    stages = [
        (x0 + 0.18, 1.32, AMBER_LIGHT, AMBER, "Typed PIT DSL", "DuckDB + 3-Way\n0% Leakage"),
        (x0 + 1.78, 1.44, BLUE_LIGHT, BLUE, "Orth-Swap", "Orthog. + Matched\nProp. 1 & Lem. 1"),
        (x0 + 3.50, 1.38, TEAL_LIGHT, TEAL, "Calibrated e-BH", "Wang-Ramdas Cal.\n0/80 FWER"),
        (x0 + 5.16, 1.28, PLUM_LIGHT, PLUM, "Freq-Reuse", "Cross-DB LODO\n+10.0% R1 (p<.05)"),
    ]
    for i, (sx, sw, fc, ec, t1, t2) in enumerate(stages):
        rbox(ax, sx, y0 + 0.72, sw, 1.00, fc=fc, ec=ec, lw=1.05, r=0.10, z=3)
        ax.text(sx + sw / 2, y0 + 1.44, t1, fontsize=7.6, fontweight="bold",
                color=INK, ha="center", va="center", zorder=4)
        ax.text(sx + sw / 2, y0 + 1.02, t2, fontsize=6.8,
                color=MUTED, ha="center", va="center", zorder=4)
        if i < len(stages) - 1:
            nx = stages[i + 1][0]
            arrow(ax, sx + sw + 0.02, y0 + 1.22, nx - 0.02, y0 + 1.22, color=BLUE_DARK, lw=1.2)

    pill(ax, x0 + 4.46, y0 + 0.28, 3.56, 0.32, "0/80 Cls & 0/35 Reg  |  9.5x Fewer  |  $0.015/task",
         fc=TEAL_LIGHT, tc=TEAL, ec="#8DD3C7", fs=7.3, icon="check")
    ax.text(x0 + 0.22, y0 + 0.28, r"Exact online FDR at $O(R)$ API cost",
            fontsize=7.3, color=BLUE_DARK, fontweight="bold", va="center", zorder=4)

    plt.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig0_motivation.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig0_motivation.pdf/png")


def draw_method_arch_fig(out_dir):
    """
    Figure 2: Two-Tier Architecture Overview of CHRONO-RSI (inspired by BaseRSI Fig. 3).
    Top Tier: End-to-End Dual-Loop Discovery, PIT Compilation, Cohort Retirement & Template Distillation.
    Bottom-Left (1): Frozen-Base Centered Residual Probe (Lemma 1).
    Bottom-Right (2): Zero-Symmetry Bounded Betting & Deferred-Pool e-BH (Theorems 1-2).
    """
    fig, ax = plt.subplots(figsize=(13.8, 6.25), dpi=300)
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 6.25)
    ax.axis("off")

    # ==================== TOP TIER: DUAL-LOOP OVERVIEW ====================
    ty0, th = 3.12, 3.02
    rbox(ax, 0.08, ty0, 13.64, th, fc="#FFFFFF", ec=BORDER, lw=1.2, ls="--", r=0.16, z=1)

    # Top title bar with clean pill header
    ax.text(0.28, ty0 + th - 0.24, "Dual-Loop Relational Feature Discovery",
            fontsize=9.6, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(4.02, ty0 + th - 0.24, r"$\S$4.1 & $\S$4.4  |  Inner Loop Discovers Operators, Outer Loop Distills Templates",
            fontsize=7.9, color=MUTED, va="center", zorder=4)

    # Legend items top-right (ample right margin inside dashed frame)
    lx = 10.02
    for col, lbl, step in [
        (AMBER, "PIT SQL", 0.80),
        (BLUE, "Fresh Probe", 0.96),
        (TEAL, "e-BH Gate", 0.88),
        (PLUM, "Meta Distill", 0.85),
    ]:
        ax.add_patch(patches.Rectangle((lx, ty0 + th - 0.30), 0.16, 0.12, facecolor=col, zorder=4))
        ax.text(lx + 0.21, ty0 + th - 0.24, lbl, fontsize=7.0, color=MUTED, va="center", zorder=4)
        lx += step

    ax.plot([0.22, 13.58], [ty0 + th - 0.44, ty0 + th - 0.44], color="#E2E8F0", lw=0.85, zorder=2)

    # --- Node 1: Multi-Table DB & Cohort Partition ---
    rbox(ax, 0.26, ty0 + 0.96, 1.98, 1.46, fc=BG_CARD, ec=BORDER, lw=1.0, r=0.12, z=3)
    draw_db_icon(ax, 0.68, ty0 + 1.92, scale=0.82, color=BLUE)
    ax.text(1.52, ty0 + 1.94, "Relational\nDatabase", fontsize=7.6, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    # Disjoint entity cohorts strip
    cohort_cols = ["#94A3B8", BLUE, "#60A5FA", "#93C5FD", "#BFDBFE"]
    cohort_lbls = [r"$\mathcal{E}_0$", r"$\mathcal{E}_1$", r"$\mathcal{E}_2$", "...", r"$\mathcal{E}_R$"]
    for i, (cc, cl) in enumerate(zip(cohort_cols, cohort_lbls)):
        cx = 0.36 + i * 0.36
        rbox(ax, cx, ty0 + 1.20, 0.32, 0.32, fc=cc, ec="white", lw=0.6, r=0.05, z=4)
        ax.text(cx + 0.16, ty0 + 1.36, cl, fontsize=6.5, fontweight="bold",
                color="white" if i < 2 else INK, ha="center", va="center", zorder=5)
    ax.text(1.25, ty0 + 1.06, "MD5 Entity Firewall", fontsize=6.6,
            color=SUBTLE, ha="center", va="center", zorder=4)

    # --- Node 2: Scalar Recursive Feedback & LLM Proposer ---
    rbox(ax, 2.66, ty0 + 0.96, 2.24, 1.46, fc=AMBER_LIGHT, ec=AMBER, lw=1.05, r=0.12, z=3)
    ax.text(3.78, ty0 + 2.22, "Scalar Feedback & LLM Mutator", fontsize=7.5, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rbox(ax, 2.82, ty0 + 1.56, 1.92, 0.44, fc="#FFFFFF", ec="#E6C28B", lw=0.8, r=0.08, z=4)
    ax.text(3.78, ty0 + 1.78, r"Fold Metrics on $\mathcal{E}_0 \cup \mathcal{E}_{<r}$",
            fontsize=7.0, color=INK, ha="center", va="center", zorder=5)
    rbox(ax, 2.82, ty0 + 1.06, 1.92, 0.40, fc="#FFFFFF", ec="#E6C28B", lw=0.8, r=0.08, z=4)
    ax.text(3.78, ty0 + 1.26, r"Propose $C \leq 6$ Typed ASTs",
            fontsize=7.1, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    arrow(ax, 2.26, ty0 + 1.69, 2.64, ty0 + 1.69, color=MUTED, lw=1.2)

    # --- Node 3: Typed PIT Compiler & Pre-Gate Refit Audit ---
    rbox(ax, 5.32, ty0 + 0.96, 2.40, 1.46, fc="#FFFBF4", ec=AMBER, lw=1.05, r=0.12, z=3)
    ax.text(6.52, ty0 + 2.22, "PIT Compiler & Exposed Audit", fontsize=7.7, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rbox(ax, 5.46, ty0 + 1.58, 2.12, 0.44, fc="#FFFFFF", ec=BORDER, lw=0.8, r=0.08, z=4)
    ax.text(6.52, ty0 + 1.80, "DuckDB CTE: ts <= __cutoff_ts", fontsize=6.9,
            family="monospace", color=INK, ha="center", va="center", zorder=5)
    rbox(ax, 5.46, ty0 + 1.06, 2.12, 0.42, fc=TEAL_LIGHT, ec="#8DD3C7", lw=0.8, r=0.08, z=4)
    ax.text(6.52, ty0 + 1.27, r"3-Way Audit & $|r|\leq 0.99$ ($\mathcal{E}_{\mathrm{exp}}$)",
            fontsize=6.8, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
    arrow(ax, 4.92, ty0 + 1.69, 5.30, ty0 + 1.69, color=MUTED, lw=1.2)

    # --- Node 4: Fresh Verification Modules (1 & 2) ---
    rbox(ax, 8.14, ty0 + 0.96, 2.66, 1.46, fc=BLUE_LIGHT, ec=BLUE, lw=1.15, r=0.12, z=3)
    ax.text(9.47, ty0 + 2.22, r"Fresh-Cohort Verification ($\mathcal{E}_r$)", fontsize=7.7,
            fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=4)
    # Mini pill for Module 1 and Module 2
    rbox(ax, 8.30, ty0 + 1.58, 2.34, 0.44, fc="#FFFFFF", ec=BLUE, lw=0.85, r=0.08, z=4)
    badge(ax, 8.50, ty0 + 1.80, "1", fc=BLUE, r=0.13, fs=7.2, z=5)
    ax.text(9.58, ty0 + 1.80, "Orth-Matched Swap (Lem. 1)", fontsize=6.9,
            fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    rbox(ax, 8.30, ty0 + 1.06, 2.34, 0.42, fc="#FFFFFF", ec=TEAL, lw=0.85, r=0.08, z=4)
    badge(ax, 8.50, ty0 + 1.27, "2", fc=TEAL, r=0.13, fs=7.2, z=5)
    ax.text(9.58, ty0 + 1.27, "Calibrated e-BH / Betting", fontsize=6.9,
            fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    arrow(ax, 7.74, ty0 + 1.69, 8.12, ty0 + 1.69, color=BLUE_DARK, lw=1.25)

    # --- Node 5: Verified Feature Set & Cross-DB Library ---
    rbox(ax, 11.22, ty0 + 0.96, 2.32, 1.46, fc=PLUM_LIGHT, ec=PLUM, lw=1.05, r=0.12, z=3)
    ax.text(12.38, ty0 + 2.22, "Survivors & Meta Library", fontsize=7.7, fontweight="bold",
            color=PLUM, ha="center", va="center", zorder=4)
    rbox(ax, 11.36, ty0 + 1.58, 2.04, 0.44, fc="#FFFFFF", ec="#C8B6E2", lw=0.8, r=0.08, z=4)
    ax.text(12.38, ty0 + 1.80, r"Admit Unconditionally ($\mathcal{R}_r$)",
            fontsize=7.0, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
    rbox(ax, 11.36, ty0 + 1.06, 2.04, 0.42, fc="#FFFFFF", ec="#C8B6E2", lw=0.8, r=0.08, z=4)
    ax.text(12.38, ty0 + 1.27, r"Distill Freq-Reuse $\mathcal{M}_t$",
            fontsize=7.0, fontweight="bold", color=PLUM, ha="center", va="center", zorder=5)
    arrow(ax, 10.82, ty0 + 1.69, 11.20, ty0 + 1.69, color=TEAL, lw=1.25)

    # --- Feedback Loops (Inner & Outer) cleanly below the boxes with zero overlap ---
    # Inner loop: Retire E_r into H_r -> back to Profiler
    ax.plot([9.47, 9.47, 3.78, 3.78], [ty0 + 0.94, ty0 + 0.56, ty0 + 0.56, ty0 + 0.92],
            color=BLUE, lw=1.15, ls="-", zorder=3)
    arrow(ax, 3.78, ty0 + 0.62, 3.78, ty0 + 0.95, color=BLUE, lw=1.15)
    pill(ax, 6.62, ty0 + 0.56, 4.40, 0.28,
         r"Inner Loop: Permanently Retire $\mathcal{E}_r \to \mathcal{H}_r$, Advance to Fresh $\mathcal{E}_{r+1}$",
         fc=BLUE_LIGHT, tc=BLUE_DARK, ec="#BFDBFE", fs=7.1, bold=True)

    # Outer loop: Cross-DB LODO warm-start
    ax.plot([12.38, 12.38, 3.20, 3.20], [ty0 + 0.94, ty0 + 0.22, ty0 + 0.22, ty0 + 0.92],
            color=PLUM, lw=1.1, ls="--", zorder=2)
    arrow(ax, 3.20, ty0 + 0.30, 3.20, ty0 + 0.95, color=PLUM, lw=1.1, ls="--")
    pill(ax, 8.80, ty0 + 0.22, 5.20, 0.26,
         r"Outer Loop (LODO): Warm-Start New Database $\mathcal{D}'$ at Round 0.5 (0 LLM Calls)",
         fc=PLUM_LIGHT, tc=PLUM, ec="#D8C9EE", fs=7.0, bold=True)

    # ==================== BOTTOM-LEFT (1): PAIRED-SWAP PROBE ====================
    bx1, by0, bw, bh = 0.08, 0.08, 6.68, 2.86
    rbox(ax, bx1, by0, bw, bh, fc="#FFFFFF", ec=BLUE, lw=1.2, ls="-", r=0.16, z=1)
    badge(ax, bx1 + 0.30, by0 + bh - 0.26, "1", fc=BLUE, r=0.16, fs=8.5, z=5)
    ax.text(bx1 + 0.56, by0 + bh - 0.26, "Orthogonalized Margin-Matched Paired-Swap",
            fontsize=8.9, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(bx1 + bw - 0.18, by0 + bh - 0.26, r"$\S$4.2  |  Prop. 1, Lem. 1",
            fontsize=7.7, color=BLUE_DARK, ha="right", va="center", fontweight="bold", zorder=4)
    ax.plot([bx1 + 0.16, bx1 + bw - 0.16], [by0 + bh - 0.48, by0 + bh - 0.48],
            color="#DBEAFE", lw=0.9, zorder=2)

    # Step 1a: Frozen Base + Two-Stage Orthogonalizer + 1-D Adapter fit strictly on E_{<r}
    rbox(ax, bx1 + 0.20, by0 + 1.46, 2.02, 0.78, fc=SLATE_LIGHT, ec=MUTED, lw=0.95, r=0.10, z=3)
    ax.text(bx1 + 1.21, by0 + 2.02, r"$\mathcal{H}_{r-1}$-Fitted Models", fontsize=7.5, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(bx1 + 1.21, by0 + 1.68, r"Frozen $z_b$, $f_i^\perp{=}f_i{-}\hat{g}(X)$" "\n" r"1-D $u{=}h_i(f_i^\perp)$ on $\mathcal{E}_{\mathrm{exp}}$",
            fontsize=6.5, color=MUTED, ha="center", va="center", zorder=4)

    # Step 1b: Prognostic Base-Margin-Matched Same-Fold Entity Pairs
    rbox(ax, bx1 + 0.20, by0 + 0.48, 2.02, 0.80, fc=BLUE_LIGHT, ec=BLUE, lw=0.95, r=0.10, z=3)
    ax.text(bx1 + 1.21, by0 + 1.06, "Prognostic Same-Fold Pairs", fontsize=7.3, fontweight="bold",
            color=BLUE_DARK, ha="center", va="center", zorder=4)
    ax.text(bx1 + 1.21, by0 + 0.71, r"$(a_p, b_p) \subset \mathcal{E}_r$, Fold + $\bar{z}_b$ Match" "\nMD5 Tie-Break + Canon. ID",
            fontsize=6.5, color=INK, ha="center", va="center", zorder=4)

    # Step 1c: Cross-Swap Difference & Exact |D_p| Box
    rbox(ax, bx1 + 2.54, by0 + 0.56, 2.18, 1.68, fc="#FFFFFF", ec=BLUE, lw=0.95, r=0.10, z=3)
    ax.text(bx1 + 3.63, by0 + 2.04, "Cross-Swap Evaluation", fontsize=7.5, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    # Clean 2-row swap diagram inside box
    rbox(ax, bx1 + 2.68, by0 + 1.48, 0.84, 0.34, fc=BLUE_LIGHT, ec=BLUE, lw=0.7, r=0.06, z=4)
    ax.text(bx1 + 3.10, by0 + 1.65, r"$z_a + u_a$", fontsize=6.8, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=5)
    rbox(ax, bx1 + 3.74, by0 + 1.48, 0.84, 0.34, fc=AMBER_LIGHT, ec=AMBER, lw=0.7, r=0.06, z=4)
    ax.text(bx1 + 4.16, by0 + 1.65, r"$z_a + u_b$", fontsize=6.8, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    rbox(ax, bx1 + 2.68, by0 + 1.02, 0.84, 0.34, fc=BLUE_LIGHT, ec=BLUE, lw=0.7, r=0.06, z=4)
    ax.text(bx1 + 3.10, by0 + 1.19, r"$z_b + u_b$", fontsize=6.8, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=5)
    rbox(ax, bx1 + 3.74, by0 + 1.02, 0.84, 0.34, fc=AMBER_LIGHT, ec=AMBER, lw=0.7, r=0.06, z=4)
    ax.text(bx1 + 4.16, by0 + 1.19, r"$z_b + u_a$", fontsize=6.8, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    # Bidirectional swap label between columns
    ax.text(bx1 + 3.63, by0 + 1.42, r"$\leftrightarrow$", fontsize=9.0, fontweight="bold", color=MUTED, ha="center", va="center", zorder=5)
    ax.text(bx1 + 3.63, by0 + 0.78, r"Log-Odds / $\delta_m$-Huber Loss" "\n" r"$D_p \mapsto -D_p,\; |D_p| \mapsto |D_p|$",
            fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    arrow(ax, bx1 + 2.24, by0 + 1.82, bx1 + 2.52, by0 + 1.62, color=MUTED, lw=1.1)
    arrow(ax, bx1 + 2.24, by0 + 0.90, bx1 + 2.52, by0 + 1.12, color=BLUE, lw=1.1)

    # Step 1d: Exact Finite-Sample Null Guarantee Box
    rbox(ax, bx1 + 4.96, by0 + 0.56, 1.56, 1.68, fc=TEAL_LIGHT, ec=TEAL, lw=1.0, r=0.10, z=3)
    ax.text(bx1 + 5.74, by0 + 2.00, "Exact Unbiased", fontsize=7.5, fontweight="bold",
            color=TEAL, ha="center", va="center", zorder=4)
    ax.text(bx1 + 5.74, by0 + 1.52, r"$\mathbb{E}[D_p \mid \mathcal{G}_{r,p-1}^+]{=}0$",
            fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(bx1 + 5.74, by0 + 0.98, r"Exact $|D_p| \in \mathcal{S}_r$" "\nAddresses Correlated\nNulls (Prop. 1 TV)",
            fontsize=6.3, color=MUTED, ha="center", va="center", zorder=4)
    arrow(ax, bx1 + 4.74, by0 + 1.40, bx1 + 4.94, by0 + 1.40, color=TEAL, lw=1.2)

    ax.text(bx1 + bw / 2, by0 + 0.22,
            r"Eliminates retraining jitter, correlated-null confounding & centering bias; cancels quadratic penalty under $H_1$",
            fontsize=6.7, color=SUBTLE, ha="center", va="center", zorder=4)

    # ==================== BOTTOM-RIGHT (2): CALIBRATED e-BH & BETTING ====================
    bx2 = 7.04
    rbox(ax, bx2, by0, bw, bh, fc="#FFFFFF", ec=TEAL, lw=1.2, ls="-", r=0.16, z=1)
    badge(ax, bx2 + 0.30, by0 + bh - 0.26, "2", fc=TEAL, r=0.16, fs=8.5, z=5)
    ax.text(bx2 + 0.56, by0 + bh - 0.26, "Calibrated e-BH & Anytime Betting",
            fontsize=9.1, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(bx2 + bw - 0.18, by0 + bh - 0.26, r"$\S$4.3  |  Thms. 1–2",
            fontsize=8.0, color=TEAL, ha="right", va="center", fontweight="bold", zorder=4)
    ax.plot([bx2 + 0.16, bx2 + bw - 0.16], [by0 + bh - 0.48, by0 + bh - 0.48],
            color="#CCFBF1", lw=0.9, zorder=2)

    # Step 2a: Exact Finite-Sample Sign-Flip Randomization p-value
    rbox(ax, bx2 + 0.20, by0 + 0.56, 1.62, 1.68, fc=BG_CARD, ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(bx2 + 1.01, by0 + 2.02, "Exact Sign-Flip", fontsize=7.5, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 1.01, by0 + 1.64, r"$p_i^{\mathrm{rand}}$ ($B{=}19{,}999$)",
            fontsize=7.2, color=BLUE_DARK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 1.01, by0 + 1.24, r"$\Pr(p_i^{\mathrm{rand}}{\leq}u \mid \mathcal{S}_r){\leq}u$",
            fontsize=6.7, color=INK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 1.01, by0 + 0.80, "Finite-Sample Exact\nZero Asymptotics",
            fontsize=6.5, color=MUTED, ha="center", va="center", zorder=4)

    # Step 2b: Wang-Ramdas Step Calibration & Optional Exact-|D_p| Betting
    rbox(ax, bx2 + 2.06, by0 + 0.56, 2.24, 1.68, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(bx2 + 3.18, by0 + 2.04, "Wang-Ramdas Cal. / Betting", fontsize=7.2, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    # Mini axes inside box
    gx0, gx1 = bx2 + 2.24, bx2 + 4.12
    gy0, gy1 = by0 + 0.98, by0 + 1.84
    ax.plot([gx0, gx1], [gy0, gy0], color=BORDER, lw=0.8, zorder=4)
    ax.plot([gx0, gx0], [gy0, gy1], color=BORDER, lw=0.8, zorder=4)
    # Threshold line
    ax.plot([gx0, gx1], [gy0 + 0.54, gy0 + 0.54], color=CORAL, ls=":", lw=1.0, zorder=4)
    ax.text(gx0 + 0.04, gy0 + 0.62, r"$M_{\max}/\alpha$", fontsize=6.4, color=CORAL, zorder=5)
    # Signal curve rising
    t_arr = np.linspace(0, 1, 24)
    sig_y = gy0 + 0.12 + 0.68 * (t_arr ** 1.75)
    null_y = gy0 + 0.14 + 0.06 * np.sin(9 * t_arr) - 0.06 * t_arr
    ax.plot(gx0 + t_arr * (gx1 - gx0), sig_y, color=TEAL, lw=1.8, zorder=5)
    ax.plot(gx0 + t_arr * (gx1 - gx0), null_y, color=SUBTLE, lw=1.2, ls="--", zorder=5)
    ax.text(gx0 + 0.72 * (gx1 - gx0), gy0 + 0.76, "Signal", fontsize=6.5, fontweight="bold",
            color=TEAL, ha="right", va="center", zorder=6)
    ax.text(gx1 - 0.02, null_y[-1] + 0.09, "Null", fontsize=6.3, color=SUBTLE,
            ha="right", va="bottom", zorder=6)
    ax.text(bx2 + 3.18, by0 + 0.74, r"$E_i^{\mathrm{cal,MDL}} = \mathbb{I}_{\mathrm{st}}\max\{t_k : p_i^{\mathrm{rand}} \leq u_k\}$",
            fontsize=6.3, color=INK, ha="center", va="center", zorder=5)
    arrow(ax, bx2 + 1.84, by0 + 1.40, bx2 + 2.04, by0 + 1.40, color=MUTED, lw=1.2)

    # Step 2c: Deferred-Pool e-BH
    rbox(ax, bx2 + 4.54, by0 + 0.56, 1.96, 1.68, fc=TEAL_LIGHT, ec=TEAL, lw=1.0, r=0.10, z=3)
    ax.text(bx2 + 5.52, by0 + 2.00, r"Online e-BH ($\mathcal{P}_r$)", fontsize=7.5, fontweight="bold",
            color=TEAL, ha="center", va="center", zorder=4)
    ax.text(bx2 + 5.52, by0 + 1.48, r"$E_{(k)}^{\mathrm{cal}} \geq \frac{M_{\max}}{\alpha(R_{r-1}+k)}$",
            fontsize=7.6, color=INK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 5.52, by0 + 0.88, r"$\mathrm{FDR}_{\mathrm{online}} \leq \alpha$ ($H_0^{\mathrm{pair}}$)" "\nUnconditional Admit",
            fontsize=6.5, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=4)
    arrow(ax, bx2 + 4.32, by0 + 1.40, bx2 + 4.52, by0 + 1.40, color=TEAL, lw=1.2)

    ax.text(bx2 + bw / 2, by0 + 0.22,
            r"Exact finite-sample super-uniformity with zero boost tuning; optional anytime exact-$|D_p|$ betting",
            fontsize=6.8, color=SUBTLE, ha="center", va="center", zorder=4)

    plt.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig0_method_arch.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig0_method_arch.pdf/png")


if __name__ == "__main__":
    out_dir = "paper/figures"
    os.makedirs(out_dir, exist_ok=True)
    draw_motivation_fig(out_dir)
    draw_method_arch_fig(out_dir)
