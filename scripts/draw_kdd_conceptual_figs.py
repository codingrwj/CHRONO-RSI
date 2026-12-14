#!/usr/bin/env python3
"""
Draw publication-grade Motivation (Fig 1) and Architecture Overview (Fig 2)
for CHRONO-RSI (KDD 2027), engineered for high print legibility (>= 6.0 pt
rendered labels at 0.90-0.94 textwidth in ACM SIGKDD two-column format)
with compact vertical height and zero text/border/arrow collisions.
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


def badge(ax, cx, cy, num, fc=BLUE, r=0.17, fs=9.5, z=6):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor="white", linewidth=1.0, zorder=z)
    ax.add_patch(c)
    ax.text(cx, cy - 0.005, str(num), ha="center", va="center",
            fontsize=fs, fontweight="bold", color="white", zorder=z + 1)


def pill(ax, cx, cy, w, h, text, fc, tc, ec=None, fs=8.5, bold=True, z=5, icon=None):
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
        ax.text(cx + h * 0.56, cy, text, ha="center", va="center", fontsize=fs,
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
    w = 0.44 * scale
    h = 0.46 * scale
    eh = 0.12 * scale
    rect = patches.Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=BLUE_LIGHT,
                             edgecolor=color, linewidth=1.0, zorder=4)
    ax.add_patch(rect)
    eb = patches.Ellipse((cx, cy - h / 2), w, eh, facecolor=BLUE_LIGHT,
                         edgecolor=color, linewidth=1.0, zorder=4)
    ax.add_patch(eb)
    ax.plot([cx - w / 2, cx + w / 2], [cy - 0.02 * scale, cy - 0.02 * scale],
            color=color, lw=0.7, alpha=0.6, zorder=5)
    et = patches.Ellipse((cx, cy + h / 2), w, eh, facecolor="#D6E6FC",
                         edgecolor=color, linewidth=1.0, zorder=5)
    ax.add_patch(et)


def draw_motivation_fig(out_dir):
    """
    Figure 1: Publication-grade 2x2 Paradigm Comparison (9.2 x 2.55 in).
    Included at 0.98\\textwidth (~6.86 in) -> scale 0.746 -> all rendered labels >= 6.3 pt!
    """
    fig, ax = plt.subplots(figsize=(9.2, 2.55), dpi=300)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    pw, ph = 6.80, 2.02
    positions = [
        (0.08, 2.24),  # (a) top-left
        (7.12, 2.24),  # (b) top-right
        (0.08, 0.08),  # (c) bottom-left
        (7.12, 0.08),  # (d) bottom-right
    ]

    # ---------- PANEL (a): Exhaustive Multi-Hop DFS ----------
    x0, y0 = positions[0]
    rbox(ax, x0, y0, pw, ph, fc="#FFFFFF", ec=BORDER, lw=1.15, ls="--", r=0.14, z=1)
    ax.text(x0 + 0.16, y0 + ph - 0.22, "(a) Exhaustive DFS",
            fontsize=11.0, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(x0 + pw - 0.16, y0 + ph - 0.22, "Undirected Bloat",
            fontsize=9.6, color=SUBTLE, ha="right", va="center", style="italic", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.42, y0 + ph - 0.42],
            color="#E2E8F0", lw=0.8, zorder=2)

    draw_db_icon(ax, x0 + 0.56, y0 + 1.08, scale=0.92, color=MUTED)
    ax.text(x0 + 0.56, y0 + 0.60, "Schema", fontsize=9.4, color=MUTED, ha="center", va="center", zorder=4)

    rbox(ax, x0 + 1.18, y0 + 0.62, 1.62, 0.86, fc=SLATE_LIGHT, ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 1.99, y0 + 1.22, "Enumerate All", fontsize=9.8, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(x0 + 1.99, y0 + 0.86, "1H & 2H Joins", fontsize=9.4, color=MUTED, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 0.84, y0 + 1.05, x0 + 1.16, y0 + 1.05, color=MUTED)

    rbox(ax, x0 + 3.06, y0 + 0.62, 1.66, 0.86, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 3.89, y0 + 1.28, "37.5 Cols/Task", fontsize=9.2, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rng = np.random.default_rng(7)
    for k in range(9):
        bx = x0 + 3.22 + k * 0.15
        bh = 0.12 + 0.32 * (0.88 if k in (2, 6) else rng.uniform(0.15, 0.42))
        bc = TEAL if k in (2, 6) else "#CBD5E1"
        ax.add_patch(patches.Rectangle((bx, y0 + 0.69), 0.10, bh, facecolor=bc, zorder=4))
    arrow(ax, x0 + 2.82, y0 + 1.05, x0 + 3.04, y0 + 1.05, color=MUTED)

    rbox(ax, x0 + 4.98, y0 + 0.62, 1.48, 0.86, fc=CORAL_LIGHT, ec=CORAL, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 5.72, y0 + 1.22, "9.8x", fontsize=11.4, fontweight="bold",
            color=CORAL, ha="center", va="center", zorder=4)
    ax.text(x0 + 5.72, y0 + 0.86, "8-DB WH", fontsize=9.8, color=INK, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 4.74, y0 + 1.05, x0 + 4.96, y0 + 1.05, color=CORAL)

    pill(ax, x0 + 4.96, y0 + 0.25, 3.02, 0.34, "37.5 vs 3.9f (8-DB)",
         fc=CORAL_LIGHT, tc=CORAL, ec="#F1B8AE", fs=9.2, icon="cross")
    ax.text(x0 + 0.16, y0 + 0.25, "No feedback or gating",
            fontsize=9.1, color=SUBTLE, va="center", zorder=4)

    # ---------- PANEL (b): Ungated LLM Discovery ----------
    x0, y0 = positions[1]
    rbox(ax, x0, y0, pw, ph, fc="#FFFFFF", ec=BORDER, lw=1.15, ls="--", r=0.14, z=1)
    ax.text(x0 + 0.16, y0 + ph - 0.22, "(b) Ungated LLM Agents",
            fontsize=10.8, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(x0 + pw - 0.16, y0 + ph - 0.22, "Val Reuse & Leaks",
            fontsize=9.6, color=SUBTLE, ha="right", va="center", style="italic", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.42, y0 + ph - 0.42],
            color="#E2E8F0", lw=0.8, zorder=2)

    rbox(ax, x0 + 0.14, y0 + 0.64, 1.24, 0.82, fc=AMBER_LIGHT, ec=AMBER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 0.76, y0 + 1.21, "LLM Agent", fontsize=9.3, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(x0 + 0.76, y0 + 0.85, "Free SQL", fontsize=8.9, color=MUTED, ha="center", va="center", zorder=4)

    rbox(ax, x0 + 1.62, y0 + 0.64, 1.38, 0.82, fc=CORAL_LIGHT, ec=CORAL, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 2.31, y0 + 1.21, "Shared Val", fontsize=9.3, fontweight="bold",
            color=CORAL, ha="center", va="center", zorder=4)
    ax.text(x0 + 2.31, y0 + 0.85, "Keep Δ>0", fontsize=8.9, color=INK, ha="center", va="center", zorder=4)

    arrow(ax, x0 + 1.40, y0 + 1.18, x0 + 1.60, y0 + 1.18, color=MUTED)
    arrow(ax, x0 + 1.60, y0 + 0.90, x0 + 1.40, y0 + 0.90, color=CORAL, ls="--")

    rbox(ax, x0 + 3.16, y0 + 0.50, 3.52, 1.08, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    # Row 1: Per-run null FWER (clearly separated from per-query crash rates below)
    by0 = y0 + 1.38
    ax.text(x0 + 3.24, by0, "CAAFE (Null)", fontsize=8.6, color=MUTED, va="center", zorder=4)
    bx0, bw_max = x0 + 4.66, 0.48
    ax.add_patch(patches.Rectangle((bx0, by0 - 0.07), bw_max * 0.938, 0.14,
                                   facecolor=CORAL, alpha=0.88, zorder=4))
    ax.text(bx0 + bw_max * 0.938 + 0.06, by0, "93.8% (75/80)", fontsize=8.5,
            fontweight="bold", color=CORAL, va="center", zorder=4)
    # Subtle dashed divider separating per-run FWER from per-query SQL crash rates
    ax.plot([x0 + 3.24, x0 + 6.60], [y0 + 1.19, y0 + 1.19], color="#CBD5E1", lw=0.7, ls="--", zorder=3)
    bars_q = [
        ("FreeSQL (q)",  0.269, "26.9% (215/800)", AMBER, y0 + 0.98),
        ("RelAg. (q)",   0.181, "18.1% (86/474)",  PLUM,  y0 + 0.68),
    ]
    for lbl, frac, val_s, col, by in bars_q:
        ax.text(x0 + 3.24, by, lbl, fontsize=8.6, color=MUTED, va="center", zorder=4)
        ax.add_patch(patches.Rectangle((bx0, by - 0.07), bw_max * frac, 0.14,
                                       facecolor=col, alpha=0.88, zorder=4))
        ax.text(bx0 + bw_max * frac + 0.06, by, val_s, fontsize=8.5,
                fontweight="bold", color=col, va="center", zorder=4)
    arrow(ax, x0 + 3.00, y0 + 1.05, x0 + 3.14, y0 + 1.05, color=CORAL)

    pill(ax, x0 + 5.04, y0 + 0.25, 3.24, 0.34, "Overfits & Leaks Future",
         fc=CORAL_LIGHT, tc=CORAL, ec="#F1B8AE", fs=8.8, icon="cross")
    ax.text(x0 + 0.16, y0 + 0.25, "Reuse breaks validation",
            fontsize=9.0, color=SUBTLE, va="center", zorder=4)

    # ---------- PANEL (c): Firewall + Full Retraining ----------
    x0, y0 = positions[2]
    rbox(ax, x0, y0, pw, ph, fc="#FFFFFF", ec=BORDER, lw=1.15, ls="--", r=0.14, z=1)
    ax.text(x0 + 0.16, y0 + ph - 0.22, "(c) Fresh Cohort + Retraining",
            fontsize=10.8, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(x0 + pw - 0.16, y0 + ph - 0.22, "Refit Perturbation",
            fontsize=9.6, color=SUBTLE, ha="right", va="center", style="italic", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.42, y0 + ph - 0.42],
            color="#E2E8F0", lw=0.8, zorder=2)

    rbox(ax, x0 + 0.16, y0 + 0.62, 1.32, 0.86, fc=BLUE_LIGHT, ec=BLUE, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 0.82, y0 + 1.22, "Fresh", fontsize=9.8, fontweight="bold",
            color=BLUE_DARK, ha="center", va="center", zorder=4)
    ax.text(x0 + 0.82, y0 + 0.86, r"$\mathcal{E}_r$ Split", fontsize=9.6, color=INK, ha="center", va="center", zorder=4)

    rbox(ax, x0 + 1.80, y0 + 0.62, 2.02, 0.86, fc=CORAL_LIGHT, ec=CORAL, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 2.81, y0 + 1.22, r"Refit $[X, f_{\mathrm{null}}]$",
            fontsize=9.6, fontweight="bold", color=CORAL, ha="center", va="center", zorder=4)
    ax.text(x0 + 2.81, y0 + 0.86, "Shifts Tree Splits", fontsize=9.3, color=INK, ha="center", va="center", zorder=4)
    arrow(ax, x0 + 1.50, y0 + 1.05, x0 + 1.78, y0 + 1.05, color=MUTED)

    rbox(ax, x0 + 4.10, y0 + 0.54, 2.54, 1.00, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(x0 + 5.37, y0 + 1.36, "22.5% FWER (18/80)", fontsize=8.8,
            fontweight="bold", color=CORAL, ha="center", va="center", zorder=4)
    bx0 = x0 + 4.26
    ax.add_patch(patches.Rectangle((bx0, y0 + 0.90), 1.30, 0.24, facecolor=CORAL, alpha=0.85, zorder=4))
    ax.plot([bx0 + 0.86, bx0 + 0.86], [y0 + 0.80, y0 + 1.20], color=INK, ls="--", lw=1.1, zorder=5)
    ax.text(bx0 + 0.86, y0 + 0.68, r"$\alpha{=}15\%$", fontsize=8.9, color=INK, ha="center", va="center", zorder=5)
    ax.text(bx0 + 1.38, y0 + 1.02, "22.5%", fontsize=9.0, fontweight="bold", color=CORAL, va="center", zorder=5)
    arrow(ax, x0 + 3.84, y0 + 1.05, x0 + 4.08, y0 + 1.05, color=CORAL)

    pill(ax, x0 + 4.96, y0 + 0.25, 3.36, 0.34, "Split Alone Is Insufficient",
         fc=CORAL_LIGHT, tc=CORAL, ec="#F1B8AE", fs=8.8, icon="cross")
    ax.text(x0 + 0.16, y0 + 0.25, "Null perturbs GBDT risk",
            fontsize=9.0, color=SUBTLE, va="center", zorder=4)

    # ---------- PANEL (d): CHRONO-RSI (Ours) ----------
    x0, y0 = positions[3]
    rbox(ax, x0, y0, pw, ph, fc="#FAFCFF", ec=BLUE, lw=1.6, ls="-", r=0.14, z=1)
    ax.text(x0 + 0.16, y0 + ph - 0.22, "(d) CHRONO-RSI (Ours)",
            fontsize=11.0, fontweight="bold", color=BLUE_DARK, va="center", zorder=4)
    ax.text(x0 + pw - 0.16, y0 + ph - 0.22, "Audited & Compact",
            fontsize=9.6, color=TEAL, ha="right", va="center", fontweight="bold", zorder=4)
    ax.plot([x0 + 0.14, x0 + pw - 0.14], [y0 + ph - 0.42, y0 + ph - 0.42],
            color="#BFDBFE", lw=0.9, zorder=2)

    stages = [
        (x0 + 0.14, 1.46, AMBER_LIGHT, AMBER, "PIT DSL",     "0 Crash\n0/936 PIT"),
        (x0 + 1.82, 1.46, BLUE_LIGHT,  BLUE,  "ExTS Swap",   "Matched\nLem. 1"),
        (x0 + 3.50, 1.56, TEAL_LIGHT,  TEAL,  "MatchBonf*",  "0/16 Ext.\nNull DBs"),
        (x0 + 5.28, 1.38, PLUM_LIGHT,  PLUM,  "Compact",     "9.8x 8-DB\n1.98f Ext."),
    ]
    for i, (sx, sw, fc, ec, t1, t2) in enumerate(stages):
        rbox(ax, sx, y0 + 0.56, sw, 0.96, fc=fc, ec=ec, lw=1.05, r=0.10, z=3)
        ax.text(sx + sw / 2, y0 + 1.29, t1, fontsize=9.2, fontweight="bold",
                color=INK, ha="center", va="center", zorder=4)
        ax.text(sx + sw / 2, y0 + 0.85, t2, fontsize=8.8, color=MUTED, ha="center", va="center", zorder=4)
        if i < len(stages) - 1:
            nx = stages[i + 1][0]
            arrow(ax, sx + sw + 0.02, y0 + 1.04, nx - 0.02, y0 + 1.04, color=BLUE_DARK, lw=1.2)

    pill(ax, x0 + 4.42, y0 + 0.25, 4.44, 0.34, "ExTS-M* (Full): Audited & Compact",
         fc=TEAL_LIGHT, tc=TEAL, ec="#8DD3C7", fs=8.8, icon="check")
    ax.text(x0 + 0.16, y0 + 0.25, r"$\mathrm{FDR}_{H_0^{\mathrm{pair}}}$, $O(R)$",
            fontsize=8.9, color=BLUE_DARK, fontweight="bold", va="center", zorder=4)

    plt.tight_layout(pad=0.10)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig0_motivation.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig0_motivation.pdf/png")


def draw_method_arch_fig(out_dir):
    """
    Figure 2: Publication-grade Two-Tier Architecture (9.2 x 2.95 in).
    Included at 0.98\\textwidth (~6.86 in) -> scale 0.746 -> all labels >= 6.4 pt, ZERO box overflow!
    """
    fig, ax = plt.subplots(figsize=(9.2, 2.95), dpi=300)
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 5.65)
    ax.axis("off")

    # ==================== TOP TIER: DUAL-LOOP OVERVIEW ====================
    ty0, th = 2.90, 2.68
    rbox(ax, 0.08, ty0, 13.64, th, fc="#FFFFFF", ec=BORDER, lw=1.2, ls="--", r=0.16, z=1)

    ax.text(0.26, ty0 + th - 0.23, "Dual-Loop Relational Feature Discovery",
            fontsize=10.8, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(6.00, ty0 + th - 0.23, r"$\S$4.1–$\S$4.4",
            fontsize=9.4, color=MUTED, va="center", zorder=4)

    lx = 7.75
    for col, lbl, step in [
        (AMBER, "PIT SQL", 1.56),
        (BLUE,  "Probe",   1.38),
        (TEAL,  "e-Gate",  1.48),
        (PLUM,  "LODO",    1.25),
    ]:
        ax.add_patch(patches.Rectangle((lx, ty0 + th - 0.30), 0.20, 0.15, facecolor=col, zorder=4))
        ax.text(lx + 0.26, ty0 + th - 0.23, lbl, fontsize=9.2, color=MUTED, va="center", zorder=4)
        lx += step

    ax.plot([0.20, 13.60], [ty0 + th - 0.42, ty0 + th - 0.42], color="#E2E8F0", lw=0.85, zorder=2)

    # --- Node 1: Multi-Table DB & Cohort Partition ---
    rbox(ax, 0.22, ty0 + 0.86, 2.04, 1.30, fc=BG_CARD, ec=BORDER, lw=1.0, r=0.12, z=3)
    draw_db_icon(ax, 0.56, ty0 + 1.77, scale=0.66, color=BLUE)
    ax.text(1.48, ty0 + 1.79, "Relational\nDB", fontsize=9.8, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    cohort_cols = ["#94A3B8", BLUE, "#60A5FA", "#93C5FD", "#BFDBFE"]
    cohort_lbls = [r"$\mathcal{E}_0$", r"$\mathcal{E}_1$", r"$\mathcal{E}_2$", "..", r"$\mathcal{E}_R$"]
    for i, (cc, cl) in enumerate(zip(cohort_cols, cohort_lbls)):
        cx = 0.31 + i * 0.375
        rbox(ax, cx, ty0 + 1.15, 0.34, 0.30, fc=cc, ec="white", lw=0.6, r=0.05, z=4)
        ax.text(cx + 0.17, ty0 + 1.30, cl, fontsize=9.5, fontweight="bold",
                color="white" if i < 2 else INK, ha="center", va="center", zorder=5)
    ax.text(1.24, ty0 + 0.99, "MD5 Firewall", fontsize=9.5, color=SUBTLE, ha="center", va="center", zorder=4)

    # --- Node 2: LLM Proposer ---
    rbox(ax, 2.58, ty0 + 0.86, 2.30, 1.30, fc=AMBER_LIGHT, ec=AMBER, lw=1.05, r=0.12, z=3)
    ax.text(3.73, ty0 + 1.98, "LLM Proposer", fontsize=10.0, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rbox(ax, 2.69, ty0 + 1.40, 2.08, 0.40, fc="#FFFFFF", ec="#E6C28B", lw=0.8, r=0.08, z=4)
    ax.text(3.73, ty0 + 1.60, r"Folds on $\mathcal{E}_{\mathrm{exp}}$",
            fontsize=9.8, color=INK, ha="center", va="center", zorder=5)
    rbox(ax, 2.69, ty0 + 0.93, 2.08, 0.40, fc="#FFFFFF", ec="#E6C28B", lw=0.8, r=0.08, z=4)
    ax.text(3.73, ty0 + 1.13, r"$C{\leq}6$ Typed ASTs",
            fontsize=8.9, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    arrow(ax, 2.28, ty0 + 1.51, 2.56, ty0 + 1.51, color=MUTED, lw=1.2)

    # --- Node 3: Typed PIT Compiler & Audit ---
    rbox(ax, 5.20, ty0 + 0.86, 2.50, 1.30, fc="#FFFBF4", ec=AMBER, lw=1.05, r=0.12, z=3)
    ax.text(6.45, ty0 + 1.98, "PIT Compiler", fontsize=9.8, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rbox(ax, 5.31, ty0 + 1.40, 2.28, 0.40, fc="#FFFFFF", ec=BORDER, lw=0.8, r=0.08, z=4)
    ax.text(6.45, ty0 + 1.60, "ts<=cut; TieBrk", fontsize=8.8,
            family="monospace", color=INK, ha="center", va="center", zorder=5)
    rbox(ax, 5.31, ty0 + 0.93, 2.28, 0.40, fc=TEAL_LIGHT, ec="#8DD3C7", lw=0.8, r=0.08, z=4)
    ax.text(6.45, ty0 + 1.13, r"3-Way & $|r|{\leq}.99$",
            fontsize=9.0, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
    arrow(ax, 4.90, ty0 + 1.51, 5.18, ty0 + 1.51, color=MUTED, lw=1.2)

    # --- Node 4: Fresh Verification ---
    rbox(ax, 8.02, ty0 + 0.86, 2.86, 1.30, fc=BLUE_LIGHT, ec=BLUE, lw=1.15, r=0.12, z=3)
    ax.text(9.45, ty0 + 1.98, r"Fresh Test ($\mathcal{E}_r$)", fontsize=10.0,
            fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=4)
    rbox(ax, 8.13, ty0 + 1.40, 2.64, 0.40, fc="#FFFFFF", ec=BLUE, lw=0.85, r=0.08, z=4)
    badge(ax, 8.33, ty0 + 1.60, "1", fc=BLUE, r=0.14, fs=9.6, z=5)
    ax.text(9.62, ty0 + 1.60, "Paired-Swap", fontsize=9.8,
            fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    rbox(ax, 8.13, ty0 + 0.93, 2.64, 0.40, fc="#FFFFFF", ec=TEAL, lw=0.85, r=0.08, z=4)
    badge(ax, 8.33, ty0 + 1.13, "2", fc=TEAL, r=0.14, fs=9.6, z=5)
    ax.text(9.62, ty0 + 1.13, "Match* / e-BH", fontsize=9.8,
            fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    arrow(ax, 7.72, ty0 + 1.51, 8.00, ty0 + 1.51, color=BLUE_DARK, lw=1.25)

    # --- Node 5: Survivors & LODO ---
    rbox(ax, 11.20, ty0 + 0.86, 2.38, 1.30, fc=PLUM_LIGHT, ec=PLUM, lw=1.05, r=0.12, z=3)
    ax.text(12.39, ty0 + 1.98, "Admit & LODO", fontsize=10.0, fontweight="bold",
            color=PLUM, ha="center", va="center", zorder=4)
    rbox(ax, 11.31, ty0 + 1.40, 2.16, 0.40, fc="#FFFFFF", ec="#C8B6E2", lw=0.8, r=0.08, z=4)
    ax.text(12.39, ty0 + 1.60, r"Admit ($\mathcal{R}_r$)",
            fontsize=9.8, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
    rbox(ax, 11.31, ty0 + 0.93, 2.16, 0.40, fc="#FFFFFF", ec="#C8B6E2", lw=0.8, r=0.08, z=4)
    ax.text(12.39, ty0 + 1.13, r"Templates $\mathcal{M}_t$",
            fontsize=9.8, fontweight="bold", color=PLUM, ha="center", va="center", zorder=5)
    arrow(ax, 10.90, ty0 + 1.51, 11.18, ty0 + 1.51, color=TEAL, lw=1.25)

    # --- Feedback Loops ---
    ax.plot([9.45, 9.45, 3.73, 3.73], [ty0 + 0.84, ty0 + 0.56, ty0 + 0.56, ty0 + 0.82],
            color=BLUE, lw=1.15, ls="-", zorder=3)
    arrow(ax, 3.73, ty0 + 0.60, 3.73, ty0 + 0.85, color=BLUE, lw=1.15)
    pill(ax, 6.59, ty0 + 0.56, 6.20, 0.27,
         r"Inner Loop: Retire $\mathcal{E}_r \to \mathcal{H}_r$, Advance $\mathcal{E}_{r+1}$",
         fc=BLUE_LIGHT, tc=BLUE_DARK, ec="#BFDBFE", fs=9.4, bold=True)

    ax.plot([12.39, 12.39, 3.16, 3.16], [ty0 + 0.84, ty0 + 0.16, ty0 + 0.16, ty0 + 0.82],
            color=PLUM, lw=1.1, ls="--", zorder=2)
    arrow(ax, 3.16, ty0 + 0.24, 3.16, ty0 + 0.85, color=PLUM, lw=1.1, ls="--")
    pill(ax, 8.15, ty0 + 0.16, 7.60, 0.27,
         r"Outer Loop (LODO): Source-Only Warm-Start $\mathcal{D}'$ (0 LLM)",
         fc=PLUM_LIGHT, tc=PLUM, ec="#D8C9EE", fs=9.4, bold=True)

    # ==================== BOTTOM-LEFT (1): FIXED VS SWAPPED PROBE ====================
    bx1, by0, bw, bh = 0.08, 0.08, 6.68, 2.70
    rbox(ax, bx1, by0, bw, bh, fc="#FFFFFF", ec=BLUE, lw=1.2, ls="-", r=0.16, z=1)
    badge(ax, bx1 + 0.28, by0 + bh - 0.25, "1", fc=BLUE, r=0.16, fs=10.2, z=5)
    ax.text(bx1 + 0.54, by0 + bh - 0.25, "Frozen Paired-Swap Probe",
            fontsize=11.0, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(bx1 + bw - 0.16, by0 + bh - 0.25, r"$\S$4.2 | Lem. 1",
            fontsize=9.8, color=BLUE_DARK, ha="right", va="center", fontweight="bold", zorder=4)
    ax.plot([bx1 + 0.14, bx1 + bw - 0.14], [by0 + bh - 0.46, by0 + bh - 0.46],
            color="#DBEAFE", lw=0.9, zorder=2)

    # Left: FIXED on E_exp
    rbox(ax, bx1 + 0.14, by0 + 0.47, 1.98, 1.64, fc=SLATE_LIGHT, ec=MUTED, lw=0.95, r=0.10, z=3)
    ax.text(bx1 + 1.13, by0 + 1.88, "FIXED (" + r"$\mathcal{E}_{\mathrm{exp}}$)", fontsize=9.6, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(bx1 + 1.13, by0 + 1.48, r"Frozen $z_b$", fontsize=9.6, color=BLUE_DARK, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(bx1 + 1.13, by0 + 1.10, r"$f_i^\perp$, 1-D $h_i$", fontsize=9.6, color=INK, ha="center", va="center", zorder=4)
    ax.text(bx1 + 1.13, by0 + 0.72, r"$(a_p,b_p){\subset}\mathcal{E}_r$", fontsize=9.6, color=MUTED, ha="center", va="center", zorder=4)

    # Center: SWAPPED updates (visual aligned vs swapped!)
    rbox(ax, bx1 + 2.34, by0 + 0.47, 2.38, 1.64, fc="#FFFFFF", ec=BLUE, lw=0.95, r=0.10, z=3)
    ax.text(bx1 + 3.53, by0 + 1.88, r"SWAP $u_a{\leftrightarrow}u_b$", fontsize=9.8, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    rbox(ax, bx1 + 2.44, by0 + 1.34, 0.96, 0.36, fc=BLUE_LIGHT, ec=BLUE, lw=0.75, r=0.06, z=4)
    ax.text(bx1 + 2.92, by0 + 1.52, r"$z_a{+}u_a$", fontsize=9.8, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=5)
    rbox(ax, bx1 + 3.66, by0 + 1.34, 0.96, 0.36, fc=AMBER_LIGHT, ec=AMBER, lw=0.75, r=0.06, z=4)
    ax.text(bx1 + 4.14, by0 + 1.52, r"$z_a{+}u_b$", fontsize=9.8, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    rbox(ax, bx1 + 2.44, by0 + 0.90, 0.96, 0.36, fc=BLUE_LIGHT, ec=BLUE, lw=0.75, r=0.06, z=4)
    ax.text(bx1 + 2.92, by0 + 1.08, r"$z_b{+}u_b$", fontsize=9.8, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=5)
    rbox(ax, bx1 + 3.66, by0 + 0.90, 0.96, 0.36, fc=AMBER_LIGHT, ec=AMBER, lw=0.75, r=0.06, z=4)
    ax.text(bx1 + 4.14, by0 + 1.08, r"$z_b{+}u_a$", fontsize=9.8, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    ax.text(bx1 + 3.53, by0 + 1.30, r"$\leftrightarrow$", fontsize=10.2, fontweight="bold", color=MUTED, ha="center", va="center", zorder=5)
    ax.text(bx1 + 3.53, by0 + 0.66, "Aligned vs. Swap", fontsize=9.6, fontweight="bold", color=MUTED, ha="center", va="center", zorder=5)
    arrow(ax, bx1 + 2.13, by0 + 1.29, bx1 + 2.32, by0 + 1.29, color=BLUE, lw=1.2)

    # Right: Exact Symmetry Output
    rbox(ax, bx1 + 4.94, by0 + 0.47, 1.60, 1.64, fc=TEAL_LIGHT, ec=TEAL, lw=1.0, r=0.10, z=3)
    ax.text(bx1 + 5.74, by0 + 1.88, "Exact Sign", fontsize=10.0, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)
    ax.text(bx1 + 5.74, by0 + 1.40, r"$D_p{\mapsto}{-}D_p$", fontsize=10.4, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(bx1 + 5.74, by0 + 0.88, "Log-Odds /\nHuber TV", fontsize=9.6, color=MUTED, ha="center", va="center", zorder=4)
    arrow(ax, bx1 + 4.74, by0 + 1.29, bx1 + 4.92, by0 + 1.29, color=TEAL, lw=1.2)

    ax.text(bx1 + bw / 2, by0 + 0.21,
            "Frozen base & adapter; only pair updates swap",
            fontsize=10.0, color=SUBTLE, ha="center", va="center", zorder=4)

    # ==================== BOTTOM-RIGHT (2): CALIBRATED GATE ====================
    bx2 = 7.04
    rbox(ax, bx2, by0, bw, bh, fc="#FFFFFF", ec=TEAL, lw=1.2, ls="-", r=0.16, z=1)
    badge(ax, bx2 + 0.28, by0 + bh - 0.25, "2", fc=TEAL, r=0.16, fs=10.2, z=5)
    ax.text(bx2 + 0.54, by0 + bh - 0.25, "Step-Calibrated Gate",
            fontsize=11.0, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(bx2 + bw - 0.16, by0 + bh - 0.25, r"$\S$4.3 | Thms. 1–2",
            fontsize=9.8, color=TEAL, ha="right", va="center", fontweight="bold", zorder=4)
    ax.plot([bx2 + 0.14, bx2 + bw - 0.14], [by0 + bh - 0.46, by0 + bh - 0.46],
            color="#CCFBF1", lw=0.9, zorder=2)

    rbox(ax, bx2 + 0.14, by0 + 0.47, 1.88, 1.64, fc=BG_CARD, ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(bx2 + 1.08, by0 + 1.88, "Sign-Flip", fontsize=9.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 1.08, by0 + 1.44, r"$p_i^{\mathrm{rand}}$ ($B{=}20$K)", fontsize=9.0, color=BLUE_DARK, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(bx2 + 1.08, by0 + 1.04, r"Exact ($P_{\mathrm{nz}}{\leq}14$)", fontsize=8.8, color=INK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 1.08, by0 + 0.70, "OS-Seed MC", fontsize=9.0, color=MUTED, ha="center", va="center", zorder=4)

    rbox(ax, bx2 + 2.22, by0 + 0.47, 2.08, 1.64, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.10, z=3)
    ax.text(bx2 + 3.26, by0 + 1.92, "MDL Calib.", fontsize=9.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    gx0, gx1 = bx2 + 2.36, bx2 + 4.16
    gy0, gy1 = by0 + 0.86, by0 + 1.72
    cap_y = gy0 + 0.62
    ax.plot([gx0, gx1], [gy0, gy0], color=BORDER, lw=0.85, zorder=4)
    ax.plot([gx0, gx0], [gy0, gy1], color=BORDER, lw=0.85, zorder=4)
    ax.plot([gx0, gx1], [cap_y, cap_y], color=CORAL, ls=":", lw=1.2, zorder=4)
    ax.text(gx0 + 0.06, cap_y + 0.14, r"Cap $M/\alpha$", fontsize=8.9, fontweight="bold", color=CORAL, va="center", zorder=5)
    sx_pts = np.array([0.00, 0.24, 0.24, 0.44, 0.44, 0.62, 0.62, 0.76, 0.76, 1.00])
    sy_pts = gy0 + np.array([0.02, 0.02, 0.14, 0.14, 0.26, 0.26, 0.40, 0.40, 0.56, 0.56])
    t_arr = np.linspace(0, 1, 24)
    null_y = gy0 + 0.05 + 0.025 * np.sin(9 * t_arr)
    ax.plot(gx0 + sx_pts * (gx1 - gx0), sy_pts, color=TEAL, lw=2.1, zorder=5)
    ax.plot(gx0 + t_arr * (gx1 - gx0), null_y, color=SUBTLE, lw=1.35, ls="--", zorder=5)
    ax.text(gx0 + 0.36 * (gx1 - gx0), gy0 + 0.36, "Sig.", fontsize=8.9, fontweight="bold", color=TEAL, ha="right", va="center", zorder=6)
    ax.text(gx1 - 0.03, gy0 + 0.11, "Null", fontsize=8.9, color=SUBTLE, ha="right", va="bottom", zorder=6)
    ax.text(bx2 + 3.26, by0 + 0.64, "No Boost (Eq. 5)", fontsize=8.8, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    arrow(ax, bx2 + 2.04, by0 + 1.29, bx2 + 2.20, by0 + 1.29, color=MUTED, lw=1.2)

    rbox(ax, bx2 + 4.50, by0 + 0.47, 2.04, 1.64, fc=TEAL_LIGHT, ec=TEAL, lw=1.0, r=0.10, z=3)
    ax.text(bx2 + 5.52, by0 + 1.88, "e-Gates", fontsize=9.6, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)
    ax.text(bx2 + 5.52, by0 + 1.44, "Exact-TS M*", fontsize=9.4, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(bx2 + 5.52, by0 + 1.10, "e-LOND / e-BH*", fontsize=8.8, color=MUTED, ha="center", va="center", zorder=4)
    ax.text(bx2 + 5.52, by0 + 0.74, r"$\mathrm{FDR}_{H_0^{\mathrm{pair}}}{\leq}\alpha$", fontsize=9.8, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=4)
    arrow(ax, bx2 + 4.32, by0 + 1.29, bx2 + 4.48, by0 + 1.29, color=TEAL, lw=1.2)

    ax.text(bx2 + bw / 2, by0 + 0.21,
            r"Tests $H_0^{\mathrm{pair}}$ symmetry; set utility audited on test",
            fontsize=9.2, color=SUBTLE, ha="center", va="center", zorder=4)

    plt.tight_layout(pad=0.10)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig0_method_arch.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig0_method_arch.pdf/png")


if __name__ == "__main__":
    out_dir = "paper/figures"
    os.makedirs(out_dir, exist_ok=True)
    draw_motivation_fig(out_dir)
    draw_method_arch_fig(out_dir)
