#!/usr/bin/env python3
"""Regenerate ultra-legible Figures 3 & 4 for KDD 2027 (printed font >= 8.5pt at 0.92\\textwidth).

- Figure 3 (`fig1_fdr_and_drift_v7.pdf`):
    (a) All-Null Calibration (incl. Naive Retrain task-clustered 95% CI [6.3, 41.3]%)
        & Balanced 240/Cell Hard-Null Factorial
    (b) Exact-k=1 Frontier (K*=12) + Post-Admission SQL Controls (C1-Mix / C2-Mix)
    (c) Fixed-Table Mixed Natural-Operator (18r, updated with Exact-TS FullRnd* 5.6%/3.7%)
- Figure 4 (`fig3_meta_and_efficiency_v7.pdf`):
    (a) Prospective 16-DB Rate-Matched Frontier (48 Runs/Arm: Non-Empty 4t Serving Med. vs. LGB Gain,
        annotated with realized features & 16-DB predictive-null hits)
    (b) Paired DB-Level 95% CIs (8 RelBench Warehouses + 16 Prospective External DBs at matched rates)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})

INK = "#0F172A"
SLATE = "#475569"
BLUE = "#2563EB"
TEAL = "#0D9488"
PLUM = "#7C3AED"
CORAL = "#DC2626"
AMBER = "#D97706"
INDIGO = "#4F46E5"

FIG_DIR = Path("paper/figures")
V40 = json.loads(Path("data_cache/kdd2027_v40/summary_v40_master.json").read_text())
V20 = json.loads(Path("data_cache/reports/summary_v20_codex_r11.json").read_text())


def draw_fig3() -> None:
    bhn_dir = Path("data_cache/kdd2027_v17/balanced_hard_null_v17")
    bhn_files = sorted(bhn_dir.rglob("*.json"))
    bhn_agg = {}
    for gk in ("crsi_def_a15", "bonf_exact_mdl", "bonf_nom_a15"):
        bhn_agg[gk] = {}
        for pk in ("neither", "orth_only", "match_only", "orth_match"):
            tk = tn = 0
            for p in bhn_files:
                d = json.loads(p.read_text())
                c = ((d or {}).get("cells") or {}).get(pk, {}).get(gk)
                if c:
                    tn += 1; tk += int(c.get("fwer", 0))
            bhn_agg[gk][pk] = 100.0 * tk / max(tn, 1)

    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.15), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0, 1.08], "wspace": 0.31})

    # (a) All-Null Calibration (with Task-Clustered CI for Naive Retrain) & 240/Cell Hard Nulls
    ax = axes[0]
    fx = np.arange(5)
    flbls = ["Naive\nRetr.", "None", "Orth", "Mtch", "O+M"]
    w = 0.27
    # Slot 0: Naive Retrain (22.5%, task-clustered 95% CI [6.3, 41.3]%)
    ax.bar([0], [22.5], width=0.52, color=AMBER, alpha=0.88, edgecolor="white", lw=0.5, zorder=3)
    ax.errorbar([0], [22.5], yerr=[[22.5 - 6.25], [41.25 - 22.5]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.0, zorder=5)
    ax.text(0.06, 43.0, "Clust.\n[6.3,41.3]", ha="center", va="bottom", fontsize=8.2, color=INK,
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=6)
    # Slots 1..4: 240/Cell Hard Nulls
    pks = ["neither", "orth_only", "match_only", "orth_match"]
    x4 = np.arange(1, 5)
    ax.bar(x4 - w, [bhn_agg["bonf_nom_a15"][p] for p in pks], width=w * 0.92, color=CORAL, label="NomBonf", zorder=3)
    ax.bar(x4,     [bhn_agg["bonf_exact_mdl"][p] for p in pks], width=w * 0.92, color=PLUM, label="Match*", zorder=3)
    ax.bar(x4 + w, [bhn_agg["crsi_def_a15"][p] for p in pks], width=w * 0.92, color=BLUE, label="Def.e-BH", zorder=3)
    ax.axvline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.axhline(15.0, color=INK, ls="--", lw=0.95)
    ax.set_xticks(fx)
    ax.set_xticklabels(flbls, fontsize=8.8)
    ax.tick_params(axis="y", labelsize=8.8)
    ax.set_ylim(0, 58.0)
    ax.set_ylabel("Run Any-Null FWER (%)", fontsize=9.2, color=INK)
    ax.set_title("(a) Retrain CI & 240/Cell Nulls", fontsize=9.6, fontweight="bold", color=INK)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, handlelength=0.85, borderpad=0.2, labelspacing=0.14)

    # (b) Exact-k=1 Frontier (K*=12)
    ax = axes[1]
    fr12 = V20["exact_frontier_reconciled_v20"].get("12") or V20["exact_frontier_reconciled_v20"].get(12)
    pts = [
        ("bonf_exact_mdl", "Match*",   PLUM,   "s", (6, -4)),
        ("elond_u_a15",    "eL(.15)",  BLUE,   "o", (-44, -3)),
        ("nodef_a15",      "NoD(.15)", INDIGO, "P", (-18, 9)),
        ("crsi_def_a15",   "Def(.15)", TEAL,   "D", (6, -12)),
        ("bonf_nom_a15",   "NomB",     CORAL,  "^", (6, 6)),
        ("crsi_def_a35",   "Def(.35)", AMBER,  "D", (-50, -4)),
    ]
    all_tps = [fr12[g]["tp"] for g, *_ in pts if g in fr12]
    all_fdps = [fr12[g]["mean_fdp"] for g, *_ in pts if g in fr12]
    for gk, lbl, col, mk, (ox, oy) in pts:
        r = fr12.get(gk)
        if not r:
            continue
        ax.scatter([r["mean_fdp"]], [r["tp"]], s=50, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=5)
        ax.annotate(lbl, (r["mean_fdp"], r["tp"]), textcoords="offset points", xytext=(ox, oy),
                    fontsize=8.6, fontweight="bold" if gk in ("bonf_exact_mdl", "crsi_def_a15") else "normal", color=col)
    ax.set_xlabel("Mean Trial Planted FDP (%)", fontsize=9.2, color=INK)
    ax.set_ylabel("True Pos. (/288)", fontsize=9.2, color=INK)
    ax.set_title(r"(b) Planted Frontier ($K^*{=}12$, $k{=}1$)", fontsize=9.5, fontweight="bold", color=INK)
    ax.tick_params(labelsize=8.8)
    ax.set_xlim(-1.5, max(7.4, max(all_fdps) + 1.8))
    ax.set_ylim(min(all_tps) - 4.8, max(all_tps) + 5.5)
    ax.grid(alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (c) Fixed-Table Mixed Natural-Operator (18r) — updated with Exact-TS FullRnd* (5.6% All / 3.7% A+B)!
    ax = axes[2]
    mix_bars = [
        ("CAAFE",  61.5, 48.0, CORAL),
        ("Pos5",   36.3, 36.3, AMBER),
        ("Nom",    10.2,  5.6, "#EA580C"),
        ("ExTS*",   6.5,  5.6, PLUM),
        ("Rnd*",    5.6,  3.7, TEAL),
        ("FS-M*",   3.7,  1.9, BLUE),
    ]
    xm = np.arange(len(mix_bars))
    y_all = [b[1] for b in mix_bars]
    y_ab = [b[2] for b in mix_bars]
    cols = [b[3] for b in mix_bars]
    w2 = 0.38
    ax.bar(xm - w2 / 2, y_all, width=w2 * 0.92, color=cols, alpha=0.92, edgecolor="white", lw=0.4, label="All (A+B+C)", zorder=3)
    ax.bar(xm + w2 / 2, y_ab,  width=w2 * 0.92, color=cols, alpha=0.36, edgecolor=INK, lw=0.45, hatch="//", label="A+B Only", zorder=3)
    ax.axhline(15.0, color=INK, ls="--", lw=0.95, zorder=2)
    for idx_b, (bx, by) in enumerate(zip(xm - w2 / 2, y_all)):
        yt = by + 2.0 if by > 25.0 else (17.2 if by >= 9.0 else by + 1.8)
        fw = "bold" if idx_b in (3, 4) else "normal"
        ax.text(bx, yt, f"{by:.0f}%" if by > 25 else f"{by:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight=fw, color=INK, zorder=5)
    ax.set_xticks(xm)
    ax.set_xticklabels([b[0] for b in mix_bars], fontsize=8.6)
    ax.tick_params(axis="y", labelsize=8.8)
    ax.set_ylim(0, 77.0)
    ax.set_ylabel("Mean Trial Planted FDP (%)", fontsize=9.0, color=INK)
    ax.set_title("(c) Fixed-Table Mixed (18r)", fontsize=9.6, fontweight="bold", color=INK)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, handlelength=0.85, borderpad=0.2, labelspacing=0.14)

    plt.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.20, wspace=0.30)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_fdr_and_drift_v7.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_fig4() -> None:
    rows = V40["databases"]

    def _arm_summary(k: str):
        lgbs = [r["arms"][k]["lgb_pp"] for r in rows]
        srvs = [x for r in rows for x in r["arms"][k]["serve_ms_runs"]]
        nz = [x for x in srvs if x > 0]
        return float(np.mean(lgbs)), float(np.median(nz))

    def _paired_ci(ka: str, kb: str, seed: int = 42):
        da = np.array([r["arms"][ka]["lgb_pp"] - r["arms"][kb]["lgb_pp"] for r in rows], dtype=np.float64)
        rng = np.random.default_rng(seed)
        boot = np.mean(rng.choice(da, size=(10000, len(da)), replace=True), axis=1)
        return float(np.mean(da)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), float(np.median(da))

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.38), dpi=300, gridspec_kw={"width_ratios": [1.14, 1.02], "wspace": 0.44})

    # (a) Prospective 16-DB Full Unconditional Frontier (48 Runs/Arm): Non-Empty 4t Serving Med (ms, log) vs LGB Gain
    ax = axes[0]
    frontier_pts = [
        ("exts_match_full",   "ExTS-M* (1.98f, 0/16)",   PLUM,   "s", 74, (9, -3)),
        ("exts_def_full",     "ExTS-Def* (3.04f, 0/16)", TEAL,   "D", 66, (-20, 11)),
        ("exts_rnd_full",     "FullRnd* (1.88f, 0/16)",  BLUE,   "^", 54, (9, -3)),
        ("exts_rnd_def_full", "Rnd-Def* (3.23f, 1/16)",  INDIGO, "v", 54, (9, -4)),
        ("wft4_full",         "WF-T4 (3.40f, 1/16)",     AMBER,  "o", 58, (-24, 11)),
        ("wft2_full",         "WF-T2 (4.88f, 4/16)",     CORAL,  "o", 62, (9, 8)),
        ("fix4",              "Fix4 (4.00f)",            SLATE,  "P", 54, (44, -10)),
        ("dfs2h",             "DFS-2H (20.9f)",          "#334155", "X", 62, (-46, -18)),
    ]
    for k, lbl, col, mk, sz, (ox, oy) in frontier_pts:
        y, x = _arm_summary(k)
        ax.scatter([x], [y], s=sz, color=col, marker=mk, edgecolor="white", lw=0.75, zorder=5)
        ap = dict(arrowstyle="-", color="#94A3B8", lw=0.65) if k == "fix4" else None
        ax.annotate(
            lbl, (x, y), textcoords="offset points", xytext=(ox, oy),
            fontsize=8.2, fontweight="bold" if k in ("exts_match_full", "exts_def_full") else "normal",
            color=col, arrowprops=ap,
            bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.84),
            zorder=6,
        )
    ax.set_xscale("log")
    ax.set_xlim(54, 1120)
    ax.set_ylim(21.0, 46.5)
    ax.set_xticks([80, 150, 300, 750])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(labelsize=8.8)
    ax.set_xlabel("Non-Empty 4t Serving Med. (ms, log; Full)", fontsize=9.1, color=INK)
    ax.set_ylabel("16-DB LGB Norm. Gain", fontsize=9.1, color=INK)
    ax.set_title("(a) 16-DB Full Frontier (Null DBs /16)", fontsize=9.5, fontweight="bold", color=INK)
    ax.grid(alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (b) Paired DB-Level 95% Bootstrap CIs (8 WH & 16 Prospective Full Policies)
    ax = axes[1]
    cmps = [
        ("WH-8: M* vs. FullRnd*",    2.64,  0.82,  4.72,  2.42, BLUE),
        ("WH-8: M* vs. DFS-2H",     -0.22, -2.02,  2.16, -0.78, BLUE),
        ("Ext-16: M* vs. FullRnd*", *_paired_ci("exts_match_full", "exts_rnd_full"), PLUM),
        ("Ext-16: M* vs. WF-T4",    *_paired_ci("exts_match_full", "wft4_full"),     AMBER),
        ("Ext-16: M* vs. WF-T2",    *_paired_ci("exts_match_full", "wft2_full"),     CORAL),
        ("Ext-16: Def* vs. WF-T2",  *_paired_ci("exts_def_full",   "wft2_full"),     TEAL),
    ]
    y_pos = np.arange(len(cmps))
    for i, (lbl, m, lo, hi, med, col) in enumerate(cmps):
        ax.errorbar([m], [i], xerr=[[m - lo], [hi - m]], fmt="D", color=col, capsize=3.2, lw=1.7, ms=5.0, zorder=4)
        ax.scatter([med], [i], s=28, color="white", edgecolor=INK, lw=0.95, marker="o", zorder=5, label="Median" if i == 0 else None)
    ax.axvline(0.0, color=INK, ls="--", lw=1.0)
    ax.axvline(-5.0, color=CORAL, ls=":", lw=0.95)
    ax.axhline(1.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in cmps], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(-18.5, 20.5)
    ax.tick_params(axis="x", labelsize=8.8)
    ax.set_xlabel("Paired LGB Diff. (norm.-gain pts; ◆ Mean, ○ Med)", fontsize=8.5, color=INK)
    ax.set_title("(b) Paired DB-Level 95% CIs (Full Policies)", fontsize=9.4, fontweight="bold", color=INK)
    ax.grid(axis="x", alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.20, wspace=0.42)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_meta_and_efficiency_v7.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_fig3()
    draw_fig4()
    print("Regenerated crisp high-legibility Figures 3 & 4 successfully.")
