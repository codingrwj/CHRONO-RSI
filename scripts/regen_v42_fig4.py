#!/usr/bin/env python3
"""Regenerate high-legibility Figure 4 (`fig3_meta_and_efficiency_v7.pdf/png`):
  (a) Per-DB Prospective Resolution Floor vs. Utility Delta & Serving Cost (All 16 External DBs):
      Connects Theorem 1's exact finite-pair resolution floor (2^{-P_nz} > alpha_k, P_nz <= 10)
      directly to observed ExTS-M* - WF-T(2.0) utility differences and 4-thread serving speedups.
  (b) Paired DB-Level 95% Bootstrap CIs for Final Full Policies + V42 16-DB NoFeedback Ablation.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

FIG_DIR = Path("paper/figures")
V40 = json.loads(Path("data_cache/kdd2027_v40/summary_v40_master.json").read_text())
V42_RES = json.loads(Path("data_cache/kdd2027_v42/summary_v42_resolution_floor_16db.json").read_text())
V42_NOFB = json.loads(Path("data_cache/kdd2027_v42/prospective_16db_nofeedback/summary_v42_prospective_16db_nofeedback.json").read_text())
V43_PILOT = json.loads(Path("data_cache/kdd2027_v43/summary_v43_pilot_router.json").read_text())

INK = "#1E293B"
SLATE = "#64748B"
PLUM = "#7C3AED"
TEAL = "#0D9488"
BLUE = "#2563EB"
CORAL = "#DC2626"
AMBER = "#D97706"
GREEN = "#15803D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.75,
})


def draw_fig4() -> None:
    rows = V40["databases"]
    res_rows = V42_RES["per_db"]

    def _paired_ci(ka: str, kb: str, seed: int = 42):
        da = np.array([r["arms"][ka]["lgb_pp"] - r["arms"][kb]["lgb_pp"] for r in rows], dtype=np.float64)
        rng = np.random.default_rng(seed)
        boot = np.mean(rng.choice(da, size=(10000, len(da)), replace=True), axis=1)
        return float(np.mean(da)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), float(np.median(da))

    fig, axes = plt.subplots(
        1, 2, figsize=(8.4, 2.32), dpi=300,
        gridspec_kw={"width_ratios": [1.14, 1.00], "wspace": 0.56},
    )

    # ---- Panel (a): Per-DB Resolution Floor vs Utility Delta & Serving Speedup (All 16 Prospective DBs) ----
    ax = axes[0]
    # Exact unweighted floor at M=36, alpha=0.15: alpha/(M*H_M)=0.0009981 -> P_nz<=9 (2^-9=0.001953)
    # MDL-weighted cutoff alpha_k~0.00088 also blocks P_nz=10 (2^-10=0.000977); causal R1 pilot threshold at 30
    ax.axvspan(6.2, 9.5, color="#FEE2E2", alpha=0.76, zorder=1)
    ax.axvline(9.5, color=CORAL, ls="--", lw=0.95, zorder=2)
    ax.axvspan(9.5, 30.0, color="#FEF3C7", alpha=0.38, zorder=1)
    ax.axvline(30.0, color=GREEN, ls=":", lw=1.05, zorder=2)
    ax.axhline(0.0, color=INK, ls="--", lw=0.85, alpha=0.75, zorder=2)

    ax.text(7.65, -31.0, "Unw. floor ($P_{\\mathrm{nz}}\\leq 9$)", fontsize=8.0, color=CORAL,
            fontweight="bold", ha="center", va="center", rotation=90, zorder=4)
    ax.text(28.5, 22.8, "R1 pilot ($\\theta{=}30$)", fontsize=7.6, color=GREEN,
            fontweight="bold", ha="right", va="top", zorder=4,
            bbox=dict(boxstyle="round,pad=0.04", fc="#FEF3C7", ec="none", alpha=0.88))

    # Categorize each of the 16 DBs cleanly by serving speedup / abstention regime
    for r in res_rows:
        x = max(float(r["pnz_med"]), 8.0)
        y = float(r["delta_vs_wft2_pp"])
        sm = float(r["exm_serve_med_ms"])
        sw = float(r["wft2_serve_med_ms"])
        incap = float(r["incap_mdl_pct"])
        abst = int(r["abst_runs"])

        if abst >= 2 and incap >= 10.0:
            col, mk, sz = CORAL, "X", 74
        elif sm <= 0.0 and sw >= 0.0:
            col, mk, sz = AMBER, "D", 46
        elif sw / max(sm, 1e-6) >= 3.0:
            col, mk, sz = TEAL, "o", 74
        elif sw / max(sm, 1e-6) >= 1.05:
            col, mk, sz = BLUE, "o", 52
        else:
            col, mk, sz = AMBER, "D", 46

        ax.scatter([x], [y], s=sz, color=col, marker=mk, edgecolor="white", lw=0.75, zorder=5)

    # Legend proxies (exact match to all 4 marker types: 5 + 5 + 3 + 3 = 16 DBs!)
    ax.scatter([], [], s=58, color=TEAL, marker="o", edgecolor="white", lw=0.6, label=r"$\geq 3\times$ faster srv (5)")
    ax.scatter([], [], s=44, color=BLUE, marker="o", edgecolor="white", lw=0.6, label=r"$1.1$–$1.2\times$ faster (5)")
    ax.scatter([], [], s=42, color=AMBER, marker="D", edgecolor="white", lw=0.6, label=r"$\approx 1\times$ / abstain (3)")
    ax.scatter([], [], s=56, color=CORAL, marker="X", edgecolor="white", lw=0.6, label=r"Sparse floor (3)")

    # Crisp non-overlapping callouts for key representative DBs
    annotations = {
        "join-fma":            ("fma (38% inc.)", (9, 0), "left", CORAL),
        "join-apple-podcasts": ("podcasts (10%)", (5, 14), "left", CORAL),
        "join-bird-menu":      ("bird-menu (30%)", (-8, -11), "center", CORAL),
        "join-iowa-liquor":    ("iowa (+16.1)", (0, 8), "center", BLUE),
        "join-fec-campaign":   ("fec (-16.9)", (-10, -10), "right", BLUE),
        "join-online-retail":  ("retail (33.5$\\times$)", (12, -2), "left", TEAL),
        "join-nsf-awards":     ("nsf (14.2$\\times$)", (-4, 10), "center", TEAL),
        "join-drugsfda":       ("fda (7.4$\\times$)", (-12, -13), "right", TEAL),
        "join-foodcom":        ("foodcom", (-2, 10), "right", AMBER),
    }
    by_db = {r["db"]: r for r in res_rows}
    for db, (txt, (ox, oy), ha, col) in annotations.items():
        r = by_db[db]
        x, y = float(r["pnz_med"]), float(r["delta_vs_wft2_pp"])
        ax.annotate(
            txt, (x, y), textcoords="offset points", xytext=(ox, oy),
            fontsize=8.2, fontweight="bold" if db in ("join-fma", "join-apple-podcasts", "join-iowa-liquor", "join-online-retail") else "normal",
            color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55) if abs(ox) > 9 or abs(oy) > 9 else None,
            bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.84),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(6.2, 1300)
    ax.set_ylim(-64, 26)
    ax.set_xticks([9, 30, 100, 250, 750])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(labelsize=8.6)
    ax.set_xlabel(r"Per-DB Median Active Pairs $P_{\mathrm{nz}}$ (log)", fontsize=8.8, color=INK)
    ax.set_ylabel(r"LGB $\Delta$: ExTS-M* $-$ WF-T(2.0)", fontsize=8.8, color=INK)
    ax.set_title("(a) 16-DB Resolution Floor vs. Utility & Serving", fontsize=9.2, fontweight="bold", color=INK)
    ax.grid(alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.94, handletextpad=0.28, borderpad=0.20, labelspacing=0.14)

    # ---- Panel (b): Paired DB-Level 95% Bootstrap CIs (Final Full Policies + NoFeedback + Pilot-R1) ----
    ax = axes[1]
    nofb_c = V42_NOFB["contrasts"]["fb_minus_nofb_lgb"]
    pilot30 = [r for r in V43_PILOT["prospective_16db_pilot_grid"] if r["theta_r1"] == 30 and r["fallback"] == "w4"][0]["delta_vs_w2"]
    cmps = [
        ("WH-8: M* vs. FullRnd*",    2.64,  0.82,  4.72,  2.42, BLUE),
        ("WH-8: M* vs. DFS-2H",     -0.22, -2.02,  2.16, -0.78, BLUE),
        ("Ext-16: M* vs. FullRnd*", *_paired_ci("exts_match_full", "exts_rnd_full"), PLUM),
        ("Ext-16: M* vs. NoFeedb.", nofb_c["mean_pp"], nofb_c["boot_ci95"][0], nofb_c["boot_ci95"][1], nofb_c["med_pp"], GREEN),
        ("Ext-16: Pilot-R1 vs. WF2", pilot30["mean"], pilot30["ci95"][0], pilot30["ci95"][1], pilot30["med"], TEAL),
        ("Ext-16: M* vs. WF-T4",    *_paired_ci("exts_match_full", "wft4_full"),     AMBER),
        ("Ext-16: M* vs. WF-T2",    *_paired_ci("exts_match_full", "wft2_full"),     CORAL),
    ]
    y_pos = np.arange(len(cmps))
    for i, (lbl, m, lo, hi, med, col) in enumerate(cmps):
        ax.errorbar([m], [i], xerr=[[m - lo], [hi - m]], fmt="D", color=col, capsize=3.0, lw=1.7, ms=4.8, zorder=4)
        ax.scatter([med], [i], s=26, color="white", edgecolor=INK, lw=0.95, marker="o", zorder=5)
    ax.axvline(0.0, color=INK, ls="--", lw=1.0)
    ax.axvline(-5.0, color=CORAL, ls=":", lw=0.95)
    ax.axhline(1.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in cmps], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(-18.5, 19.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Paired LGB Diff. (norm.-gain pts; ◆ Mean, ○ Med)", fontsize=8.4, color=INK)
    ax.set_title("(b) Paired DB 95% CIs (incl. NoFB & Pilot-R1)", fontsize=9.2, fontweight="bold", color=INK)
    ax.grid(axis="x", alpha=0.25, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.subplots_adjust(left=0.07, right=0.99, top=0.87, bottom=0.20, wspace=0.56)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_meta_and_efficiency_v7.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved upgraded Figure 4 (fig3_meta_and_efficiency_v7.pdf/png)")


if __name__ == "__main__":
    draw_fig4()
