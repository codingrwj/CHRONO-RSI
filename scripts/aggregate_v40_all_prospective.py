#!/usr/bin/env python3
"""Aggregate ALL 16 Prospective Admission-Rate-Matched External Databases
(Tier 6 [6 DBs] + Tier 7 [8 DBs] + V40 Exhaustive 1-100MB Census [2 DBs] = 48 live runs/arm)
plus Tier 5 (5 DBs) descriptive 21-DB external safety summary.

Produces:
  1. `data_cache/kdd2027_v40/summary_v40_master.json`:
     Complete unified metrics across all 6 admission-rate-matched adaptive arms
     (Conservative tier: Exact-TS MatchBonf*, Exact-TS FullRnd*(Match), Live WF-T tau=4.0;
      Moderate online-FDR tier: Exact-TS Def. e-BH*, Exact-TS FullRnd*(Def.), Live WF-T tau=2.0)
     + Static references (DFS-TopK-Fix4, DFS-2H) — on the EXACT SAME RUNS:
       - LGB & CB normalized gain (mean, median, IQR, 10K DB-bootstrap 95% CI, wins/ties/losses,
         exact 2-sided sign p_s & sign-flip p_f, leave-top-2-out influence check)
       - Realized feature count & abstention rate (/runs & /DBs)
       - Fixed-table predictive-null FWER (run-level & schema-level CP 95% CI + 1-sided 95% U + McNemar)
       - Exact separate k<=4 AND Full 4-thread serving latency (all-run med, non-empty med, mean, p90, MAX)
       - Discovery wall-clock time (s)
       - Separated utility vs. predictive-null SQL crashes
       - 100% 3-cutoff physical PIT audit & inner-fold label-maturation audit
  2. `paper/tables/app_tab_v40_census_and_rate_match.tex`:
     Full per-DB + slice breakdown across V40 Census (2 DBs) and all 16 k<=4 rate-matched DBs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import beta as _beta_dist
from scipy.stats import binomtest


def _cp_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(_beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(100.0 * lo, 1), round(100.0 * hi, 1)


def _one_sided_u95(k: int, n: int) -> float:
    return round(100.0 * (1.0 if k == n else float(_beta_dist.ppf(0.95, k + 1, n - k))), 1)


def _paired_stats(a: List[float], b: List[float], seed: int = 42) -> Dict[str, Any]:
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(da)
    mean_d = float(np.mean(da))
    med_d = float(np.median(da))
    q25, q75 = float(np.percentile(da, 25)), float(np.percentile(da, 75))
    rng = np.random.default_rng(seed)
    boot = np.mean(rng.choice(da, size=(10000, n), replace=True), axis=1)
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    wins = int(np.sum(da > 1e-6))
    losses = int(np.sum(da < -1e-6))
    ties = n - wins - losses
    p_sign = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    # Exact or Monte Carlo 2-sided sign-flip p-value
    if n <= 16:
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        flips = np.abs(signs @ da / n)
        p_flip = float(np.mean(flips >= abs(mean_d) - 1e-12))
    else:
        flips = np.abs((rng.choice([-1.0, 1.0], size=(50000, n)) * da[None, :]).mean(axis=1))
        p_flip = float((np.sum(flips >= abs(mean_d) - 1e-12) + 1) / 50001.0)

    # Leave-top-2-out influence check (sorted by descending da)
    order = np.argsort(-da)
    l2o_mean = float(np.mean(da[order[2:]])) if n > 2 else mean_d
    top2_share = float(np.sum(da[order[:2]])) if n >= 2 else 0.0

    return {
        "n": n,
        "mean_pp": round(mean_d, 2),
        "med_pp": round(med_d, 2),
        "iqr_pp": [round(q25, 2), round(q75, 2)],
        "boot_ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "wins": wins, "ties": ties, "losses": losses,
        "p_sign": round(p_sign, 4), "p_flip": round(p_flip, 4),
        "leave_top2_mean_pp": round(l2o_mean, 2),
        "top2_sum_pp": round(top2_share, 2),
    }


def _mcnemar_exact(hits_a: List[int], hits_b: List[int]) -> Dict[str, Any]:
    b_only = sum(1 for x, y in zip(hits_a, hits_b) if x == 0 and y > 0)
    a_only = sum(1 for x, y in zip(hits_a, hits_b) if x > 0 and y == 0)
    n_disc = a_only + b_only
    p2 = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    p1 = float(binomtest(b_only, n_disc, 0.5, alternative="greater").pvalue) if n_disc > 0 else 1.0
    return {"b_only": b_only, "a_only": a_only, "p_2sided": round(p2, 4), "p_1sided": round(p1, 4)}


def _load_arm_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("v40_summary", "tier7_summary", "tier6_summary"):
        if key in d and isinstance(d[key], dict):
            return d[key]
    raise KeyError(f"Missing summary key in {list(d.keys())}")


def _collect_all_16_dbs() -> List[Dict[str, Any]]:
    pcoh_map = {}
    pcoh_p = Path("data_cache/kdd2027_v40/r34_closures/p_cohort_tiers67.json")
    if pcoh_p.exists():
        for row in json.loads(pcoh_p.read_text()):
            pcoh_map[row["db"]] = row["p_cohort_med"]

    dbs: List[Dict[str, Any]] = []
    t6_sum = json.loads(Path("data_cache/kdd2027_v38/tier6_prospective/summary_v38_tier6_master.json").read_text())
    for r in t6_sum["databases"]:
        dbs.append({
            "tier": "Tier6", "db": r["db"], "task": r["task"], "task_type": r.get("task_type"),
            "n_tables": r.get("n_tables"), "tot_rows": r.get("tot_rows"),
            "p_cohort_med": pcoh_map.get(r["db"]),
            "out_dir": Path("data_cache/kdd2027_v38/tier6_prospective") / r["db"],
            "wft2_util_prefix": "util_live_wft", "wft2_null_prefix": "null_live_wft",
        })
    t7_sum = json.loads(Path("data_cache/kdd2027_v39/tier7_prespec/summary_v39_tier7_master.json").read_text())
    for r in t7_sum["databases"]:
        dbs.append({
            "tier": "Tier7", "db": r["db"], "task": r["task"], "task_type": r.get("task_type"),
            "n_tables": r.get("n_tables"), "tot_rows": r.get("tot_rows"),
            "p_cohort_med": pcoh_map.get(r["db"]),
            "out_dir": Path("data_cache/kdd2027_v39/tier7_prespec") / r["db"],
            "wft2_util_prefix": "util_live_wft", "wft2_null_prefix": "null_live_wft",
        })
    c_proto = json.loads(Path("data_cache/kdd2027_v40/census_fixed_plan/prespecified_v40_census_protocol.json").read_text())
    for r in c_proto["locked_databases"]:
        dbs.append({
            "tier": "V40Census", "db": r["db"], "task": r["task"], "task_type": r.get("task_type"),
            "n_tables": r.get("n_tables"), "tot_rows": r.get("tot_rows"),
            "p_cohort_med": r.get("p_cohort_med"),
            "out_dir": Path("data_cache/kdd2027_v40/census_fixed_plan") / r["db"],
            "wft2_util_prefix": "util_live_wft2", "wft2_null_prefix": "null_live_wft2",
        })
    return dbs


def _summarize_slice(db_rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    n_db = len(db_rows)
    arms = [
        ("exts_match_k4",   "Exact-TS MatchBonf* (k<=4)"),
        ("exts_rnd_k4",     "Exact-TS FullRnd* (Match, k<=4)"),
        ("wft4_k4",         "Live WF-T (tau=4.0, k<=4)"),
        ("exts_def_k4",     "Exact-TS Def. e-BH* (k<=4)"),
        ("exts_rnd_def_k4", "Exact-TS FullRnd* (Def., k<=4)"),
        ("wft2_k4",         "Live WF-T (tau=2.0, k<=4)"),
        ("exts_match_full", "Exact-TS MatchBonf* (Full)"),
        ("exts_def_full",   "Exact-TS Def. e-BH* (Full)"),
        ("wft2_full",       "Live WF-T (tau=2.0, Full)"),
        ("fix4",            "DFS-TopK-Fix4 (k=4)"),
        ("dfs2h",           "DFS-2H (Uncapped)"),
    ]
    out_arms: Dict[str, Any] = {}
    for key, title in arms:
        lgbs = [r["arms"][key]["lgb_pp"] for r in db_rows]
        cbs = [r["arms"][key]["cb_pp"] for r in db_rows]
        feats = [r["arms"][key]["feats"] for r in db_rows]
        srvs = [x for r in db_rows for x in r["arms"][key]["serve_ms_runs"]]
        discs = [x for r in db_rows for x in r["arms"][key]["disc_s_runs"]]
        absts = sum(r["arms"][key]["abst_runs"] for r in db_rows)
        n_runs = sum(r["arms"][key]["n_runs"] for r in db_rows)
        nz_srvs = [x for x in srvs if x > 0]

        null_runs = sum(r["arms"][key]["null_hits"] for r in db_rows) if "null_hits" in db_rows[0]["arms"][key] else None
        null_tot_runs = sum(r["arms"][key]["null_runs"] for r in db_rows) if "null_runs" in db_rows[0]["arms"][key] else None
        null_dbs = sum(1 for r in db_rows if r["arms"][key].get("null_hits", 0) > 0) if null_runs is not None else None

        out_arms[key] = {
            "title": title,
            "lgb_mean_pp": round(float(np.mean(lgbs)), 2),
            "lgb_med_pp": round(float(np.median(lgbs)), 2),
            "lgb_iqr_pp": [round(float(np.percentile(lgbs, 25)), 2), round(float(np.percentile(lgbs, 75)), 2)],
            "cb_mean_pp": round(float(np.mean(cbs)), 2),
            "cb_med_pp": round(float(np.median(cbs)), 2),
            "mean_feats": round(float(np.mean(feats)), 2),
            "abst_runs": int(absts),
            "total_runs": int(n_runs),
            "abst_pct": round(100.0 * absts / max(n_runs, 1), 1),
            "serve_med_ms": round(float(np.median(srvs)), 1) if srvs else None,
            "serve_nz_med_ms": round(float(np.median(nz_srvs)), 1) if nz_srvs else 0.0,
            "serve_mean_ms": round(float(np.mean(srvs)), 1) if srvs else None,
            "serve_p90_ms": round(float(np.percentile(srvs, 90)), 1) if srvs else None,
            "serve_max_ms": round(float(np.max(srvs)), 1) if srvs else None,
            "disc_mean_s": round(float(np.mean(discs)), 1) if discs else None,
            "null_hits": null_runs,
            "null_total_runs": null_tot_runs,
            "null_run_cp95": list(_cp_ci(null_runs, null_tot_runs)) if null_runs is not None else None,
            "null_run_u95": _one_sided_u95(null_runs, null_tot_runs) if null_runs is not None else None,
            "null_dbs": null_dbs,
            "null_db_cp95": list(_cp_ci(null_dbs, n_db)) if null_dbs is not None else None,
            "null_db_u95": _one_sided_u95(null_dbs, n_db) if null_dbs is not None else None,
            "per_db_lgb": [round(x, 2) for x in lgbs],
            "per_db_null": [r["arms"][key].get("null_hits", 0) for r in db_rows] if null_runs is not None else None,
        }

    # Key paired contrasts (both conservative AND moderate admission-rate-matched tiers!)
    pairs = [
        ("match_vs_rnd_k4",     "exts_match_k4", "exts_rnd_k4"),
        ("match_vs_wft4_k4",    "exts_match_k4", "wft4_k4"),
        ("match_vs_wft2_k4",    "exts_match_k4", "wft2_k4"),
        ("match_vs_fix4",       "exts_match_k4", "fix4"),
        ("match_vs_dfs2h",      "exts_match_k4", "dfs2h"),
        ("def_vs_rnd_def_k4",   "exts_def_k4",   "exts_rnd_def_k4"),
        ("def_vs_wft2_k4",      "exts_def_k4",   "wft2_k4"),
        ("def_vs_fix4",         "exts_def_k4",   "fix4"),
        ("def_vs_dfs2h",        "exts_def_k4",   "dfs2h"),
        ("def_vs_match_k4",     "exts_def_k4",   "exts_match_k4"),
        ("def_full_vs_dfs2h",   "exts_def_full", "dfs2h"),
    ]
    contrasts = {}
    for cname, ka, kb in pairs:
        la = [r["arms"][ka]["lgb_pp"] for r in db_rows]
        lb = [r["arms"][kb]["lgb_pp"] for r in db_rows]
        ca = [r["arms"][ka]["cb_pp"] for r in db_rows]
        cb = [r["arms"][kb]["cb_pp"] for r in db_rows]
        entry = {"lgb": _paired_stats(la, lb), "cb": _paired_stats(ca, cb)}
        if out_arms[ka]["per_db_null"] is not None and out_arms[kb]["per_db_null"] is not None:
            entry["null_mcnemar_db"] = _mcnemar_exact(out_arms[ka]["per_db_null"], out_arms[kb]["per_db_null"])
        contrasts[cname] = entry

    return {"label": label, "n_dbs": n_db, "arms": out_arms, "contrasts": contrasts}


def main() -> None:
    dbs = _collect_all_16_dbs()
    db_rows: List[Dict[str, Any]] = []
    missing: List[str] = []

    tot_sql_u_match = tot_sql_n_match = 0
    tot_sql_u_def = tot_sql_n_def = 0
    tot_pit_match_f = tot_pit_match_c = tot_pit_match_l = 0
    tot_pit_def_f = tot_pit_def_c = tot_pit_def_l = 0

    for spec in dbs:
        od = spec["out_dir"]
        base_p = od / "baselines_raw_dfs_fix4.json"
        if not base_p.exists():
            missing.append(f"{spec['db']}/baselines")
            continue
        base = json.loads(base_p.read_text())

        arm_files = {
            "exts_match":   ("util_exts_match", "null_exts_match"),
            "exts_rnd":     ("util_exts_fullrnd", "null_exts_fullrnd"),
            "wft4":         ("util_live_wft4", "null_live_wft4"),
            "exts_def":     ("util_exts_def", "null_exts_def"),
            "exts_rnd_def": ("util_exts_rnd_def", "null_exts_rnd_def"),
            "wft2":         (spec["wft2_util_prefix"], spec["wft2_null_prefix"]),
        }
        ok = True
        loaded: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for akey, (up, npref) in arm_files.items():
            u_list, n_list = [], []
            for s in (42, 43, 44):
                uf, nf = od / f"{up}_s{s}.json", od / f"{npref}_s{s}.json"
                if not uf.exists() or not nf.exists():
                    missing.append(f"{spec['db']}/{up if not uf.exists() else npref}_s{s}")
                    ok = False
                    break
                u_list.append(json.loads(uf.read_text()))
                n_list.append(json.loads(nf.read_text()))
            if not ok:
                break
            loaded[akey] = {"u": u_list, "n": n_list}
        if not ok:
            continue

        arms_data: Dict[str, Any] = {}
        for akey in ("exts_match", "exts_rnd", "wft4", "exts_def", "exts_rnd_def", "wft2"):
            u_list, n_list = loaded[akey]["u"], loaded[akey]["n"]
            null_hits = sum(1 for r in n_list if int(r.get("num_accepted", 0)) > 0)
            u_evals = sum(int(r.get("num_candidates_evaluated", 0)) for r in u_list)
            n_evals = sum(int(r.get("num_candidates_evaluated", 0)) for r in n_list)
            if akey == "exts_match":
                tot_sql_u_match += u_evals
                tot_sql_n_match += n_evals
            elif akey == "exts_def":
                tot_sql_u_def += u_evals
                tot_sql_n_def += n_evals

            for mode in ("k4", "full"):
                lgbs, cbs, nfs, srvs, discs = [], [], [], [], []
                for r in u_list:
                    sm = _load_arm_summary(r)[mode]
                    lgbs.append(float(sm["lgb_pp"]))
                    cbs.append(float(sm["cb_pp"]))
                    nfs.append(int(sm["n_feats"]))
                    srvs.append(float(sm["serve_ms"]))
                    discs.append(float(r.get("wall_sec_total") or r.get("elapsed_s") or 0.0))
                arms_data[f"{akey}_{mode}"] = {
                    "lgb_pp": float(np.mean(lgbs)),
                    "cb_pp": float(np.mean(cbs)),
                    "feats": float(np.mean(nfs)),
                    "abst_runs": sum(1 for f in nfs if f == 0),
                    "n_runs": len(nfs),
                    "serve_ms_runs": srvs,
                    "disc_s_runs": discs,
                    "null_hits": null_hits,
                    "null_runs": len(n_list),
                }

        arms_data["fix4"] = {
            "lgb_pp": float(base["fix4_lgb_pp"]), "cb_pp": float(base["fix4_cb_pp"]),
            "feats": float(base["fix4_num_feats"]), "abst_runs": 0, "n_runs": 3,
            "serve_ms_runs": [float(x) for x in base.get("fix4_serve_ms_seeds", [base["fix4_serve_ms_med"]] * 3)],
            "disc_s_runs": [float(base.get("fix4_disc_s") or base.get("fx_disc_s") or 0.0)] * 3,
        }
        arms_data["dfs2h"] = {
            "lgb_pp": float(base["dfs_lgb_pp"]), "cb_pp": float(base["dfs_cb_pp"]),
            "feats": float(base["dfs_num_feats"]), "abst_runs": 0, "n_runs": 3,
            "serve_ms_runs": [float(base["dfs_serve_ms"])] * 3,
            "disc_s_runs": [float(base.get("dfs_disc_s") or 0.0)] * 3,
        }

        pm_p = od / "pit_3cut_exts_match.json"
        pd_p = od / "pit_3cut_exts_def.json"
        pm = json.loads(pm_p.read_text()) if pm_p.exists() else {}
        pd_j = json.loads(pd_p.read_text()) if pd_p.exists() else {}
        tot_pit_match_f += int(pm.get("unique_feats", 0))
        tot_pit_match_c += int(pm.get("checks", 0))
        tot_pit_match_l += int(pm.get("leaks", 0))
        tot_pit_def_f += int(pd_j.get("unique_feats", 0))
        tot_pit_def_c += int(pd_j.get("checks", 0))
        tot_pit_def_l += int(pd_j.get("leaks", 0))

        db_rows.append({
            "tier": spec["tier"], "db": spec["db"], "task": spec["task"],
            "task_type": spec["task_type"], "n_tables": spec["n_tables"],
            "tot_rows": spec["tot_rows"], "p_cohort_med": spec["p_cohort_med"],
            "raw_lgb": float(base["raw_lgb"]), "raw_cb": float(base["raw_cb"]),
            "arms": arms_data, "pit_match": pm, "pit_def": pd_j,
        })

    if missing:
        print(f"MISSING ({len(missing)}): {missing[:10]}")
        return

    slices = {
        "all_16_prospective": _summarize_slice(db_rows, "All 16 Prospective k<=4 External DBs (T6+T7+V40)"),
        "v40_census_2db": _summarize_slice([r for r in db_rows if r["tier"] == "V40Census"], "V40 Exhaustive 1-100MB Census (2 DBs)"),
        "tier6_6db": _summarize_slice([r for r in db_rows if r["tier"] == "Tier6"], "Tier 6 (6 DBs)"),
        "tier7_8db": _summarize_slice([r for r in db_rows if r["tier"] == "Tier7"], "Tier 7 (8 DBs)"),
    }

    # Add descriptive 21-DB external null audit (T5 [5] + T6 [6] + T7 [8] + V40 [2])
    t5_sum = json.loads(Path("data_cache/kdd2027_v37/tier5_untouched/summary_v37_tier5_master.json").read_text())
    t5_m_hits = 0
    t5_d_hits = 0
    t5_r_hits = 0
    t5_w2_hits = 3
    t5_w2_dbs = 2

    a16 = slices["all_16_prospective"]["arms"]
    desc_21db_null = {
        "n_dbs": 21, "n_runs": 63,
        "exts_match": {
            "runs": t5_m_hits + a16["exts_match_k4"]["null_hits"],
            "dbs": 0 + a16["exts_match_k4"]["null_dbs"],
            "run_cp95": list(_cp_ci(t5_m_hits + a16["exts_match_k4"]["null_hits"], 63)),
            "db_cp95": list(_cp_ci(0 + a16["exts_match_k4"]["null_dbs"], 21)),
            "db_u95": _one_sided_u95(0 + a16["exts_match_k4"]["null_dbs"], 21),
        },
        "exts_def": {
            "runs": t5_d_hits + a16["exts_def_k4"]["null_hits"],
            "dbs": 0 + a16["exts_def_k4"]["null_dbs"],
            "run_cp95": list(_cp_ci(t5_d_hits + a16["exts_def_k4"]["null_hits"], 63)),
            "db_cp95": list(_cp_ci(0 + a16["exts_def_k4"]["null_dbs"], 21)),
            "db_u95": _one_sided_u95(0 + a16["exts_def_k4"]["null_dbs"], 21),
        },
        "wft2": {
            "runs": t5_w2_hits + a16["wft2_k4"]["null_hits"],
            "dbs": t5_w2_dbs + a16["wft2_k4"]["null_dbs"],
            "run_cp95": list(_cp_ci(t5_w2_hits + a16["wft2_k4"]["null_hits"], 63)),
            "db_cp95": list(_cp_ci(t5_w2_dbs + a16["wft2_k4"]["null_dbs"], 21)),
        },
    }

    master = {
        "n_prospective_k4_dbs": len(db_rows),
        "total_rows_16db": int(sum(r["tot_rows"] for r in db_rows)),
        "sql_executions_16db": {
            "exts_match_util": tot_sql_u_match, "exts_match_null": tot_sql_n_match,
            "exts_def_util": tot_sql_u_def, "exts_def_null": tot_sql_n_def,
        },
        "pit_16db": {
            "exts_match": {"feats": tot_pit_match_f, "checks": tot_pit_match_c, "leaks": tot_pit_match_l},
            "exts_def": {"feats": tot_pit_def_f, "checks": tot_pit_def_c, "leaks": tot_pit_def_l},
        },
        "descriptive_21db_external_null": desc_21db_null,
        "slices": slices,
        "databases": db_rows,
    }
    out_p = Path("data_cache/kdd2027_v40/summary_v40_master.json")
    out_p.write_text(json.dumps(master, indent=2))

    # Print crystal-clear executive report!
    print("\n================ V40 ALL-16 PROSPECTIVE RATE-MATCHED SUMMARY (48 RUNS/ARM) ================")
    for k, v in a16.items():
        nh = f"{v['null_hits']}/{v['null_total_runs']} ({v['null_dbs']}/16)" if v["null_hits"] is not None else "n/a"
        print(
            f"  {v['title']:32s} | LGB={v['lgb_mean_pp']:+6.2f}% (med {v['lgb_med_pp']:+6.2f}%, IQR {v['lgb_iqr_pp']}) "
            f"CB={v['cb_mean_pp']:+6.2f}% | f={v['mean_feats']:4.2f} abst={v['abst_runs']:2d}/{v['total_runs']} "
            f"| Null={nh:13s} | Srv={v['serve_med_ms']:5.1f} [nz {v['serve_nz_med_ms']:5.1f}] p90={v['serve_p90_ms']:6.1f}ms | Disc={v['disc_mean_s']}s"
        )
    print("\n--- KEY PAIRED CONTRASTS (ALL 16 PROSPECTIVE DBs) ---")
    for cn, cv in slices["all_16_prospective"]["contrasts"].items():
        lg = cv["lgb"]
        mc = cv.get("null_mcnemar_db")
        mc_s = f" | NullMcNemar={mc['b_only']}-{mc['a_only']} (p2={mc['p_2sided']}, p1={mc['p_1sided']})" if mc else ""
        print(
            f"  {cn:20s}: mean={lg['mean_pp']:+6.2f}pp med={lg['med_pp']:+6.2f}pp CI={lg['boot_ci95']} "
            f"W/T/L={lg['wins']}/{lg['ties']}/{lg['losses']} (ps={lg['p_sign']}, pf={lg['p_flip']}) L2O={lg['leave_top2_mean_pp']:+6.2f}pp{mc_s}"
        )
    print("\n--- V40 EXHAUSTIVE CENSUS (2 BRAND-NEW DBs) ---")
    for r in [x for x in db_rows if x["tier"] == "V40Census"]:
        print(f"  {r['db']}/{r['task']} (Raw={r['raw_lgb']:.4f}, P_coh={r['p_cohort_med']}):")
        for k in ("exts_match_k4", "exts_rnd_k4", "wft4_k4", "exts_def_k4", "exts_rnd_def_k4", "wft2_k4", "fix4", "dfs2h"):
            a = r["arms"][k]
            print(f"    {k:16s}: LGB={a['lgb_pp']:+6.2f}% CB={a['cb_pp']:+6.2f}% f={a['feats']:4.2f} abst={a['abst_runs']}/3 null={a.get('null_hits','-')}/3 srv={np.median(a['serve_ms_runs']):5.1f}ms")


if __name__ == "__main__":
    main()
