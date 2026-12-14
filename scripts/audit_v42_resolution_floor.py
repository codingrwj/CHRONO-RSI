#!/usr/bin/env python3
"""V42 Exact Finite-Pair Resolution Floor Audit across All 16 Prospective DBs.

Zero-cost audit over existing V38/V39/V40 JSON artifacts quantifying:
  1. Exact fraction of evaluated proposals mathematically incapable of step-1 admission
     under Exact-TS MatchBonf* (2^{-P_nz} > w_i * alpha / (M * H_M), where w_i = exp(-gamma_mdl * mdl)),
     versus proposals with sufficient resolution (2^{-P_nz} <= p_cut) rejected on stability,
     statistical evidence, or collinearity, versus admitted proposals.
  2. Per-DB summary linking median active P_nz, incapable fraction, utility delta vs WF-T(2.0)/FullRnd*,
     and 4-thread serving latency for all 16 prospective external schemas.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)
from scripts.run_v41_correlated_nulls import PROSPECTIVE_16_SPECS

DIR_MAP = {
    "T6":  Path("data_cache/kdd2027_v38/tier6_prospective"),
    "T7":  Path("data_cache/kdd2027_v39/tier7_prespec"),
    "V40": Path("data_cache/kdd2027_v40/census_fixed_plan"),
}
OUT_PATH = Path("data_cache/kdd2027_v42/summary_v42_resolution_floor_16db.json")


def _find_run_file(db_dir: Path, seed: int) -> Path:
    for pat in (
        f"exts_match_s{seed}.json",
        f"util_exts_match_s{seed}.json",
        f"v40_exts_match_s{seed}.json",
        f"*match*s{seed}.json",
    ):
        hits = [p for p in sorted(db_dir.glob(pat)) if "null" not in p.name and "rnd" not in p.name and "pit" not in p.name]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No match run found in {db_dir} for seed {seed}")


def main() -> None:
    v40 = json.loads(Path("data_cache/kdd2027_v40/summary_v40_master.json").read_text())
    v40_by_db = {r["db"]: r for r in v40["databases"]}

    tot_eval = 0
    tot_incap = 0
    tot_incap_le10 = 0
    tot_cap_stab = 0
    tot_cap_evid = 0
    tot_cap_other = 0
    tot_adm = 0
    all_pnz: List[int] = []
    per_db_rows: List[Dict[str, Any]] = []

    for tier, _, db, task in PROSPECTIVE_16_SPECS:
        db_dir = DIR_MAP[tier] / db
        db_eval = db_incap = db_incap10 = db_cstab = db_cevid = db_coth = db_adm = 0
        db_pnz: List[int] = []
        db_cap_pnz: List[int] = []
        for s in (42, 43, 44):
            p = _find_run_file(db_dir, s)
            d = json.loads(p.read_text())
            M = int(d.get("effective_max_candidates", 36))
            alpha = float((d.get("config") or {}).get("alpha", 0.15))
            gamma_mdl = float((d.get("config") or {}).get("gamma_mdl", 0.08))
            hm = sum(1.0 / k for k in range(1, M + 1))
            base_cut = alpha / (M * hm)
            for ev in d.get("all_evaluations") or []:
                db_eval += 1
                tot_eval += 1
                pnz = int(ev.get("n_active_units", 0) or 0)
                alpha_k = float(ev.get("alpha_k", 0.0) or 0.0)
                if alpha_k <= 0.0:
                    mdl = float(ev.get("mdl", 2.0) or 2.0)
                    w_i = math.exp(-gamma_mdl * max(mdl - 1.0, 0.0))
                    alpha_k = base_cut * w_i
                min_p_orbit = 2.0 ** (-pnz) if pnz <= 60 else 0.0
                # Exact step-1 BY threshold (unweighted ceiling 2^{-P_nz} > alpha/(M*H_M), and exact logged alpha_k)
                incap_unw = (min_p_orbit > base_cut)
                incap_mdl = (min_p_orbit > alpha_k)
                accepted = bool(ev.get("accepted", False))
                reason = str(ev.get("reason", "")).lower()
                is_pregate = ("pregate" in reason or "collinear" in reason or "pit" in reason or "leak" in reason or "dup" in reason or "const" in reason or "error" in reason)
                if accepted:
                    db_adm += 1
                    tot_adm += 1
                    db_pnz.append(pnz)
                    all_pnz.append(pnz)
                    db_cap_pnz.append(pnz)
                elif is_pregate:
                    db_coth += 1
                    tot_cap_other += 1
                elif incap_mdl:
                    db_incap += 1
                    tot_incap += 1
                    db_pnz.append(pnz)
                    all_pnz.append(pnz)
                    if incap_unw:
                        db_incap10 += 1
                        tot_incap_le10 += 1
                else:
                    db_pnz.append(pnz)
                    all_pnz.append(pnz)
                    db_cap_pnz.append(pnz)
                    if "unstable" in reason or "fold" in reason or "collapse" in reason:
                        db_cstab += 1
                        tot_cap_stab += 1
                    else:
                        db_cevid += 1
                        tot_cap_evid += 1

        a = v40_by_db[db]["arms"]
        m_full = a["exts_match_full"]
        w2_full = a["wft2_full"]
        rnd_k4 = a["exts_rnd_k4"]
        per_db_rows.append({
            "tier": tier, "db": db, "task": task,
            "task_type": "Cls" if "class" in v40_by_db[db]["task_type"] else "Reg",
            "p_cohort_med": v40_by_db[db]["p_cohort_med"],
            "n_evals": db_eval,
            "pnz_med": round(float(np.median(db_pnz)), 1) if db_pnz else 0.0,
            "pnz_iqr": [round(float(np.percentile(db_pnz, 25)), 1), round(float(np.percentile(db_pnz, 75)), 1)] if db_pnz else [0.0, 0.0],
            "incap_unw": db_incap10,
            "incap_mdl": db_incap,
            "incap_mdl_pct": round(100.0 * db_incap / max(db_eval, 1), 1),
            "cap_stab": db_cstab,
            "cap_evid": db_cevid,
            "cap_other": db_coth,
            "admitted": db_adm,
            "exm_lgb_pp": m_full["lgb_pp"],
            "wft2_lgb_pp": w2_full["lgb_pp"],
            "rnd_lgb_pp": rnd_k4["lgb_pp"],
            "delta_vs_wft2_pp": round(m_full["lgb_pp"] - w2_full["lgb_pp"], 2),
            "delta_vs_rnd_pp": round(m_full["lgb_pp"] - rnd_k4["lgb_pp"], 2),
            "exm_serve_med_ms": round(float(np.median(m_full["serve_ms_runs"])), 1),
            "wft2_serve_med_ms": round(float(np.median(w2_full["serve_ms_runs"])), 1),
            "abst_runs": m_full["abst_runs"],
        })

    out = {
        "n_dbs": len(PROSPECTIVE_16_SPECS),
        "total_evals": tot_eval,
        "incapable_unweighted_2pow": tot_incap_le10,
        "incapable_unweighted_pct": round(100.0 * tot_incap_le10 / max(tot_eval, 1), 1),
        "incapable_mdl_weighted": tot_incap,
        "incapable_mdl_pct": round(100.0 * tot_incap / max(tot_eval, 1), 1),
        "capable_rejected_stability": tot_cap_stab,
        "capable_rejected_stability_pct": round(100.0 * tot_cap_stab / max(tot_eval, 1), 1),
        "capable_rejected_evidence": tot_cap_evid,
        "capable_rejected_evidence_pct": round(100.0 * tot_cap_evid / max(tot_eval, 1), 1),
        "capable_rejected_other": tot_cap_other,
        "capable_rejected_other_pct": round(100.0 * tot_cap_other / max(tot_eval, 1), 1),
        "admitted": tot_adm,
        "admitted_pct": round(100.0 * tot_adm / max(tot_eval, 1), 1),
        "per_db": per_db_rows,
    }
    _atomic_write_json(OUT_PATH, out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_db"}, indent=2))
    print("\nPer-DB Breakdown:")
    for r in per_db_rows:
        print(
            f"  {r['db']:26s} {r['task_type']} P_coh={r['p_cohort_med']:5.0f} med_Pnz={r['pnz_med']:6.1f} "
            f"incap={r['incap_mdl']:2d}/{r['n_evals']:2d} ({r['incap_mdl_pct']:4.1f}%) "
            f"stab={r['cap_stab']:2d} evid={r['cap_evid']:2d} adm={r['admitted']:2d} "
            f"dWF2={r['delta_vs_wft2_pp']:+6.2f} dRnd={r['delta_vs_rnd_pp']:+6.2f}"
        )


if __name__ == "__main__":
    main()
