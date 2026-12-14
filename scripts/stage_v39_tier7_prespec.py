#!/usr/bin/env python3
"""Stage, label-free audit, and SHA-256 lock 8 brand-new untouched multi-attribute,
multi-event Regime-I external schemas from huggingface.co/datasets/stanford-star/the-join
(commit 03bb55dd34a9) for V39 Tier-7 Prespecified Compact Budget-Matched (k<=4) Validation.

Strictly ZERO overlap with:
  - RelBench 9-DBs (event, trial, hm, arxiv, stack, avito, ratebeer, amazon, f1)
  - Tier-5 5-DBs (dbinfer-retailrocket, ctu-grants, join-oulad, join-yoochoose, join-cricsheet)
  - Tier-6 6-DBs (join-ctu-financial, join-drugsfda, join-movielens, join-atp-tennis,
                  join-apple-podcasts, join-foodcom)

Strictly label-free Multi-Attribute, Multi-Event Regime-I Criteria (computed ONLY from
schema metadata, timestamps, and foreign-key joins — ZERO target/model peeking):
  1. n_tables >= 3
  2. dev_span_days >= 90.0
  3. n_ent_dev >= 1000 (matching Remark 2 warehouse entity floor)
  4. fact_attr_cols >= 4  (non-ID columns on timestamped fact tables)
  5. frac_ge2 >= 0.50     (>=50% of dev anchors have >=2 prior 1-hop reverse-FK fact rows)
  6. horizon_days >= 1.0 AND val_gap_days >= horizon_days AND te_gap_days >= horizon_days
  7. tot_rows <= 25_000_000 (tractable local 4-thread serving & 3-seed evaluation)
  8. No post-cutoff target columns in entity table.

Locks the first 8 eligible distinct-database schemas (balanced 4 Cls + 4 Reg when >=4 of
each qualify in the ordered queue, else first 8 eligible) into prespecified_tier7_protocol.json
and emits its SHA-256 digest BEFORE any baseline or model runs.
"""
from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

import datetime
import hashlib
import json
import shutil
from pathlib import Path
from typing import List, Tuple

import duckdb
import numpy as np
import pandas as pd
import yaml
from huggingface_hub import snapshot_download

TIER6_ROOT = Path("data_cache/relbench_tier6")
TIER7_ROOT = Path("data_cache/relbench_tier7")
OUT_ROOT = Path("data_cache/kdd2027_v39/tier7_prespec")

# Pre-registered ordered queue of distinct-domain external schemas from stanford-star/the-join
# (commit 03bb55dd34a9). Each DB appears at most once; alternating Cls and Reg for clean balance.
CANDIDATES: List[Tuple[str, str, str]] = [
    ("join-fec-campaign",               "committee-receives-contribution",        "Campaign Finance"),
    ("join-iowa-liquor",                "item-bottles-sold",                      "Retail Distribution"),
    ("join-renttherunway",              "item-churn",                             "Apparel Rental"),
    ("join-openfoodfacts",              "brand-churn",                            "Nutrition/CPG"),
    ("join-fma",                        "artist-churn",                           "Music Audio"),
    ("join-bird-food-inspection",       "business-inspection-count",              "Food Safety"),
    ("join-bird-menu",                  "dish-activity-concentration",            "Culinary Archives"),
    ("join-cms-nursing-homes",          "facility-deficiency-category-diversity", "Elder Care/CMS"),
]


def _strip_tz_parquet(pq_path: Path) -> None:
    df = pd.read_parquet(pq_path)
    changed = False
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_convert("UTC").dt.tz_localize(None)
            changed = True
    if changed:
        df.to_parquet(pq_path, index=False)


def _parse_timedelta_sec(td_str: str) -> float:
    return float(pd.Timedelta(td_str).total_seconds())


def _stage_one(db: str, task: str, dom: str) -> dict:
    db_dir = TIER7_ROOT / db
    tdir = db_dir / "tasks" / task

    # Reuse already-downloaded clean staging from Tier-6 directory if present (e.g. join-fec-campaign)
    if not ((db_dir / "manifest.yaml").exists() and (tdir / "_orig_train.parquet").exists()):
        t6_src = TIER6_ROOT / db
        if (t6_src / "manifest.yaml").exists() and (t6_src / "tasks" / task / "_orig_train.parquet").exists():
            if db_dir.exists():
                shutil.rmtree(db_dir)
            shutil.copytree(t6_src, db_dir)
        else:
            snapshot_download(
                repo_id="stanford-star/the-join",
                repo_type="dataset",
                revision="03bb55dd34a9",
                local_dir=str(TIER7_ROOT),
                allow_patterns=[f"{db}/manifest.yaml", f"{db}/db/*.parquet", f"{db}/tasks/{task}/*"],
                max_workers=2,
            )

    tr_p = tdir / "train.parquet"
    va_p = tdir / "val.parquet"
    te_p = tdir / "test.parquet"

    for pq_f in list((db_dir / "db").glob("*.parquet")) + [
        p for p in [tr_p, va_p, te_p, tdir / "_orig_train.parquet"] if p.exists()
    ]:
        _strip_tz_parquet(pq_f)

    m = yaml.safe_load((db_dir / "manifest.yaml").read_text())
    tm = yaml.safe_load((tdir / "manifest.yaml").read_text())

    if "timedelta" not in tm or tm["timedelta"] is None:
        return {"db": db, "task": task, "domain": dom, "task_type": tm.get("task_type"), "eligible": False, "reject_reasons": ["no_timedelta"]}
    h_sec = _parse_timedelta_sec(str(tm["timedelta"]))
    h_days = h_sec / 86400.0
    time_col = tm["time_col"]
    ent_col = tm["entity_col"]
    ent_tbl = tm["entity_table"]
    target_col = tm["target_col"]

    orig_tr_backup = tdir / "_orig_train.parquet"
    if not orig_tr_backup.exists() and tr_p.exists():
        orig_tr_backup.write_bytes(tr_p.read_bytes())

    raw_df = pd.read_parquet(orig_tr_backup)
    has_official = (
        va_p.exists()
        and te_p.exists()
        and len(pd.read_parquet(va_p)) > 0
        and target_col in pd.read_parquet(va_p).columns
        and target_col in pd.read_parquet(te_p).columns
    )
    if not has_official:
        ts = pd.to_datetime(raw_df[time_col])
        q70 = pd.Timestamp(ts.quantile(0.70))
        tr_df = raw_df[ts <= q70].copy()
        va_start = pd.Timestamp(tr_df[time_col].max()) + pd.Timedelta(seconds=h_sec)
        rem = raw_df[ts >= va_start].copy()
        if len(rem) < 200:
            return {"db": db, "task": task, "domain": dom, "task_type": tm["task_type"], "eligible": False, "reject_reasons": [f"few_post_train({len(rem)})"]}
        rem_ts = pd.to_datetime(rem[time_col])
        q_mid = pd.Timestamp(rem_ts.quantile(0.50))
        va_df = rem[rem_ts <= q_mid].copy()
        te_start = pd.Timestamp(va_df[time_col].max()) + pd.Timedelta(seconds=h_sec)
        te_df = raw_df[ts >= te_start].copy()
        if len(va_df) < 100 or len(te_df) < 100:
            return {"db": db, "task": task, "domain": dom, "task_type": tm["task_type"], "eligible": False, "reject_reasons": [f"small_val_test({len(va_df)}/{len(te_df)})"]}
        tr_df.to_parquet(tr_p, index=False)
        va_df.to_parquet(va_p, index=False)
        te_df.to_parquet(te_p, index=False)
        m["val_timestamp"] = str(pd.Timestamp(va_df[time_col].min()))
        m["test_timestamp"] = str(pd.Timestamp(te_df[time_col].min()))
        (db_dir / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    else:
        tr_df = pd.read_parquet(tr_p)
        va_df = pd.read_parquet(va_p)
        te_df = pd.read_parquet(te_p)

    # Strictly label-free structural & temporal history depth audit (ZERO target peeking!)
    dev_ts = pd.concat([pd.to_datetime(tr_df[time_col]), pd.to_datetime(va_df[time_col])])
    dev_span_days = float((dev_ts.max() - dev_ts.min()).total_seconds() / 86400.0)
    n_ent_dev = int(pd.concat([tr_df[ent_col], va_df[ent_col]]).nunique())
    val_gap_d = float((pd.to_datetime(va_df[time_col]).min() - pd.to_datetime(tr_df[time_col]).max()).total_seconds() / 86400.0)
    te_gap_d = float((pd.to_datetime(te_df[time_col]).min() - pd.to_datetime(va_df[time_col]).max()).total_seconds() / 86400.0)

    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4")
    tot_rows = 0
    fact_attr_cols = 0
    tbl_info = {}
    for tname, tmeta in (m.get("tables") or {}).items():
        pq = db_dir / "db" / f"{tname}.parquet"
        if not pq.exists():
            continue
        cnt = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq}')").fetchone()[0])
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq}')").fetchall()]
        tot_rows += cnt
        tbl_info[tname] = {"rows": cnt, "cols": cols, "time_col": tmeta.get("time_col")}
        if tmeta.get("time_col"):
            id_like = {tmeta.get("pkey"), tmeta.get("time_col")} | set((tmeta.get("fkeys") or {}).keys())
            non_id = [c for c in cols if c not in id_like]
            fact_attr_cols += len(non_id)

    # Compute label-free multi-event prior history depth (frac_ge2, mean_ev, med_ev) on up to 50K dev anchors
    dev_anc = pd.concat([tr_df[[ent_col, time_col]], va_df[[ent_col, time_col]]], ignore_index=True)
    if len(dev_anc) > 50000:
        dev_anc = dev_anc.sample(50000, random_state=42).reset_index(drop=True)
    dev_anc["__rid"] = np.arange(len(dev_anc), dtype=np.int64)
    con.register("_dev_anc", dev_anc)

    best_frac_ge2 = 0.0
    best_mean_ev = 0.0
    best_med_ev = 0.0
    best_path = None
    for tname, tmeta in (m.get("tables") or {}).items():
        tc = tmeta.get("time_col")
        if not tc:
            continue
        pq = db_dir / "db" / f"{tname}.parquet"
        if not pq.exists():
            continue
        for fk_col, ref_tbl in (tmeta.get("fkeys") or {}).items():
            if ref_tbl != ent_tbl:
                continue
            row = con.execute(f"""
                WITH cnt AS (
                    SELECT a.__rid, COUNT(f."{fk_col}") AS c
                    FROM _dev_anc a
                    LEFT JOIN read_parquet('{pq}') f
                      ON a."{ent_col}" = f."{fk_col}"
                     AND CAST(f."{tc}" AS TIMESTAMP) <= CAST(a."{time_col}" AS TIMESTAMP)
                    GROUP BY a.__rid
                )
                SELECT AVG(CASE WHEN c >= 2 THEN 1.0 ELSE 0.0 END), AVG(c), MEDIAN(c) FROM cnt
            """).fetchone()
            if row and float(row[0]) > best_frac_ge2:
                best_frac_ge2 = float(row[0])
                best_mean_ev = float(row[1])
                best_med_ev = float(row[2])
                best_path = f"{tname}.{fk_col}"
    con.close()

    # Check target column is NOT present in entity table (zero post-cutoff leakage)
    ent_cols = (tbl_info.get(ent_tbl) or {}).get("cols") or []
    clean_entity = target_col not in ent_cols

    reasons = []
    if len(tbl_info) < 3:
        reasons.append(f"n_tables={len(tbl_info)}<3")
    if dev_span_days < 90.0:
        reasons.append(f"span={dev_span_days:.1f}d<90d")
    if n_ent_dev < 1000:
        reasons.append(f"n_ent={n_ent_dev}<1000")
    if fact_attr_cols < 4:
        reasons.append(f"fact_attrs={fact_attr_cols}<4")
    if best_frac_ge2 < 0.50:
        reasons.append(f"frac_ge2={best_frac_ge2:.3f}<0.50")
    if h_days < 1.0:
        reasons.append(f"horizon={h_days:.2f}d<1.0d")
    if val_gap_d < h_days - 1e-6 or te_gap_d < h_days - 1e-6:
        reasons.append(f"gap={val_gap_d:.2f}/{te_gap_d:.2f}<{h_days:.2f}")
    if tot_rows > 25_000_000:
        reasons.append(f"rows={tot_rows}>25M")
    if not clean_entity:
        reasons.append("target_in_entity_table")

    eligible = len(reasons) == 0
    return {
        "db": db,
        "task": task,
        "domain": dom,
        "task_type": tm["task_type"],
        "eligible": eligible,
        "reject_reasons": reasons,
        "n_tables": len(tbl_info),
        "tot_rows": tot_rows,
        "fact_attr_cols": fact_attr_cols,
        "n_ent_dev": n_ent_dev,
        "dev_span_days": round(dev_span_days, 1),
        "horizon_days": round(h_days, 2),
        "val_gap_days": round(val_gap_d, 2),
        "te_gap_days": round(te_gap_d, 2),
        "frac_ge2": round(best_frac_ge2, 4),
        "mean_prior_ev": round(best_mean_ev, 2),
        "med_prior_ev": round(best_med_ev, 1),
        "best_1hop_path": best_path,
        "n_tr": len(tr_df),
        "n_va": len(va_df),
        "n_te": len(te_df),
        "tr_span": [str(pd.to_datetime(tr_df[time_col]).min())[:10], str(pd.to_datetime(tr_df[time_col]).max())[:10]],
        "va_span": [str(pd.to_datetime(va_df[time_col]).min())[:10], str(pd.to_datetime(va_df[time_col]).max())[:10]],
        "te_span": [str(pd.to_datetime(te_df[time_col]).min())[:10], str(pd.to_datetime(te_df[time_col]).max())[:10]],
        "n_unique_dev_ts": int(dev_ts.nunique()),
    }


def main() -> None:
    TIER7_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    reports = []
    cls_elig = []
    reg_elig = []
    for db, task, dom in CANDIDATES:
        # Stop early once we have 8 eligible distinct-domain schemas (aiming for 4+4, or 5+3)
        if len(cls_elig) + len(reg_elig) >= 8:
            break
        print(f"[Stage Tier-7] {db}/{task} ({dom}) ...", flush=True)
        try:
            rep = _stage_one(db, task, dom)
        except Exception as exc:
            rep = {"db": db, "task": task, "domain": dom, "eligible": False, "reject_reasons": [f"err:{exc}"]}
        reports.append(rep)
        tag = "ELIGIBLE" if rep.get("eligible") else f"SKIP({','.join(rep.get('reject_reasons', []))})"
        print(
            f"  -> {tag} | {rep.get('task_type')} tbls={rep.get('n_tables')} rows={rep.get('tot_rows')} "
            f"attrs={rep.get('fact_attr_cols')} ent={rep.get('n_ent_dev')} frac2={rep.get('frac_ge2')} H={rep.get('horizon_days')}d",
            flush=True,
        )
        if rep.get("eligible"):
            if rep["task_type"] == "binary_classification" and len(cls_elig) < 4:
                cls_elig.append(rep)
            elif rep["task_type"] == "regression" and len(reg_elig) < 4:
                reg_elig.append(rep)

    # Combine up to 8 eligible schemas (4 Cls + 4 Reg, or top up from any extra eligible if one side < 4)
    all_elig = [r for r in reports if r.get("eligible")]
    locked = cls_elig[:4] + reg_elig[:4]
    if len(locked) < 8:
        seen = {r["db"] for r in locked}
        for r in all_elig:
            if r["db"] not in seen and len(locked) < 8:
                locked.append(r)
                seen.add(r["db"])

    print(f"\n=== LOCKED TIER-7 MULTI-ATTR MULTI-EVENT SCHEMAS: {len(locked)} (Cls={sum(r['task_type']=='binary_classification' for r in locked)}, Reg={sum(r['task_type']=='regression' for r in locked)}) ===")
    for r in locked:
        print(f"  * {r['db']}/{r['task']} ({r['domain']}, {r['task_type']}, {r['n_tables']}t, {r['tot_rows']:,}r, attrs={r['fact_attr_cols']}, frac2={r['frac_ge2']}, H={r['horizon_days']}d)")

    proto = {
        "protocol_id": "V39_Tier7_Prespecified_MultiAttr_MultiEvent_k4",
        "locked_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_repo": "huggingface.co/datasets/stanford-star/the-join",
        "source_commit": "03bb55dd34a9",
        "overlap_assertion": "0% overlap with RelBench 9-DBs, Tier-5 5-DBs, and Tier-6 6-DBs",
        "label_free_eligibility_criteria": {
            "min_tables": 3,
            "min_dev_span_days": 90.0,
            "min_dev_entities": 1000,
            "min_fact_non_id_cols": 4,
            "min_prior_multi_event_anchor_frac_ge2": 0.50,
            "min_horizon_days": 1.0,
            "max_total_rows": 25000000,
            "strict_horizon_gap": "min(t_val - t_tr) >= H_task AND min(t_test - t_val) >= H_task",
            "clean_entity_table": "target_col absent from entity_table",
        },
        "locked_databases": locked,
        "all_screened": reports,
        "frozen_policy_and_competitors": {
            "primary_selector": "Exact-TS MatchBonf* (frozen post-Amazon; alpha=0.15, gamma_mdl=0.08, qwen3.7-plus, temp=0.4, seeds={42,43,44}, sequential cap k<=4 primary + full reference)",
            "matched_random": "Exact-TS FullRnd* (0-LLM matched full-grammar random under identical Exact-TS + MatchBonf*; k<=4 & full)",
            "simple_wf": "Live Simple-WF-T (frozen tau_wf=2.0 from RelBench 8-DBs; k<=4 & full)",
            "static_compact": "DFS-TopK-Fix4 (static walk-forward split-gain top-4 DFS; k=4)",
            "exhaustive_ref": "DFS-2H (unconstrained exhaustive reference)",
        },
        "prespecified_operating_objective": {
            "E1_utility_margin_k4": "At common feature budget k<=4 across all locked Tier-7 DBs: DB-equal LGB normalized gain within -5.0 pp of Live Simple-WF-T (k<=4) and DFS-TopK-Fix4 (k=4), with full 8-DB paired bootstrap 95% CIs, exact 2-sided sign/sign-flip p-values, and raw AUC/MAE metrics.",
            "E2_primary_latency_stat": "ONE primary latency statistic: lower all-run median 4-thread warm-batch SQL materialization latency (ms) than Live Simple-WF-T (k<=4) and DFS-2H, with non-zero median, mean, p90, MAX, and discovery wall-clock reported in separate columns.",
            "E3_schema_null_and_pit": "Reproducible fixed-table predictive-null FWER (App. G item 5 Cls & Reg generators) targeting <=15% schema-level 1-sided 95% upper bound when pooled across all 19 untouched external schemas (Tier 5 + Tier 6 + Tier 7 = 57 fresh live runs; 0/19 schemas yields 14.6% < 15%), plus 0 SQL crashes (utility vs. null separated) and 0 physical 3-cutoff PIT leaks across 100% of unique admitted features.",
        },
    }
    proto_bytes = (json.dumps(proto, indent=2) + "\n").encode("utf-8")
    proto_path = OUT_ROOT / "prespecified_tier7_protocol.json"
    proto_path.write_bytes(proto_bytes)
    sha256 = hashlib.sha256(proto_bytes).hexdigest()
    (OUT_ROOT / "prespecified_tier7_protocol.sha256").write_text(f"{sha256}  prespecified_tier7_protocol.json\n", encoding="utf-8")
    print(f"\nLOCKED PROTOCOL -> {proto_path}")
    print(f"PROTOCOL SHA-256 -> {sha256}")


if __name__ == "__main__":
    main()
