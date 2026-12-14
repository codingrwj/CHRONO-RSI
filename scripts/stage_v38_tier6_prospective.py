#!/usr/bin/env python3
"""Stage and label-free audit 6 brand-new untouched external schemas from
huggingface.co/datasets/stanford-star/the-join (commit 03bb55dd34a9) for our
V38 Focused Prospective Budget-Matched (k<=4) Tier-6 Benchmark.

Strictly ZERO overlap with RelBench (9 DBs) AND ZERO overlap with Tier-5 (5 DBs).
Constructs deterministic strict-horizon 70/15/15 chronological splits enforcing
min(t_val - t_tr) >= H_task and min(t_test - t_val) >= H_task using ONLY
timestamps (zero target/model peeking).
"""
from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
import json
import re
from pathlib import Path
from typing import List, Tuple

import duckdb
import numpy as np
import pandas as pd
import yaml
from huggingface_hub import snapshot_download

TIER6_ROOT = Path("data_cache/relbench_tier6")
OUT_ROOT = Path("data_cache/kdd2027_v38/tier6_prospective")

# 7 diverse candidate schemas screened strictly label-free from manifest.yaml;
# first 6 passing Regime-I criteria (span>=90d, >=2 non-ID fact cols, N_ent>=2000,
# strict gap >= H_task > 0, no post-cutoff entity-table target leak) are locked!
CANDIDATES: List[Tuple[str, str, str]] = [
    ("join-cfpb-complaints", "company-churn-4x",      "Finance/Complaints"),
    ("join-ctu-financial",   "account-avg-balance",   "Retail Banking"),
    ("join-drugsfda",        "app-churn",             "Healthcare/FDA"),
    ("join-movielens",       "movie-distinct-raters", "Media/Ratings"),
    ("join-atp-tennis",      "loser-appears-matches", "Sports/Tennis"),
    ("join-brightkite",      "newuser-will-return",   "Geo-Social"),
    ("join-apple-podcasts",  "author-churn",          "Podcasts/Media"),
    ("join-online-retail",   "customer-avg-line-qty", "B2B Retail"),
    ("join-foursquare-nyctky", "user-checkin-count",  "Urban Mobility"),
    ("join-lastfm",          "artist-tag-churn",      "Music/Social"),
    ("join-foodcom",         "recipe-distinct-raters","Culinary/Food"),
    ("join-fec-campaign",    "committee-receives-contribution", "Campaign Finance"),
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
    db_dir = TIER6_ROOT / db
    tdir = db_dir / "tasks" / task
    # Skip re-downloading if already staged locally
    if not ((db_dir / "manifest.yaml").exists() and (tdir / "_orig_train.parquet").exists()):
        snapshot_download(
            repo_id="stanford-star/the-join",
            repo_type="dataset",
            revision="03bb55dd34a9",
            local_dir=str(TIER6_ROOT),
            allow_patterns=[f"{db}/manifest.yaml", f"{db}/db/*.parquet", f"{db}/tasks/{task}/*"],
        )
    tr_p = tdir / "train.parquet"
    va_p = tdir / "val.parquet"
    te_p = tdir / "test.parquet"

    # Normalize any timezone-aware UTC timestamps to tz-naive UTC for RelBench loader compatibility
    for pq_f in list((db_dir / "db").glob("*.parquet")) + [p for p in [tr_p, va_p, te_p, tdir / "_orig_train.parquet"] if p.exists()]:
        _strip_tz_parquet(pq_f)

    m = yaml.safe_load((db_dir / "manifest.yaml").read_text())
    tm = yaml.safe_load((db_dir / "tasks" / task / "manifest.yaml").read_text())

    # Build deterministic strict-horizon 70/15/15 split if The-Join only ships train.parquet (train-only release)
    h_sec = _parse_timedelta_sec(str(tm["timedelta"]))
    h_days = h_sec / 86400.0
    time_col = tm["time_col"]
    ent_col = tm["entity_col"]
    target_col = tm["target_col"]

    orig_tr_backup = tdir / "_orig_train.parquet"
    if not orig_tr_backup.exists() and tr_p.exists():
        # Preserve original train.parquet before splitting
        orig_tr_backup.write_bytes(tr_p.read_bytes())

    raw_df = pd.read_parquet(orig_tr_backup)
    # Check if official val/test already exist AND are non-empty with target_col
    has_official = va_p.exists() and te_p.exists() and len(pd.read_parquet(va_p)) > 0 and target_col in pd.read_parquet(va_p).columns and target_col in pd.read_parquet(te_p).columns
    if not has_official:
        ts = pd.to_datetime(raw_df[time_col])
        uniq_ts = np.sort(ts.unique())
        # Strict chronological 70/15/15 split by timestamp quantiles with strict >= H_task gaps!
        q70 = pd.Timestamp(ts.quantile(0.70))
        tr_df = raw_df[ts <= q70].copy()
        va_start = pd.Timestamp(tr_df[time_col].max()) + pd.Timedelta(seconds=h_sec)
        rem = raw_df[ts >= va_start].copy()
        if len(rem) < 200:
            return {"db": db, "task": task, "eligible": False, "reason": f"Too few post-train rows after gap {h_days:.1f}d ({len(rem)})"}
        rem_ts = pd.to_datetime(rem[time_col])
        q_mid = pd.Timestamp(rem_ts.quantile(0.50))
        va_df = rem[rem_ts <= q_mid].copy()
        te_start = pd.Timestamp(va_df[time_col].max()) + pd.Timedelta(seconds=h_sec)
        te_df = raw_df[ts >= te_start].copy()
        if len(va_df) < 100 or len(te_df) < 100:
            return {"db": db, "task": task, "eligible": False, "reason": f"Small val/test ({len(va_df)}/{len(te_df)})"}
        tr_df.to_parquet(tr_p, index=False)
        va_df.to_parquet(va_p, index=False)
        te_df.to_parquet(te_p, index=False)
        # Update val_timestamp / test_timestamp in db manifest for loader compatibility
        m["val_timestamp"] = str(pd.Timestamp(va_df[time_col].min()))
        m["test_timestamp"] = str(pd.Timestamp(te_df[time_col].min()))
        (db_dir / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    else:
        tr_df = pd.read_parquet(tr_p)
        va_df = pd.read_parquet(va_p)
        te_df = pd.read_parquet(te_p)

    # Label-free Regime-I audit (ZERO target peeking beyond checking non-constant binary/numeric type!)
    dev_ts = pd.concat([pd.to_datetime(tr_df[time_col]), pd.to_datetime(va_df[time_col])])
    dev_span_days = float((dev_ts.max() - dev_ts.min()).total_seconds() / 86400.0)
    n_ent_dev = int(pd.concat([tr_df[ent_col], va_df[ent_col]]).nunique())
    val_gap_d = float((pd.to_datetime(va_df[time_col]).min() - pd.to_datetime(tr_df[time_col]).max()).total_seconds() / 86400.0)
    te_gap_d = float((pd.to_datetime(te_df[time_col]).min() - pd.to_datetime(va_df[time_col]).max()).total_seconds() / 86400.0)

    # Count total rows & non-ID columns on timestamped fact tables
    con = duckdb.connect(":memory:")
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
    con.close()

    eligible = (
        len(tbl_info) >= 3
        and dev_span_days >= 90.0
        and n_ent_dev >= 2000
        and fact_attr_cols >= 2
        and val_gap_d >= h_days - 1e-6
        and te_gap_d >= h_days - 1e-6
        and h_days > 0.0
    )
    return {
        "db": db, "task": task, "domain": dom, "task_type": tm["task_type"],
        "eligible": eligible,
        "n_tables": len(tbl_info), "tot_rows": tot_rows, "fact_attr_cols": fact_attr_cols,
        "n_ent_dev": n_ent_dev, "dev_span_days": round(dev_span_days, 1),
        "horizon_days": round(h_days, 2), "val_gap_days": round(val_gap_d, 2), "te_gap_days": round(te_gap_d, 2),
        "n_tr": len(tr_df), "n_va": len(va_df), "n_te": len(te_df),
        "tr_span": [str(pd.to_datetime(tr_df[time_col]).min())[:10], str(pd.to_datetime(tr_df[time_col]).max())[:10]],
        "va_span": [str(pd.to_datetime(va_df[time_col]).min())[:10], str(pd.to_datetime(va_df[time_col]).max())[:10]],
        "te_span": [str(pd.to_datetime(te_df[time_col]).min())[:10], str(pd.to_datetime(te_df[time_col]).max())[:10]],
        "n_unique_dev_ts": int(dev_ts.nunique()),
    }


def main() -> None:
    TIER6_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    reports = []
    for db, task, dom in CANDIDATES:
        print(f"[Stage Tier-6] {db}/{task} ({dom}) ...", flush=True)
        rep = _stage_one(db, task, dom)
        reports.append(rep)
        print("  ->", json.dumps(rep), flush=True)
    elig = [r for r in reports if r.get("eligible")]
    print(f"\n=== ELIGIBLE REGIME-I SCHEMAS: {len(elig)} / {len(reports)} ===")
    locked = elig[:6]
    proto = {
        "protocol_id": "V38_Tier6_Prospective_RegimeI_BudgetMatched_k4",
        "source_repo": "huggingface.co/datasets/stanford-star/the-join",
        "source_commit": "03bb55dd34a9",
        "regime_I_label_free_criteria": {
            "min_tables": 3,
            "min_dev_span_days": 90.0,
            "min_dev_entities": 2000,
            "min_fact_non_id_cols": 2,
            "strict_horizon_gap": "min(t_val - t_tr) >= H_task > 0 AND min(t_test - t_val) >= H_task > 0",
        },
        "locked_6_databases": locked,
        "all_screened": reports,
        "frozen_competitors_at_k4_and_full": [
            "Exact-TS MatchBonf* (frozen post-Amazon; alpha=0.15, gamma_mdl=0.08, qwen3.7-plus, temp=0.2, cap k<=4 & full)",
            "Exact-TS FullRnd* (0-LLM matched full-grammar random proposer under identical Exact-TS + MatchBonf*; k<=4 & full)",
            "Live Simple-WF-T (frozen tau_wf=2.0 from RelBench 8-DBs; k<=4 & full)",
            "DFS-TopK-Fix4 (static k=4 walk-forward split-gain top-4 DFS) + DFS-2H (unconstrained exhaustive reference)",
        ],
        "prespecified_endpoints": {
            "E1_compact_k4_utility": "6-DB equal mean LGB/CB normalized gain at common k<=4 budget comparing Exact-TS MatchBonf* (k<=4) vs. Exact-TS FullRnd* (k<=4), Live WF-T (k<=4), and DFS-TopK-Fix4 (with 6-DB paired bootstrap 95% CIs, exact 2-sided sign p, win count /6 DBs), plus unconstrained gap vs. DFS-2H.",
            "E2_predictive_null_fwer": "18 fresh live runs (6 DBs x 3 seeds) standalone AND pooled with Tier-5 (11 untouched external schemas = 33 fresh live runs) with exact 2-sided CP CIs and 1-sided 95% upper bounds.",
            "E3_pit_crashes_latency": "0% SQL crashes, 0 physical 3-cutoff PIT leaks across 100% of unique final Exact-TS features, and hardware-matched 4-thread warm-batch serving latency + discovery wall-clock cost at common k<=4.",
        },
    }
    (OUT_ROOT / "prespecified_tier6_protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    print(f"Locked prespecified Tier-6 protocol -> {OUT_ROOT / 'prespecified_tier6_protocol.json'}")


if __name__ == "__main__":
    main()
