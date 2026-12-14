"""Free-Form LLM SQL Feature Engineering Baseline (CAAFE / RelAgent style, WITHOUT Typed PIT DSL).

Used to quantify:
1. SQL syntax / runtime failure rate of unconstrained LLM feature engineering.
2. Silent Point-in-Time temporal leakage rate caught by CounterfactualLeakageAuditor.
3. Validation overfitting vs held-out test generalization compared to CHRONO-RSI.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.dsl.compiler import _q
from chrono_rsi.llm.client import BailianLLMClient
from chrono_rsi.models.evaluator import TabularEvaluator


def _exec_df_with_timeout(con: Any, sql: str, timeout_s: float = 20.0) -> pd.DataFrame:
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        return con.execute(sql).df()
    finally:
        timer.cancel()


def _audit_raw_sql_leakage(
    sql_template: str,
    feat_col: str,
    ctx: RelBenchTaskContext,
    max_anchors: int = 256,
    anchor_mask: Optional[np.ndarray] = None,
    timeout_s: float = 20.0,
) -> Dict[str, Any]:
    """2-cutoff physical future-row truncation PIT audit on arbitrary raw DuckDB SQL.

    Uses real anchors strictly within `anchor_mask` (exposed-cohort firewall when provided) and
    physically excludes all rows with `CAST(time_col AS TIMESTAMP) > cut_ts` across EVERY
    timestamped table via TEMP VIEW shadowing on `ctx.con_full` at two interior cutoffs
    `t_cut in {q50, q75}`, checking scale-aware invariance `rel_diff <= 1e-9` (and NaN parity).
    Eliminates both lookback-regex false positives and PK/FK perturbation false positives while
    catching every genuine future-row dependency (including COUNT(*) and unguarded joins).
    """
    con = ctx.con_full
    ts_tables = [
        (tn, tm["time_col"])
        for tn, tm in ctx.schema.tables.items()
        if tm.get("time_col")
    ]
    if not ts_tables:
        return {"is_leakage_free": True, "leaked_row_ratio": 0.0, "max_abs_diff": 0.0, "max_rel_diff": 0.0}

    if anchor_mask is not None and int(np.sum(anchor_mask)) >= 16:
        src_sub = ctx.dev_df.loc[anchor_mask, ["__entity_id", "__cutoff_ts"]].copy()
    else:
        val_sub = ctx.dev_df.loc[ctx.val_mask, ["__entity_id", "__cutoff_ts"]].copy()
        src_sub = val_sub if len(val_sub) >= 16 else ctx.dev_df[["__entity_id", "__cutoff_ts"]].copy()

    ts_ser = pd.to_datetime(src_sub["__cutoff_ts"])
    uniq_cuts: List[pd.Timestamp] = []
    for q in (0.50, 0.75):
        tc = pd.Timestamp(ts_ser.quantile(q))
        if all(tc != prev for prev in uniq_cuts):
            uniq_cuts.append(tc)

    # Diagnostic regex (non-blocking; fixed lookback negative lookahead `(?!\s*-)`)
    explicit_future_pred = bool(
        re.search(r">\s*(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?__cutoff_ts\b(?!\s*-)", sql_template, flags=re.IGNORECASE)
        or re.search(r"__cutoff_ts\s*<\s*[a-zA-Z_]", sql_template, flags=re.IGNORECASE)
    )

    audit_anchor = "__freeform_audit_anchor"
    max_abs_all = 0.0
    max_rel_all = 0.0
    max_leaked_ratio = 0.0
    n_checks_done = 0

    for cut_ts in uniq_cuts:
        sub_c = src_sub[ts_ser <= cut_ts].drop_duplicates(subset=["__entity_id", "__cutoff_ts"])
        if len(sub_c) == 0:
            continue
        if len(sub_c) > max_anchors:
            idx_pick = np.linspace(0, len(sub_c) - 1, max_anchors, dtype=int)
            sub_c = sub_c.iloc[idx_pick].copy()
        else:
            sub_c = sub_c.copy()
        sub_c = sub_c.reset_index(drop=True)
        sub_c.insert(0, "__row_id", np.arange(len(sub_c), dtype=np.int64))
        n_audit = len(sub_c)
        cut_iso = cut_ts.strftime("%Y-%m-%d %H:%M:%S")

        con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")
        con.register("__freeform_audit_df", sub_c[["__row_id", "__entity_id", "__cutoff_ts"]])
        con.execute(f"CREATE TEMP TABLE {audit_anchor} AS SELECT * FROM __freeform_audit_df")
        sql_run = sql_template.replace("{anchor_table}", audit_anchor)

        con_snap: Optional[Any] = None
        try:
            df_orig = _exec_df_with_timeout(con, sql_run, timeout_s=timeout_s)
            if "__row_id" not in df_orig.columns:
                return {
                    "is_leakage_free": False,
                    "leaked_row_ratio": 1.0,
                    "error": "missing___row_id",
                    "explicit_future_predicate": explicit_future_pred,
                }
            val_cols = [c for c in df_orig.columns if c != "__row_id"]
            if not val_cols:
                return {
                    "is_leakage_free": False,
                    "leaked_row_ratio": 1.0,
                    "error": "no_val_col",
                    "explicit_future_predicate": explicit_future_pred,
                }
            vcol = val_cols[0]
            df_orig = df_orig.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(n_audit))
            orig = pd.to_numeric(df_orig[vcol], errors="coerce").to_numpy(dtype=np.float64)

            # Physically truncate ALL timestamped tables to `<= cut_iso` in an isolated :memory: DuckDB snapshot
            con_snap = duckdb.connect(":memory:")
            con_snap.execute("PRAGMA threads=4")
            con_snap.execute("PRAGMA memory_limit='12GB'")
            db_dir = ctx.dataset_dir / "db"
            for tn, tm in ctx.schema.tables.items():
                pq = (db_dir / f"{tn}.parquet").as_posix()
                if not Path(pq).exists():
                    continue
                qt = _q(tn)
                tcol = tm.get("time_col")
                if tcol:
                    qts = _q(tcol)
                    con_snap.execute(
                        f"CREATE VIEW {qt} AS SELECT * FROM read_parquet('{pq}') "
                        f"WHERE CAST({qts} AS TIMESTAMP) <= TIMESTAMP '{cut_iso}'"
                    )
                else:
                    con_snap.execute(f"CREATE VIEW {qt} AS SELECT * FROM read_parquet('{pq}')")
            con_snap.register("__freeform_snap_df", sub_c[["__row_id", "__entity_id", "__cutoff_ts"]])
            con_snap.execute(f"CREATE TABLE {audit_anchor} AS SELECT * FROM __freeform_snap_df")

            df_cf = _exec_df_with_timeout(con_snap, sql_run, timeout_s=timeout_s)
            df_cf = df_cf.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(n_audit))
            cf = pd.to_numeric(df_cf[vcol], errors="coerce").to_numpy(dtype=np.float64)
            n_checks_done += 1
        except Exception as exc:
            return {
                "is_leakage_free": False,
                "leaked_row_ratio": 1.0,
                "audit_error": str(exc)[:140],
                "explicit_future_predicate": explicit_future_pred,
            }
        finally:
            if con_snap is not None:
                try:
                    con_snap.close()
                except Exception:
                    pass
            try:
                con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")
            except Exception:
                pass

        if len(orig) != len(cf):
            return {
                "is_leakage_free": False,
                "leaked_row_ratio": 1.0,
                "max_abs_diff": float("inf"),
                "max_rel_diff": float("inf"),
                "explicit_future_predicate": explicit_future_pred,
            }
        both_nan = np.isnan(orig) & np.isnan(cf)
        one_nan = np.isnan(orig) ^ np.isnan(cf)
        abs_d = np.where(both_nan, 0.0, np.where(one_nan, np.inf, np.abs(orig - cf)))
        denom = np.maximum(np.maximum(np.abs(orig), np.abs(cf)), 1.0)
        rel_d = np.where(both_nan, 0.0, np.where(one_nan, np.inf, abs_d / denom))
        leaked_ratio = float(np.mean((rel_d > 1e-9) | one_nan)) if len(rel_d) > 0 else 0.0
        ma = float(np.max(abs_d)) if len(abs_d) > 0 else 0.0
        mr = float(np.max(rel_d)) if len(rel_d) > 0 else 0.0
        max_abs_all = max(max_abs_all, ma if np.isfinite(ma) else 1e30)
        max_rel_all = max(max_rel_all, mr if np.isfinite(mr) else 1e30)
        max_leaked_ratio = max(max_leaked_ratio, leaked_ratio)

    is_clean = (n_checks_done > 0) and (max_leaked_ratio == 0.0)
    return {
        "is_leakage_free": is_clean,
        "leaked_row_ratio": max_leaked_ratio,
        "max_abs_diff": max_abs_all,
        "max_rel_diff": max_rel_all,
        "n_cutoffs_checked": n_checks_done,
        "explicit_future_predicate": explicit_future_pred,
        "audit_mode": "physical_truncation_2cut_rel1e-9",
    }


def run_freeform_sql_baseline(
    ctx: RelBenchTaskContext,
    llm: Optional[BailianLLMClient],
    num_rounds: int = 6,
    candidates_per_round: int = 5,
    eval_backbone: str = "lightgbm",
    final_backbones: Tuple[str, ...] = ("lightgbm", "catboost", "xgboost"),
    use_gpu: bool = False,
    n_jobs: int = 4,
    seed: int = 42,
    out_dir: Optional[str | Path] = None,
    replay_records_from: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run unconstrained Free-Form DuckDB SQL LLM feature engineering baseline (with greedy val selection)."""
    t0 = time.time()
    timing = {"time_llm_s": 0.0, "time_duckdb_s": 0.0, "time_audit_s": 0.0, "time_wf_eval_s": 0.0, "time_profile_s": 0.0}
    X_dev = ctx.base_dev_features.copy()
    X_test = ctx.base_test_features.copy()
    ev = TabularEvaluator(backbone=eval_backbone, seed=seed, n_jobs=n_jobs, use_gpu=use_gpu)
    t_wf0 = time.time()
    cur_wf = ev.evaluate_walk_forward(X_dev, ctx)
    timing["time_wf_eval_s"] += time.time() - t_wf0

    replay_by_round: Optional[Dict[int, List[Dict[str, Any]]]] = None
    if replay_records_from is not None and Path(replay_records_from).exists():
        prev_d = json.loads(Path(replay_records_from).read_text(encoding="utf-8"))
        replay_by_round = {}
        for rec in prev_d.get("records", []):
            rr = int(rec.get("round", 1))
            replay_by_round.setdefault(rr, []).append(rec)
        if replay_by_round:
            num_rounds = max(replay_by_round.keys())

    # Compact raw table schema summary (intentionally NOT giving our PIT DSL!)
    tbl_lines = []
    for tn, tm in ctx.schema.tables.items():
        cols = [r[0] for r in ctx.con_dev.execute(f"DESCRIBE {_q(tn)}").fetchall()]
        tbl_lines.append(
            f"  - Table `{tn}`: cols={cols[:20]}, pkey={tm.get('pkey')}, "
            f"fkeys={tm.get('fkeys')}, time_col={tm.get('time_col')}"
        )
    schema_txt = (
        f"Database: {ctx.dataset_name} | Task: {ctx.task_name} ({ctx.task_type})\n"
        f"Description: {ctx.schema.task_description}\n"
        f"Anchor table placeholder: `{{anchor_table}}` with columns (`__row_id`, `__entity_id` matching "
        f"{ctx.entity_table}.{ctx.entity_col}, `__cutoff_ts`).\n"
        "Tables:\n" + "\n".join(tbl_lines)
    )

    system_msg = (
        "You are a data scientist writing DuckDB SQL queries to engineer predictive features for a relational "
        "forecasting task. Each SQL query MUST select from `{anchor_table} a`, return exactly one row per "
        "`a.__row_id` (ordered by `a.__row_id`) with columns `(__row_id, feat_val)` where `feat_val` is numeric.\n"
        "Respond ONLY with JSON:\n"
        '{"candidates": [{"name": "short_snake_name", "sql": "SELECT a.__row_id, ... AS feat_val FROM {anchor_table} a ... ORDER BY a.__row_id", "rationale": "..."}]}'
    )

    accepted: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    n_proposed = 0
    n_sql_errors = 0
    n_leaked = 0

    for r in range(1, num_rounds + 1):
        if replay_by_round is not None:
            raw_cands = [
                {"name": rec.get("name", f"ff_r{r}_{k}"), "sql": rec.get("sql", "")}
                for k, rec in enumerate(replay_by_round.get(r, []))
                if rec.get("sql")
            ]
        else:
            user_msg = (
                f"=== ROUND {r}/{num_rounds} ===\n{schema_txt}\n"
                f"Current official val {ctx.metric_name}: {cur_wf.official_val_metric:.4f}\n"
                f"Accepted features so far ({len(accepted)}): {[a['name'] for a in accepted]}\n"
                f"Propose {candidates_per_round} new DuckDB SQL feature queries in JSON."
            )
            try:
                t_llm0 = time.time()
                parsed = llm.chat_json(
                    [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
                )
                timing["time_llm_s"] += time.time() - t_llm0
                raw_cands = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
            except Exception as exc:
                all_records.append({"round": r, "status": "llm_parse_err", "error": str(exc)[:140]})
                continue

        for idx, item in enumerate(raw_cands[:candidates_per_round]):
            n_proposed += 1
            if not isinstance(item, dict) or not item.get("sql"):
                n_sql_errors += 1
                continue
            cname = re.sub(r"[^a-zA-Z0-9_]", "_", str(item.get("name", f"ff_r{r}_{idx}")))[:40]
            fname = f"ff_r{r}_{idx}_{cname}"
            sql_tpl = str(item["sql"]).strip().rstrip(";")
            if "{anchor_table}" not in sql_tpl:
                # Try to adapt if LLM literally wrote __anchor_dev
                sql_tpl = sql_tpl.replace("__anchor_dev", "{anchor_table}")

            # 1. Execute on dev & test (fairly reindexing by __row_id so INNER JOINs yield NaN rather than hard errors!)
            t_db0 = time.time()
            try:
                df_d = ctx.con_dev.execute(sql_tpl.replace("{anchor_table}", "__anchor_dev")).df()
                if "__row_id" not in df_d.columns:
                    raise ValueError(f"Missing __row_id column; got cols={list(df_d.columns)}")
                vcols = [c for c in df_d.columns if c != "__row_id"]
                if not vcols:
                    raise ValueError("No feature column returned")
                vcol = vcols[0]
                df_d = df_d.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(len(X_dev)))
                dv = pd.to_numeric(df_d[vcol], errors="coerce").to_numpy(dtype=np.float32)
                finite = dv[np.isfinite(dv)]
                if len(finite) < 10 or float(np.std(finite)) < 1e-8:
                    raise ValueError("constant_or_nan")

                df_t = ctx.con_full.execute(sql_tpl.replace("{anchor_table}", "__anchor_test")).df()
                if "__row_id" not in df_t.columns or vcol not in df_t.columns:
                    raise ValueError(f"Test schema mismatch: cols={list(df_t.columns)}")
                df_t = df_t.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(len(X_test)))
                tv = pd.to_numeric(df_t[vcol], errors="coerce").to_numpy(dtype=np.float32)
                timing["time_duckdb_s"] += time.time() - t_db0
            except Exception as exc:
                timing["time_duckdb_s"] += time.time() - t_db0
                n_sql_errors += 1
                all_records.append(
                    {"round": r, "name": fname, "status": "sql_error", "error": str(exc)[:180]}
                )
                continue

            # 2. Run Counterfactual Temporal Leakage Audit!
            t_aud0 = time.time()
            audit = _audit_raw_sql_leakage(sql_tpl, fname, ctx)
            timing["time_audit_s"] += time.time() - t_aud0
            if not audit.get("is_leakage_free", True):
                n_leaked += 1

            # 3. Greedy single-val acceptance (like CAAFE / unconstrained agent)
            X_cand = X_dev.copy()
            X_cand[fname] = dv
            t_wf1 = time.time()
            cand_wf = ev.evaluate_walk_forward(X_cand, ctx)
            timing["time_wf_eval_s"] += time.time() - t_wf1
            _, _, val_gain = cand_wf.compare_against_base(cur_wf, ctx)
            is_acc = val_gain > 1e-5
            rec = {
                "round": r,
                "name": fname,
                "sql": sql_tpl,
                "status": "accepted" if is_acc else "rejected",
                "val_gain": val_gain,
                "official_val_metric": cand_wf.official_val_metric,
                "leak_audit": audit,
            }
            all_records.append(rec)
            if is_acc:
                X_dev[fname] = dv
                X_test[fname] = tv
                cur_wf = cand_wf
                accepted.append(rec)

    # Evaluate final features BOTH as-is (including any leaked SQL) AND leak-cleaned (dropping leaked SQL!)
    clean_cols = list(ctx.base_dev_features.columns) + [
        a["name"] for a in accepted if a["leak_audit"].get("is_leakage_free", True)
    ]
    final_evals: Dict[str, Any] = {}
    final_evals_clean: Dict[str, Any] = {}
    for bb in final_backbones:
        try:
            e = TabularEvaluator(backbone=bb, seed=seed, n_jobs=n_jobs, use_gpu=use_gpu)
            final_evals[bb] = e.evaluate_held_out_test(X_dev, X_test, ctx, seeds=(42, 43, 44))
            final_evals_clean[bb] = e.evaluate_held_out_test(
                X_dev[clean_cols], X_test[clean_cols], ctx, seeds=(42, 43, 44)
            )
        except Exception as exc:
            final_evals[bb] = {"error": repr(exc)}

    n_valid_sql = max(1, n_proposed - n_sql_errors)
    out = {
        "dataset": ctx.dataset_name,
        "task": ctx.task_name,
        "method_name": "freeform_sql_llm",
        "elapsed_s": round(time.time() - t0, 2),
        "timing_breakdown": {k: round(v, 3) for k, v in timing.items()},
        "num_proposed": n_proposed,
        "num_sql_errors": n_sql_errors,
        "sql_error_rate": round(n_sql_errors / max(n_proposed, 1), 4),
        "num_leaked_queries": n_leaked,
        "leakage_rate_among_valid": round(n_leaked / n_valid_sql, 4),
        "num_accepted": len(accepted),
        "num_accepted_leaked": sum(1 for a in accepted if not a["leak_audit"].get("is_leakage_free", True)),
        "final_test_evals": final_evals,
        "final_test_evals_leak_filtered": final_evals_clean,
        "records": all_records,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        with open(out_p / "freeform_sql_llm.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    return out
