"""Free-Form LLM SQL Feature Engineering Baseline (CAAFE / RelAgent style, WITHOUT Typed PIT DSL).

Used to quantify:
1. SQL syntax / runtime failure rate of unconstrained LLM feature engineering.
2. Silent Point-in-Time temporal leakage rate caught by CounterfactualLeakageAuditor.
3. Validation overfitting vs held-out test generalization compared to CHRONO-RSI.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.dsl.compiler import _q
from chrono_rsi.llm.client import LLMClient
from chrono_rsi.models.evaluator import TabularEvaluator


def _audit_raw_sql_leakage(
    sql_template: str,
    feat_col: str,
    ctx: RelBenchTaskContext,
    max_anchors: int = 256,
) -> Dict[str, Any]:
    """Counterfactual future-perturbation leakage audit on arbitrary raw DuckDB SQL.

    Uses REAL official validation anchors (at max validation timestamp `val_cut_ts`, where every
    active entity has genuine future target-horizon events in `con_full` after `val_cut_ts`) and
    violently corrupts + duplicates ALL rows with `tcol > val_cut_ts` across ALL timestamped tables.
    This catches both unbounded future reads AND target-window peeks (e.g. `date > a.__cutoff_ts AND date <= a.__cutoff_ts + 30d`).
    """
    con = ctx.con_full
    ts_tables = [
        (tn, tm["time_col"])
        for tn, tm in ctx.schema.tables.items()
        if tm.get("time_col")
    ]
    if not ts_tables:
        return {"is_leakage_free": True, "leaked_row_ratio": 0.0, "max_abs_diff": 0.0}

    # Sample REAL official validation anchors at the latest val cutoff timestamp so active entities
    # have genuine future target-window events in con_full (strictly > val_cut_ts)!
    val_sub = ctx.dev_df.loc[ctx.val_mask, ["__entity_id", "__cutoff_ts"]].copy()
    if len(val_sub) == 0:
        val_sub = ctx.dev_df[["__entity_id", "__cutoff_ts"]].copy()
    val_cut_ts = pd.Timestamp(val_sub["__cutoff_ts"].max())
    at_cut = val_sub[val_sub["__cutoff_ts"] == val_cut_ts].drop_duplicates(subset=["__entity_id"])
    if len(at_cut) < 16:
        # Fallback: pin up to max_anchors distinct val entities to val_cut_ts
        at_cut = val_sub.drop_duplicates(subset=["__entity_id"]).head(max_anchors).copy()
        at_cut["__cutoff_ts"] = val_cut_ts
    else:
        at_cut = at_cut.head(max_anchors).copy()
    at_cut = at_cut.reset_index(drop=True)
    at_cut.insert(0, "__row_id", np.arange(len(at_cut), dtype=np.int64))
    n_audit = len(at_cut)
    cut_iso = val_cut_ts.isoformat()

    audit_anchor = "__freeform_audit_anchor"
    con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")
    con.register("__freeform_audit_df", at_cut[["__row_id", "__entity_id", "__cutoff_ts"]])
    con.execute(f"CREATE TEMP TABLE {audit_anchor} AS SELECT * FROM __freeform_audit_df")

    explicit_future_pred = bool(
        re.search(r">\s*(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?__cutoff_ts\b", sql_template, flags=re.IGNORECASE)
        or re.search(r"__cutoff_ts\s*<\s*[a-zA-Z_]", sql_template, flags=re.IGNORECASE)
    )
    sql_run = sql_template.replace("{anchor_table}", audit_anchor)
    try:
        df_orig = con.execute(sql_run).df()
        if "__row_id" not in df_orig.columns:
            con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")
            return {"is_leakage_free": False, "leaked_row_ratio": 1.0, "error": "missing___row_id", "explicit_future_predicate": explicit_future_pred}
        val_cols = [c for c in df_orig.columns if c != "__row_id"]
        if not val_cols:
            con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")
            return {"is_leakage_free": not explicit_future_pred, "leaked_row_ratio": 1.0 if explicit_future_pred else 0.0, "max_abs_diff": 0.0, "explicit_future_predicate": explicit_future_pred}
        df_orig = df_orig.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(n_audit))
        orig = pd.to_numeric(df_orig[val_cols[0]], errors="coerce").to_numpy(dtype=np.float64)
    except Exception as exc:
        con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")
        return {"is_leakage_free": not explicit_future_pred, "leaked_row_ratio": 1.0 if explicit_future_pred else 0.0, "audit_error": str(exc)[:120], "explicit_future_predicate": explicit_future_pred}

    # Shadow ALL timestamped tables with future-corrupted & future-duplicated TEMP tables (tcol > val_cut_ts)!
    shadowed: List[str] = []
    try:
        for tn, tcol in ts_tables:
            qt = _q(tn)
            qts = _q(tcol)
            desc = con.execute(f"DESCRIBE main.{qt}").fetchall()
            sel = []
            for cname, ctype, *_ in desc:
                qc = _q(cname)
                ct = str(ctype).upper()
                fkeys = ctx.schema.tables[tn].get("fkeys") or {}
                pkey = ctx.schema.tables[tn].get("pkey")
                if cname == tcol or cname == pkey or cname in fkeys:
                    sel.append(qc)
                elif any(tok in ct for tok in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT")):
                    sel.append(
                        f"CASE WHEN {qts} > TIMESTAMP '{cut_iso}' THEN -999999.0 ELSE TRY_CAST({qc} AS DOUBLE) END AS {qc}"
                    )
                else:
                    sel.append(qc)
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {qt} AS "
                f"SELECT {', '.join(sel)} FROM main.{qt} "
                f"UNION ALL "
                f"SELECT {', '.join(sel)} FROM main.{qt} WHERE {qts} > TIMESTAMP '{cut_iso}'"
            )
            shadowed.append(qt)

        df_cf = con.execute(sql_run).df()
        df_cf = df_cf.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(n_audit))
        cf = pd.to_numeric(df_cf[val_cols[0]], errors="coerce").to_numpy(dtype=np.float64)
    except Exception as exc:
        return {"is_leakage_free": not explicit_future_pred, "leaked_row_ratio": 1.0 if explicit_future_pred else 0.0, "audit_error": str(exc)[:120], "explicit_future_predicate": explicit_future_pred}
    finally:
        for qt in shadowed:
            con.execute(f"DROP TABLE IF EXISTS temp.main.{qt}")
        con.execute(f"DROP TABLE IF EXISTS {audit_anchor}")

    if len(orig) != len(cf):
        return {"is_leakage_free": False, "leaked_row_ratio": 1.0, "max_abs_diff": float("inf"), "explicit_future_predicate": explicit_future_pred}
    both_nan = np.isnan(orig) & np.isnan(cf)
    diff = np.where(both_nan, 0.0, np.abs(orig - cf))
    diff = np.where(np.isnan(diff), np.inf, diff)
    leaked_ratio = float(np.mean(diff > 1e-6)) if len(diff) > 0 else 0.0
    is_clean = (leaked_ratio == 0.0) and (not explicit_future_pred)
    return {
        "is_leakage_free": is_clean,
        "leaked_row_ratio": leaked_ratio if leaked_ratio > 0 else (1.0 if explicit_future_pred else 0.0),
        "max_abs_diff": float(np.max(diff)) if len(diff) > 0 else 0.0,
        "explicit_future_predicate": explicit_future_pred,
    }


def run_freeform_sql_baseline(
    ctx: RelBenchTaskContext,
    llm: Optional[LLMClient],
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
