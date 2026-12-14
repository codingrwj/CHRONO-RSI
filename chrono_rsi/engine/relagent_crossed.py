"""RelAgent / ReFuGe-Style Iterative Free-SQL Feature Discovery Baseline (Ungated & Crossed with CHRONO-RSI Gate).

Implements a faithful iterative SQL feature synthesis agent with:
  1. Explicit point-in-time anti-leakage SQL instructions (`fact.ts <= a.__cutoff_ts`).
  2. One-shot automatic DuckDB SQL error self-repair on execution failures.
  3. Matched adaptive candidate budget (C, R_eff, M_max) identical to CHRONO-RSI (Proposition 2).
  4. Direct crossed evaluation under BOTH:
     - `relagent_val_filter`: standard validation-metric acceptance (RelAgent/ReFuGe style), logging
       both raw and counterfactual-leak-filtered 4-backbone 3-seed test metrics.
     - `relagent_crsi_gate`: the IDENTICAL iterative SQL generator crossed with CHRONO-RSI's
       exposed-cohort counterfactual PIT audit, collinearity pruning, entity-cohort firewall,
       Orthogonalized Margin-Matched Paired-Swap Probe, and Wang-Ramdas calibrated online e-BH!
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
import yaml

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.dsl.compiler import _q
from chrono_rsi.engine.freeform_sql_baseline import _audit_raw_sql_leakage, _exec_df_with_timeout
from chrono_rsi.engine.runner import build_entity_cohort_partition
from chrono_rsi.llm.client import BailianLLMClient
from chrono_rsi.models.evaluator import TabularEvaluator, WalkForwardResult
from chrono_rsi.stats.martingale_gate import WalkForwardMartingaleGate


def _adaptive_budget(ctx: RelBenchTaskContext, c_min: int = 2, c_max: int = 6, r_max: int = 6) -> Tuple[int, int, int]:
    n_dev = int(len(ctx.dev_df))
    n_ent = int(ctx.dev_df["__entity_id"].nunique())
    c_per_round = int(np.clip(int(np.floor(c_max * np.sqrt(n_dev / 20000.0))), c_min, c_max))
    r_eff = int(np.clip(int(np.floor(n_ent / 60.0)), 2, r_max))
    m_max = max(10, r_eff * c_per_round)
    return c_per_round, r_eff, m_max


def _build_schema_prompt(ctx: RelBenchTaskContext) -> str:
    tbl_lines = []
    for tn, tm in ctx.schema.tables.items():
        cols = [r[0] for r in ctx.con_dev.execute(f"DESCRIBE {_q(tn)}").fetchall()]
        tbl_lines.append(
            f"  - Table `{tn}`: cols={cols[:24]}, pkey={tm.get('pkey')}, "
            f"fkeys={tm.get('fkeys')}, time_col={tm.get('time_col')}"
        )
    return (
        f"Database: {ctx.dataset_name} | Task: {ctx.task_name} ({ctx.task_type}, metric={ctx.metric_name})\n"
        f"Description: {ctx.schema.task_description}\n"
        f"Anchor table placeholder: `{{anchor_table}}` with columns (`__row_id`, `__entity_id` matching "
        f"{ctx.entity_table}.{ctx.entity_col}, `__cutoff_ts`).\n"
        "Tables:\n" + "\n".join(tbl_lines)
    )


def _execute_sql_pair(
    sql_tpl: str,
    ctx: RelBenchTaskContext,
    n_dev: int,
    n_test: int,
    timeout_s: float = 35.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    sql_clean = str(sql_tpl).strip().rstrip(";")
    if "{anchor_table}" not in sql_clean:
        sql_clean = sql_clean.replace("__anchor_dev", "{anchor_table}")
    try:
        df_d = _exec_df_with_timeout(ctx.con_dev, sql_clean.replace("{anchor_table}", "__anchor_dev"), timeout_s=timeout_s)
        if "__row_id" not in df_d.columns:
            return None, None, f"Missing __row_id column; got cols={list(df_d.columns)[:6]}"
        vcols = [c for c in df_d.columns if c != "__row_id"]
        if not vcols:
            return None, None, "No feature column returned"
        vcol = vcols[0]
        df_d = df_d.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(n_dev))
        dv = pd.to_numeric(df_d[vcol], errors="coerce").to_numpy(dtype=np.float32)
        finite = dv[np.isfinite(dv)]
        if len(finite) < 10 or float(np.std(finite)) < 1e-8:
            return None, None, "constant_or_nan"

        df_t = _exec_df_with_timeout(ctx.con_full, sql_clean.replace("{anchor_table}", "__anchor_test"), timeout_s=timeout_s)
        if "__row_id" not in df_t.columns or vcol not in df_t.columns:
            return None, None, f"Test schema mismatch: cols={list(df_t.columns)[:6]}"
        df_t = df_t.drop_duplicates(subset=["__row_id"]).set_index("__row_id").reindex(range(n_test))
        tv = pd.to_numeric(df_t[vcol], errors="coerce").to_numpy(dtype=np.float32)
        return dv, tv, None
    except Exception as exc:
        return None, None, str(exc)[:220]


def _independent_3cut_physical_audit(
    accepted: List[Dict[str, Any]],
    ctx: RelBenchTaskContext,
    n_jobs: int = 8,
    timeout_s: float = 35.0,
) -> Dict[str, Any]:
    """Independent 3-cutoff physically truncated DuckDB snapshot verification on all accepted SQL queries."""
    if not accepted:
        return {"n_accepted": 0, "n_checks": 0, "n_phys_leaked": 0, "n_exec_errors": 0, "max_rel": 0.0, "features": []}

    anc_df = ctx.dev_df[["__row_id", "__entity_id", "__cutoff_ts"]].copy()
    ts_series = pd.to_datetime(anc_df["__cutoff_ts"])
    q_cutoffs = {
        "q25": pd.Timestamp(ts_series.quantile(0.25)),
        "q50": pd.Timestamp(ts_series.quantile(0.50)),
        "q75": pd.Timestamp(ts_series.quantile(0.75)),
    }
    db_dir = ctx.dataset_dir / "db"
    with open(ctx.dataset_dir / "manifest.yaml", "r", encoding="utf-8") as mf:
        tables_meta = yaml.safe_load(mf)["tables"]

    snap_cons: Dict[str, Tuple[Any, pd.DataFrame]] = {}
    for qk, t_cut in q_cutoffs.items():
        sub_anc = anc_df[ts_series <= t_cut].sort_values("__row_id").copy()
        con_snap = duckdb.connect(":memory:")
        con_snap.execute(f"PRAGMA threads={int(n_jobs)}")
        con_snap.execute("PRAGMA memory_limit='14GB'")
        for tbl_name, tmeta in tables_meta.items():
            pq = (db_dir / f"{tbl_name}.parquet").as_posix()
            if not Path(pq).exists():
                continue
            tcol = tmeta.get("time_col")
            if tcol:
                con_snap.execute(
                    f'CREATE VIEW "{tbl_name}" AS SELECT * FROM read_parquet(\'{pq}\') '
                    f'WHERE CAST("{tcol}" AS TIMESTAMP) <= TIMESTAMP \'{t_cut.strftime("%Y-%m-%d %H:%M:%S")}\''
                )
            else:
                con_snap.execute(f'CREATE VIEW "{tbl_name}" AS SELECT * FROM read_parquet(\'{pq}\')')
        con_snap.register("__anchor_snap_df", sub_anc)
        con_snap.execute("CREATE TABLE __anchor_snap AS SELECT * FROM __anchor_snap_df")
        snap_cons[qk] = (con_snap, sub_anc)

    ctx.con_full.register("__anchor_dev_full_df", anc_df)
    ctx.con_full.execute("CREATE OR REPLACE TABLE __anchor_dev_full AS SELECT * FROM __anchor_dev_full_df")
    all_dev_ids = anc_df["__row_id"].to_numpy()
    id_to_pos = {int(rid): i for i, rid in enumerate(all_dev_ids)}

    def _run_one(con_obj: Any, sql_tpl: str, anchor_tbl: str, expected_ids: np.ndarray) -> np.ndarray:
        df_out = _exec_df_with_timeout(con_obj, sql_tpl.replace("{anchor_table}", anchor_tbl), timeout_s=timeout_s)
        vcols = [c for c in df_out.columns if c != "__row_id"]
        if "__row_id" not in df_out.columns or not vcols:
            raise ValueError(f"Missing cols: {list(df_out.columns)}")
        s = df_out.drop_duplicates("__row_id").set_index("__row_id")[vcols[0]]
        return pd.to_numeric(s.reindex(expected_ids), errors="coerce").to_numpy(dtype=np.float64)

    feat_rows: List[Dict[str, Any]] = []
    tot_checks = 0
    tot_leaked = 0
    tot_errs = 0
    max_rel_all = 0.0
    try:
        for rec in accepted:
            fname = str(rec.get("name", "feat"))
            sql_tpl = str(rec.get("sql", ""))
            try:
                full_vals = _run_one(ctx.con_full, sql_tpl, "__anchor_dev_full", all_dev_ids)
            except Exception as exc:
                tot_errs += 1
                feat_rows.append({"name": fname, "n_checks": 0, "phys_leaked": True, "error": str(exc)[:140]})
                continue
            n_chk = 0
            any_leak = False
            mr_f = 0.0
            for qk, (con_snap, sub_anc) in snap_cons.items():
                sub_ids = sub_anc["__row_id"].to_numpy()
                sub_pos = np.array([id_to_pos[int(rid)] for rid in sub_ids], dtype=int)
                ref_vals = full_vals[sub_pos]
                try:
                    snap_vals = _run_one(con_snap, sql_tpl, "__anchor_snap", sub_ids)
                    n_chk += 1
                    tot_checks += 1
                except Exception:
                    tot_errs += 1
                    any_leak = True
                    continue
                both_nan = np.isnan(ref_vals) & np.isnan(snap_vals)
                one_nan = np.isnan(ref_vals) ^ np.isnan(snap_vals)
                abs_d = np.where(both_nan, 0.0, np.where(one_nan, np.inf, np.abs(ref_vals - snap_vals)))
                denom = np.maximum(np.maximum(np.abs(ref_vals), np.abs(snap_vals)), 1.0)
                rel_d = np.where(both_nan, 0.0, np.where(one_nan, np.inf, abs_d / denom))
                mr = float(np.max(rel_d)) if len(rel_d) else 0.0
                mr_f = max(mr_f, mr if np.isfinite(mr) else 1e30)
                if mr > 1e-9 or bool(np.any(one_nan)):
                    any_leak = True
            if any_leak:
                tot_leaked += 1
            if np.isfinite(mr_f):
                max_rel_all = max(max_rel_all, mr_f)
            feat_rows.append({"name": fname, "n_checks": n_chk, "phys_leaked": any_leak, "max_rel": mr_f})
    finally:
        for con_snap, _ in snap_cons.values():
            try:
                con_snap.close()
            except Exception:
                pass
        try:
            ctx.con_full.execute("DROP TABLE IF EXISTS __anchor_dev_full")
        except Exception:
            pass

    return {
        "n_accepted": len(accepted),
        "n_checks": tot_checks,
        "n_phys_leaked": tot_leaked,
        "n_exec_errors": tot_errs,
        "max_rel": max_rel_all,
        "features": feat_rows,
    }


def _is_collinear(dv: np.ndarray, X_dev: pd.DataFrame, mask: Optional[np.ndarray] = None, thr: float = 0.99) -> bool:
    arr = dv if mask is None else dv[mask]
    fin = np.isfinite(arr)
    if fin.sum() < 20:
        return False
    a = arr[fin].astype(np.float64)
    a_std = float(np.std(a))
    if a_std < 1e-12:
        return True
    a_z = (a - float(np.mean(a))) / a_std
    for col in X_dev.columns:
        b_raw = X_dev[col].to_numpy(dtype=np.float64)
        b = (b_raw if mask is None else b_raw[mask])[fin]
        b_fin = np.isfinite(b)
        if b_fin.sum() < 20:
            continue
        bv = b[b_fin]
        bs = float(np.std(bv))
        if bs < 1e-12:
            continue
        av = a_z[b_fin]
        r = abs(float(np.mean(av * ((bv - float(np.mean(bv))) / bs))))
        if r > thr:
            return True
    return False


def _fold_support_mask(dv: np.ndarray, ctx: RelBenchTaskContext, eval_mask: Optional[np.ndarray] = None) -> List[bool]:
    out = []
    for f in ctx.folds:
        if eval_mask is not None:
            va_idx = f.val_idx[eval_mask[f.val_idx]]
            sub = dv[va_idx]
            fin = sub[np.isfinite(sub)]
            out.append(bool(len(va_idx) >= 10 and len(fin) >= 5 and float(np.std(fin)) > 1e-8))
        else:
            sub = dv[f.val_idx]
            fin = sub[np.isfinite(sub)]
            out.append(bool(len(fin) >= 5 and float(np.std(fin)) > 1e-8))
    return out


def _repair_sql_once(
    llm: BailianLLMClient,
    schema_txt: str,
    sql_tpl: str,
    err_msg: str,
) -> Optional[str]:
    try:
        parsed = llm.chat_json([
            {
                "role": "system",
                "content": (
                    "You are a DuckDB SQL debugging assistant. Fix the broken feature query so it runs cleanly on "
                    "DuckDB, returns `(__row_id, feat_val)` ordered by `a.__row_id`, and strictly enforces "
                    "point-in-time safety (`fact_table.time_col <= a.__cutoff_ts` on every temporal join). "
                    'Respond ONLY with JSON: {"sql": "..."}'
                ),
            },
            {
                "role": "user",
                "content": f"{schema_txt}\nBroken SQL:\n{sql_tpl}\nDuckDB error:\n{err_msg}\nReturn repaired JSON.",
            },
        ])
        if isinstance(parsed, dict) and parsed.get("sql"):
            return str(parsed["sql"]).strip().rstrip(";")
    except Exception:
        pass
    return None


def run_relagent_crossed(
    ctx: RelBenchTaskContext,
    llm: BailianLLMClient,
    mode: str = "val_filter",  # "val_filter" | "crsi_gate" | "crsi_matchbonf"
    alpha: float = 0.15,
    gamma_mdl: float = 0.08,
    n_perm_rand: int = 19999,
    final_backbones: Tuple[str, ...] = ("lightgbm", "catboost", "xgboost", "mlp"),
    n_jobs: int = 8,
    seed: int = 42,
    out_dir: Optional[str | Path] = None,
    out_tag: str = "v12",
    run_phys_3cut_audit: bool = False,
) -> Dict[str, Any]:
    """Run RelAgent/ReFuGe-style iterative SQL feature agent under either validation filtering or CHRONO-RSI gates."""
    assert mode in ("val_filter", "crsi_gate", "crsi_matchbonf")
    is_gated = mode in ("crsi_gate", "crsi_matchbonf")
    t0 = time.time()
    timing = {"time_llm_s": 0.0, "time_duckdb_s": 0.0, "time_audit_s": 0.0, "time_wf_eval_s": 0.0}
    c_per_round, r_eff, m_max = _adaptive_budget(ctx)

    X_dev = ctx.base_dev_features.copy()
    X_test = ctx.base_test_features.copy()
    ev = TabularEvaluator(backbone="lightgbm", seed=seed, n_jobs=n_jobs, use_gpu=False)
    schema_txt = _build_schema_prompt(ctx)

    system_msg = (
        "You are an expert relational data mining agent (RelAgent / ReFuGe style) synthesizing DuckDB SQL "
        "features for a temporal forecasting database.\n"
        "STRICT REQUIREMENTS:\n"
        "1. Every query MUST select from `{anchor_table} a`, join temporal fact tables via valid foreign keys, "
        "and return exactly one row per `a.__row_id` (ordered by `a.__row_id`) with columns `(__row_id, feat_val)`.\n"
        "2. STRICT POINT-IN-TIME ANTI-LEAKAGE CHECK: every join to any timestamped table MUST enforce "
        "`fact.time_col <= a.__cutoff_ts` (never use future rows or unpartitioned global window functions).\n"
        "3. Propose diverse 1-hop and 2-hop temporal aggregations (counts, sums, means, recency, ratios, distinct counts).\n"
        "Respond ONLY with valid JSON:\n"
        '{"candidates": [{"name": "short_snake_name", "sql": "SELECT a.__row_id, ... AS feat_val FROM {anchor_table} a ... ORDER BY a.__row_id", "rationale": "..."}]}'
    )

    cohort_ids: Optional[np.ndarray] = None
    exposed_mask: Optional[np.ndarray] = None
    gate: Optional[WalkForwardMartingaleGate] = None
    deferred_pool: Dict[str, Dict[str, Any]] = {}
    if is_gated:
        cohort_ids = build_entity_cohort_partition(ctx, num_eval_cohorts=r_eff, warm_frac=0.25, seed=seed)
        exposed_mask = cohort_ids == 0
        gate = WalkForwardMartingaleGate(
            alpha=alpha,
            gamma_mdl=gamma_mdl,
            min_fold_pos_ratio=0.60,
            max_worst_fold_drop_ratio=0.85,
            ebh_boost=1.0,
            e_process_type="bounded_betting",
            max_rounds=r_eff,
            max_candidates=m_max,
            mode="matched_k1_bonf" if mode == "crsi_matchbonf" else "cal_ebh",
            adaptive_small_sample=True,
        )
        t_wf0 = time.time()
        cur_wf: WalkForwardResult = ev.evaluate_walk_forward_cohort(
            X_dev, ctx, eval_mask=exposed_mask, exclude_from_train_mask=(~exposed_mask)
        )
        timing["time_wf_eval_s"] += time.time() - t_wf0
    else:
        t_wf0 = time.time()
        cur_wf = ev.evaluate_walk_forward(X_dev, ctx)
        timing["time_wf_eval_s"] += time.time() - t_wf0

    accepted: List[Dict[str, Any]] = []
    rejected_names: List[str] = []
    all_records: List[Dict[str, Any]] = []
    n_proposed = 0
    n_repaired = 0
    n_sql_errors = 0
    n_audit_failed = 0
    n_collinear = 0

    for r in range(1, r_eff + 1):
        metric_line = (
            f"Exposed-cohort walk-forward {ctx.metric_name}: {cur_wf.mean_metric:.4f}"
            if is_gated
            else f"Current official val {ctx.metric_name}: {cur_wf.official_val_metric:.4f}"
        )
        user_msg = (
            f"=== ROUND {r}/{r_eff} ===\n{schema_txt}\n"
            f"{metric_line}\n"
            f"Admitted features ({len(accepted)}): {[a['name'] for a in accepted[-12:]]}\n"
            f"Previously rejected ({len(rejected_names)}): {rejected_names[-12:]}\n"
            f"Propose {c_per_round} diverse, point-in-time-safe DuckDB SQL feature queries in JSON."
        )
        try:
            t_l0 = time.time()
            parsed = llm.chat_json([{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}])
            timing["time_llm_s"] += time.time() - t_l0
            raw_cands = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
        except Exception as exc:
            all_records.append({"round": r, "status": "llm_parse_err", "error": str(exc)[:140]})
            if is_gated and cohort_ids is not None and exposed_mask is not None:
                exposed_mask = exposed_mask | (cohort_ids == r)
            continue

        # Execute & 1-shot repair batch
        exec_items: List[Tuple[str, str, np.ndarray, np.ndarray, Dict[str, Any]]] = []
        for idx, item in enumerate(raw_cands[:c_per_round]):
            n_proposed += 1
            if not isinstance(item, dict) or not item.get("sql"):
                n_sql_errors += 1
                continue
            cname = re.sub(r"[^a-zA-Z0-9_]", "_", str(item.get("name", f"ra_r{r}_{idx}")))[:36]
            fname = f"ra_r{r}_{idx}_{cname}"
            sql_tpl = str(item["sql"]).strip().rstrip(";")

            t_db0 = time.time()
            dv, tv, err = _execute_sql_pair(sql_tpl, ctx, len(X_dev), len(X_test))
            timing["time_duckdb_s"] += time.time() - t_db0
            if err is not None:
                # 1-shot SQL self-repair (RelAgent-style debugging loop)
                t_l1 = time.time()
                repaired_sql = _repair_sql_once(llm, schema_txt, sql_tpl, err)
                timing["time_llm_s"] += time.time() - t_l1
                if repaired_sql:
                    t_db1 = time.time()
                    dv, tv, err = _execute_sql_pair(repaired_sql, ctx, len(X_dev), len(X_test))
                    timing["time_duckdb_s"] += time.time() - t_db1
                    if err is None:
                        sql_tpl = repaired_sql
                        n_repaired += 1
            if err is not None or dv is None or tv is None:
                n_sql_errors += 1
                rejected_names.append(f"{fname}(sql_err)")
                all_records.append({"round": r, "name": fname, "status": "sql_error", "error": str(err)[:180]})
                continue

            # Exposed-cohort 2-cutoff physical-truncation PIT leakage audit (zero lookback-regex / PK false alarms!)
            t_aud0 = time.time()
            audit = _audit_raw_sql_leakage(sql_tpl, fname, ctx, anchor_mask=(exposed_mask if is_gated else None))
            timing["time_audit_s"] += time.time() - t_aud0
            if not audit.get("is_leakage_free", True):
                n_audit_failed += 1
                if is_gated:
                    rejected_names.append(f"{fname}(pit_leak)")
                    all_records.append({"round": r, "name": fname, "sql": sql_tpl, "status": "pregate_pit_reject", "leak_audit": audit})
                    continue

            if is_gated and _is_collinear(dv, X_dev, mask=exposed_mask):
                n_collinear += 1
                rejected_names.append(f"{fname}(collinear)")
                all_records.append({"round": r, "name": fname, "sql": sql_tpl, "status": "pregate_collinear", "leak_audit": audit})
                continue

            exec_items.append((fname, sql_tpl, dv, tv, audit))

        if mode == "val_filter":
            for fname, sql_tpl, dv, tv, audit in exec_items:
                X_cand = X_dev.copy()
                X_cand[fname] = dv
                t_wf1 = time.time()
                cand_wf = ev.evaluate_walk_forward(X_cand, ctx)
                timing["time_wf_eval_s"] += time.time() - t_wf1
                _, _, val_gain = cand_wf.compare_against_base(cur_wf, ctx)
                is_acc = val_gain > 1e-5
                rec = {
                    "round": r, "name": fname, "sql": sql_tpl,
                    "status": "accepted" if is_acc else "rejected",
                    "val_gain": float(val_gain), "official_val_metric": float(cand_wf.official_val_metric),
                    "leak_audit": audit,
                }
                all_records.append(rec)
                if is_acc:
                    X_dev[fname] = dv
                    X_test[fname] = tv
                    cur_wf = cand_wf
                    accepted.append(rec)
                else:
                    rejected_names.append(fname)
        elif mode == "crsi_matchbonf":
            assert cohort_ids is not None and exposed_mask is not None and gate is not None
            fresh_mask = cohort_ids == r
            unexposed_mask = cohort_ids >= r
            t_wf_b = time.time()
            base_wf_stage = ev.evaluate_walk_forward_cohort(
                X_dev,
                ctx,
                eval_mask=fresh_mask,
                exclude_from_train_mask=unexposed_mask,
                store_frozen_margins=True,
            )
            timing["time_wf_eval_s"] += time.time() - t_wf_b
            Xb_arr = X_dev.to_numpy(dtype=np.float32, copy=False)

            for seq_i, (fname, sql_tpl, dv, tv, audit) in enumerate(exec_items, start=1):
                t_wf1 = time.time()
                cand_wf = ev.evaluate_candidate_frozen_probe(
                    dv, base_wf_stage, ctx, X_base_dev=Xb_arr, use_orthogonalize=True
                )
                ent_s, _, _, fg, vg, _ = cand_wf.compare_against_base_paired_swap(
                    base_wf_stage,
                    ctx,
                    pair_seed=seed + int(r * 101),
                    match_base_margin=True,
                    use_exact_abs_env=True,
                )
                timing["time_wf_eval_s"] += time.time() - t_wf1
                f_mask = _fold_support_mask(dv, ctx, eval_mask=exposed_mask)
                mdl_sql = 2.50
                dec, p_val = gate.evaluate_matched_k1_bonf(
                    ent_s, fg, mdl_sql, active_fold_mask=f_mask, n_perm=n_perm_rand, perm_seed=None
                )
                rec = {
                    "round": r, "name": fname, "sql": sql_tpl,
                    "status": "accepted" if dec.accepted else "rejected",
                    "reason": dec.reason, "e_value": float(dec.e_value), "p_value": float(p_val),
                    "n_active_units": int(len(ent_s)), "leak_audit": audit,
                }
                all_records.append(rec)
                if dec.accepted:
                    gate.num_discoveries += 1
                    X_dev[fname] = dv
                    X_test[fname] = tv
                    accepted.append(rec)
                    t_rf = time.time()
                    base_wf_stage = ev.evaluate_walk_forward_cohort(
                        X_dev,
                        ctx,
                        eval_mask=fresh_mask,
                        exclude_from_train_mask=unexposed_mask,
                        store_frozen_margins=True,
                    )
                    timing["time_wf_eval_s"] += time.time() - t_rf
                    Xb_arr = X_dev.to_numpy(dtype=np.float32, copy=False)
                else:
                    rejected_names.append(fname)

            exposed_mask = exposed_mask | fresh_mask
            t_wf2 = time.time()
            cur_wf = ev.evaluate_walk_forward_cohort(
                X_dev, ctx, eval_mask=exposed_mask, exclude_from_train_mask=(~exposed_mask)
            )
            timing["time_wf_eval_s"] += time.time() - t_wf2
        else:
            assert cohort_ids is not None and exposed_mask is not None and gate is not None
            fresh_mask = cohort_ids == r
            unexposed_mask = cohort_ids >= r
            t_wf_b = time.time()
            base_wf_stage = ev.evaluate_walk_forward_cohort(
                X_dev,
                ctx,
                eval_mask=fresh_mask,
                exclude_from_train_mask=unexposed_mask,
                store_frozen_margins=True,
            )
            timing["time_wf_eval_s"] += time.time() - t_wf_b
            Xb_arr = X_dev.to_numpy(dtype=np.float32, copy=False)

            round_recs: Dict[str, Dict[str, Any]] = {}
            for seq_i, (fname, sql_tpl, dv, tv, audit) in enumerate(exec_items, start=1):
                t_wf1 = time.time()
                cand_wf = ev.evaluate_candidate_frozen_probe(
                    dv, base_wf_stage, ctx, X_base_dev=Xb_arr, use_orthogonalize=True
                )
                ent_s, _, _, fg, vg, _ = cand_wf.compare_against_base_paired_swap(
                    base_wf_stage,
                    ctx,
                    pair_seed=seed + int(r * 101),
                    match_base_margin=True,
                    use_exact_abs_env=True,
                )
                timing["time_wf_eval_s"] += time.time() - t_wf1
                f_mask = _fold_support_mask(dv, ctx, eval_mask=exposed_mask)
                mdl_sql = 2.50
                dec, p_val = gate.score_candidate_calibrated(
                    ent_s, fg, mdl_sql, active_fold_mask=f_mask, n_perm=n_perm_rand, perm_seed=None
                )
                rec = {
                    "round": r, "name": fname, "sql": sql_tpl, "status": "rejected",
                    "reason": dec.reason, "e_value": float(dec.e_value), "p_value": float(p_val),
                    "n_active_units": int(len(ent_s)), "leak_audit": audit,
                }
                round_recs[fname] = rec
                all_records.append(rec)
                if dec.is_stable and dec.e_value > 0.0:
                    deferred_pool[fname] = {"dv": dv, "tv": tv, "e_value": float(dec.e_value), "rec": rec}

            # Deferred-pool online e-BH (Theorem 2, unconditional admission!)
            if deferred_pool:
                pool_sorted = sorted(deferred_pool.items(), key=lambda kv: kv[1]["e_value"], reverse=True)
                r_prev = gate.num_discoveries
                k_star = 0
                for k_idx, (_, ent) in enumerate(pool_sorted, start=1):
                    thr_k = float(m_max) / (alpha * float(r_prev + k_idx))
                    if ent["e_value"] >= thr_k:
                        k_star = k_idx
                if k_star > 0:
                    for fname, ent in pool_sorted[:k_star]:
                        deferred_pool.pop(fname, None)
                        X_dev[fname] = ent["dv"]
                        X_test[fname] = ent["tv"]
                        ent["rec"]["status"] = "accepted"
                        ent["rec"]["reason"] = "martingale_ebh_accept"
                        gate.num_discoveries += 1
                        accepted.append(ent["rec"])
            for fname, rec in round_recs.items():
                if rec["status"] != "accepted":
                    rejected_names.append(fname)

            # Permanently retire cohort r into exposed history
            exposed_mask = exposed_mask | fresh_mask
            t_wf2 = time.time()
            cur_wf = ev.evaluate_walk_forward_cohort(
                X_dev, ctx, eval_mask=exposed_mask, exclude_from_train_mask=(~exposed_mask)
            )
            timing["time_wf_eval_s"] += time.time() - t_wf2

    phys_3cut = _independent_3cut_physical_audit(accepted, ctx, n_jobs=n_jobs) if run_phys_3cut_audit else None

    # Final 4-backbone 3-seed evaluation
    clean_cols = list(ctx.base_dev_features.columns) + [
        a["name"] for a in accepted if (a.get("leak_audit") or {}).get("is_leakage_free", True)
    ]
    final_evals: Dict[str, Any] = {}
    final_evals_clean: Dict[str, Any] = {}
    for bb in final_backbones:
        try:
            e_bb = TabularEvaluator(backbone=bb, seed=seed, n_jobs=n_jobs, use_gpu=False)
            final_evals[bb] = e_bb.evaluate_held_out_test(X_dev, X_test, ctx, seeds=(42, 43, 44))
            final_evals_clean[bb] = e_bb.evaluate_held_out_test(
                X_dev[clean_cols], X_test[clean_cols], ctx, seeds=(42, 43, 44)
            )
        except Exception as exc:
            final_evals[bb] = {"error": repr(exc)}

    n_exec = max(0, n_proposed - n_sql_errors)
    n_adm_leaked = sum(1 for a in accepted if not (a.get("leak_audit") or {}).get("is_leakage_free", True))
    out = {
        "dataset": ctx.dataset_name,
        "task": ctx.task_name,
        "method_name": f"relagent_{mode}_{out_tag}",
        "mode": mode,
        "seed": seed,
        "budget": {"C": c_per_round, "R_eff": r_eff, "M_max": m_max},
        "elapsed_s": round(time.time() - t0, 2),
        "timing_breakdown": {k: round(v, 3) for k, v in timing.items()},
        "num_proposed": n_proposed,
        "num_repaired": n_repaired,
        "num_sql_errors": n_sql_errors,
        "num_executable": n_exec,
        "sql_error_rate": round(n_sql_errors / max(n_proposed, 1), 4),
        "num_audit_failed": n_audit_failed,
        "leakage_rate_among_exec": round(n_audit_failed / max(n_exec, 1), 4),
        "num_collinear_dropped": n_collinear,
        "num_accepted": len(accepted),
        "num_accepted_leaked": n_adm_leaked,
        "phys_3cut_audit": phys_3cut,
        "final_test_evals": final_evals,
        "final_test_evals_leak_filtered": final_evals_clean,
        "records": all_records,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / f"relagent_{mode}_{out_tag}.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
    return out
