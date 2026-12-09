"""Semi-Synthetic Known Ground-Truth Benchmark for Joint True-FDP & True-Recall Evaluation (v10).

Constructs controlled semi-synthetic tasks directly on real RelBench schemas, real entity panels,
real timestamps, real walk-forward folds, and real materialized PIT relational features:
  - Extracts K* = 6 real, non-collinear PIT relational features f*_1..f*_6 from the database.
  - Generates semi-synthetic binary labels Y_syn ~ Bernoulli(sigmoid(0.85*z_0(X_base) + sum_k w_k * s*_k))
    with heterogeneous incremental weights w_k in {0.20, 0.26, 0.32, 0.38, 0.46, 0.54}, where s*_k is
    the standardized X_base-orthogonal component of f*_k so every f*_k is a provable non-null signal!
  - Mixes the K* = 6 true features with 30 hard conditional nulls H_0 (10 linear correlated F = z_0 + eta,
    10 nonlinear correlated F = tanh(1.5*z_0) + 0.5*z_0^2 + eta, 5 shared-neighbor relational hub nulls,
    and 5 time-varying heteroscedastic nulls) across 6 rounds x 6 candidates/round.
  - Evaluates ALL competing statistical gates on the EXACT same candidate stream & labels, reporting:
      True Empirical FDP, True Discovery Recall, True TP/FP, and Held-Out Test ROC-AUC (vs Raw & Oracle)!
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.dsl.ast_nodes import CombinatorSpec
from chrono_rsi.dsl.compiler import PITCombinatorCompiler
from chrono_rsi.engine.runner import (
    ChronoRSIConfig,
    ChronoRSIRunner,
    _compute_h0_base_signal_score,
    _extract_shared_neighbor_ids,
    build_dfs_2hop_specs,
    generate_spurious_decoy_column,
    sample_random_dsl_specs,
)
from chrono_rsi.models.evaluator import TabularEvaluator, build_entity_cohort_partition


def _orth_component(f_dev: np.ndarray, f_test: np.ndarray, Xb_dev: np.ndarray, Xb_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute standardized X_base-orthogonal innovation s* = (f - Ridge(X_base)) / std."""
    fd = np.asarray(f_dev, dtype=np.float64)
    ft = np.asarray(f_test, dtype=np.float64)
    fin_d = np.isfinite(fd)
    med_f = float(np.median(fd[fin_d])) if np.any(fin_d) else 0.0
    fd_c = np.where(fin_d, fd, med_f)
    ft_c = np.where(np.isfinite(ft), ft, med_f)
    if Xb_dev.shape[1] > 0:
        med_x = np.nanmedian(Xb_dev, axis=0)
        med_x = np.where(np.isfinite(med_x), med_x, 0.0)
        Xd = np.where(np.isfinite(Xb_dev), Xb_dev, med_x)
        Xt = np.where(np.isfinite(Xb_test), Xb_test, med_x)
        mu = np.mean(Xd, axis=0)
        sd = np.maximum(np.std(Xd, axis=0), 1e-6)
        Xd_z = np.clip((Xd - mu) / sd, -10.0, 10.0)
        Xt_z = np.clip((Xt - mu) / sd, -10.0, 10.0)
        A = np.column_stack([np.ones(len(Xd_z)), Xd_z])
        reg = np.eye(A.shape[1]) * 2.0
        reg[0, 0] = 1e-6
        try:
            w = np.linalg.solve(A.T @ A + reg, A.T @ fd_c)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(A, fd_c, rcond=None)[0]
        rd = fd_c - (w[0] + Xd_z @ w[1:])
        rt = ft_c - (w[0] + Xt_z @ w[1:])
    else:
        rd = fd_c - float(np.mean(fd_c))
        rt = ft_c - float(np.mean(fd_c))
    r_sd = float(np.std(rd))
    if r_sd < 1e-6:
        return np.zeros_like(rd), np.zeros_like(rt), 0.0
    r_mu = float(np.mean(rd))
    return np.clip((rd - r_mu) / r_sd, -4.0, 4.0), np.clip((rt - r_mu) / r_sd, -4.0, 4.0), r_sd / max(float(np.std(fd_c)), 1e-6)


def build_semisynthetic_benchmark(
    ctx: RelBenchTaskContext,
    seed: int = 42,
    k_true: int = 6,
    n_rounds: int = 6,
    cands_per_round: int = 6,
) -> Tuple[RelBenchTaskContext, List[List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool, str]]], Dict[str, Any]]:
    """Build a real-schema semi-synthetic task context + fixed 6-round candidate stream with known truth.

    Returns:
      - `syn_ctx`: shallow copy of `ctx` with binary semi-synthetic `__target` on `dev_df` and `test_df`.
      - `round_batches`: list of `n_rounds` batches; each item is `(spec, dev_col, test_col, num_hops, is_null, kind)`.
      - `meta`: dict containing true feature names, raw/oracle test AUC, and null type breakdown.
    """
    rng = np.random.default_rng(70_000 + int(seed) * 1009)
    compiler = PITCombinatorCompiler(ctx.schema)
    X_dev_base = ctx.base_dev_features
    X_test_base = ctx.base_test_features
    Xb_dev = X_dev_base.to_numpy(dtype=np.float64, copy=False)
    Xb_test = X_test_base.to_numpy(dtype=np.float64, copy=False)
    mdl_map = {c: 1.0 for c in X_dev_base.columns}

    # 1. Materialize K* = 6 real, diverse, low-collinearity PIT relational features from the real DB!
    cand_pool = build_dfs_2hop_specs(ctx, max_features=40)
    seen_k = {s.canonical_key() for s in cand_pool}
    cand_pool.extend(
        sample_random_dsl_specs(ctx, [], seen_k, n=25, rng=rng, enable_text_stats=False)
    )
    true_items: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]] = []
    orth_vecs: List[np.ndarray] = []

    for sp in cand_pool:
        if len(true_items) >= k_true:
            break
        ok, _, nh = compiler.validate_spec(sp, mdl_map)
        if not ok:
            continue
        try:
            dv = compiler.materialize(sp, ctx.con_dev, "__anchor_dev", existing_df=X_dev_base)
            fin = dv[np.isfinite(dv)]
            if len(fin) < max(30, int(0.10 * len(dv))) or float(np.std(fin)) < 1e-6:
                continue
            tv = compiler.materialize(sp, ctx.con_full, "__anchor_test", existing_df=X_test_base)
        except Exception:
            continue
        sd_orth, st_orth, var_frac = _orth_component(dv, tv, Xb_dev, Xb_test)
        if var_frac < 0.25:
            continue  # Require genuine novel variance beyond X_base!
        # Ensure low pairwise correlation (< 0.70) among planted true features
        u = sd_orth / max(float(np.linalg.norm(sd_orth)), 1e-8)
        if any(abs(float(np.dot(u, prev))) > 0.70 for prev in orth_vecs):
            continue
        orth_vecs.append(u)
        true_items.append((sp, dv.astype(np.float32), tv.astype(np.float32), nh, sd_orth, st_orth))

    # Fallback synthetic orthogonal signal features if a tiny schema had fewer than k_true distinct real features
    while len(true_items) < k_true:
        idx = len(true_items) + 1
        s_d = rng.normal(0.0, 1.0, size=len(ctx.dev_df))
        s_t = rng.normal(0.0, 1.0, size=len(ctx.test_df))
        sp = CombinatorSpec("WindowAgg", "mean", f"__syn_true_{idx}", value_col=f"sig_{idx}", window_days=30, source="true_syn")
        true_items.append((sp, s_d.astype(np.float32), s_t.astype(np.float32), 1, s_d, s_t))

    # 2. Construct realistic semi-synthetic binary labels Y_syn on dev & test!
    # Base prognostic component z_base_syn is a fixed deterministic function of X_base
    if Xb_dev.shape[1] > 0:
        med_x = np.nanmedian(Xb_dev, axis=0)
        med_x = np.where(np.isfinite(med_x), med_x, 0.0)
        Xd = np.where(np.isfinite(Xb_dev), Xb_dev, med_x)
        Xt = np.where(np.isfinite(Xb_test), Xb_test, med_x)
        mu = np.mean(Xd, axis=0)
        sd = np.maximum(np.std(Xd, axis=0), 1e-6)
        Xd_z = np.clip((Xd - mu) / sd, -6.0, 6.0)
        Xt_z = np.clip((Xt - mu) / sd, -6.0, 6.0)
        w_base = rng.normal(0.0, 1.0, size=Xb_dev.shape[1])
        w_base /= max(float(np.linalg.norm(w_base)), 1e-6)
        zb_d = Xd_z @ w_base
        zb_t = Xt_z @ w_base
        zb_sd = max(float(np.std(zb_d)), 1e-6)
        zb_d = (zb_d - float(np.mean(zb_d))) / zb_sd
        zb_t = (zb_t - float(np.mean(zb_d))) / zb_sd
    else:
        zb_d = np.zeros(len(ctx.dev_df), dtype=np.float64)
        zb_t = np.zeros(len(ctx.test_df), dtype=np.float64)

    weights = [0.22, 0.28, 0.34, 0.40, 0.48, 0.56][:k_true]
    logits_d = 0.85 * zb_d.copy()
    logits_t = 0.85 * zb_t.copy()
    for wk, (_, _, _, _, sd_o, st_o) in zip(weights, true_items):
        logits_d += wk * sd_o
        logits_t += wk * st_o

    p_d = 1.0 / (1.0 + np.exp(-np.clip(logits_d, -12.0, 12.0)))
    p_t = 1.0 / (1.0 + np.exp(-np.clip(logits_t, -12.0, 12.0)))
    y_syn_d = (rng.random(len(p_d)) < p_d).astype(np.float64)
    y_syn_t = (rng.random(len(p_t)) < p_t).astype(np.float64)

    syn_ctx = copy.copy(ctx)
    syn_ctx.dev_df = ctx.dev_df.copy()
    syn_ctx.test_df = ctx.test_df.copy()
    syn_ctx.dev_df["__target"] = y_syn_d
    syn_ctx.test_df["__target"] = y_syn_t
    syn_ctx.task_type = "binary_classification"
    syn_ctx.metric_name = "roc_auc"
    syn_ctx.higher_is_better = True

    # 3. Precompute H_0 base score (strictly on Cohort 0!) & relational hub IDs for hard conditional nulls
    cohort_ids = build_entity_cohort_partition(syn_ctx, num_eval_cohorts=n_rounds, warm_frac=0.25, seed=seed)
    h0_scores = _compute_h0_base_signal_score(syn_ctx, cohort_ids=cohort_ids)
    shared_hubs = _extract_shared_neighbor_ids(syn_ctx)

    # 4. Build 6 rounds x 6 candidates/round = 36 candidates (1 true + 5 hard conditional nulls per round!)
    # Per-round hard null mix: 2 corr_linear + 1 corr_nonlinear + 1 shared_neighbor + 1 heteroscedastic (30 total!)
    null_schedule = ["corr_linear", "corr_linear", "corr_nonlinear", "shared_neighbor", "heteroscedastic"]
    round_batches: List[List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool, str]]] = []
    decoy_id = 0
    true_names: List[str] = []

    perm_true = rng.permutation(k_true).tolist()
    for r in range(n_rounds):
        batch: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool, str]] = []
        if r < len(perm_true):
            sp, dv, tv, nh, _, _ = true_items[perm_true[r]]
            true_names.append(sp.feature_name())
            batch.append((sp, dv, tv, nh, False, "true_signal"))
        n_nulls_r = cands_per_round - len(batch)
        for j in range(n_nulls_r):
            decoy_id += 1
            ntype = null_schedule[j % len(null_schedule)]
            dv_n, tv_n = generate_spurious_decoy_column(
                syn_ctx.dev_df,
                syn_ctx.test_df,
                syn_ctx,
                decoy_id=decoy_id,
                decoy_type=ntype,
                seed=seed,
                h0_base_scores=h0_scores,
                shared_hubs=shared_hubs,
            )
            sp_n = CombinatorSpec(
                op="WindowAgg",
                agg="mean",
                path_id=f"__hardnull_{decoy_id}",
                value_col=f"{ntype}_{decoy_id}",
                window_days=30,
                rationale=f"Hard conditional null ({ntype})",
                source="decoy",
            )
            batch.append((sp_n, dv_n, tv_n, 2, True, ntype))
        order = rng.permutation(len(batch)).tolist()
        round_batches.append([batch[i] for i in order])

    # Evaluate Raw and Oracle (X_base + exact K* true features) test AUC
    ev_lgb = TabularEvaluator(backbone="lightgbm", seed=seed, n_jobs=4)
    raw_auc = ev_lgb.evaluate_held_out_test(X_dev_base, X_test_base, syn_ctx, seeds=(42, 43, 44))["test_metric_mean"]
    X_dev_or = X_dev_base.copy()
    X_test_or = X_test_base.copy()
    for sp, dv, tv, _, _, _ in true_items:
        X_dev_or[sp.feature_name()] = dv
        X_test_or[sp.feature_name()] = tv
    oracle_auc = ev_lgb.evaluate_held_out_test(X_dev_or, X_test_or, syn_ctx, seeds=(42, 43, 44))["test_metric_mean"]

    meta = {
        "k_true": k_true,
        "n_nulls": decoy_id,
        "true_feature_names": true_names,
        "raw_test_auc": float(raw_auc),
        "oracle_test_auc": float(oracle_auc),
        "signal_weights": weights,
    }
    return syn_ctx, round_batches, meta


def run_semisynthetic_gate_eval(
    syn_ctx: RelBenchTaskContext,
    round_batches: List[List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool, str]]],
    meta: Dict[str, Any],
    cfg: ChronoRSIConfig,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one statistical gate configuration over the fixed semi-synthetic stream and measure True FDP & Recall."""
    t0 = time.time()
    cfg_run = copy.copy(cfg)
    cfg_run.num_rounds = len(round_batches)
    cfg_run.candidates_per_round = max(len(b) for b in round_batches)
    cfg_run.adaptive_small_sample = False  # Fixed 6x6 = 36 horizon for exact controlled ground-truth audit!
    cfg_run.audit_leakage = False
    cfg_run.inject_decoys_per_round = 0
    cfg_run.all_null_mode = False

    runner = ChronoRSIRunner(syn_ctx, cfg_run, llm_client=None)
    X_dev = syn_ctx.base_dev_features.copy()
    X_test = syn_ctx.base_test_features.copy()
    mdl_map: Dict[str, float] = {c: 1.0 for c in X_dev.columns}
    deferred_pool: Dict[str, Dict[str, Any]] = {}

    cohort_ids: Optional[np.ndarray] = None
    exposed_mask: Optional[np.ndarray] = None
    stage_cursor = 0
    if cfg_run.use_fresh_cohorts:
        cohort_ids = build_entity_cohort_partition(
            syn_ctx, num_eval_cohorts=len(round_batches), warm_frac=cfg_run.warm_cohort_frac, seed=cfg_run.seed
        )
        exposed_mask = cohort_ids == 0
        cur_wf = runner.evaluator.evaluate_walk_forward_cohort(
            X_dev, syn_ctx, eval_mask=exposed_mask, exclude_from_train_mask=(~exposed_mask)
        )
    else:
        cur_wf = runner.evaluator.evaluate_walk_forward(X_dev, syn_ctx)

    all_recs: List[Dict[str, Any]] = []
    acc_recs: List[Dict[str, Any]] = []
    kind_map: Dict[str, str] = {}

    for r_idx, raw_batch in enumerate(round_batches, start=1):
        batch_5 = [(sp, dv, tv, nh, is_null) for (sp, dv, tv, nh, is_null, _) in raw_batch]
        for sp, _, _, _, _, kind in raw_batch:
            kind_map[sp.feature_name()] = kind

        if cfg_run.use_fresh_cohorts and cohort_ids is not None and exposed_mask is not None:
            stage_cursor += 1
            fresh_mask = cohort_ids == stage_cursor
            unexposed_mask = cohort_ids >= stage_cursor
            base_stage_wf = runner.evaluator.evaluate_walk_forward_cohort(
                X_dev,
                syn_ctx,
                eval_mask=fresh_mask,
                exclude_from_train_mask=unexposed_mask,
                store_frozen_margins=cfg_run.use_frozen_base_probe,
            )
            r_acc, r_all, cur_wf = runner._evaluate_and_gate_batch(
                batch_5,
                r_idx,
                X_dev,
                X_test,
                base_stage_wf,
                mdl_map,
                deferred_pool,
                fresh_mask=fresh_mask,
                unexposed_mask=unexposed_mask,
            )
            exposed_mask = exposed_mask | fresh_mask
        else:
            r_acc, r_all, cur_wf = runner._evaluate_and_gate_batch(
                batch_5, r_idx, X_dev, X_test, cur_wf, mdl_map, deferred_pool
            )
        all_recs.extend(r_all)
        acc_recs.extend(r_acc)

    # Exact Ground-Truth FDP, Recall, Precision, F1, per-null-family FP breakdown, and Held-Out Test AUC!
    n_tp = sum(1 for r in acc_recs if not r.get("is_decoy"))
    n_fp = sum(1 for r in acc_recs if r.get("is_decoy"))
    k_true = int(meta["k_true"])
    n_tot = n_tp + n_fp
    true_fdp = (n_fp / n_tot) if n_tot > 0 else 0.0
    true_recall = (n_tp / k_true) if k_true > 0 else 0.0
    true_prec = (n_tp / n_tot) if n_tot > 0 else 1.0
    true_f1 = (2.0 * true_prec * true_recall / (true_prec + true_recall)) if (true_prec + true_recall) > 0 else 0.0

    fp_by_type: Dict[str, int] = {"corr_linear": 0, "corr_nonlinear": 0, "shared_neighbor": 0, "heteroscedastic": 0}
    for r in acc_recs:
        if r.get("is_decoy"):
            knd = kind_map.get(r.get("feature_name", ""), "other")
            fp_by_type[knd] = fp_by_type.get(knd, 0) + 1

    ev_lgb = TabularEvaluator(backbone="lightgbm", seed=cfg_run.seed, n_jobs=cfg_run.n_jobs)
    test_eval = ev_lgb.evaluate_held_out_test(X_dev, X_test, syn_ctx, seeds=(42, 43, 44))

    res = {
        "dataset": syn_ctx.dataset_name,
        "task": syn_ctx.task_name,
        "method_name": cfg_run.method_name,
        "seed": cfg_run.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "k_true": k_true,
        "n_nulls": int(meta["n_nulls"]),
        "num_accepted": n_tot,
        "true_tp": n_tp,
        "true_fp": n_fp,
        "true_fdp": float(true_fdp),
        "true_recall": float(true_recall),
        "true_precision": float(true_prec),
        "true_f1": float(true_f1),
        "fp_by_null_type": fp_by_type,
        "raw_test_auc": float(meta["raw_test_auc"]),
        "oracle_test_auc": float(meta["oracle_test_auc"]),
        "test_auc": float(test_eval["test_metric_mean"]),
        "final_test_evals": {"lightgbm": test_eval},
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fp = out_dir / f"{cfg_run.method_name}.json"
        tmp = out_dir / f".{cfg_run.method_name}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp, fp)
    return res
