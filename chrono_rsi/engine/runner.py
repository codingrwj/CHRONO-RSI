"""Full CHRONO-RSI Dual-Loop Runner & Comprehensive Baseline Suite."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.dsl.ast_nodes import CombinatorSpec, FilterPredicate, MetaOperatorTemplate
from chrono_rsi.dsl.compiler import PITCombinatorCompiler
from chrono_rsi.dsl.leakage_auditor import CounterfactualLeakageAuditor
from chrono_rsi.engine.meta_library import MetaOperatorLibrary
from chrono_rsi.engine.residual_profiler import ResidualSliceProfiler
from chrono_rsi.llm.client import BailianLLMClient
from chrono_rsi.llm.prompts import build_abstractor_messages, build_mutator_messages
from chrono_rsi.models.evaluator import (
    TabularEvaluator,
    WalkForwardResult,
    build_entity_cohort_partition,
)
from chrono_rsi.stats.martingale_gate import GateDecision, WalkForwardMartingaleGate


def build_simple_1hop_specs(ctx: RelBenchTaskContext, max_features: int = 24) -> List[CombinatorSpec]:
    """Build a strong standard 1-hop auto-aggregation baseline (Featuretools/DFS style, strictly PIT-safe)."""
    specs: List[CombinatorSpec] = []
    one_hop_paths = [
        p for p in ctx.schema.join_paths.values()
        if p.num_hops == 1 and p.pit_coverage_frac >= 0.02
    ]
    if not one_hop_paths:
        one_hop_paths = [p for p in ctx.schema.join_paths.values() if p.num_hops == 1]
    one_hop_paths.sort(
        key=lambda p: (-p.pit_coverage_frac, 0 if p.target_time_col else 1, -len(p.numeric_cols), p.path_id)
    )
    for path in one_hop_paths:
        if len(specs) >= max_features:
            break
        # Count of all past events
        specs.append(
            CombinatorSpec(
                op="WindowAgg",
                agg="count",
                path_id=path.path_id,
                window_days=None,
                rationale="1-hop auto count (all history)",
                source="simple_1hop",
            )
        )
        if path.target_time_col:
            specs.append(
                CombinatorSpec(
                    op="WindowAgg",
                    agg="count",
                    path_id=path.path_id,
                    window_days=90,
                    rationale="1-hop auto count (90d)",
                    source="simple_1hop",
                )
            )
        for col in path.numeric_cols[:3]:
            for agg in ("mean", "std", "min", "max"):
                if len(specs) >= max_features:
                    break
                specs.append(
                    CombinatorSpec(
                        op="WindowAgg",
                        agg=agg,
                        path_id=path.path_id,
                        value_col=col,
                        window_days=None,
                        rationale=f"1-hop auto {agg}({col})",
                        source="simple_1hop",
                    )
                )
    return specs[:max_features]


def build_dfs_2hop_specs(ctx: RelBenchTaskContext, max_features: int = 56) -> List[CombinatorSpec]:
    """Build a strong Featuretools-style 1-hop + 2-hop Deep Feature Synthesis (DFS) baseline (strictly PIT-safe)."""
    specs = build_simple_1hop_specs(ctx, max_features=24)
    seen = {s.canonical_key() for s in specs}

    # Add temporal recency + 30d/365d windows on 1-hop paths
    active_paths = [p for p in ctx.schema.join_paths.values() if p.pit_coverage_frac >= 0.02]
    if not active_paths:
        active_paths = list(ctx.schema.join_paths.values())
    active_paths.sort(key=lambda p: (p.num_hops, -p.pit_coverage_frac, 0 if p.target_time_col else 1, -len(p.numeric_cols), p.path_id))

    for path in active_paths:
        if len(specs) >= max_features:
            break
        if path.num_hops == 1 and path.target_time_col:
            for sp in [
                CombinatorSpec("RecencyStats", "days_since_last", path.path_id, rationale="DFS recency", source="dfs_2hop"),
                CombinatorSpec("WindowAgg", "count", path.path_id, window_days=30, rationale="DFS 30d count", source="dfs_2hop"),
                CombinatorSpec("WindowAgg", "count", path.path_id, window_days=365, rationale="DFS 365d count", source="dfs_2hop"),
            ]:
                if len(specs) < max_features and sp.canonical_key() not in seen:
                    seen.add(sp.canonical_key())
                    specs.append(sp)
        elif path.num_hops == 2:
            for sp in [
                CombinatorSpec("WindowAgg", "count", path.path_id, window_days=None, rationale="DFS 2-hop count", source="dfs_2hop"),
            ] + (
                [CombinatorSpec("WindowAgg", "count", path.path_id, window_days=180, rationale="DFS 2-hop 180d count", source="dfs_2hop")]
                if path.target_time_col else []
            ):
                if len(specs) < max_features and sp.canonical_key() not in seen:
                    seen.add(sp.canonical_key())
                    specs.append(sp)
            for col in path.numeric_cols[:3]:
                for agg in ("mean", "std", "min", "max"):
                    if len(specs) >= max_features:
                        break
                    sp = CombinatorSpec("WindowAgg", agg, path.path_id, value_col=col, window_days=None, rationale=f"DFS 2-hop {agg}({col})", source="dfs_2hop")
                    if sp.canonical_key() not in seen:
                        seen.add(sp.canonical_key())
                        specs.append(sp)
            for col in path.categorical_cols[:2]:
                if len(specs) >= max_features:
                    break
                sp = CombinatorSpec("DiversityStats", "distinct_count", path.path_id, value_col=col, window_days=None, rationale=f"DFS 2-hop nunique({col})", source="dfs_2hop")
                if sp.canonical_key() not in seen:
                    seen.add(sp.canonical_key())
                    specs.append(sp)
    return specs[:max_features]


def sample_random_dsl_specs(
    ctx: RelBenchTaskContext,
    existing_features: List[str],
    seen_keys: set[str],
    n: int,
    rng: np.random.Generator,
    enable_text_stats: bool = True,
    matched_burst_grid: bool = False,
    full_grammar: bool = False,
) -> List[CombinatorSpec]:
    """Sample valid random AST combinators over the exact same Typed PIT DSL (0 LLM calls baseline)."""
    active_paths = [p for p in ctx.schema.join_paths.values() if p.pit_coverage_frac >= 0.02]
    if not active_paths:
        active_paths = list(ctx.schema.join_paths.values())
    if not active_paths:
        return []

    ops_pool = ["WindowAgg", "ExpDecayAgg", "BurstRatio", "LagDiff", "RecencyStats", "TemporalSlope", "LastKStats", "DiversityStats", "PeerRelative"]
    if enable_text_stats and (ctx.schema.entity_text_cols or any(p.text_cols for p in active_paths)):
        ops_pool.append("TextStats")
    if len(existing_features) >= 2:
        ops_pool.append("CompositeOp")

    specs: List[CombinatorSpec] = []
    for _ in range(n * 14):
        if len(specs) >= n:
            break
        op = str(rng.choice(ops_pool))
        sp: Optional[CombinatorSpec] = None
        if op == "CompositeOp" and len(existing_features) >= 2:
            f1, f2 = rng.choice(existing_features, size=2, replace=False)
            agg = str(rng.choice(["ratio", "diff", "log_ratio", "product", "sum"]))
            sp = CombinatorSpec("CompositeOp", agg, left_feat=str(f1), right_feat=str(f2), rationale="Random DSL composite", source="randdsl_full" if full_grammar else "random_dsl")
        elif op == "TextStats":
            agg = str(rng.choice(["char_len", "word_count", "digit_ratio", "upper_ratio", "non_null_rate"]))
            txt_paths = [p for p in active_paths if p.text_cols]
            if ctx.schema.entity_text_cols and (not txt_paths or rng.random() < 0.6):
                col = str(rng.choice(ctx.schema.entity_text_cols))
                sp = CombinatorSpec("TextStats", agg, path_id="entity_self", value_col=col, rationale="Random DSL TextStats", source="random_dsl")
            elif txt_paths:
                p = txt_paths[int(rng.integers(len(txt_paths)))]
                col = str(rng.choice(p.text_cols))
                sp = CombinatorSpec("TextStats", agg, path_id=p.path_id, value_col=col, rationale="Random DSL TextStats", source="random_dsl")
        else:
            p = active_paths[int(rng.integers(len(active_paths)))]
            w = None if rng.random() < 0.35 else int(rng.choice([7, 14, 30, 90, 180, 365]))
            fp: Optional[FilterPredicate] = None
            if full_grammar and p.categorical_top_values and op == "WindowAgg" and rng.random() < 0.30:
                fcols = [c for c, vs in p.categorical_top_values.items() if vs]
                if fcols:
                    fc = str(rng.choice(fcols))
                    fv = p.categorical_top_values[fc][int(rng.integers(len(p.categorical_top_values[fc])))]
                    fp = FilterPredicate(column=fc, op="=", value=fv)
            if op == "WindowAgg":
                if full_grammar and fp is not None and rng.random() < 0.45:
                    sp = CombinatorSpec("WindowAgg", "share", p.path_id, window_days=w, filter_pred=fp, rationale="Full-grammar filtered share", source="randdsl_full")
                elif p.numeric_cols and rng.random() < (0.65 if full_grammar else 0.7):
                    agg = str(rng.choice(["mean", "std", "min", "max", "sum", "median", "q90"]))
                    col = str(rng.choice(p.numeric_cols))
                    sp = CombinatorSpec("WindowAgg", agg, p.path_id, value_col=col, window_days=w, filter_pred=fp, rationale="Random DSL WindowAgg", source="randdsl_full" if full_grammar else "random_dsl")
                else:
                    sp = CombinatorSpec("WindowAgg", "count", p.path_id, window_days=w, filter_pred=fp, rationale="Random DSL count", source="randdsl_full" if full_grammar else "random_dsl")
            elif op == "ExpDecayAgg" and p.target_time_col:
                hl = float(rng.choice([7.0, 14.0, 30.0, 90.0, 180.0, 365.0]))
                if p.numeric_cols and rng.random() < 0.65:
                    agg = str(rng.choice(["mean", "sum"]))
                    sp = CombinatorSpec("ExpDecayAgg", agg, p.path_id, value_col=str(rng.choice(p.numeric_cols)), half_life_days=hl, rationale="Random DSL ExpDecay", source="randdsl_full" if full_grammar else "random_dsl")
                else:
                    sp = CombinatorSpec("ExpDecayAgg", "count", p.path_id, half_life_days=hl, rationale="Random DSL ExpDecay count", source="randdsl_full" if full_grammar else "random_dsl")
            elif op in ("BurstRatio", "LagDiff") and p.target_time_col:
                if matched_burst_grid or full_grammar:
                    wgrid = (7, 14, 30, 60, 90, 180, 365)
                    bpairs = [(a, b) for a in wgrid for b in wgrid if a < b]
                    ws, wl = bpairs[int(rng.integers(len(bpairs)))]
                else:
                    ws, wl = [(7, 60), (14, 90), (30, 180), (60, 365)][int(rng.integers(4))]
                if p.numeric_cols and rng.random() < 0.55:
                    agg = str(rng.choice(["mean", "sum"]))
                    sp = CombinatorSpec(op, agg, p.path_id, value_col=str(rng.choice(p.numeric_cols)), short_window_days=ws, long_window_days=wl, rationale=f"Random DSL {op}", source="randdsl_full" if full_grammar else "random_dsl")
                else:
                    agg = "rate_ratio" if (op == "BurstRatio" and rng.random() < 0.5) else "count"
                    sp = CombinatorSpec(op, agg, p.path_id, short_window_days=ws, long_window_days=wl, rationale=f"Random DSL {op}", source="randdsl_full" if full_grammar else "random_dsl")
            elif op == "RecencyStats" and p.target_time_col:
                rec_aggs = (
                    ["days_since_last", "days_since_first", "active_span_days", "inter_arrival_mean", "inter_arrival_std", "inter_arrival_cv", "event_rate"]
                    if (matched_burst_grid or full_grammar)
                    else ["days_since_last", "days_since_first", "active_span_days", "inter_arrival_mean", "inter_arrival_cv", "event_rate"]
                )
                agg = str(rng.choice(rec_aggs))
                sp = CombinatorSpec("RecencyStats", agg, p.path_id, window_days=w, rationale="Random DSL Recency", source="randdsl_full" if full_grammar else "random_dsl")
            elif op == "TemporalSlope" and p.target_time_col and p.numeric_cols:
                sp = CombinatorSpec("TemporalSlope", "slope", p.path_id, value_col=str(rng.choice(p.numeric_cols)), window_days=w, rationale="Random DSL Slope", source="randdsl_full" if full_grammar else "random_dsl")
            elif op == "LastKStats" and p.target_time_col and p.numeric_cols:
                agg = str(rng.choice(["mean", "std", "min", "max", "trend_last_vs_prev"]))
                k_val = int(rng.integers(1, 11)) if full_grammar else int(rng.choice([3, 5, 10]))
                sp = CombinatorSpec("LastKStats", agg, p.path_id, value_col=str(rng.choice(p.numeric_cols)), last_k=k_val, rationale="Random DSL LastK", source="randdsl_full" if full_grammar else "random_dsl")
            elif op == "DiversityStats" and (p.categorical_cols or p.id_cols):
                cat_pool = p.categorical_cols + p.id_cols
                agg = str(rng.choice(["distinct_count", "distinct_ratio", "shannon_entropy", "top1_share"]))
                sp = CombinatorSpec("DiversityStats", agg, p.path_id, value_col=str(rng.choice(cat_pool)), window_days=w, rationale="Random DSL Diversity", source="randdsl_full" if full_grammar else "random_dsl")
            elif op == "PeerRelative" and p.numeric_cols:
                agg = str(rng.choice(["zscore", "ratio_to_global", "diff_from_global"]))
                sp = CombinatorSpec("PeerRelative", agg, p.path_id, value_col=str(rng.choice(p.numeric_cols)), window_days=w, rationale="Random DSL PeerRel", source="randdsl_full" if full_grammar else "random_dsl")

        if sp is not None and sp.canonical_key() not in seen_keys:
            seen_keys.add(sp.canonical_key())
            specs.append(sp)
    return specs


def _extract_shared_neighbor_ids(ctx: RelBenchTaskContext) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a real 1-hop relational hub/parent ID per anchor (strictly PIT) for shared-neighbor nulls.

    Falls back to deterministic entity-cluster hubs (avg ~25 entities/hub) if no 1-hop categorical/ID column exists.
    """
    n_dev = len(ctx.dev_df)
    n_test = len(ctx.test_df)
    # Try querying a real 1-hop join path's most-recent linked parent/categorical ID strictly <= cutoff_ts
    try:
        one_hops = sorted(
            [p for p in ctx.schema.join_paths.values() if p.num_hops == 1 and (p.id_cols or p.categorical_cols)],
            key=lambda p: (-p.pit_coverage_frac, p.path_id),
        )
        for p in one_hops[:2]:
            col = (p.id_cols or p.categorical_cols)[0]
            step = p.steps[0]
            pit_clause = (
                f"AND f.\"{p.target_time_col}\" <= a.__cutoff_ts"
                if p.target_time_col
                else ""
            )
            order_clause = f"ORDER BY f.\"{p.target_time_col}\" DESC" if p.target_time_col else ""
            q_tpl = (
                f"SELECT a.__row_id, ANY_VALUE(f.\"{col}\") AS hub_val "
                f"FROM {{anchor_tbl}} a LEFT JOIN \"{step.to_table}\" f "
                f"ON a.\"{step.from_col}\" = f.\"{step.to_col}\" {pit_clause} "
                f"GROUP BY a.__row_id ORDER BY a.__row_id"
            )
            df_d = ctx.con_dev.execute(q_tpl.format(anchor_tbl="__anchor_dev")).fetchdf()
            df_t = ctx.con_full.execute(q_tpl.format(anchor_tbl="__anchor_test")).fetchdf()
            vals_d = df_d["hub_val"].astype(str).to_numpy()
            vals_t = df_t["hub_val"].astype(str).to_numpy()
            n_uniq = len(np.unique(vals_d[vals_d != "None"]))
            if len(vals_d) == n_dev and len(vals_t) == n_test and 10 <= n_uniq <= max(50, n_dev // 3):
                return vals_d, vals_t
    except Exception:
        pass

    # Deterministic entity-cluster fallback (~25 unique entities per shared relational hub)
    import hashlib
    ent_d = ctx.dev_df["__entity_id"].to_numpy()
    ent_t = ctx.test_df["__entity_id"].to_numpy()
    n_hubs = max(12, min(200, int(len(np.unique(ent_d)) // 25)))
    hub_d = np.array([f"hub_{int(hashlib.md5(f'hub|{e}'.encode()).hexdigest()[:8], 16) % n_hubs}" for e in ent_d])
    hub_t = np.array([f"hub_{int(hashlib.md5(f'hub|{e}'.encode()).hexdigest()[:8], 16) % n_hubs}" for e in ent_t])
    return hub_d, hub_t


def _compute_h0_base_signal_score(
    ctx: RelBenchTaskContext,
    cohort_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a standardized linear base-risk score z_0(X_base) strictly on Cohort 0 (E_0).

    Because parameters are fitted EXCLUSIVELY on E_0 (and zero E_1..E_R labels are ever touched!),
    for every entity e in fresh verification cohorts E_1..E_R, F_e = phi(z_0(X_base,e)) + eta_e
    satisfies EXACT conditional independence Y_e _|_ F_e | X_base,e while maximizing marginal correlation with Y!
    """
    Xb_dev = ctx.base_dev_features.to_numpy(dtype=np.float64, copy=False)
    Xb_test = ctx.base_test_features.to_numpy(dtype=np.float64, copy=False)
    y_dev = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
    n_dev, d = Xb_dev.shape
    n_test = len(Xb_test)
    if d == 0:
        return np.zeros(n_dev, dtype=np.float64), np.zeros(n_test, dtype=np.float64)

    fit_mask = (cohort_ids == 0) if (cohort_ids is not None and int(np.sum(cohort_ids == 0)) >= 30) else ctx.train_mask
    Xf = Xb_dev[fit_mask]
    yf = y_dev[fit_mask]
    med = np.nanmedian(Xf, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf_c = np.where(np.isfinite(Xf), Xf, med)
    mu = np.mean(Xf_c, axis=0)
    sd = np.maximum(np.std(Xf_c, axis=0), 1e-6)
    Xf_z = np.clip((Xf_c - mu) / sd, -10.0, 10.0)
    yc = (yf - float(np.mean(yf))) / max(float(np.std(yf)), 1e-6)

    A = np.column_stack([np.ones(len(Xf_z), dtype=np.float64), Xf_z])
    reg = np.eye(A.shape[1], dtype=np.float64) * 5.0
    reg[0, 0] = 1e-6
    try:
        w = np.linalg.solve(A.T @ A + reg, A.T @ yc)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(A, yc, rcond=None)[0]

    def _score(X_in: np.ndarray) -> np.ndarray:
        Xc = np.where(np.isfinite(X_in), X_in, med)
        Xz = np.clip((Xc - mu) / sd, -10.0, 10.0)
        return w[0] + Xz @ w[1:]

    z_dev = _score(Xb_dev)
    z_test = _score(Xb_test)
    # Standardize using E_0 mean/std so signal-to-noise is uniform across datasets
    z_f = z_dev[fit_mask]
    z_sd = float(np.std(z_f))
    if z_sd < 1e-6:
        # Fallback if base features are constant/degenerate: use first standardized PC of X_base
        z_dev = np.mean(np.clip((np.where(np.isfinite(Xb_dev), Xb_dev, med) - mu) / sd, -10.0, 10.0), axis=1)
        z_test = np.mean(np.clip((np.where(np.isfinite(Xb_test), Xb_test, med) - mu) / sd, -10.0, 10.0), axis=1)
        z_sd = max(float(np.std(z_dev[fit_mask])), 1e-6)
    z_mu = float(np.mean(z_dev[fit_mask]))
    return (z_dev - z_mu) / z_sd, (z_test - z_mu) / z_sd


def generate_spurious_decoy_column(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ctx: RelBenchTaskContext,
    decoy_id: int,
    decoy_type: str = "pure_noise",  # pure_noise | corr_linear | corr_nonlinear | shared_neighbor | heteroscedastic | val_overfit | regime_spurious
    seed: int = 42,
    h0_base_scores: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    shared_hubs: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic null/decoy features for empirical Online FDR, Hard Conditional-Null, & drift audits.

    True conditional nulls (Y _|_ F | X_base on E_1..E_R):
      - pure_noise      : i.i.d. N(0, 1) noise (classic baseline null)
      - corr_linear     : F = z_0(X_base) + 0.45 * eta (Reviewer's F = Z + eta counterexample! Marginally correlated with Y!)
      - corr_nonlinear  : F = tanh(1.5 * z_0) + 0.5 * z_0^2 + 0.45 * eta (nonlinear correlated conditional null)
      - shared_neighbor : shared noise assigned per real relational 1-hop hub/neighbor ID + 0.15 * nu
      - heteroscedastic : time-varying scale F_t = sigma(t) * eta_t with 25x amplitude ramp across time folds
    Post-validation / concept-drift stress distractors (NOT H_0 in dev!):
      - regime_spurious : correlates positively in Fold 0 only, flips negatively in late folds & test
      - val_overfit     : correlates weakly with target ONLY in official val split & train tail, pure noise on test
    """
    rng = np.random.default_rng(10_000 + int(seed) * 100_003 + decoy_id * 97)
    n_dev = len(dev_df)
    n_test = len(test_df)
    eps_dev = rng.normal(0.0, 1.0, size=n_dev)
    eps_test = rng.normal(0.0, 1.0, size=n_test)

    if decoy_type == "corr_linear":
        z_d, z_t = h0_base_scores if h0_base_scores is not None else _compute_h0_base_signal_score(ctx)
        # Random sign/scale perturbation strictly from seed+decoy_id (H_0-measurable!)
        sgn = 1.0 if (decoy_id % 2 == 0) else -1.0
        dev_col = (sgn * z_d + 0.45 * eps_dev).astype(np.float32)
        test_col = (sgn * z_t + 0.45 * eps_test).astype(np.float32)
        return dev_col, test_col

    if decoy_type == "corr_nonlinear":
        z_d, z_t = h0_base_scores if h0_base_scores is not None else _compute_h0_base_signal_score(ctx)
        dev_col = (np.tanh(1.5 * z_d) + 0.5 * np.clip(z_d, -4.0, 4.0) ** 2 + 0.45 * eps_dev).astype(np.float32)
        test_col = (np.tanh(1.5 * z_t) + 0.5 * np.clip(z_t, -4.0, 4.0) ** 2 + 0.45 * eps_test).astype(np.float32)
        return dev_col, test_col

    if decoy_type == "shared_neighbor":
        hub_d, hub_t = shared_hubs if shared_hubs is not None else _extract_shared_neighbor_ids(ctx)
        all_hubs = np.unique(np.concatenate([hub_d, hub_t]))
        hub_vals = rng.normal(0.0, 1.0, size=len(all_hubs))
        h_map = dict(zip(all_hubs.tolist(), hub_vals.tolist()))
        hd_v = np.array([h_map.get(h, 0.0) for h in hub_d], dtype=np.float64)
        ht_v = np.array([h_map.get(h, 0.0) for h in hub_t], dtype=np.float64)
        return (hd_v + 0.15 * eps_dev).astype(np.float32), (ht_v + 0.15 * eps_test).astype(np.float32)

    if decoy_type == "heteroscedastic":
        ts_d = pd.to_datetime(dev_df["__cutoff_ts"]).to_numpy(dtype="datetime64[ns]").view("i8").astype(np.float64)
        ts_t = pd.to_datetime(test_df["__cutoff_ts"]).to_numpy(dtype="datetime64[ns]").view("i8").astype(np.float64)
        t_min = float(np.min(ts_d))
        t_span = max(float(np.max(ts_d)) - t_min, 1.0)
        sc_d = 0.2 + 4.8 * np.clip((ts_d - t_min) / t_span, 0.0, 1.0)
        sc_t = np.full(n_test, 5.0, dtype=np.float64)
        return (sc_d * eps_dev).astype(np.float32), (sc_t * eps_test).astype(np.float32)

    if decoy_type == "cov_heteroscedastic":
        # X_base-dependent conditional heteroscedastic null: Y _|_ F | X_base AND E[F | X_base] = 0,
        # yet Var(F | X_base) varies ~30x with z_0(X_base)! Directly stresses mean-only orthogonalization.
        z_d, z_t = h0_base_scores if h0_base_scores is not None else _compute_h0_base_signal_score(ctx)
        sd_d = 0.35 + 1.65 / (1.0 + np.exp(-np.clip(2.0 * z_d, -10.0, 10.0)))
        sd_t = 0.35 + 1.65 / (1.0 + np.exp(-np.clip(2.0 * z_t, -10.0, 10.0)))
        return (sd_d * eps_dev).astype(np.float32), (sd_t * eps_test).astype(np.float32)

    if decoy_type == "missingness_confounded":
        # Missingness-pattern-confounded conditional null: non-missing values are pure N(0, 1) noise,
        # while missingness probability depends strongly on z_0(X_base).
        z_d, z_t = h0_base_scores if h0_base_scores is not None else _compute_h0_base_signal_score(ctx)
        p_na_d = 0.10 + 0.70 / (1.0 + np.exp(-np.clip(2.0 * z_d, -10.0, 10.0)))
        p_na_t = 0.10 + 0.70 / (1.0 + np.exp(-np.clip(2.0 * z_t, -10.0, 10.0)))
        dev_out = eps_dev.astype(np.float32).copy()
        test_out = eps_test.astype(np.float32).copy()
        dev_out[rng.random(n_dev) < p_na_d] = np.nan
        test_out[rng.random(n_test) < p_na_t] = np.nan
        return dev_out, test_out

    dev_col = eps_dev.astype(np.float32)
    test_col = eps_test.astype(np.float32)
    y_dev = dev_df["__target"].to_numpy(dtype=np.float64)
    y_norm = (y_dev - np.mean(y_dev)) / (np.std(y_dev) + 1e-6)

    if decoy_type == "regime_spurious" and len(ctx.folds) >= 3:
        f0 = ctx.folds[0].val_idx
        dev_col[f0] = (0.45 * y_norm[f0] + rng.normal(0.0, 0.9, size=len(f0))).astype(np.float32)
        f_last = ctx.folds[-1].val_idx
        dev_col[f_last] = (-0.25 * y_norm[f_last] + rng.normal(0.0, 1.0, size=len(f_last))).astype(np.float32)
    elif decoy_type == "val_overfit":
        va = np.where(ctx.val_mask)[0]
        tr = np.where(ctx.train_mask)[0]
        dev_col[va] = (0.25 * y_norm[va] + rng.normal(0.0, 0.97, size=len(va))).astype(np.float32)
        tail_tr = tr[int(0.85 * len(tr)) :]
        dev_col[tail_tr] = (0.18 * y_norm[tail_tr] + rng.normal(0.0, 0.98, size=len(tail_tr))).astype(np.float32)

    return dev_col, test_col


@dataclass
class ChronoRSIConfig:
    method_name: str = "chrono_rsi_v10"
    gate_mode: str = "cal_ebh"             # cal_ebh (v10 default!) | martingale (anytime betting) | rand_bonf | matched_k1_bonf | simple_wf_t | wf_greedy | val_greedy | no_mdl | bh_pvalue | lord_pp | e_lond
    wf_t_threshold: float = 3.0            # Out-of-DB locked walk-forward t-statistic cutoff for gate_mode='simple_wf_t'
    use_fresh_cohorts: bool = True         # Entity-Cohort Data-Access Firewall
    use_frozen_base_probe: bool = True     # Frozen-Base 1-D Residual Probe
    use_paired_swap_probe: bool = True     # Exact Paired-Swap Probe over matched pairs
    use_orthogonalize: bool = True         # v10 H_{r-1}-fitted 2-stage Ridge+LGBM orthogonalization f_i^perp = f_i - g_hat(X_base)
    match_base_margin: bool = True         # v10 Prognostic Base-Margin-Matched Same-Fold Pairing (Hansen 2008)
    exact_ts_match: bool = False           # v34 Stratify pairs on exact (fold_id, cutoff_ts) [or ts-bucket] within fold
    use_exact_abs_env: bool = True         # v10 Exact U_r-measurable |D_p| envelope for anytime betting
    n_perm_rand: int = 19999               # Exact Monte Carlo sign-flip permutations (Phipson & Smyth 2010)
    warm_cohort_frac: float = 0.25         # Core training & warm-start profiling pool E_0 (never tested!)
    e_process_type: str = "bounded_betting"  # bounded_betting | self_normalized
    strict_pregate_filter: bool = True     # PIT audit + covariate collinearity BEFORE e-BH; ZERO post-selection pruning!
    use_deferred_pool: bool = True         # v15: allow deferred across-round pool (False = single-pass NoDefer-eBH ablation)
    use_residual_profiling: bool = False   # v10 default simplified to scalar recursive feedback (CART slices ablated!)
    feedback_mode: Optional[str] = None    # Optional explicit override: "none" | "scalar" | "cart_slices"
    use_meta_library: bool = False
    meta_mode: str = "anti_unified"        # anti_unified | fixed_heuristic | freq_reuse
    budget_match_meta: bool = True         # Round 0.5 + (R-1) LLM rounds so M_max and cohorts match Cold identically!
    meta_library_path: Optional[str] = None
    save_meta_library_path: Optional[str] = None
    init_with_1hop: bool = False
    init_with_2hop_dfs: bool = False
    use_random_dsl: bool = False
    matched_burst_grid: bool = False
    full_grammar_random: bool = False
    use_dfs_gated: bool = False            # v10 Budget-matched Gated-DFS baseline (DFS candidates + identical gate & budget!)
    all_null_mode: bool = False            # 100%-All-Null adaptive FDR/FWER audit (0 LLM calls!)
    all_null_decoy_type: str = "pure_noise"  # pure_noise | corr_linear | corr_nonlinear | shared_neighbor | heteroscedastic
    enable_text_stats: bool = False        # Off by default
    enable_text_semantic: bool = False     # Strictly pre-registered calendar PIT TF-IDF+SVD
    adaptive_small_sample: bool = True     # F_0-measurable sample- & entity-size-scaled horizon budgeting
    ebh_boost: float = 1.0                 # Exact universal unboosted e-BH default (b=1.0)
    e_lond_decay_p: float = 1.05           # Power-law decay (1.05) or 0.0 for matched finite-horizon uniform e-LOND!
    num_rounds: int = 6
    candidates_per_round: int = 6
    alpha: float = 0.15
    gamma_mdl: float = 0.08
    min_fold_pos_ratio: float = 0.60
    llm_model: str = "qwen3.7-plus"
    eval_backbone: str = "lightgbm"
    final_backbones: Tuple[str, ...] = ("lightgbm", "catboost", "xgboost")
    use_gpu: bool = False
    seed: int = 42
    n_jobs: int = 4
    audit_leakage: bool = True
    # Optional decoy injection for Mixed Pure-Null iFDP / Concept-Drift Stress Tests
    inject_decoys_per_round: int = 0
    decoy_type: str = "pure_noise"
    # Track held-out test trajectory per round (strictly post-hoc, NEVER fed to gate/LLM!)
    log_test_trajectory: bool = True
    log_3seed_meta_r0: bool = False        # Log 3-seed (42,43,44) test score at R0 & R0.5 for exact LODO alignment!


class ChronoRSIRunner:
    """Runs CHRONO-RSI v7 (with exact Fresh-Cohort Firewall & Zero-Symmetry Bounded Betting) and all baselines."""

    def __init__(
        self,
        ctx: RelBenchTaskContext,
        cfg: ChronoRSIConfig,
        llm_client: Optional[BailianLLMClient] = None,
    ):
        self.ctx = ctx
        self.cfg = cfg
        self.llm = llm_client
        self.compiler = PITCombinatorCompiler(ctx.schema)
        self.auditor = CounterfactualLeakageAuditor(ctx.schema, self.compiler)
        self.profiler = ResidualSliceProfiler(max_depth=3, top_k_slices=3)
        n_oof = sum(len(f.val_idx) for f in ctx.folds)
        n_unique_ents = int(ctx.dev_df["__entity_id"].nunique())
        self.n_unique_ents = n_unique_ents
        self.evaluator = TabularEvaluator(
            backbone=cfg.eval_backbone,
            seed=cfg.seed,
            n_jobs=cfg.n_jobs,
            use_gpu=cfg.use_gpu,
            wf_bag_seeds=1,
        )

        # Proposition 1 (F_0-Measurable Sample- & Entity-Size-Scaled Hypothesis Budgeting):
        # Depends strictly on (N_dev, N_entities) from covariates only — ZERO label dependence!
        if cfg.adaptive_small_sample and cfg.gate_mode in (
            "cal_ebh", "martingale", "no_mdl", "bh_pvalue", "lord_pp", "e_lond", "e_lond_unif", "rand_bonf", "matched_k1_bonf"
        ):
            scaled_c = int(math.floor(cfg.candidates_per_round * math.sqrt(len(ctx.dev_df) / 20000.0)))
            eff_cands_per_round = max(2, min(cfg.candidates_per_round, scaled_c))
        else:
            eff_cands_per_round = cfg.candidates_per_round
        self.eff_cands_per_round = eff_cands_per_round

        # Ensure fresh entity cohorts never get fragmented into <~45 entities on tiny-entity panels (e.g. rel-f1/driver-top3)
        if (cfg.use_fresh_cohorts or cfg.gate_mode == "simple_wf_t") and cfg.adaptive_small_sample:
            max_cohorts_by_ents = max(2, int(n_unique_ents // 60))
            eff_total_rounds = min(cfg.num_rounds, max_cohorts_by_ents)
        else:
            eff_total_rounds = cfg.num_rounds
        self.eff_total_rounds = max(1, eff_total_rounds)

        has_meta_r05 = bool(
            cfg.use_meta_library
            and (cfg.meta_mode == "fixed_heuristic" or bool(cfg.meta_library_path))
        )
        eff_llm_rounds = (
            max(1, self.eff_total_rounds - 1)
            if (has_meta_r05 and cfg.budget_match_meta and self.eff_total_rounds > 1)
            else self.eff_total_rounds
        )
        meta_slots = (
            eff_cands_per_round
            if (has_meta_r05 and cfg.budget_match_meta)
            else (10 if has_meta_r05 else 0)
        )
        per_round_slots = (
            eff_cands_per_round
            if cfg.all_null_mode
            else (eff_cands_per_round + cfg.inject_decoys_per_round)
        )
        max_cands = eff_llm_rounds * per_round_slots + meta_slots
        self.eff_llm_rounds = eff_llm_rounds
        self.meta_slots = meta_slots
        self.total_eval_stages = eff_llm_rounds + (1 if has_meta_r05 else 0)

        self.gate = WalkForwardMartingaleGate(
            alpha=cfg.alpha,
            gamma_mdl=cfg.gamma_mdl,
            min_fold_pos_ratio=cfg.min_fold_pos_ratio,
            ebh_boost=cfg.ebh_boost,
            e_process_type=cfg.e_process_type,
            e_lond_decay_p=cfg.e_lond_decay_p,
            max_rounds=self.total_eval_stages,
            max_candidates=max(4, max_cands),
            mode=cfg.gate_mode,
            adaptive_small_sample=cfg.adaptive_small_sample,
            n_oof_rows=n_oof,
        )
        self.timing: Dict[str, float] = {
            "time_llm_s": 0.0,
            "time_duckdb_s": 0.0,
            "time_audit_s": 0.0,
            "time_wf_eval_s": 0.0,
            "time_profile_s": 0.0,
            "time_final_eval_s": 0.0,
        }

    def _safe_materialize_pair(
        self,
        spec: CombinatorSpec,
        X_dev: pd.DataFrame,
        X_test: pd.DataFrame,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        t0 = time.time()
        try:
            if spec.op == "TextSemantic":
                tname, cname = self.compiler.resolve_text_semantic_target(spec)
                self.compiler.ensure_text_semantic_table(
                    tname, cname, self.ctx.con_dev, self.ctx.con_full
                )
            dev_v = self.compiler.materialize(spec, self.ctx.con_dev, "__anchor_dev", existing_df=X_dev)
            # Check degenerate constant/all-NaN feature strictly on dev!
            finite = dev_v[np.isfinite(dev_v)]
            if len(finite) < 10 or float(np.std(finite)) < 1e-8:
                self.timing["time_duckdb_s"] += time.time() - t0
                return None, None, "constant_or_all_nan"
            test_v = self.compiler.materialize(spec, self.ctx.con_full, "__anchor_test", existing_df=X_test)
            self.timing["time_duckdb_s"] += time.time() - t0
            return dev_v, test_v, ""
        except Exception as exc:
            self.timing["time_duckdb_s"] += time.time() - t0
            return None, None, f"sql_error:{str(exc)[:140]}"

    def _evaluate_and_gate_candidate(
        self,
        spec: CombinatorSpec,
        dev_v: np.ndarray,
        test_v: np.ndarray,
        num_hops: int,
        X_dev: pd.DataFrame,
        X_test: pd.DataFrame,
        base_wf: WalkForwardResult,
        mdl_map: Dict[str, float],
        is_decoy: bool = False,
    ) -> Tuple[bool, Dict[str, Any], WalkForwardResult]:
        fname = spec.feature_name()
        parent_mdl = 0.0
        if spec.op == "CompositeOp" and spec.left_feat and spec.right_feat:
            parent_mdl = 0.5 * (mdl_map.get(spec.left_feat, 2.0) + mdl_map.get(spec.right_feat, 2.0))
        mdl = spec.mdl_complexity(num_hops=num_hops, parent_mdl=parent_mdl)

        X_dev_cand = X_dev.copy()
        X_dev_cand[fname] = dev_v
        t_wf = time.time()
        cand_wf = self.evaluator.evaluate_walk_forward(X_dev_cand, self.ctx)
        self.timing["time_wf_eval_s"] += time.time() - t_wf
        block_gains, fold_gains, val_gain = cand_wf.compare_against_base(base_wf, self.ctx)

        dec: GateDecision = self.gate.evaluate_candidate(
            block_gains=block_gains,
            fold_gains=fold_gains,
            mdl_complexity=mdl,
            official_val_metric_gain=val_gain,
        )

        # Optional automated Counterfactual Leakage Audit on accepted real features!
        leak_audit = None
        if dec.accepted and self.cfg.audit_leakage and not is_decoy:
            t_a = time.time()
            leak_audit = self.auditor.audit_spec(spec, self.ctx.con_full)
            self.timing["time_audit_s"] += time.time() - t_a
            if not leak_audit["is_leakage_free"]:
                dec.accepted = False
                dec.reason = f"LEAKAGE_AUDIT_FAILED({leak_audit['leaked_row_ratio']:.4f})"

        rec = {
            **spec.to_dict(),
            "num_hops": num_hops,
            "mdl": mdl,
            "is_decoy": is_decoy,
            "accepted": dec.accepted,
            "reason": dec.reason,
            "e_value": dec.e_value,
            "log_e_value": dec.log_e_value,
            "threshold_e": dec.threshold_e,
            "alpha_k": dec.alpha_k,
            "mean_block_gain": dec.mean_block_gain,
            "mean_fold_gain": float(np.mean(dec.fold_gains)) if dec.fold_gains else 0.0,
            "fold_pos_ratio": dec.fold_pos_ratio,
            "fold_gains": dec.fold_gains,
            "official_val_gain": val_gain,
            "wf_mean_metric": cand_wf.mean_metric,
            "official_val_metric": cand_wf.official_val_metric,
            "leak_audit": leak_audit,
        }

        if dec.accepted:
            X_dev[fname] = dev_v
            X_test[fname] = test_v
            mdl_map[fname] = mdl
            return True, rec, cand_wf
        return False, rec, base_wf

    def _covariate_support_masks(
        self,
        dev_v: np.ndarray,
        eval_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[bool], List[bool]]:
        """Strictly covariate-only (zero label dependence!) active block & fold masks."""
        block_mask: List[bool] = []
        fold_mask: List[bool] = []
        for fold in self.ctx.folds:
            if eval_mask is not None:
                va_idx = fold.val_idx[eval_mask[fold.val_idx]]
                vf = dev_v[va_idx]
                fin_f = vf[np.isfinite(vf)]
                fold_mask.append(len(va_idx) >= 10 and len(fin_f) >= 5 and float(np.std(fin_f)) > 1e-8)
                continue
            vf = dev_v[fold.val_idx]
            fin_f = vf[np.isfinite(vf)]
            fold_mask.append(len(fin_f) >= 5 and float(np.std(fin_f)) > 1e-8)
            n_b = int(fold.block_ids.max()) + 1 if len(fold.block_ids) > 0 else 0
            for b in range(n_b):
                m = fold.block_ids == b
                if np.any(m):
                    vb = vf[m]
                    fin_b = vb[np.isfinite(vb)]
                    block_mask.append(len(fin_b) >= 3 and float(np.std(fin_b)) > 1e-8)
        return block_mask, fold_mask

    @staticmethod
    def _is_collinear_with_matrix(
        vec: np.ndarray,
        ref_cols: List[np.ndarray],
        corr_threshold: float = 0.99,
    ) -> bool:
        """Strictly covariate-only collinearity check (ZERO label dependence!) on finite dev values."""
        v = np.asarray(vec, dtype=np.float64)
        fin_v = np.isfinite(v)
        if int(fin_v.sum()) < 20:
            return False
        v_fill = np.where(fin_v, v, float(np.median(v[fin_v])))
        v_c = v_fill - float(np.mean(v_fill))
        v_norm = float(np.linalg.norm(v_c))
        if v_norm < 1e-10:
            return True
        for ref in ref_cols:
            if len(ref) != len(v_c):
                continue
            c = abs(float(np.dot(v_c, ref)) / v_norm)
            if c >= corr_threshold:
                return True
        return False

    def _pregate_filter_batch(
        self,
        batch_items: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool]],
        round_num: int,
        X_dev: pd.DataFrame,
        mdl_map: Dict[str, float],
        exposed_mask: Optional[np.ndarray] = None,
    ) -> Tuple[
        List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool, Optional[Dict[str, Any]]]],
        List[Dict[str, Any]],
    ]:
        """Strictly H_{r-1}-measurable Pre-Gate Filter (3-Way PIT Audit + Collinearity |r| > 0.99).

        When `exposed_mask` is supplied (entity-cohort firewall), collinearity and PIT auditing inspect
        STRICTLY exposed entities E_0 U E_{<r} — ZERO access to covariates or labels of E_{>=r}!
        Executes BEFORE hypothesis scoring and e-BH so ZERO post-selection pruning is ever needed.
        """
        row_sel = (
            np.asarray(exposed_mask, dtype=bool)
            if (exposed_mask is not None and int(np.sum(exposed_mask)) >= 30)
            else np.ones(len(X_dev), dtype=bool)
        )
        audit_ent_ids: Optional[np.ndarray] = None
        if exposed_mask is not None and int(np.sum(exposed_mask)) >= 20:
            audit_ent_ids = np.unique(self.ctx.dev_df["__entity_id"].to_numpy()[row_sel])

        # Prepare unit-normalized covariate reference vectors strictly on exposed rows (H_{r-1}-measurable!)
        ref_unit_vecs: List[np.ndarray] = []
        for col in X_dev.columns:
            arr = X_dev[col].to_numpy(dtype=np.float64, copy=False)[row_sel]
            fin = np.isfinite(arr)
            if int(fin.sum()) < 20:
                continue
            filled = np.where(fin, arr, float(np.median(arr[fin])))
            centered = filled - float(np.mean(filled))
            norm = float(np.linalg.norm(centered))
            if norm > 1e-10:
                ref_unit_vecs.append(centered / norm)

        # Sort real candidates by ascending MDL before collinearity check so simpler specs take precedence
        def _sort_key(item: Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool]) -> Tuple[int, float]:
            sp, _, _, nh, is_dec = item
            if is_dec:
                return (1, 0.0)
            p_mdl = 0.0
            if sp.op == "CompositeOp" and sp.left_feat and sp.right_feat:
                p_mdl = 0.5 * (mdl_map.get(sp.left_feat, 2.0) + mdl_map.get(sp.right_feat, 2.0))
            return (0, sp.mdl_complexity(num_hops=nh, parent_mdl=p_mdl))

        kept: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool, Optional[Dict[str, Any]]]] = []
        dropped_recs: List[Dict[str, Any]] = []

        for spec, dv, tv, nhops, is_decoy in sorted(batch_items, key=_sort_key):
            leak_audit: Optional[Dict[str, Any]] = None
            if self.cfg.audit_leakage and not is_decoy:
                t_a = time.time()
                leak_audit = self.auditor.audit_spec(
                    spec, self.ctx.con_full, audit_entity_ids=audit_ent_ids
                )
                self.timing["time_audit_s"] += time.time() - t_a
                if not leak_audit["is_leakage_free"]:
                    dropped_recs.append(
                        {
                            **spec.to_dict(),
                            "round": round_num,
                            "num_hops": nhops,
                            "is_decoy": is_decoy,
                            "accepted": False,
                            "reason": f"PREGATE_LEAKAGE_AUDIT_FAILED({leak_audit['leaked_row_ratio']:.4f})",
                            "leak_audit": leak_audit,
                        }
                    )
                    continue

            dv_exp = np.asarray(dv, dtype=np.float64)[row_sel]
            if not is_decoy and self._is_collinear_with_matrix(dv_exp, ref_unit_vecs, corr_threshold=0.99):
                dropped_recs.append(
                    {
                        **spec.to_dict(),
                        "round": round_num,
                        "num_hops": nhops,
                        "is_decoy": is_decoy,
                        "accepted": False,
                        "reason": "pregate_collinear_duplicate(|r|>0.99)",
                        "leak_audit": leak_audit,
                    }
                )
                continue

            if not is_decoy:
                fin = np.isfinite(dv_exp)
                if int(fin.sum()) >= 20:
                    vf = np.where(fin, dv_exp, float(np.median(dv_exp[fin])))
                    vc = vf - float(np.mean(vf))
                    vn = float(np.linalg.norm(vc))
                    if vn > 1e-10:
                        ref_unit_vecs.append(vc / vn)
            kept.append((spec, dv, tv, nhops, is_decoy, leak_audit))
        return kept, dropped_recs

    def _evaluate_and_gate_batch(
        self,
        batch_items: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool]],
        round_num: int,
        X_dev: pd.DataFrame,
        X_test: pd.DataFrame,
        base_wf: WalkForwardResult,
        mdl_map: Dict[str, float],
        deferred_pool: Dict[str, Dict[str, Any]],
        fresh_mask: Optional[np.ndarray] = None,
        unexposed_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], WalkForwardResult]:
        """Evaluate a full round batch via Fresh-Cohort Bounded-Betting Deferred-Pool e-BH (Theorems 1 & 2)
        or classical baseline gates (val_greedy, wf_greedy, bh_pvalue, lord_pp, e_lond)."""
        if not batch_items and not deferred_pool:
            return [], [], base_wf

        use_fc = bool(self.cfg.use_fresh_cohorts and fresh_mask is not None and unexposed_mask is not None)
        use_pregate = bool(self.cfg.strict_pregate_filter and self.cfg.gate_mode not in ("val_greedy", "wf_greedy"))

        if self.cfg.gate_mode in ("val_greedy", "wf_greedy"):
            acc_list: List[Dict[str, Any]] = []
            all_list: List[Dict[str, Any]] = []
            cur_wf = base_wf
            for spec, dv, tv, nhops, is_decoy in batch_items:
                acc, rec, cur_wf = self._evaluate_and_gate_candidate(
                    spec, dv, tv, nhops, X_dev, X_test, cur_wf, mdl_map, is_decoy=is_decoy
                )
                rec["round"] = round_num
                all_list.append(rec)
                if acc:
                    acc_list.append(rec)
            return acc_list, all_list, cur_wf

        # Pre-gate strictly H_{r-1}-measurable PIT audit + collinearity filter on exposed cohorts E_0 U E_{<r}!
        exposed_mask_pre = (~unexposed_mask) if (use_fc and unexposed_mask is not None) else None
        pregate_dropped: List[Dict[str, Any]] = []
        if use_pregate:
            filtered_items, pregate_dropped = self._pregate_filter_batch(
                batch_items, round_num, X_dev, mdl_map, exposed_mask=exposed_mask_pre
            )
        else:
            filtered_items = [(s, d, t, n, dec, None) for (s, d, t, n, dec) in batch_items]

        if self.cfg.gate_mode == "simple_wf_t":
            acc_list = []
            all_list = []
            cur_wf = base_wf
            tau_wf = float(self.cfg.wf_t_threshold)
            for spec, dv, tv, nhops, is_decoy, pre_audit in filtered_items:
                fname = spec.feature_name()
                parent_mdl = 0.0
                if spec.op == "CompositeOp" and spec.left_feat and spec.right_feat:
                    parent_mdl = 0.5 * (mdl_map.get(spec.left_feat, 2.0) + mdl_map.get(spec.right_feat, 2.0))
                mdl = spec.mdl_complexity(num_hops=nhops, parent_mdl=parent_mdl)
                X_cand = X_dev.copy()
                X_cand[fname] = dv
                t_wf = time.time()
                cand_wf = self.evaluator.evaluate_walk_forward(X_cand, self.ctx)
                self.timing["time_wf_eval_s"] += time.time() - t_wf
                gains: List[float] = []
                for fb, fc in zip(cur_wf.fold_results, cand_wf.fold_results):
                    if np.isfinite(fb.metric) and np.isfinite(fc.metric):
                        g = (fc.metric - fb.metric) if self.ctx.higher_is_better else (fb.metric - fc.metric)
                        gains.append(float(g))
                g_arr = np.asarray(gains, dtype=np.float64)
                mean_g = float(np.mean(g_arr)) if len(g_arr) > 0 else 0.0
                pos_frac = float(np.mean(g_arr > 0.0)) if len(g_arr) > 0 else 0.0
                if len(g_arr) >= 2:
                    sd = float(np.std(g_arr, ddof=1))
                    t_stat = float(mean_g / (sd / math.sqrt(len(g_arr)))) if sd > 1e-12 else (10.0 if mean_g > 0 else 0.0)
                else:
                    t_stat = 0.0
                vg = (
                    (cand_wf.official_val_metric - cur_wf.official_val_metric)
                    if self.ctx.higher_is_better
                    else (cur_wf.official_val_metric - cand_wf.official_val_metric)
                )
                accepted = bool(
                    pos_frac >= 0.60 - 1e-12
                    and mean_g > 0.0
                    and t_stat >= tau_wf - 1e-12
                )
                reason = (
                    f"ACCEPTED_WF_T(t={t_stat:.2f}>={tau_wf:.2f})"
                    if accepted
                    else f"REJECTED_WF_T(t={t_stat:.2f}<{tau_wf:.2f},pos={pos_frac:.2f})"
                )
                if accepted:
                    self.gate.num_discoveries += 1
                    X_dev[fname] = dv
                    X_test[fname] = tv
                    mdl_map[fname] = mdl
                    cur_wf = cand_wf
                rec = {
                    **spec.to_dict(),
                    "round": round_num,
                    "num_hops": nhops,
                    "mdl": mdl,
                    "is_decoy": is_decoy,
                    "accepted": accepted,
                    "reason": reason,
                    "e_value": float(max(0.0, t_stat)),
                    "raw_e_value": float(t_stat),
                    "log_e_value": 0.0,
                    "p_value": None,
                    "wf_t_stat": float(t_stat),
                    "wf_t_threshold": float(tau_wf),
                    "mean_fold_gain": float(mean_g),
                    "fold_pos_ratio": float(pos_frac),
                    "fold_gains": [float(x) for x in gains],
                    "official_val_gain": float(vg),
                    "wf_mean_metric": float(cand_wf.mean_metric),
                    "official_val_metric": float(cand_wf.official_val_metric),
                    "leak_audit": pre_audit,
                }
                all_list.append(rec)
                if accepted:
                    acc_list.append(rec)
            return acc_list, pregate_dropped + all_list, cur_wf

        if self.cfg.gate_mode in ("lord_pp", "e_lond", "e_lond_unif", "rand_bonf", "matched_k1_bonf"):
            acc_list = []
            all_list = []
            cur_wf = base_wf
            cand_seq_idx = 0
            for spec, dv, tv, nhops, is_decoy, pre_audit in filtered_items:
                cand_seq_idx += 1
                fname = spec.feature_name()
                parent_mdl = 0.0
                if spec.op == "CompositeOp" and spec.left_feat and spec.right_feat:
                    parent_mdl = 0.5 * (mdl_map.get(spec.left_feat, 2.0) + mdl_map.get(spec.right_feat, 2.0))
                mdl = spec.mdl_complexity(num_hops=nhops, parent_mdl=parent_mdl)
                X_cand = X_dev.copy()
                X_cand[fname] = dv
                t_wf = time.time()
                prior_rms_w: Optional[float] = None
                if use_fc:
                    if self.cfg.use_frozen_base_probe:
                        Xb_arr = X_dev.to_numpy(dtype=np.float32, copy=False) if self.cfg.use_orthogonalize else None
                        cand_wf = self.evaluator.evaluate_candidate_frozen_probe(
                            dv, cur_wf, self.ctx, X_base_dev=Xb_arr, use_orthogonalize=self.cfg.use_orthogonalize
                        )
                    else:
                        cand_wf = self.evaluator.evaluate_walk_forward_cohort(
                            X_cand, self.ctx, eval_mask=fresh_mask, exclude_from_train_mask=unexposed_mask
                        )
                    if self.cfg.use_frozen_base_probe and self.cfg.use_paired_swap_probe:
                        ent_s, ent_w, raw_ent, fg, vg, prior_rms_w = cand_wf.compare_against_base_paired_swap(
                            cur_wf,
                            self.ctx,
                            pair_seed=self.cfg.seed + int(round_num * 101),
                            match_base_margin=self.cfg.match_base_margin,
                            use_exact_abs_env=self.cfg.use_exact_abs_env,
                            exact_ts_match=self.cfg.exact_ts_match,
                        )
                    else:
                        ent_s, ent_w, raw_ent, fg, vg = cand_wf.compare_against_base_envelope(cur_wf, self.ctx)
                    bg = ent_s if self.cfg.e_process_type == "bounded_betting" else raw_ent
                    _, f_mask = self._covariate_support_masks(dv, eval_mask=exposed_mask_pre)
                    b_mask = None
                    n_active_units = int(len(ent_s))
                else:
                    cand_wf = self.evaluator.evaluate_walk_forward(X_cand, self.ctx)
                    bg, fg, vg = cand_wf.compare_against_base(cur_wf, self.ctx)
                    ent_w = None
                    raw_ent = bg
                    b_mask, f_mask = self._covariate_support_masks(dv)
                    n_active_units = int(len(bg))
                self.timing["time_wf_eval_s"] += time.time() - t_wf

                if self.cfg.gate_mode == "lord_pp":
                    p_input = raw_ent if use_fc else bg
                    dec, p_val = self.gate.evaluate_online_lord_pp(
                        p_input, fg, mdl, vg, active_block_mask=b_mask, active_fold_mask=f_mask
                    )
                elif self.cfg.gate_mode == "rand_bonf":
                    dec, p_val = self.gate.evaluate_rand_bonf(
                        ent_s if use_fc else bg,
                        fg,
                        mdl,
                        active_fold_mask=f_mask,
                        n_perm=self.cfg.n_perm_rand,
                        perm_seed=None,
                    )
                elif self.cfg.gate_mode == "matched_k1_bonf":
                    dec, p_val = self.gate.evaluate_matched_k1_bonf(
                        ent_s if use_fc else bg,
                        fg,
                        mdl,
                        active_fold_mask=f_mask,
                        n_perm=self.cfg.n_perm_rand,
                        perm_seed=None,
                    )
                elif self.cfg.gate_mode == "e_lond_unif":
                    dec, p_val = self.gate.score_candidate_calibrated(
                        ent_s if use_fc else bg,
                        fg,
                        mdl,
                        active_fold_mask=f_mask,
                        n_perm=self.cfg.n_perm_rand,
                        perm_seed=None,
                    )
                    thr = float(self.gate.max_candidates) / (
                        self.cfg.alpha * float(self.gate.num_discoveries + 1)
                    )
                    dec.threshold_e = float(thr)
                    dec.alpha_k = float(self.cfg.alpha * (self.gate.num_discoveries + 1) / self.gate.max_candidates)
                    dec.accepted = bool(dec.is_stable and dec.e_value >= thr)
                    dec.reason = (
                        "ACCEPTED_ELOND_UNIF"
                        if dec.accepted
                        else (
                            "REJECTED_UNSTABLE"
                            if not dec.is_stable
                            else f"REJECTED_ELOND_UNIF(e={dec.e_value:.2f}<{thr:.2f})"
                        )
                    )
                else:
                    dec = self.gate.evaluate_online_elond(
                        bg,
                        fg,
                        mdl,
                        vg,
                        active_block_mask=b_mask,
                        active_fold_mask=f_mask,
                        entity_w=ent_w,
                        prior_rms_w=prior_rms_w,
                    )
                    p_val = None

                leak_audit = pre_audit
                if not use_pregate and dec.accepted and self.cfg.audit_leakage and not is_decoy:
                    t_a = time.time()
                    leak_audit = self.auditor.audit_spec(spec, self.ctx.con_full)
                    self.timing["time_audit_s"] += time.time() - t_a
                    if not leak_audit["is_leakage_free"]:
                        dec.accepted = False
                        dec.reason = f"LEAKAGE_AUDIT_FAILED({leak_audit['leaked_row_ratio']:.4f})"

                if dec.accepted:
                    if self.cfg.gate_mode == "lord_pp":
                        self.gate.record_lord_discovery()
                    else:
                        self.gate.num_discoveries += 1
                    X_dev[fname] = dv
                    X_test[fname] = tv
                    mdl_map[fname] = mdl
                    if use_fc and self.cfg.use_frozen_base_probe:
                        t_rf = time.time()
                        cur_wf = self.evaluator.evaluate_walk_forward_cohort(
                            X_dev,
                            self.ctx,
                            eval_mask=fresh_mask,
                            exclude_from_train_mask=unexposed_mask,
                            store_frozen_margins=True,
                        )
                        self.timing["time_wf_eval_s"] += time.time() - t_rf
                    else:
                        cur_wf = cand_wf

                rec = {
                    **spec.to_dict(),
                    "round": round_num,
                    "num_hops": nhops,
                    "mdl": mdl,
                    "is_decoy": is_decoy,
                    "accepted": dec.accepted,
                    "reason": dec.reason,
                    "e_value": dec.e_value,
                    "raw_e_value": dec.raw_e_value,
                    "log_e_value": dec.log_e_value,
                    "p_value": p_val,
                    "mc_audit_seed": dec.mc_audit_seed,
                    "rand_mode": dec.rand_mode,
                    "threshold_e": dec.threshold_e,
                    "alpha_k": dec.alpha_k,
                    "n_active_units": n_active_units,
                    "mean_block_gain": dec.mean_block_gain,
                    "mean_fold_gain": float(np.mean(fg)) if fg else 0.0,
                    "fold_pos_ratio": dec.fold_pos_ratio,
                    "fold_gains": [float(x) for x in fg],
                    "official_val_gain": vg,
                    "wf_mean_metric": cand_wf.mean_metric,
                    "official_val_metric": cand_wf.official_val_metric,
                    "leak_audit": leak_audit,
                }
                all_list.append(rec)
                if dec.accepted:
                    acc_list.append(rec)
            return acc_list, pregate_dropped + all_list, cur_wf

        # 1. Score all pre-gate-verified candidates in Round `round_num` against current `base_wf`
        new_records: Dict[str, Dict[str, Any]] = {}
        new_order_keys: List[str] = []
        Xb_cur_arr = X_dev.to_numpy(dtype=np.float32, copy=False) if (use_fc and self.cfg.use_orthogonalize) else None
        cand_seq_idx = 0

        for spec, dv, tv, nhops, is_decoy, pre_audit in filtered_items:
            cand_seq_idx += 1
            fname = spec.feature_name()
            parent_mdl = 0.0
            if spec.op == "CompositeOp" and spec.left_feat and spec.right_feat:
                parent_mdl = 0.5 * (mdl_map.get(spec.left_feat, 2.0) + mdl_map.get(spec.right_feat, 2.0))
            mdl = spec.mdl_complexity(num_hops=nhops, parent_mdl=parent_mdl)
            X_cand = X_dev.copy()
            X_cand[fname] = dv
            t_wf = time.time()
            prior_rms_w = None
            if use_fc:
                if self.cfg.use_frozen_base_probe:
                    cand_wf = self.evaluator.evaluate_candidate_frozen_probe(
                        dv, base_wf, self.ctx, X_base_dev=Xb_cur_arr, use_orthogonalize=self.cfg.use_orthogonalize
                    )
                else:
                    cand_wf = self.evaluator.evaluate_walk_forward_cohort(
                        X_cand, self.ctx, eval_mask=fresh_mask, exclude_from_train_mask=unexposed_mask
                    )
                if self.cfg.use_frozen_base_probe and self.cfg.use_paired_swap_probe:
                    ent_s, ent_w, raw_ent, fg, vg, prior_rms_w = cand_wf.compare_against_base_paired_swap(
                        base_wf,
                        self.ctx,
                        pair_seed=self.cfg.seed + int(round_num * 101),
                        match_base_margin=self.cfg.match_base_margin,
                        use_exact_abs_env=self.cfg.use_exact_abs_env,
                        exact_ts_match=self.cfg.exact_ts_match,
                    )
                else:
                    ent_s, ent_w, raw_ent, fg, vg = cand_wf.compare_against_base_envelope(base_wf, self.ctx)
                bg = ent_s if self.cfg.e_process_type == "bounded_betting" else raw_ent
                _, f_mask = self._covariate_support_masks(dv, eval_mask=exposed_mask_pre)
                b_mask = None
                n_active_units = int(len(ent_s))
            else:
                cand_wf = self.evaluator.evaluate_walk_forward(X_cand, self.ctx)
                bg, fg, vg = cand_wf.compare_against_base(base_wf, self.ctx)
                ent_w = None
                raw_ent = bg
                b_mask, f_mask = self._covariate_support_masks(dv)
                n_active_units = int(len(bg))
            self.timing["time_wf_eval_s"] += time.time() - t_wf

            if self.cfg.gate_mode == "cal_ebh":
                dec, p_val = self.gate.score_candidate_calibrated(
                    ent_s if use_fc else bg,
                    fg,
                    mdl,
                    active_fold_mask=f_mask,
                    n_perm=self.cfg.n_perm_rand,
                    perm_seed=None,
                )
            else:
                dec = self.gate.score_candidate_evalue(
                    bg,
                    fg,
                    mdl,
                    vg,
                    active_block_mask=b_mask,
                    active_fold_mask=f_mask,
                    entity_w=ent_w,
                    prior_rms_w=prior_rms_w,
                )
                p_val = (
                    self.gate.compute_paired_pvalue(raw_ent if use_fc else bg, active_block_mask=b_mask)
                    if self.cfg.gate_mode == "bh_pvalue"
                    else None
                )
            rec = {
                **spec.to_dict(),
                "round": round_num,
                "num_hops": nhops,
                "mdl": mdl,
                "is_decoy": is_decoy,
                "accepted": False,
                "reason": dec.reason,
                "e_value": dec.e_value,
                "raw_e_value": dec.raw_e_value,
                "log_e_value": dec.log_e_value,
                "p_value": p_val,
                "mc_audit_seed": dec.mc_audit_seed,
                "rand_mode": dec.rand_mode,
                "threshold_e": dec.threshold_e,
                "alpha_k": dec.alpha_k,
                "n_active_units": n_active_units,
                "mean_block_gain": dec.mean_block_gain,
                "mean_fold_gain": float(np.mean(fg)) if fg else 0.0,
                "fold_pos_ratio": dec.fold_pos_ratio,
                "fold_gains": [float(x) for x in fg],
                "official_val_gain": vg,
                "wf_mean_metric": cand_wf.mean_metric,
                "official_val_metric": cand_wf.official_val_metric,
                "leak_audit": pre_audit,
            }
            new_records[fname] = rec
            new_order_keys.append(fname)

            # For bh_pvalue baseline, pool all positive-gain candidates;
            # for CHRONO-RSI e-BH gates, E_i^{eff} = E_i^{MDL} * I(is_stable) preserves E_{H0}[T(E_i^{eff})|H_{r-1}] <= 1!
            can_pool = (float(np.mean(fg)) > 0.0) if self.cfg.gate_mode == "bh_pvalue" else (dec.is_stable and dec.e_value > 0.0)
            if can_pool:
                deferred_pool[fname] = {
                    "spec": spec,
                    "dv": dv,
                    "tv": tv,
                    "nhops": nhops,
                    "mdl": mdl,
                    "is_decoy": is_decoy,
                    "e_value": dec.e_value,
                    "p_value": p_val if p_val is not None else 1.0,
                    "cand_wf": cand_wf,
                    "rec": rec,
                    "from_round": round_num,
                    "leak_audit": pre_audit,
                }

        # 2. Run Exact Deferred-Pool Finite-Horizon e-BH (or Classical BH-pValue baseline!)
        if self.cfg.gate_mode == "bh_pvalue":
            pool_p_map = {k: v["p_value"] for k, v in deferred_pool.items()}
            selected_keys, eff_thr, eff_alpha = self.gate.select_from_pool_bh_pvalue(pool_p_map)
        else:
            pool_e_map = {k: v["e_value"] for k, v in deferred_pool.items()}
            pool_p_tb = {k: v["p_value"] for k, v in deferred_pool.items()} if self.cfg.gate_mode == "cal_ebh" else None
            selected_keys, eff_thr, eff_alpha = self.gate.select_from_pool_ebh(pool_e_map, pool_tiebreak_p=pool_p_tb)

        for k in new_order_keys:
            r_obj = new_records[k]
            r_obj["threshold_e"] = eff_thr
            r_obj["alpha_k"] = eff_alpha
            if k not in selected_keys and r_obj["reason"] == "scored_stable":
                r_obj["reason"] = f"ebh_deferred({r_obj['e_value']:.2f}<{eff_thr:.2f})"

        # 3. Admit selected candidates!
        # CRITICAL v7 GUARANTEE (strict_pregate_filter=True):
        # PIT audit & covariate collinearity ALREADY ran BEFORE e-BH, so ALL k* e-BH selections are
        # admitted UNCONDITIONALLY with ZERO post-selection pruning! Thus every i in R_final literally
        # satisfies E_i^{eff} >= M_max / (b * alpha * |R_final|)!
        cur_wf = base_wf
        acc_list = []
        admitted_in_round = 0

        for fname in selected_keys:
            entry = deferred_pool.pop(fname)
            spec = entry["spec"]
            dv = entry["dv"]
            tv = entry["tv"]
            mdl = entry["mdl"]
            is_decoy = entry["is_decoy"]
            rec = entry["rec"]
            rec["threshold_e"] = eff_thr
            rec["alpha_k"] = eff_alpha

            if use_pregate:
                X_dev[fname] = dv
                X_test[fname] = tv
                mdl_map[fname] = mdl
                if admitted_in_round == 0 and entry["from_round"] == round_num:
                    cur_wf = entry["cand_wf"]
                rec["accepted"] = True
                rec["reason"] = (
                    "bh_pvalue_accept"
                    if self.cfg.gate_mode == "bh_pvalue"
                    else (
                        "martingale_ebh_reactivated"
                        if entry["from_round"] < round_num
                        else "martingale_ebh_accept"
                    )
                )
                self.gate.num_discoveries += 1
                admitted_in_round += 1
                acc_list.append(rec)
            else:
                # Legacy post-selection path (only used if strict_pregate_filter=False for ablation)
                leak_audit = entry.get("leak_audit")
                if self.cfg.audit_leakage and not is_decoy and leak_audit is None:
                    t_a = time.time()
                    leak_audit = self.auditor.audit_spec(spec, self.ctx.con_full)
                    self.timing["time_audit_s"] += time.time() - t_a
                    rec["leak_audit"] = leak_audit
                    if not leak_audit["is_leakage_free"]:
                        rec["accepted"] = False
                        rec["reason"] = f"LEAKAGE_AUDIT_FAILED({leak_audit['leaked_row_ratio']:.4f})"
                        continue
                if admitted_in_round == 0 and entry["from_round"] == round_num:
                    X_dev[fname] = dv
                    X_test[fname] = tv
                    mdl_map[fname] = mdl
                    cur_wf = entry["cand_wf"]
                    rec["accepted"] = True
                    rec["reason"] = "bh_pvalue_accept" if self.cfg.gate_mode == "bh_pvalue" else "martingale_ebh_accept"
                    self.gate.num_discoveries += 1
                    admitted_in_round += 1
                    acc_list.append(rec)
                else:
                    X_inc = X_dev.copy()
                    X_inc[fname] = dv
                    inc_wf = self.evaluator.evaluate_walk_forward(X_inc, self.ctx)
                    inc_bg, inc_fg, inc_vg = inc_wf.compare_against_base(cur_wf, self.ctx)
                    _, f_mask = self._covariate_support_masks(dv)
                    fg_arr = np.asarray(inc_fg, dtype=np.float64)
                    fg_act = fg_arr[np.asarray(f_mask, dtype=bool)] if sum(f_mask) >= 2 else fg_arr
                    inc_pos = float(np.mean(fg_act > 0.0)) if len(fg_act) > 0 else 0.0
                    inc_mean = float(np.mean(fg_act)) if len(fg_act) > 0 else 0.0
                    accept_inc = (inc_mean > 0.0) if self.cfg.gate_mode == "bh_pvalue" else (inc_mean > 0.0 and inc_pos >= self.cfg.min_fold_pos_ratio)
                    if accept_inc:
                        X_dev[fname] = dv
                        X_test[fname] = tv
                        mdl_map[fname] = mdl
                        cur_wf = inc_wf
                        rec["accepted"] = True
                        rec["reason"] = (
                            "bh_pvalue_accept" if self.cfg.gate_mode == "bh_pvalue"
                            else ("martingale_ebh_reactivated" if entry["from_round"] < round_num else "martingale_ebh_accept")
                        )
                        rec["wf_mean_metric"] = inc_wf.mean_metric
                        rec["official_val_metric"] = inc_wf.official_val_metric
                        self.gate.num_discoveries += 1
                        admitted_in_round += 1
                        acc_list.append(rec)
                    else:
                        rec["accepted"] = False
                        rec["reason"] = f"redundant_after_update(inc_fg={inc_mean:+.5f})"

        if not self.cfg.use_deferred_pool:
            deferred_pool.clear()

        all_list = pregate_dropped + [new_records[k] for k in new_order_keys]
        return acc_list, all_list, cur_wf

    def run(self, out_dir: Optional[str | Path] = None) -> Dict[str, Any]:
        t_start = time.time()
        X_dev = self.ctx.base_dev_features.copy()
        X_test = self.ctx.base_test_features.copy()
        mdl_map: Dict[str, float] = {c: 1.0 for c in X_dev.columns}
        seen_keys: set[str] = set()

        # Optional 1-hop or 2-hop DFS initialization
        if self.cfg.init_with_1hop or self.cfg.init_with_2hop_dfs:
            init_specs = build_dfs_2hop_specs(self.ctx) if self.cfg.init_with_2hop_dfs else build_simple_1hop_specs(self.ctx)
            for spec in init_specs:
                ok, _, nh = self.compiler.validate_spec(spec, mdl_map)
                if not ok:
                    continue
                dv, tv, err = self._safe_materialize_pair(spec, X_dev, X_test)
                if dv is not None and tv is not None:
                    fn = spec.feature_name()
                    X_dev[fn] = dv
                    X_test[fn] = tv
                    mdl_map[fn] = spec.mdl_complexity(num_hops=nh)
                    seen_keys.add(spec.canonical_key())

        # v7 Entity-Cohort Data-Access Firewall (strictly F_0-measurable, ZERO label access!)
        cohort_ids: Optional[np.ndarray] = None
        exposed_mask: Optional[np.ndarray] = None
        cohort_entity_counts: Dict[str, int] = {}
        stage_cursor = 0
        if self.cfg.use_fresh_cohorts:
            cohort_ids = build_entity_cohort_partition(
                self.ctx,
                num_eval_cohorts=self.total_eval_stages,
                warm_frac=self.cfg.warm_cohort_frac,
                seed=self.cfg.seed,
            )
            exposed_mask = cohort_ids == 0
            ents_arr = self.ctx.dev_df["__entity_id"].to_numpy()
            for cid in range(self.total_eval_stages + 1):
                cohort_entity_counts[f"cohort_{cid}"] = int(len(np.unique(ents_arr[cohort_ids == cid])))

        t_wf0 = time.time()
        if self.cfg.use_fresh_cohorts and cohort_ids is not None and exposed_mask is not None:
            # Initial profiling walk-forward uses ONLY Cohort 0 (E_0), excluding E_1..E_R completely!
            cur_wf = self.evaluator.evaluate_walk_forward_cohort(
                X_dev, self.ctx, eval_mask=exposed_mask, exclude_from_train_mask=(~exposed_mask)
            )
        else:
            cur_wf = self.evaluator.evaluate_walk_forward(X_dev, self.ctx)
        self.timing["time_wf_eval_s"] += time.time() - t_wf0

        init_test = (
            self.evaluator.evaluate_held_out_test(X_dev, X_test, self.ctx, seeds=(self.cfg.seed,))
            if self.cfg.log_test_trajectory
            else None
        )
        init_test_3seed = (
            self.evaluator.evaluate_held_out_test(X_dev, X_test, self.ctx, seeds=(42, 43, 44))
            if self.cfg.log_3seed_meta_r0
            else None
        )

        accepted_records: List[Dict[str, Any]] = []
        rejected_records: List[Dict[str, Any]] = []
        all_eval_records: List[Dict[str, Any]] = []
        deferred_pool: Dict[str, Dict[str, Any]] = {}
        trajectory: List[Dict[str, Any]] = [
            {
                "round": 0,
                "num_features": X_dev.shape[1],
                "num_accepted": 0,
                "wf_mean_metric": cur_wf.mean_metric,
                "official_val_metric": cur_wf.official_val_metric,
                "test_metric_seed0": init_test["test_metric_mean"] if init_test else None,
                "test_metric_3seed": init_test_3seed["test_metric_mean"] if init_test_3seed else None,
            }
        ]

        # Load Meta-Operator Library (or Fixed Heuristic Bank) if enabled
        if self.cfg.use_meta_library and self.cfg.meta_mode == "fixed_heuristic":
            meta_lib = MetaOperatorLibrary.build_fixed_heuristic_library()
            transfer_templates = list(meta_lib.templates.values())
        else:
            meta_lib = (
                MetaOperatorLibrary.load(self.cfg.meta_library_path)
                if (self.cfg.use_meta_library and self.cfg.meta_library_path)
                else MetaOperatorLibrary()
            )
            transfer_templates = (
                meta_lib.filter_excluding_dataset(self.ctx.dataset_name)
                if self.cfg.use_meta_library
                else []
            )

        # Round 0.5: Zero-shot instantiation from Cross-DB Meta-Operator Library / Baselines
        if self.cfg.use_meta_library and transfer_templates:
            if self.cfg.meta_mode == "fixed_heuristic":
                meta_specs = meta_lib.instantiate_for_schema(
                    self.ctx.schema, exclude_dataset=None, max_candidates=self.meta_slots
                )
            elif self.cfg.meta_mode == "freq_reuse":
                meta_specs = meta_lib.instantiate_frequency_reuse(
                    self.ctx.schema, exclude_dataset=self.ctx.dataset_name, max_candidates=self.meta_slots
                )
            else:
                meta_specs = meta_lib.instantiate_for_schema(
                    self.ctx.schema, exclude_dataset=self.ctx.dataset_name, max_candidates=self.meta_slots
                )

            meta_batch: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool]] = []
            for spec in meta_specs:
                ck = spec.canonical_key()
                if ck in seen_keys:
                    continue
                seen_keys.add(ck)
                ok, err, nhops = self.compiler.validate_spec(spec, mdl_map)
                if not ok:
                    continue
                dv, tv, merr = self._safe_materialize_pair(spec, X_dev, X_test)
                if dv is None or tv is None:
                    continue
                meta_batch.append((spec, dv, tv, nhops, False))

            if self.cfg.use_fresh_cohorts and cohort_ids is not None and exposed_mask is not None:
                stage_cursor += 1
                fresh_mask = cohort_ids == stage_cursor
                unexposed_mask = cohort_ids >= stage_cursor
                assert not np.any(exposed_mask & fresh_mask), "Firewall violation: exposed_mask overlaps fresh_mask!"
                assert not np.any(exposed_mask & unexposed_mask), "Firewall violation: exposed_mask overlaps unexposed_mask!"
                t_wf = time.time()
                base_stage_wf = self.evaluator.evaluate_walk_forward_cohort(
                    X_dev,
                    self.ctx,
                    eval_mask=fresh_mask,
                    exclude_from_train_mask=unexposed_mask,
                    store_frozen_margins=self.cfg.use_frozen_base_probe,
                )
                self.timing["time_wf_eval_s"] += time.time() - t_wf
                m_acc, m_all, cur_wf = self._evaluate_and_gate_batch(
                    meta_batch,
                    0,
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
                m_acc, m_all, cur_wf = self._evaluate_and_gate_batch(
                    meta_batch, 0, X_dev, X_test, cur_wf, mdl_map, deferred_pool
                )

            all_eval_records.extend(m_all)
            accepted_records.extend(m_acc)
            rejected_records.extend([r for r in m_all if not r["accepted"]])

            r0_test = (
                self.evaluator.evaluate_held_out_test(X_dev, X_test, self.ctx, seeds=(self.cfg.seed,))
                if self.cfg.log_test_trajectory
                else None
            )
            r0_test_3seed = (
                self.evaluator.evaluate_held_out_test(X_dev, X_test, self.ctx, seeds=(42, 43, 44))
                if self.cfg.log_3seed_meta_r0
                else None
            )
            trajectory.append(
                {
                    "round": 0.5,
                    "phase": f"meta_zero_shot_{self.cfg.meta_mode}",
                    "num_features": X_dev.shape[1],
                    "num_accepted": len(accepted_records),
                    "wf_mean_metric": cur_wf.mean_metric,
                    "official_val_metric": cur_wf.official_val_metric,
                    "test_metric_seed0": r0_test["test_metric_mean"] if r0_test else None,
                    "test_metric_3seed": r0_test_3seed["test_metric_mean"] if r0_test_3seed else None,
                }
            )

        decoy_counter = 0
        rand_rng = np.random.default_rng(self.cfg.seed + 777)

        # Precompute strictly H_0-measurable base score / relational hub IDs if hard conditional nulls are active
        active_decoy_type = self.cfg.all_null_decoy_type if self.cfg.all_null_mode else self.cfg.decoy_type
        h0_base_scores: Optional[Tuple[np.ndarray, np.ndarray]] = None
        shared_hubs: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if (self.cfg.all_null_mode or self.cfg.inject_decoys_per_round > 0):
            if active_decoy_type in ("corr_linear", "corr_nonlinear", "cov_heteroscedastic", "missingness_confounded"):
                h0_base_scores = _compute_h0_base_signal_score(self.ctx, cohort_ids=cohort_ids)
            elif active_decoy_type == "shared_neighbor":
                shared_hubs = _extract_shared_neighbor_ids(self.ctx)

        # Precompute deterministic budget-matched DFS candidate stream if `use_dfs_gated=True`
        dfs_stream_specs: List[CombinatorSpec] = []
        dfs_cursor = 0
        if self.cfg.use_dfs_gated:
            dfs_stream_specs = build_dfs_2hop_specs(
                self.ctx, max_features=max(64, self.gate.max_candidates * 2)
            )

        eff_fb_mode = (
            self.cfg.feedback_mode
            if self.cfg.feedback_mode is not None
            else ("cart_slices" if self.cfg.use_residual_profiling else "scalar")
        )

        # Main Dual-Loop Recursive Self-Improvement (or Random-DSL / DFS-Gated / All-Null Audit)
        for r in range(1, self.eff_llm_rounds + 1):
            if (
                not self.cfg.all_null_mode
                and not self.cfg.use_random_dsl
                and not self.cfg.use_dfs_gated
                and self.llm is None
            ):
                break

            # Prepare fresh cohort firewall masks for this stage (BEFORE profiling or LLM calls!)
            fresh_mask = None
            unexposed_mask = None
            if self.cfg.use_fresh_cohorts and cohort_ids is not None and exposed_mask is not None:
                stage_cursor += 1
                fresh_mask = cohort_ids == stage_cursor
                unexposed_mask = cohort_ids >= stage_cursor
                assert not np.any(exposed_mask & fresh_mask), "Firewall violation: exposed_mask overlaps fresh_mask!"
                assert not np.any(exposed_mask & unexposed_mask), "Firewall violation: exposed_mask overlaps unexposed_mask!"

            cand_specs: List[CombinatorSpec] = []
            if self.cfg.all_null_mode:
                pass  # Pure 100%-all-null mode injects eff_cands_per_round controlled nulls below
            elif self.cfg.use_dfs_gated:
                # Stream up to `eff_cands_per_round` unseen DFS-2Hop specs per round (exact matched budget & gate!)
                while dfs_cursor < len(dfs_stream_specs) and len(cand_specs) < self.eff_cands_per_round:
                    sp_d = dfs_stream_specs[dfs_cursor]
                    dfs_cursor += 1
                    if sp_d.canonical_key() not in seen_keys:
                        cand_specs.append(sp_d)
            elif self.cfg.use_random_dsl:
                cand_specs = sample_random_dsl_specs(
                    self.ctx,
                    existing_features=[a["feature_name"] for a in accepted_records],
                    seen_keys=seen_keys,
                    n=self.eff_cands_per_round,
                    rng=rand_rng,
                    enable_text_stats=self.cfg.enable_text_stats,
                    matched_burst_grid=self.cfg.matched_burst_grid,
                    full_grammar=self.cfg.full_grammar_random,
                )
            else:
                # 1. Inner-loop Diagnostics — STRICTLY on exposed_mask when firewall enabled (skipped in `none` ablation)
                res_profile: Optional[str] = None
                if eff_fb_mode != "none":
                    t_prof = time.time()
                    if self.cfg.use_fresh_cohorts and exposed_mask is not None and unexposed_mask is not None:
                        prof_wf = self.evaluator.evaluate_walk_forward_cohort(
                            X_dev, self.ctx, eval_mask=exposed_mask, exclude_from_train_mask=unexposed_mask
                        )
                    else:
                        prof_wf = cur_wf
                    res_profile = self.profiler.build_profile(
                        X_dev,
                        prof_wf,
                        self.ctx,
                        scalar_only=(eff_fb_mode != "cart_slices"),
                    )
                    self.timing["time_profile_s"] += time.time() - t_prof

                # 2. Mutator API Proposal
                msgs = build_mutator_messages(
                    schema=self.ctx.schema,
                    num_candidates=self.eff_cands_per_round,
                    round_num=r,
                    accepted_features=accepted_records,
                    rejected_features=rejected_records,
                    residual_profile=res_profile,
                    meta_templates=(
                        transfer_templates
                        if (self.cfg.use_meta_library and self.cfg.meta_mode == "anti_unified")
                        else None
                    ),
                    use_residual_profiling=(eff_fb_mode == "cart_slices"),
                    enable_text_stats=self.cfg.enable_text_stats,
                    enable_text_semantic=self.cfg.enable_text_semantic,
                    feedback_mode=eff_fb_mode,
                )

                t_llm = time.time()
                try:
                    parsed = self.llm.chat_json(msgs)
                    raw_cands = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
                    for item in raw_cands:
                        if isinstance(item, dict) and item.get("op") and item.get("agg"):
                            try:
                                sp_obj = CombinatorSpec.from_dict(item)
                                if not self.cfg.enable_text_stats and sp_obj.op == "TextStats":
                                    continue
                                if not self.cfg.enable_text_semantic and sp_obj.op == "TextSemantic":
                                    continue
                                cand_specs.append(sp_obj)
                            except Exception:
                                continue
                except Exception as exc:
                    rejected_records.append(
                        {"op": "LLM_ERROR", "agg": "none", "reason": str(exc)[:140], "round": r}
                    )
                self.timing["time_llm_s"] += time.time() - t_llm

            # 3. Compile, Materialize, and Gate the Round Batch
            round_batch: List[Tuple[CombinatorSpec, np.ndarray, np.ndarray, int, bool]] = []
            for spec in cand_specs[: self.eff_cands_per_round]:
                ck = spec.canonical_key()
                if not self.cfg.use_random_dsl:
                    if ck in seen_keys:
                        rejected_records.append(
                            {"op": spec.op, "agg": spec.agg, "path_id": spec.path_id, "value_col": spec.value_col, "reason": "duplicate", "round": r}
                        )
                        continue
                    seen_keys.add(ck)

                ok, err, nhops = self.compiler.validate_spec(spec, mdl_map)
                if not ok:
                    rejected_records.append(
                        {"op": spec.op, "agg": spec.agg, "path_id": spec.path_id, "value_col": spec.value_col, "reason": f"invalid:{err}", "round": r}
                    )
                    continue

                dv, tv, merr = self._safe_materialize_pair(spec, X_dev, X_test)
                if dv is None or tv is None:
                    rejected_records.append(
                        {"op": spec.op, "agg": spec.agg, "path_id": spec.path_id, "value_col": spec.value_col, "reason": merr, "round": r}
                    )
                    continue

                round_batch.append((spec, dv, tv, nhops, False))

            # Pure-Null / Hard Conditional-Null / Decoy Injection
            n_inject = self.eff_cands_per_round if self.cfg.all_null_mode else self.cfg.inject_decoys_per_round
            inj_type = self.cfg.all_null_decoy_type if self.cfg.all_null_mode else self.cfg.decoy_type
            for _ in range(n_inject):
                decoy_counter += 1
                dv, tv = generate_spurious_decoy_column(
                    self.ctx.dev_df,
                    self.ctx.test_df,
                    self.ctx,
                    decoy_id=decoy_counter,
                    decoy_type=inj_type,
                    seed=self.cfg.seed,
                    h0_base_scores=h0_base_scores,
                    shared_hubs=shared_hubs,
                )
                d_spec = CombinatorSpec(
                    op="WindowAgg",
                    agg="mean",
                    path_id=f"__decoy_{decoy_counter}",
                    value_col=f"{inj_type}_{decoy_counter}",
                    window_days=30,
                    rationale=f"Injected null/spurious decoy ({inj_type})",
                    source="decoy",
                )
                round_batch.append((d_spec, dv, tv, 2, True))

            if self.cfg.use_fresh_cohorts and fresh_mask is not None and unexposed_mask is not None and exposed_mask is not None:
                t_wf = time.time()
                base_stage_wf = self.evaluator.evaluate_walk_forward_cohort(
                    X_dev,
                    self.ctx,
                    eval_mask=fresh_mask,
                    exclude_from_train_mask=unexposed_mask,
                    store_frozen_margins=self.cfg.use_frozen_base_probe,
                )
                self.timing["time_wf_eval_s"] += time.time() - t_wf
                r_acc, r_all, cur_wf = self._evaluate_and_gate_batch(
                    round_batch,
                    r,
                    X_dev,
                    X_test,
                    base_stage_wf,
                    mdl_map,
                    deferred_pool,
                    fresh_mask=fresh_mask,
                    unexposed_mask=unexposed_mask,
                )
                # Retire fresh cohort E_r into H_r — NEVER used for future hypothesis tests!
                exposed_mask = exposed_mask | fresh_mask
            else:
                r_acc, r_all, cur_wf = self._evaluate_and_gate_batch(
                    round_batch, r, X_dev, X_test, cur_wf, mdl_map, deferred_pool
                )

            all_eval_records.extend(r_all)
            accepted_records.extend(r_acc)
            rejected_records.extend([rec for rec in r_all if not rec["accepted"]])

            # 4. Outer-Loop Anti-Unification Distillation (periodically & at end)
            if self.cfg.save_meta_library_path and accepted_records and (r % 3 == 0 or r == self.eff_llm_rounds):
                meta_lib.distill_heuristic_from_survivors(self.ctx.dataset_name, accepted_records)
                if r == self.eff_llm_rounds and len(accepted_records) >= 2 and self.llm is not None:
                    t_llm_a = time.time()
                    try:
                        abs_msgs = build_abstractor_messages(
                            self.ctx.dataset_name, self.ctx.task_name, accepted_records
                        )
                        abs_json = self.llm.chat_json(abs_msgs, temperature=0.2)
                        for td in abs_json.get("templates", []):
                            try:
                                tpl = MetaOperatorTemplate(
                                    template_id=str(td["template_id"]),
                                    op=str(td["op"]),
                                    agg=str(td["agg"]).lower(),
                                    requires_temporal=bool(td.get("requires_temporal", True)),
                                    preferred_hops=int(td.get("preferred_hops", 1)),
                                    value_semantic_role=str(td.get("value_semantic_role", "any_numeric")),
                                    window_days=td.get("window_days"),
                                    short_window_days=td.get("short_window_days"),
                                    long_window_days=td.get("long_window_days"),
                                    half_life_days=td.get("half_life_days"),
                                    last_k=td.get("last_k"),
                                    use_top_category_filter=bool(td.get("use_top_category_filter", False)),
                                    origin_datasets=[self.ctx.dataset_name],
                                    mean_e_value_log=float(np.mean([x["log_e_value"] for x in accepted_records])),
                                    survival_count=1,
                                    description=str(td.get("description", ""))[:180],
                                )
                                meta_lib.add_or_merge(tpl)
                            except Exception:
                                continue
                    except Exception:
                        pass
                    self.timing["time_llm_s"] += time.time() - t_llm_a
                meta_lib.save(self.cfg.save_meta_library_path)

            # Log round trajectory (held-out test tracked strictly post-hoc for plots)
            r_test = (
                self.evaluator.evaluate_held_out_test(X_dev, X_test, self.ctx, seeds=(self.cfg.seed,))
                if self.cfg.log_test_trajectory
                else None
            )
            trajectory.append(
                {
                    "round": r,
                    "num_features": X_dev.shape[1],
                    "num_accepted": len(accepted_records),
                    "wf_mean_metric": cur_wf.mean_metric,
                    "official_val_metric": cur_wf.official_val_metric,
                    "test_metric_seed0": r_test["test_metric_mean"] if r_test else None,
                }
            )
            print(
                f"[{self.cfg.method_name} | {self.ctx.dataset_name}/{self.ctx.task_name}] "
                f"Round {r}/{self.eff_llm_rounds}: feats={X_dev.shape[1]} (acc={len(accepted_records)}) "
                f"wf={cur_wf.mean_metric:.4f} val={cur_wf.official_val_metric:.4f} "
                + (f"test={r_test['test_metric_mean']:.4f}" if r_test else ""),
                flush=True,
            )

        # Final Multi-Backbone, Multi-Seed Held-Out Test Evaluation!
        t_fin = time.time()
        final_evals: Dict[str, Any] = {}
        for bb in self.cfg.final_backbones:
            try:
                ev = TabularEvaluator(
                    backbone=bb,
                    seed=self.cfg.seed,
                    n_jobs=self.cfg.n_jobs,
                    use_gpu=self.cfg.use_gpu,
                )
                final_evals[bb] = ev.evaluate_held_out_test(
                    X_dev, X_test, self.ctx, seeds=(42, 43, 44)
                )
            except Exception as exc:
                final_evals[bb] = {"error": repr(exc)}
        self.timing["time_final_eval_s"] += time.time() - t_fin

        # Compute decoy / pure-null FDR metrics
        n_decoy_eval = sum(1 for r in all_eval_records if r.get("is_decoy"))
        n_decoy_acc = sum(1 for r in all_eval_records if r.get("is_decoy") and r.get("accepted"))
        n_total_acc = len(accepted_records)
        decoy_stats = {
            "decoys_evaluated": n_decoy_eval,
            "decoys_accepted": n_decoy_acc,
            "empirical_decoy_fpr": (n_decoy_acc / n_decoy_eval) if n_decoy_eval > 0 else 0.0,
            "empirical_fdr_among_accepted": (n_decoy_acc / n_total_acc) if n_total_acc > 0 else 0.0,
            "any_false_discovery": int(n_decoy_acc > 0),
        }

        leakage_checks = [r["leak_audit"] for r in all_eval_records if r.get("leak_audit")]
        acc_leakage_checks = [r["leak_audit"] for r in accepted_records if r.get("leak_audit")]
        leakage_pass_rate = (
            float(np.mean([1.0 if a["is_leakage_free"] else 0.0 for a in acc_leakage_checks]))
            if acc_leakage_checks
            else 1.0
        )

        result = {
            "dataset": self.ctx.dataset_name,
            "task": self.ctx.task_name,
            "task_type": self.ctx.task_type,
            "metric_name": self.ctx.metric_name,
            "higher_is_better": self.ctx.higher_is_better,
            "config": asdict(self.cfg),
            "elapsed_s": round(time.time() - t_start, 2),
            "timing_breakdown": {k: round(v, 3) for k, v in self.timing.items()},
            "dataset_scale": {
                "num_dev_rows": int(len(self.ctx.dev_df)),
                "num_test_rows": int(len(self.ctx.test_df)),
                "num_unique_dev_entities": self.n_unique_ents,
                "cohort_entity_counts": cohort_entity_counts,
            },
            "llm_stats": dict(self.llm.stats) if self.llm else {},
            "num_base_features": self.ctx.base_dev_features.shape[1],
            "num_final_features": X_dev.shape[1],
            "effective_total_rounds": self.eff_total_rounds,
            "effective_cands_per_round": self.eff_cands_per_round,
            "effective_max_candidates": self.gate.max_candidates,
            "num_candidates_evaluated": len(all_eval_records),
            "num_accepted": len(accepted_records),
            "mean_accepted_mdl": (
                float(np.mean([float(r.get("mdl", 0.0)) for r in accepted_records]))
                if accepted_records
                else 0.0
            ),
            "total_accepted_mdl": float(sum(float(r.get("mdl", 0.0)) for r in accepted_records)),
            "leakage_audit_pass_rate": leakage_pass_rate,
            "num_pregate_audits": len(leakage_checks),
            "decoy_stats": decoy_stats,
            "final_wf_mean_metric": cur_wf.mean_metric,
            "final_official_val_metric": cur_wf.official_val_metric,
            "final_test_evals": final_evals,
            "trajectory": trajectory,
            "accepted_features": accepted_records,
            "rejected_sample": rejected_records[:60],
            "all_evaluations": all_eval_records,
        }

        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            final_path = out_p / f"{self.cfg.method_name}.json"
            tmp_path = out_p / f".{self.cfg.method_name}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False, default=str)
            os.replace(tmp_path, final_path)

        return result
