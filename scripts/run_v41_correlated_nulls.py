#!/usr/bin/env python3
"""V41 Entity + Calendar-Time Correlated Predictive-Null Audit across All 16 Prospective External DBs.

Addresses the exact limitation of row-wise i.i.d. outcome redraws by preserving BOTH:
  (1) Within-entity serial outcome dependence via shared entity random effects u_e ~ N(0, 1)
      across all repeated anchor timestamps of entity e, AND
  (2) Cross-entity common calendar-epoch shocks via shared calendar-day shocks nu_d ~ N(0, 1)
      across all entities sharing the same calendar cutoff day d = floor(t / 86400s),
while keeping (u_e, nu_d, eps_{e,t}) strictly independent of relational tables D_rel given X_base.

Evaluates 4 live selectors across all 16 prospective external DBs (Tiers 6-7 + V40 Census) x 3 seeds
= 48 live runs/selector (192 live runs total):
  - Exact-TS MatchBonf* (Primary deployment policy)
  - Exact-TS Def. e-BH* (Online-FDR policy)
  - Live Simple-WF-T (tau=4.0, conservative WF)
  - Live Simple-WF-T (tau=2.0, standard WF)
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from chrono_rsi.data.relbench_loader import RelBenchTaskContext, load_relbench_task
from chrono_rsi.engine.runner import ChronoRSIConfig, ChronoRSIRunner
from chrono_rsi.llm.client import BailianLLMClient
def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)

OUT_ROOT = Path("data_cache/kdd2027_v41/correlated_nulls_16db")
CACHE_ROOT = Path("data_cache/llm_cache_v41_corrnull")

PROSPECTIVE_16_SPECS: List[Tuple[str, str, str, str]] = [
    # (tier, data_root, db, task)
    ("T6",  "data_cache/relbench_tier6",      "join-ctu-financial",       "account-avg-balance"),
    ("T6",  "data_cache/relbench_tier6",      "join-drugsfda",            "app-churn"),
    ("T6",  "data_cache/relbench_tier6",      "join-movielens",           "movie-distinct-raters"),
    ("T6",  "data_cache/relbench_tier6",      "join-atp-tennis",          "loser-appears-matches"),
    ("T6",  "data_cache/relbench_tier6",      "join-apple-podcasts",      "author-churn"),
    ("T6",  "data_cache/relbench_tier6",      "join-foodcom",             "recipe-distinct-raters"),
    ("T7",  "data_cache/relbench_tier7",      "join-fec-campaign",        "committee-receives-contribution"),
    ("T7",  "data_cache/relbench_tier7",      "join-renttherunway",       "item-churn"),
    ("T7",  "data_cache/relbench_tier7",      "join-openfoodfacts",       "brand-churn"),
    ("T7",  "data_cache/relbench_tier7",      "join-fma",                 "artist-churn"),
    ("T7",  "data_cache/relbench_tier7",      "join-iowa-liquor",         "item-bottles-sold"),
    ("T7",  "data_cache/relbench_tier7",      "join-bird-food-inspection","business-inspection-count"),
    ("T7",  "data_cache/relbench_tier7",      "join-bird-menu",           "dish-activity-concentration"),
    ("T7",  "data_cache/relbench_tier7",      "join-cms-nursing-homes",   "facility-deficiency-category-diversity"),
    ("V40", "data_cache/relbench_v40_census", "join-nsf-awards",          "org-adopts-new-program-officer"),
    ("V40", "data_cache/relbench_v40_census", "join-online-retail",       "customer-appears-invoices"),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _empirical_group_icc(resid: np.ndarray, groups: np.ndarray) -> Tuple[float, int]:
    """One-way random-effects ANOVA intraclass correlation for multi-member groups."""
    df = pd.DataFrame({"r": resid, "g": groups})
    vc = df["g"].value_counts()
    multi = vc[vc >= 2].index
    if len(multi) < 2:
        return 0.0, int(len(multi))
    sub = df[df["g"].isin(multi)]
    g_means = sub.groupby("g")["r"].transform("mean").to_numpy()
    r_arr = sub["r"].to_numpy()
    grand = float(np.mean(r_arr))
    ss_between = float(np.sum((g_means - grand) ** 2))
    ss_within = float(np.sum((r_arr - g_means) ** 2))
    k = int(len(multi))
    n = int(len(r_arr))
    if n <= k or k <= 1:
        return 0.0, k
    ms_b = ss_between / (k - 1)
    ms_w = ss_within / (n - k)
    # Effective group size n0
    counts = sub.groupby("g").size().to_numpy(dtype=np.float64)
    n0 = (n - float(np.sum(counts ** 2)) / n) / (k - 1)
    if n0 <= 0:
        return 0.0, k
    denom = ms_b + (n0 - 1.0) * ms_w
    icc = (ms_b - ms_w) / denom if denom > 1e-12 else 0.0
    return float(np.clip(icc, -1.0, 1.0)), k


def build_correlated_entity_time_null_ctx(
    ctx: RelBenchTaskContext,
    task_spec: str,
    seed: int,
) -> Tuple[RelBenchTaskContext, Dict[str, Any]]:
    """Build fixed-table predictive-null ctx preserving BOTH entity random effects u_e
    AND shared calendar-day shocks nu_d, strictly independent of D_rel given X_base."""
    X_dev = ctx.base_dev_features.to_numpy(dtype=np.float64)
    X_test = ctx.base_test_features.to_numpy(dtype=np.float64)
    y_orig = ctx.dev_df["__target"].to_numpy(dtype=np.float64)

    med = np.nanmedian(X_dev, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xd_c = np.where(np.isfinite(X_dev), X_dev, med)
    Xt_c = np.where(np.isfinite(X_test), X_test, med)
    sd = np.std(Xd_c, axis=0)
    keep = sd > 1e-8
    if not np.any(keep):
        raise ValueError(f"Task {task_spec} has zero non-constant base features.")
    mu = np.mean(Xd_c[:, keep], axis=0)
    sdk = sd[keep]
    Zd = np.clip((Xd_c[:, keep] - mu) / sdk, -5.0, 5.0)
    Zt = np.clip((Xt_c[:, keep] - mu) / sdk, -5.0, 5.0)

    # Shared entity IDs and calendar cutoff days across dev + test
    ent_dev = ctx.dev_df["__entity_id"].to_numpy()
    ent_test = ctx.test_df["__entity_id"].to_numpy()
    day_dev = (pd.to_datetime(ctx.dev_df["__cutoff_ts"]).astype("datetime64[ns]").to_numpy().view("i8") // 86_400_000_000_000)
    day_test = (pd.to_datetime(ctx.test_df["__cutoff_ts"]).astype("datetime64[ns]").to_numpy().view("i8") // 86_400_000_000_000)

    all_ents = pd.unique(np.concatenate([ent_dev, ent_test]))
    all_days = pd.unique(np.concatenate([day_dev, day_test]))

    h_int = int(hashlib.md5(f"corrnull_v41|{task_spec}".encode("utf-8")).hexdigest()[:8], 16)
    rng_y = np.random.default_rng(91000 + seed * 1009 + (h_int % 997))

    u_ent_map = dict(zip(all_ents, rng_y.normal(0.0, 1.0, size=len(all_ents))))
    nu_day_map = dict(zip(all_days, rng_y.normal(0.0, 1.0, size=len(all_days))))

    u_d = np.array([u_ent_map[e] for e in ent_dev], dtype=np.float64)
    u_t = np.array([u_ent_map[e] for e in ent_test], dtype=np.float64)
    nu_d = np.array([nu_day_map[d] for d in day_dev], dtype=np.float64)
    nu_t = np.array([nu_day_map[d] for d in day_test], dtype=np.float64)

    if ctx.task_type == "binary_classification":
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)
        clf.fit(Zd, y_orig.astype(int))
        w_lr = clf.coef_.ravel().astype(np.float64)
        eta_d_lin = Zd @ w_lr
        eta_t_lin = Zt @ w_lr

        rng_w = np.random.default_rng(h_int)
        u_det = rng_w.normal(0.0, 1.0, size=Zd.shape[1])
        u_det = u_det / max(float(np.linalg.norm(u_det)), 1e-8)
        if float(np.std(eta_d_lin)) < 0.45:
            eta_d_base = eta_d_lin + 0.85 * (Zd @ u_det)
            eta_t_base = eta_t_lin + 0.85 * (Zt @ u_det)
        else:
            eta_d_base = eta_d_lin
            eta_t_base = eta_t_lin

        j1 = 1 if Zd.shape[1] > 1 else 0
        eta_d_raw = eta_d_base + 0.35 * (Zd[:, 0] ** 2 - 1.0) + 0.35 * np.sin(1.2 * Zd[:, j1])
        eta_t_raw = eta_t_base + 0.35 * (Zt[:, 0] ** 2 - 1.0) + 0.35 * np.sin(1.2 * Zt[:, j1])
        e_mu = float(np.mean(eta_d_raw))
        e_sd = max(float(np.std(eta_d_raw)), 1e-8)
        eta_d = 1.15 * (eta_d_raw - e_mu) / e_sd
        eta_t = 1.15 * (eta_t_raw - e_mu) / e_sd

        # Strong entity random effect (sigma_u=1.25) + calendar-day shock (sigma_nu=0.90)
        lin_d = eta_d + 1.25 * u_d + 0.90 * nu_d
        lin_t = eta_t + 1.25 * u_t + 0.90 * nu_t

        target_rate = float(np.clip(np.mean(y_orig), 0.15, 0.50))
        lo, hi = -10.0, 10.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if float(np.mean(_sigmoid(mid + lin_d))) < target_rate:
                lo = mid
            else:
                hi = mid
        beta0 = 0.5 * (lo + hi)
        p_d = _sigmoid(beta0 + lin_d)
        p_t = _sigmoid(beta0 + lin_t)
        y_dev_null = (rng_y.uniform(0.0, 1.0, size=len(p_d)) < p_d).astype(np.float64)
        y_test_null = (rng_y.uniform(0.0, 1.0, size=len(p_t)) < p_t).astype(np.float64)
        # Residual relative to marginal E[Y | X_base] (averaged over random effects via Monte Carlo approx)
        p_base_d = _sigmoid((beta0 + eta_d) / np.sqrt(1.0 + (1.25**2 + 0.90**2) * 3.0 / (np.pi**2)))
        resid_d = y_dev_null - p_base_d
    else:
        tr_m = ctx.train_mask
        y_std = max(float(np.nanstd(y_orig[tr_m])), 1e-4)
        y_mean = float(np.nanmean(y_orig[tr_m]))
        y_z = np.clip((y_orig - y_mean) / y_std, -6.0, 6.0)
        reg = Ridge(alpha=10.0)
        reg.fit(Zd[tr_m], y_z[tr_m])
        pred_d = reg.predict(Zd)
        pred_t = reg.predict(Zt)

        rng_w = np.random.default_rng(h_int)
        u_det = rng_w.normal(0.0, 1.0, size=Zd.shape[1])
        u_det = u_det / max(float(np.linalg.norm(u_det)), 1e-8)
        sig_d = 0.55 * pred_d + 0.35 * np.tanh(Zd @ u_det)
        sig_t = 0.55 * pred_t + 0.35 * np.tanh(Zt @ u_det)
        sig_sd = max(float(np.std(sig_d)), 1e-6)
        sig_d = sig_d / sig_sd * (0.65 * y_std) + y_mean
        sig_t = sig_t / sig_sd * (0.65 * y_std) + y_mean
        noise_sd = 0.76 * y_std

        # Exact same total noise variance (0.76*y_std)^2: 45% entity + 25% calendar-day + 30% indep.
        eps_d = rng_y.normal(0.0, 1.0, size=len(sig_d))
        eps_t = rng_y.normal(0.0, 1.0, size=len(sig_t))
        err_d = noise_sd * (np.sqrt(0.45) * u_d + np.sqrt(0.25) * nu_d + np.sqrt(0.30) * eps_d)
        err_t = noise_sd * (np.sqrt(0.45) * u_t + np.sqrt(0.25) * nu_t + np.sqrt(0.30) * eps_t)
        y_dev_null = sig_d + err_d
        y_test_null = sig_t + err_t
        resid_d = err_d

    icc_ent, n_multi_ent = _empirical_group_icc(resid_d, ent_dev)
    icc_day, n_multi_day = _empirical_group_icc(resid_d, day_dev)

    dev_df_null = ctx.dev_df.copy()
    dev_df_null["__target"] = y_dev_null
    test_df_null = ctx.test_df.copy()
    test_df_null["__target"] = y_test_null

    ctx_null = copy.copy(ctx)
    ctx_null.dev_df = dev_df_null
    ctx_null.test_df = test_df_null
    meta = {
        "generator": "entity_plus_calendar_correlated_null_v41",
        "task_type": ctx.task_type,
        "seed": seed,
        "empirical_icc_entity": round(icc_ent, 4),
        "n_multi_anchor_entities": n_multi_ent,
        "empirical_icc_calendar_day": round(icc_day, 4),
        "n_multi_entity_days": n_multi_day,
    }
    return ctx_null, meta


def _make_exts_cfg(name: str, gate_mode: str, deferred: bool, seed: int, n_jobs: int) -> ChronoRSIConfig:
    return ChronoRSIConfig(
        method_name=name,
        gate_mode=gate_mode,
        use_deferred_pool=deferred,
        use_fresh_cohorts=True,
        use_frozen_base_probe=True,
        use_paired_swap_probe=True,
        use_orthogonalize=True,
        match_base_margin=True,
        exact_ts_match=True,
        use_exact_abs_env=True,
        warm_cohort_frac=0.25,
        e_process_type="bounded_betting",
        strict_pregate_filter=True,
        use_residual_profiling=False,
        feedback_mode="scalar",
        adaptive_small_sample=False,
        num_rounds=6,
        candidates_per_round=6,
        alpha=0.15,
        gamma_mdl=0.08,
        final_backbones=(),
        n_jobs=n_jobs,
        seed=seed,
        audit_leakage=True,
        log_test_trajectory=False,
    )


def _make_wft_cfg(name: str, tau_wf: float, seed: int, n_jobs: int) -> ChronoRSIConfig:
    return ChronoRSIConfig(
        method_name=name,
        gate_mode="simple_wf_t",
        wf_t_threshold=tau_wf,
        use_deferred_pool=False,
        use_fresh_cohorts=False,
        use_frozen_base_probe=False,
        use_paired_swap_probe=False,
        use_orthogonalize=False,
        match_base_margin=False,
        exact_ts_match=False,
        strict_pregate_filter=True,
        use_residual_profiling=False,
        feedback_mode="scalar",
        adaptive_small_sample=False,
        num_rounds=6,
        candidates_per_round=6,
        alpha=0.15,
        gamma_mdl=0.08,
        final_backbones=(),
        n_jobs=n_jobs,
        seed=seed,
        audit_leakage=True,
        log_test_trajectory=False,
    )


def run_one_db(tier: str, data_root: str, db: str, task: str, seeds: List[int], n_jobs: int) -> None:
    out_dir = OUT_ROOT / db
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(data_root) / db

    # Check if all 12 files already exist
    needed = [out_dir / f"corrnull_{pref}_s{sd}.json" for sd in seeds for pref in ("exts_match", "exts_def", "wft4", "wft2")]
    if all(p.exists() for p in needed):
        print(f"[SKIP] {db} already complete (12/12).", flush=True)
        return

    t0 = time.time()
    print(f"[START] {tier}/{db}/{task} ...", flush=True)
    ctx = load_relbench_task(
        str(db_path),
        task,
        num_folds=5,
        max_dev_rows=50000,
        duckdb_threads=2,
        duckdb_mem_limit="2GB",
    )
    try:
        for sd in seeds:
            ctx_n, meta = build_correlated_entity_time_null_ctx(ctx, f"{db}/{task}", seed=sd)
            arms = [
                ("exts_match", lambda: (_make_exts_cfg("ExTS-Match-CorrNull", "matched_k1_bonf", False, sd, n_jobs),
                                        BailianLLMClient(model="qwen3.7-plus", temperature=0.4, cache_dir=str(CACHE_ROOT / f"{db}_m_s{sd}")))),
                ("exts_def",   lambda: (_make_exts_cfg("ExTS-Def-CorrNull", "martingale_ebh", True, sd, n_jobs),
                                        BailianLLMClient(model="qwen3.7-plus", temperature=0.4, cache_dir=str(CACHE_ROOT / f"{db}_d_s{sd}")))),
                ("wft4",       lambda: (_make_wft_cfg("WFT4-CorrNull", 4.0, sd, n_jobs),
                                        BailianLLMClient(model="qwen3.7-plus", temperature=0.4, cache_dir=str(CACHE_ROOT / f"{db}_w4_s{sd}")))),
                ("wft2",       lambda: (_make_wft_cfg("WFT2-CorrNull", 2.0, sd, n_jobs),
                                        BailianLLMClient(model="qwen3.7-plus", temperature=0.4, cache_dir=str(CACHE_ROOT / f"{db}_w2_s{sd}")))),
            ]
            for pref, mk in arms:
                p_out = out_dir / f"corrnull_{pref}_s{sd}.json"
                if p_out.exists():
                    continue
                cfg, cli = mk()
                res = ChronoRSIRunner(ctx_n, cfg, llm_client=cli).run(out_dir=None)
                res["corrnull_meta"] = meta
                res["tier"] = tier
                _atomic_write_json(p_out, res)
                print(
                    f"  [{db} s{sd}] {pref:10s}: adm={res.get('num_accepted')} "
                    f"(eval={res.get('num_candidates_evaluated')}, icc_e={meta['empirical_icc_entity']:.2f}, icc_t={meta['empirical_icc_calendar_day']:.2f})",
                    flush=True,
                )
    finally:
        ctx.con_dev.close()
        ctx.con_full.close()
        gc.collect()
    print(f"[DONE] {db} in {time.time() - t0:.1f}s", flush=True)


def aggregate_results() -> None:
    from scipy.stats import binomtest

    arms = ["exts_match", "exts_def", "wft4", "wft2"]
    seeds = [42, 43, 44]
    per_db: List[Dict[str, Any]] = []
    tot_runs = {a: 0 for a in arms}
    tot_hits = {a: 0 for a in arms}
    tot_dbs_hit = {a: 0 for a in arms}
    tot_evals = {a: 0 for a in arms}
    tot_fp = {a: 0 for a in arms}
    icc_e_vals, icc_t_vals = [], []

    for tier, _, db, task in PROSPECTIVE_16_SPECS:
        row: Dict[str, Any] = {"tier": tier, "db": db, "task": task, "arms": {}}
        for a in arms:
            hits, evals, fps = 0, 0, 0
            for sd in seeds:
                p = OUT_ROOT / db / f"corrnull_{a}_s{sd}.json"
                if not p.exists():
                    continue
                j = json.load(open(p))
                acc = int(j.get("num_accepted", 0))
                ev = int(j.get("num_candidates_evaluated", 0))
                tot_runs[a] += 1
                if acc > 0:
                    hits += 1
                    tot_hits[a] += 1
                evals += ev
                fps += acc
                tot_evals[a] += ev
                tot_fp[a] += acc
                if a == "exts_match":
                    m = j.get("corrnull_meta", {})
                    if m.get("n_multi_anchor_entities", 0) >= 2:
                        icc_e_vals.append(m["empirical_icc_entity"])
                    if m.get("n_multi_entity_days", 0) >= 2:
                        icc_t_vals.append(m["empirical_icc_calendar_day"])
            if hits > 0:
                tot_dbs_hit[a] += 1
            row["arms"][a] = {"hits": hits, "runs": 3, "fp": fps, "evals": evals}
        per_db.append(row)

    # Exact Clopper-Pearson & paired McNemar vs wft2 & wft4
    def cp95(k: int, n: int) -> List[float]:
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        return [round(ci.low * 100.0, 1), round(ci.high * 100.0, 1)]

    summary_arms: Dict[str, Any] = {}
    for a in arms:
        n_r = tot_runs[a]
        summary_arms[a] = {
            "run_hits": tot_hits[a],
            "run_total": n_r,
            "run_fwer_pct": round(100.0 * tot_hits[a] / max(n_r, 1), 1),
            "run_cp95": cp95(tot_hits[a], max(n_r, 1)),
            "db_hits": tot_dbs_hit[a],
            "db_total": len(PROSPECTIVE_16_SPECS),
            "db_hit_pct": round(100.0 * tot_dbs_hit[a] / len(PROSPECTIVE_16_SPECS), 1),
            "db_cp95": cp95(tot_dbs_hit[a], len(PROSPECTIVE_16_SPECS)),
            "fp_total": tot_fp[a],
            "eval_total": tot_evals[a],
        }

    mcnemar: Dict[str, Any] = {}
    for a in ("exts_match", "exts_def"):
        for b in ("wft4", "wft2"):
            b_only = sum(1 for r in per_db if r["arms"][b]["hits"] > 0 and r["arms"][a]["hits"] == 0)
            a_only = sum(1 for r in per_db if r["arms"][a]["hits"] > 0 and r["arms"][b]["hits"] == 0)
            n_disc = a_only + b_only
            p2 = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
            mcnemar[f"{a}_vs_{b}"] = {"b_only": b_only, "a_only": a_only, "p_2sided": round(p2, 5)}

    out = {
        "n_dbs": len(PROSPECTIVE_16_SPECS),
        "empirical_icc_entity_med": round(float(np.median(icc_e_vals)), 3) if icc_e_vals else 0.0,
        "empirical_icc_entity_iqr": [round(float(np.percentile(icc_e_vals, 25)), 3), round(float(np.percentile(icc_e_vals, 75)), 3)] if icc_e_vals else [0.0, 0.0],
        "empirical_icc_calendar_day_med": round(float(np.median(icc_t_vals)), 3) if icc_t_vals else 0.0,
        "empirical_icc_calendar_day_iqr": [round(float(np.percentile(icc_t_vals, 25)), 3), round(float(np.percentile(icc_t_vals, 75)), 3)] if icc_t_vals else [0.0, 0.0],
        "arms": summary_arms,
        "mcnemar_db": mcnemar,
        "databases": per_db,
    }
    _atomic_write_json(OUT_ROOT / "summary_v41_correlated_nulls_16db.json", out)
    print("\n=== V41 CORRELATED ENTITY+TIME NULL SUMMARY (16 PROSPECTIVE DBs) ===")
    print(f"Empirical residual ICC: entity med={out['empirical_icc_entity_med']} IQR={out['empirical_icc_entity_iqr']} | calendar-day med={out['empirical_icc_calendar_day_med']} IQR={out['empirical_icc_calendar_day_iqr']}")
    for a, v in summary_arms.items():
        print(f"  {a:12s}: runs={v['run_hits']:2d}/{v['run_total']} ({v['run_fwer_pct']:4.1f}%, CP {v['run_cp95']}) | DBs={v['db_hits']:2d}/16 ({v['db_hit_pct']:4.1f}%, CP {v['db_cp95']}) | FP={v['fp_total']}/{v['eval_total']}")
    print("  McNemar DB:", mcnemar)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate_results()
        return

    seeds = [42, 43, 44]
    for i, (tier, data_root, db, task) in enumerate(PROSPECTIVE_16_SPECS):
        if i % args.num_workers != args.worker_id:
            continue
        run_one_db(tier, data_root, db, task, seeds, args.n_jobs)


if __name__ == "__main__":
    main()
