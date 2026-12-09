#!/usr/bin/env python3
"""KDD 2027 Camera-Ready v10 Unified Experiment Orchestrator on Multi-GPU / Multi-Core Nodes.

Resolves EVERY simulated ICML/KDD peer-review critique with 100% unified protocol & bit-for-bit reproducibility:
  1. H_{r-1}-Orthogonalized (2-stage Ridge + LGBM) + Prognostic Base-Margin-Matched Paired-Swap Probe (v10):
     Neutralizes correlated conditional nulls F = phi(X_base) + eta (linear & nonlinear).
  2. Exact Wang-Ramdas Step-Calibrated Deferred-Pool e-BH (`cal_ebh`, zero empirical boost!) +
     Anytime-Valid Exact-|D_p| Bounded Betting (`chrono_rsi_v10_bet`) +
     Valid Simple Budget-Matched Baseline (`valid_rand_bonf_v10`: exact sign-flip p_rand <= alpha/M_max).
  3. Simplified Scalar Recursive Default (`chrono_rsi_v10`) vs CART Error Profiling (`crsi_cart_v10`),
     Open-Loop No-Feedback (`crsi_nofeedback_v10`), `random_dsl_v10`, and Budget-Matched `dfs_gated_v10`,
     with full 3-seed paired-difference CIs across 6 warehouse tasks!
  4. Unified CatBoost-CPU deterministic baselines (`baselines_v10`: raw, 1hop, dfs2hop, dfs_gated) in the
     EXACT same v10 container so 0-feature CRSI matches Raw bit-for-bit across all 4 backbones!
  5. Hard Conditional-Null Audit (`hard_null_40trials_v10`: 4 hard null families x 40 trials, plain v9 vs v10!)
     and Semi-Synthetic Known Ground-Truth Audit (`semisynth_gt_v10`: True FDP + True Recall + Test AUC!).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from chrono_rsi.data.relbench_loader import load_relbench_task
from chrono_rsi.engine.meta_library import MetaOperatorLibrary
from chrono_rsi.engine.runner import ChronoRSIConfig, ChronoRSIRunner
from chrono_rsi.engine.semisynth import build_semisynthetic_benchmark, run_semisynthetic_gate_eval
from chrono_rsi.llm.client import LLMClient
from scripts.run_chrono_rsi_bench import resolve_dataset_dir


ALL_16_TASKS_BALANCED = [
    "rel-event/user-ignore",        # Rank 0 heavy
    "rel-hm/user-churn",            # Rank 1 heavy
    "rel-hm/item-sales",            # Rank 2 heavy
    "rel-event/user-attendance",    # Rank 3 heavy
    "rel-stack/user-engagement",    # Rank 0 med-heavy
    "rel-stack/user-badge",         # Rank 1 med-heavy
    "rel-stack/post-votes",         # Rank 2 med-heavy
    "rel-trial/study-adverse",      # Rank 3 med-heavy
    "rel-f1/driver-dnf",            # Rank 0 light
    "rel-f1/driver-top3",           # Rank 1 light
    "rel-f1/driver-position",       # Rank 2 light
    "rel-event/user-repeat",        # Rank 3 light
    "rel-trial/study-outcome",      # Rank 0 med
    "rel-trial/site-success",       # Rank 1 med
    "rel-arxiv/paper-citation",     # Rank 2 med
    "rel-arxiv/author-publication", # Rank 3 med
]

DECOY_8_TASKS_BALANCED = [
    "rel-event/user-ignore",        # Rank 0 heavy
    "rel-hm/user-churn",            # Rank 1 heavy
    "rel-stack/user-engagement",    # Rank 2 med
    "rel-stack/user-badge",         # Rank 3 med
    "rel-f1/driver-dnf",            # Rank 0 light
    "rel-f1/driver-top3",           # Rank 1 light
    "rel-event/user-repeat",        # Rank 2 light
    "rel-arxiv/paper-citation",     # Rank 3 med
]

TEXT_ABLATION_7_TASKS_BALANCED = [
    "rel-hm/item-sales",            # Rank 0 heavy
    "rel-trial/study-adverse",      # Rank 1 heavy
    "rel-stack/post-votes",         # Rank 2 med
    "rel-trial/site-success",       # Rank 3 med
    "rel-arxiv/paper-citation",     # Rank 0 med
    "rel-arxiv/author-publication", # Rank 1 med
    "rel-trial/study-outcome",      # Rank 2 light
]

MULTILLM_4_WAREHOUSE_TASKS = [
    "rel-event/user-ignore",        # Rank 0: Social
    "rel-hm/user-churn",            # Rank 1: E-Commerce
    "rel-arxiv/paper-citation",     # Rank 2: Academic
    "rel-stack/user-engagement",    # Rank 3: Q&A
]

FULLSEARCH_6_TASKS = [
    "rel-event/user-ignore",        # Rank 0
    "rel-hm/user-churn",            # Rank 1
    "rel-arxiv/paper-citation",     # Rank 2
    "rel-stack/user-engagement",    # Rank 3
    "rel-hm/item-sales",            # Rank 0
    "rel-trial/study-adverse",      # Rank 1
]


def _build_v10_fdr_gates(gamma_mdl: float) -> List[Tuple[str, str, bool, bool, bool, bool, bool, str, bool, float]]:
    """10 competing gates for All-Null, Mixed, and Drift audits under v10 unified protocol.

    Tuple:
      (method_name, gate_mode, use_fc, use_fp, use_swap, use_orth, match_zb, ep_type, adapt, gamma_mdl)
    """
    return [
        ("caafe_greedy",        "val_greedy", False, False, False, False, False, "self_normalized", False, 0.0),
        ("wf_greedy",           "wf_greedy",  False, False, False, False, False, "self_normalized", False, 0.0),
        ("bh_pvalue",           "bh_pvalue",  False, False, False, False, False, "self_normalized", True,  0.0),
        ("lord_pp",             "lord_pp",    False, False, False, False, False, "self_normalized", True,  0.0),
        ("naive_retrain_fresh", "martingale", True,  False, False, False, False, "bounded_betting", True,  gamma_mdl),
        ("bh_pvalue_fresh",     "bh_pvalue",  True,  True,  True,  True,  True,  "bounded_betting", True,  0.0),
        ("e_lond_v10",          "e_lond",     True,  True,  True,  True,  True,  "bounded_betting", True,  gamma_mdl),
        ("valid_rand_bonf_v10", "rand_bonf",  True,  True,  True,  True,  True,  "bounded_betting", True,  0.0),
        ("chrono_rsi_v10_bet",  "martingale", True,  True,  True,  True,  True,  "bounded_betting", True,  gamma_mdl),
        ("chrono_rsi_v10",      "cal_ebh",    True,  True,  True,  True,  True,  "bounded_betting", True,  gamma_mdl),
    ]


def _build_hard_null_gates(gamma_mdl: float) -> List[Tuple[str, str, bool, bool, bool, bool, bool, float]]:
    """6 focused gates comparing Plain v9 (unorthogonalized random pair) vs v10 (orthogonalized + margin-matched).

    Tuple:
      (method_name, gate_mode, use_fc, use_fp, use_swap, use_orth, match_zb, gamma_mdl)
    """
    return [
        ("plain_v9_cal_ebh",    "cal_ebh",    True, True, True, False, False, gamma_mdl),
        ("plain_v9_bet_ebh",    "martingale", True, True, True, False, False, gamma_mdl),
        ("plain_v9_rand_bonf",  "rand_bonf",  True, True, True, False, False, 0.0),
        ("chrono_rsi_v10",      "cal_ebh",    True, True, True, True,  True,  gamma_mdl),
        ("chrono_rsi_v10_bet",  "martingale", True, True, True, True,  True,  gamma_mdl),
        ("valid_rand_bonf_v10", "rand_bonf",  True, True, True, True,  True,  0.0),
        ("bh_pvalue_fresh",     "bh_pvalue",  True, True, True, True,  True,  0.0),
    ]


def _merge_meta_libraries(meta_libs_dir: Path, merged_path: Path) -> int:
    merged = MetaOperatorLibrary()
    for fp in sorted(meta_libs_dir.glob("*.json")):
        try:
            sub = MetaOperatorLibrary.load(fp)
            for tpl in sub.templates.values():
                merged.add_or_merge(tpl)
        except Exception as exc:
            print(f"[MetaMerge] Warning skipping {fp}: {exc!r}", flush=True)
    merged.save(merged_path)
    return len(merged.templates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data/relbench")
    parser.add_argument("--out-dir", default="./runs/kdd2027_v10")
    parser.add_argument("--cache-dir", default="./llm_cache")
    parser.add_argument(
        "--suites",
        default="baselines_v10,main_v10,meta_lodo_v10,fullsearch_3seed_v10,multillm_v10,text_semantic_v10",
        help="Comma-separated v10 suites",
    )
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--fdr-model", default="qwen3.7-flash")
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--gamma-mdl", type=float, default=0.08)
    parser.add_argument("--max-dev-rows", type=int, default=50000)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reverse-order", action="store_true", help="Iterate tasks & alphas in reverse to meet forward job in the middle")
    parser.add_argument("--task-filter", type=str, default="", help="Optional comma-separated ds/task allowlist for single-GPU sharding")
    parser.add_argument("--alphas", type=str, default="", help="Optional comma-separated Pareto alpha subset, e.g. 0.35,0.25")
    args = parser.parse_args()

    decoy_tasks_run = list(reversed(DECOY_8_TASKS_BALANCED)) if args.reverse_order else list(DECOY_8_TASKS_BALANCED)
    if args.task_filter.strip():
        allow = {x.strip() for x in args.task_filter.split(",") if x.strip()}
        decoy_tasks_run = [t for t in decoy_tasks_run if t in allow]
    if args.alphas.strip():
        pareto_alphas_run = tuple(float(x.strip()) for x in args.alphas.split(",") if x.strip())
    else:
        pareto_alphas_run = (0.35, 0.25, 0.10, 0.05) if args.reverse_order else (0.05, 0.10, 0.25, 0.35)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    suite_set = set(suites)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    out_root = Path(args.out_dir)
    dirs = {
        "baselines": out_root / "baselines_v10",
        "main": out_root / "main_v10",
        "meta_libs": out_root / "meta_libs_v10",
        "meta_lodo": out_root / "meta_lodo_v10",
        "fullsearch": out_root / "fullsearch_3seed_v10",
        "multillm": out_root / "multillm_v10",
        "text_sem": out_root / "text_semantic_v10",
        "all_null": out_root / "all_null_80trials_v10",
        "hard_null": out_root / "hard_null_40trials_v10",
        "semisynth": out_root / "semisynth_gt_v10",
        "mixed_null": out_root / "mixed_pure_null_v10",
        "drift": out_root / "drift_stress_v10",
        "pareto": out_root / "pareto_alpha_sweep_v10",
        "sync": out_root / "_sync",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    meta_merged_path = out_root / "meta_library_merged_v10.json"

    llm_main = LLMClient(model=args.model, cache_dir=args.cache_dir)
    llm_fdr = LLMClient(model=args.fdr_model, cache_dir=args.cache_dir)
    backbones_full = ("lightgbm", "catboost", "xgboost", "mlp")
    backbones_lgb = ("lightgbm",)
    ctx_cache: Dict[str, Any] = {}

    def get_ctx(spec: str):
        if spec not in ctx_cache:
            ds_name, task_name = spec.split("/", 1)
            ds_dir = resolve_dataset_dir(ds_name, args.data_root)
            ctx_cache[spec] = load_relbench_task(
                ds_dir, task_name, num_folds=5, max_dev_rows=args.max_dev_rows, duckdb_threads=args.n_jobs
            )
        return ctx_cache[spec]

    t_global = time.time()

    # =========================================================================
    # SUITE 0: Unified Baselines in EXACT v10 Container (Raw, 1-Hop, DFS-2Hop, DFS-Gated)
    # Ensures bit-for-bit Raw == 0-feature CRSI consistency across ALL 4 backbones including CatBoost CPU!
    # =========================================================================
    if "baselines_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 0: Unified v10 Baselines (Raw, 1-Hop, DFS-2Hop, DFS-Gated) ===", flush=True)
        for t_idx, spec in enumerate(ALL_16_TASKS_BALANCED):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            j_out = dirs["baselines"] / f"{ds_name}__{task_name}"
            j_out.mkdir(parents=True, exist_ok=True)
            try:
                ctx = get_ctx(spec)
                static_specs = [
                    ("raw_entity_v10",  False, False, False),
                    ("simple_1hop_v10", True,  False, False),
                    ("dfs_2hop_v10",    False, True,  False),
                    ("dfs_gated_v10",   False, False, True),
                ]
                for m_name, i1, i2, use_dg in static_specs:
                    if (j_out / f"{m_name}.json").exists():
                        continue
                    cfg = ChronoRSIConfig(
                        method_name=m_name,
                        gate_mode="cal_ebh",
                        use_fresh_cohorts=True,
                        use_frozen_base_probe=True,
                        use_paired_swap_probe=True,
                        use_orthogonalize=True,
                        match_base_margin=True,
                        use_exact_abs_env=True,
                        warm_cohort_frac=0.25,
                        strict_pregate_filter=True,
                        init_with_1hop=i1,
                        init_with_2hop_dfs=i2,
                        use_dfs_gated=use_dg,
                        adaptive_small_sample=True,
                        num_rounds=6,
                        candidates_per_round=6,
                        alpha=args.alpha,
                        gamma_mdl=args.gamma_mdl,
                        final_backbones=backbones_full,
                        use_gpu=args.use_gpu,
                        n_jobs=args.n_jobs,
                        seed=args.seed,
                        audit_leakage=use_dg,
                        log_test_trajectory=use_dg,
                    )
                    print(f"[Rank {rank}] BaselineV10 {m_name} on {spec}", flush=True)
                    ChronoRSIRunner(ctx, cfg, llm_client=None).run(out_dir=j_out)
            except Exception as exc:
                print(f"[Rank {rank}] BaselineV10 ERROR on {spec}: {exc!r}", flush=True)
                (j_out / "error_baselines_v10.txt").write_text(repr(exc), encoding="utf-8")

    # =========================================================================
    # SUITE 1: Main 16-Task Benchmark + Full Component Ablations (16 tasks x 7 = 112 runs)
    # =========================================================================
    if "main_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 1: CHRONO-RSI v10 Main + Ablations (16 tasks x 7) ===", flush=True)
        for t_idx, spec in enumerate(ALL_16_TASKS_BALANCED):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            j_out = dirs["main"] / f"{ds_name}__{task_name}"
            j_out.mkdir(parents=True, exist_ok=True)
            try:
                ctx = get_ctx(spec)
                # (name, gate_mode, fb_mode, use_rand, g_mdl, save_meta)
                methods_7 = [
                    ("chrono_rsi_v10",      "cal_ebh",    "scalar",      False, args.gamma_mdl, True),
                    ("crsi_cart_v10",       "cal_ebh",    "cart_slices", False, args.gamma_mdl, False),
                    ("crsi_nofeedback_v10", "cal_ebh",    "none",        False, args.gamma_mdl, False),
                    ("crsi_nomdl_v10",      "cal_ebh",    "scalar",      False, 0.0,            False),
                    ("chrono_rsi_v10_bet",  "martingale", "scalar",      False, args.gamma_mdl, False),
                    ("valid_rand_bonf_v10", "rand_bonf",  "scalar",      False, 0.0,            False),
                    ("random_dsl_v10",      "cal_ebh",    "scalar",      True,  args.gamma_mdl, False),
                ]
                for m_name, g_mode, fb_mode, use_rand, g_mdl, save_meta in methods_7:
                    if (j_out / f"{m_name}.json").exists():
                        continue
                    cfg = ChronoRSIConfig(
                        method_name=m_name,
                        gate_mode=g_mode,
                        use_fresh_cohorts=True,
                        use_frozen_base_probe=True,
                        use_paired_swap_probe=True,
                        use_orthogonalize=True,
                        match_base_margin=True,
                        use_exact_abs_env=True,
                        warm_cohort_frac=0.25,
                        e_process_type="bounded_betting",
                        strict_pregate_filter=True,
                        use_residual_profiling=(fb_mode == "cart_slices"),
                        feedback_mode=fb_mode,
                        use_random_dsl=use_rand,
                        enable_text_stats=False,
                        enable_text_semantic=False,
                        adaptive_small_sample=True,
                        ebh_boost=1.0,
                        num_rounds=6,
                        candidates_per_round=6,
                        alpha=args.alpha,
                        gamma_mdl=g_mdl,
                        llm_model=args.model,
                        final_backbones=backbones_full,
                        use_gpu=args.use_gpu,
                        n_jobs=args.n_jobs,
                        seed=args.seed,
                        audit_leakage=True,
                        log_test_trajectory=True,
                        save_meta_library_path=str(dirs["meta_libs"] / f"{ds_name}__{task_name}.json") if save_meta else None,
                    )
                    print(f"[Rank {rank}] MainV10 {m_name} on {spec}", flush=True)
                    ChronoRSIRunner(ctx, cfg, llm_client=None if use_rand else llm_main).run(out_dir=j_out)
            except Exception as exc:
                print(f"[Rank {rank}] MainV10 ERROR on {spec}: {exc!r}", flush=True)
                (j_out / "error_main_v10.txt").write_text(repr(exc), encoding="utf-8")

        (dirs["sync"] / f"main_v10_rank{rank}.done").write_text("done", encoding="utf-8")
        if "meta_lodo_v10" in suite_set or "fullsearch_3seed_v10" in suite_set:
            if rank == 0:
                while not all((dirs["sync"] / f"main_v10_rank{r}.done").exists() for r in range(world_size)):
                    time.sleep(3)
                n_tpl = _merge_meta_libraries(dirs["meta_libs"], meta_merged_path)
                print(f"[Rank 0] Merged {n_tpl} distilled v10 templates -> {meta_merged_path}", flush=True)
                (dirs["sync"] / "meta_merged_v10.done").write_text(str(n_tpl), encoding="utf-8")
            else:
                while not (dirs["sync"] / "meta_merged_v10.done").exists():
                    time.sleep(3)

    # =========================================================================
    # SUITE 2: 3-Way Aligned LODO Meta Transfer (16 tasks x 3 = 48 runs, v10)
    # =========================================================================
    if "meta_lodo_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 2: 3-Way Aligned LODO Meta Transfer (v10) ===", flush=True)
        meta_variants = [
            ("fixed_heuristic_meta_v10", "fixed_heuristic"),
            ("freq_reuse_meta_v10",      "freq_reuse"),
            ("chrono_rsi_v10_meta",      "anti_unified"),
        ]
        for t_idx, spec in enumerate(ALL_16_TASKS_BALANCED):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            j_out = dirs["meta_lodo"] / f"{ds_name}__{task_name}"
            j_out.mkdir(parents=True, exist_ok=True)
            try:
                ctx = get_ctx(spec)
                for m_name, mmode in meta_variants:
                    if (j_out / f"{m_name}.json").exists():
                        continue
                    cfg = ChronoRSIConfig(
                        method_name=m_name,
                        gate_mode="cal_ebh",
                        use_fresh_cohorts=True,
                        use_frozen_base_probe=True,
                        use_paired_swap_probe=True,
                        use_orthogonalize=True,
                        match_base_margin=True,
                        use_exact_abs_env=True,
                        warm_cohort_frac=0.25,
                        strict_pregate_filter=True,
                        use_residual_profiling=False,
                        feedback_mode="scalar",
                        use_meta_library=True,
                        meta_mode=mmode,
                        budget_match_meta=True,
                        meta_library_path=str(meta_merged_path),
                        adaptive_small_sample=True,
                        num_rounds=6,
                        candidates_per_round=6,
                        alpha=args.alpha,
                        gamma_mdl=args.gamma_mdl,
                        llm_model=args.model,
                        final_backbones=backbones_full,
                        use_gpu=args.use_gpu,
                        n_jobs=args.n_jobs,
                        seed=args.seed,
                        audit_leakage=True,
                        log_test_trajectory=True,
                        log_3seed_meta_r0=True,
                    )
                    print(f"[Rank {rank}] MetaLODO-v10 {m_name} on {spec}", flush=True)
                    ChronoRSIRunner(ctx, cfg, llm_client=llm_main).run(out_dir=j_out)
            except Exception as exc:
                print(f"[Rank {rank}] MetaLODO-v10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 3: Full End-to-End 3-Seed Paired-Difference CI Ablation Suite (6 tasks x 3 seeds x 7 variants)
    # Directly tests: Scalar vs CART vs No-Feedback vs Random-DSL vs DFS-Gated & Freq-Reuse vs Fixed-Heuristic!
    # =========================================================================
    if "fullsearch_3seed_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 3: 3-Seed Paired-Diff CI Suite (6 tasks x 3 seeds x 7) ===", flush=True)
        for t_idx, spec in enumerate(FULLSEARCH_6_TASKS):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            tkey = f"{ds_name}__{task_name}"
            try:
                ctx = get_ctx(spec)
                # (name, fb_mode, use_rand, use_dg, use_meta, mmode)
                variants_7 = [
                    ("chrono_rsi_v10",           "scalar",      False, False, False, None),
                    ("crsi_cart_v10",            "cart_slices", False, False, False, None),
                    ("crsi_nofeedback_v10",      "none",        False, False, False, None),
                    ("random_dsl_v10",           "scalar",      True,  False, False, None),
                    ("dfs_gated_v10",            "scalar",      False, True,  False, None),
                    ("freq_reuse_meta_v10",      "scalar",      False, False, True,  "freq_reuse"),
                    ("fixed_heuristic_meta_v10", "scalar",      False, False, True,  "fixed_heuristic"),
                ]
                for sd in (42, 43, 44):
                    j_out = dirs["fullsearch"] / f"{tkey}__seed{sd}"
                    j_out.mkdir(parents=True, exist_ok=True)
                    for m_name, fb_mode, use_rand, use_dg, use_meta, mmode in variants_7:
                        if (j_out / f"{m_name}.json").exists():
                            continue
                        if sd == 42:
                            src_dir = dirs["baselines"] if use_dg else (dirs["meta_lodo"] if use_meta else dirs["main"])
                            src_p = src_dir / tkey / f"{m_name}.json"
                            if src_p.exists():
                                (j_out / f"{m_name}.json").write_text(src_p.read_text(encoding="utf-8"), encoding="utf-8")
                                continue
                        cfg = ChronoRSIConfig(
                            method_name=m_name,
                            gate_mode="cal_ebh",
                            use_fresh_cohorts=True,
                            use_frozen_base_probe=True,
                            use_paired_swap_probe=True,
                            use_orthogonalize=True,
                            match_base_margin=True,
                            use_exact_abs_env=True,
                            warm_cohort_frac=0.25,
                            strict_pregate_filter=True,
                            use_residual_profiling=(fb_mode == "cart_slices"),
                            feedback_mode=fb_mode,
                            use_random_dsl=use_rand,
                            use_dfs_gated=use_dg,
                            use_meta_library=use_meta,
                            meta_mode=mmode or "anti_unified",
                            budget_match_meta=True,
                            meta_library_path=str(meta_merged_path) if use_meta else None,
                            adaptive_small_sample=True,
                            num_rounds=6,
                            candidates_per_round=6,
                            alpha=args.alpha,
                            gamma_mdl=args.gamma_mdl,
                            llm_model=args.model,
                            final_backbones=backbones_lgb,
                            use_gpu=args.use_gpu,
                            n_jobs=args.n_jobs,
                            seed=sd,
                            audit_leakage=True,
                            log_test_trajectory=True,
                            log_3seed_meta_r0=use_meta,
                        )
                        print(f"[Rank {rank}] FullSearchV10(s={sd}) {m_name} on {spec}", flush=True)
                        ChronoRSIRunner(ctx, cfg, llm_client=None if (use_rand or use_dg) else llm_main).run(out_dir=j_out)
            except Exception as exc:
                print(f"[Rank {rank}] FullSearchV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 4: Unified v10 Multi-LLM Generality (5 LLMs x 4 Warehouse Tasks = 20 runs)
    # =========================================================================
    if "multillm_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 4: Unified v10 Multi-LLM Generality ===", flush=True)
        llm_models = [
            ("qwen3_7_flash",   "qwen3.7-flash"),
            ("qwen3_7_plus",    "qwen3.7-plus"),
            ("qwen3_8_max",     "qwen3.8-max"),
            ("deepseek_v4_pro", "deepseek-v4-pro"),
            ("glm_5_4",         "glm-5.4"),
        ]
        for t_idx, spec in enumerate(MULTILLM_4_WAREHOUSE_TASKS):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            j_out = dirs["multillm"] / f"{ds_name}__{task_name}"
            j_out.mkdir(parents=True, exist_ok=True)
            try:
                ctx = get_ctx(spec)
                for tag, model_id in llm_models:
                    m_name = f"chrono_rsi_v10__{tag}"
                    if (j_out / f"{m_name}.json").exists():
                        continue
                    if model_id == args.model and (dirs["main"] / f"{ds_name}__{task_name}" / "chrono_rsi_v10.json").exists():
                        src = dirs["main"] / f"{ds_name}__{task_name}" / "chrono_rsi_v10.json"
                        (j_out / f"{m_name}.json").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                        continue
                    llm_cur = LLMClient(model=model_id, cache_dir=args.cache_dir)
                    cfg = ChronoRSIConfig(
                        method_name=m_name,
                        gate_mode="cal_ebh",
                        use_fresh_cohorts=True,
                        use_frozen_base_probe=True,
                        use_paired_swap_probe=True,
                        use_orthogonalize=True,
                        match_base_margin=True,
                        use_exact_abs_env=True,
                        warm_cohort_frac=0.25,
                        strict_pregate_filter=True,
                        use_residual_profiling=False,
                        feedback_mode="scalar",
                        adaptive_small_sample=True,
                        num_rounds=6,
                        candidates_per_round=6,
                        alpha=args.alpha,
                        gamma_mdl=args.gamma_mdl,
                        llm_model=model_id,
                        final_backbones=backbones_lgb,
                        use_gpu=args.use_gpu,
                        n_jobs=args.n_jobs,
                        seed=args.seed,
                        audit_leakage=True,
                        log_test_trajectory=True,
                    )
                    print(f"[Rank {rank}] MultiLLM-v10 {model_id} on {spec}", flush=True)
                    ChronoRSIRunner(ctx, cfg, llm_client=llm_cur).run(out_dir=j_out)
            except Exception as exc:
                print(f"[Rank {rank}] MultiLLM-v10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 5: Pre-Registered Calendar-Checkpoint TextSemantic (7 tasks, v10)
    # =========================================================================
    if "text_semantic_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 5: Calendar-Checkpoint PIT TextSemantic (v10) ===", flush=True)
        for t_idx, spec in enumerate(TEXT_ABLATION_7_TASKS_BALANCED):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            j_out = dirs["text_sem"] / f"{ds_name}__{task_name}"
            j_out.mkdir(parents=True, exist_ok=True)
            m_name = "chrono_rsi_v10_text_semantic"
            if (j_out / f"{m_name}.json").exists():
                continue
            try:
                ctx = get_ctx(spec)
                cfg = ChronoRSIConfig(
                    method_name=m_name,
                    gate_mode="cal_ebh",
                    use_fresh_cohorts=True,
                    use_frozen_base_probe=True,
                    use_paired_swap_probe=True,
                    use_orthogonalize=True,
                    match_base_margin=True,
                    use_exact_abs_env=True,
                    warm_cohort_frac=0.25,
                    strict_pregate_filter=True,
                    use_residual_profiling=False,
                    feedback_mode="scalar",
                    enable_text_stats=False,
                    enable_text_semantic=True,
                    adaptive_small_sample=True,
                    num_rounds=6,
                    candidates_per_round=6,
                    alpha=args.alpha,
                    gamma_mdl=args.gamma_mdl,
                    llm_model=args.model,
                    final_backbones=backbones_full,
                    use_gpu=args.use_gpu,
                    n_jobs=args.n_jobs,
                    seed=args.seed,
                    audit_leakage=True,
                    log_test_trajectory=True,
                )
                print(f"[Rank {rank}] TextSemV10 on {spec}", flush=True)
                ChronoRSIRunner(ctx, cfg, llm_client=llm_main).run(out_dir=j_out)
            except Exception as exc:
                print(f"[Rank {rank}] TextSemV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 6: 80-Trial Pure All-Null Audit (8 tasks x 10 seeds x 10 gates = 800 runs)
    # =========================================================================
    if "all_null_80trials_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 6: 80-Trial All-Null Audit (10 gates, v10) ===", flush=True)
        gate_specs = _build_v10_fdr_gates(args.gamma_mdl)
        for t_idx, spec in enumerate(DECOY_8_TASKS_BALANCED):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            try:
                ctx = get_ctx(spec)
                for s in range(42, 52):
                    j_out = dirs["all_null"] / f"{ds_name}__{task_name}__seed{s}"
                    j_out.mkdir(parents=True, exist_ok=True)
                    for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, ep_type, adapt, g_mdl in gate_specs:
                        if (j_out / f"{m_name}.json").exists():
                            continue
                        cfg = ChronoRSIConfig(
                            method_name=m_name,
                            gate_mode=g_mode,
                            use_fresh_cohorts=use_fc,
                            use_frozen_base_probe=use_fp,
                            use_paired_swap_probe=use_swp,
                            use_orthogonalize=use_orth,
                            match_base_margin=m_zb,
                            use_exact_abs_env=True,
                            warm_cohort_frac=0.25,
                            e_process_type=ep_type,
                            strict_pregate_filter=use_fc,
                            all_null_mode=True,
                            all_null_decoy_type="pure_noise",
                            adaptive_small_sample=adapt,
                            num_rounds=6,
                            candidates_per_round=6,
                            alpha=args.alpha,
                            gamma_mdl=g_mdl,
                            final_backbones=(),
                            use_gpu=args.use_gpu,
                            n_jobs=args.n_jobs,
                            seed=s,
                            audit_leakage=False,
                            log_test_trajectory=False,
                        )
                        ChronoRSIRunner(ctx, cfg, llm_client=None).run(out_dir=j_out)
                print(f"[Rank {rank}] Completed All-Null 80-trial on {spec}", flush=True)
            except Exception as exc:
                print(f"[Rank {rank}] AllNullV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 7: Hard Conditional-Null Stress Suite (40 trials x 4 hard families x 7 gates = 1,120 runs)
    # Directly tests Reviewer's F = Z + eta counterexample, nonlinear phi(Z) + eta,
    # real relational shared-neighbor hub nulls, and 25x time-varying heteroscedastic nulls!
    # =========================================================================
    if "hard_null_40trials_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 7: Hard Conditional-Null Suite (4 families x 40 trials) ===", flush=True)
        hn_gates = _build_hard_null_gates(args.gamma_mdl)
        hard_families = ("corr_linear", "corr_nonlinear", "shared_neighbor", "heteroscedastic")
        for t_idx, spec in enumerate(decoy_tasks_run):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            try:
                ctx = get_ctx(spec)
                for htype in (reversed(hard_families) if args.reverse_order else hard_families):
                    for s in (42, 43, 44, 45, 46):
                        j_out = dirs["hard_null"] / htype / f"{ds_name}__{task_name}__seed{s}"
                        j_out.mkdir(parents=True, exist_ok=True)
                        for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, g_mdl in hn_gates:
                            if (j_out / f"{m_name}.json").exists():
                                continue
                            cfg = ChronoRSIConfig(
                                method_name=m_name,
                                gate_mode=g_mode,
                                use_fresh_cohorts=use_fc,
                                use_frozen_base_probe=use_fp,
                                use_paired_swap_probe=use_swp,
                                use_orthogonalize=use_orth,
                                match_base_margin=m_zb,
                                use_exact_abs_env=True,
                                warm_cohort_frac=0.25,
                                e_process_type="bounded_betting",
                                strict_pregate_filter=use_fc,
                                all_null_mode=True,
                                all_null_decoy_type=htype,
                                adaptive_small_sample=True,
                                num_rounds=6,
                                candidates_per_round=6,
                                alpha=args.alpha,
                                gamma_mdl=g_mdl,
                                final_backbones=(),
                                use_gpu=args.use_gpu,
                                n_jobs=args.n_jobs,
                                seed=s,
                                audit_leakage=False,
                                log_test_trajectory=False,
                            )
                            ChronoRSIRunner(ctx, cfg, llm_client=None).run(out_dir=j_out)
                print(f"[Rank {rank}] Completed Hard-Null 4 families on {spec}", flush=True)
            except Exception as exc:
                print(f"[Rank {rank}] HardNullV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 8: Semi-Synthetic Known Ground-Truth Benchmark (8 tasks x 3 seeds x 9 gates = 216 runs)
    # Directly measures True Empirical FDP, True Discovery Recall, and Held-Out Test AUC!
    # =========================================================================
    if "semisynth_gt_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 8: Semi-Synthetic Ground-Truth Audit (True FDP + Recall) ===", flush=True)
        ss_gates = [
            ("caafe_greedy",        "val_greedy", False, False, False, False, False, 0.0),
            ("wf_greedy",           "wf_greedy",  False, False, False, False, False, 0.0),
            ("lord_pp",             "lord_pp",    False, False, False, False, False, 0.0),
            ("plain_v9_cal_ebh",    "cal_ebh",    True,  True,  True,  False, False, args.gamma_mdl),
            ("bh_pvalue_fresh",     "bh_pvalue",  True,  True,  True,  True,  True,  0.0),
            ("e_lond_v10",          "e_lond",     True,  True,  True,  True,  True,  args.gamma_mdl),
            ("valid_rand_bonf_v10", "rand_bonf",  True,  True,  True,  True,  True,  0.0),
            ("chrono_rsi_v10_bet",  "martingale", True,  True,  True,  True,  True,  args.gamma_mdl),
            ("chrono_rsi_v10",      "cal_ebh",    True,  True,  True,  True,  True,  args.gamma_mdl),
        ]
        for t_idx, spec in enumerate(decoy_tasks_run):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            try:
                ctx = get_ctx(spec)
                for s in (42, 43, 44):
                    j_out = dirs["semisynth"] / f"{ds_name}__{task_name}__seed{s}"
                    j_out.mkdir(parents=True, exist_ok=True)
                    if all((j_out / f"{g[0]}.json").exists() for g in ss_gates):
                        continue
                    syn_ctx, round_batches, meta = build_semisynthetic_benchmark(
                        ctx, seed=s, k_true=6, n_rounds=6, cands_per_round=6
                    )
                    for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, g_mdl in ss_gates:
                        if (j_out / f"{m_name}.json").exists():
                            continue
                        cfg = ChronoRSIConfig(
                            method_name=m_name,
                            gate_mode=g_mode,
                            use_fresh_cohorts=use_fc,
                            use_frozen_base_probe=use_fp,
                            use_paired_swap_probe=use_swp,
                            use_orthogonalize=use_orth,
                            match_base_margin=m_zb,
                            use_exact_abs_env=True,
                            warm_cohort_frac=0.25,
                            e_process_type="bounded_betting",
                            strict_pregate_filter=use_fc,
                            alpha=args.alpha,
                            gamma_mdl=g_mdl,
                            n_jobs=args.n_jobs,
                            seed=s,
                        )
                        run_semisynthetic_gate_eval(syn_ctx, round_batches, meta, cfg, out_dir=j_out)
                print(f"[Rank {rank}] Completed Semi-Synthetic GT (3 seeds x 9 gates) on {spec}", flush=True)
            except Exception as exc:
                print(f"[Rank {rank}] SemiSynthV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 9: Mixed Real-LLM + Pure-Null iFDP Audit (8 tasks x 3 seeds x 10 gates = 240 runs)
    # =========================================================================
    if "mixed_pure_null_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 9: Mixed Real-LLM + Pure-Null iFDP (v10) ===", flush=True)
        gate_specs = _build_v10_fdr_gates(args.gamma_mdl)
        for t_idx, spec in enumerate(decoy_tasks_run):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            try:
                ctx = get_ctx(spec)
                for s in (42, 43, 44):
                    j_out = dirs["mixed_null"] / f"{ds_name}__{task_name}__seed{s}"
                    j_out.mkdir(parents=True, exist_ok=True)
                    for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, ep_type, adapt, g_mdl in gate_specs:
                        if (j_out / f"{m_name}.json").exists():
                            continue
                        cfg = ChronoRSIConfig(
                            method_name=m_name,
                            gate_mode=g_mode,
                            use_fresh_cohorts=use_fc,
                            use_frozen_base_probe=use_fp,
                            use_paired_swap_probe=use_swp,
                            use_orthogonalize=use_orth,
                            match_base_margin=m_zb,
                            use_exact_abs_env=True,
                            warm_cohort_frac=0.25,
                            e_process_type=ep_type,
                            strict_pregate_filter=use_fc,
                            use_residual_profiling=False,
                            feedback_mode="scalar",
                            adaptive_small_sample=adapt,
                            num_rounds=6,
                            candidates_per_round=5,
                            alpha=args.alpha,
                            gamma_mdl=g_mdl,
                            llm_model=args.fdr_model,
                            final_backbones=backbones_lgb,
                            use_gpu=args.use_gpu,
                            n_jobs=args.n_jobs,
                            seed=s,
                            audit_leakage=True,
                            inject_decoys_per_round=5,
                            decoy_type="pure_noise",
                            log_test_trajectory=False,
                        )
                        ChronoRSIRunner(ctx, cfg, llm_client=llm_fdr).run(out_dir=j_out)
                print(f"[Rank {rank}] Completed Mixed-Null (3 seeds x 10 gates) on {spec}", flush=True)
            except Exception as exc:
                print(f"[Rank {rank}] MixedNullV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 10: Post-Validation Drift Stress (8 tasks x 2 drifts x 10 gates = 160 runs)
    # =========================================================================
    if "drift_stress_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 10: Post-Validation Drift Stress (v10) ===", flush=True)
        gate_specs = _build_v10_fdr_gates(args.gamma_mdl)
        for t_idx, spec in enumerate(decoy_tasks_run):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            try:
                ctx = get_ctx(spec)
                for dtype in ("val_overfit", "regime_spurious"):
                    j_out = dirs["drift"] / f"{ds_name}__{task_name}__{dtype}"
                    j_out.mkdir(parents=True, exist_ok=True)
                    for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, ep_type, adapt, g_mdl in gate_specs:
                        if (j_out / f"{m_name}.json").exists():
                            continue
                        cfg = ChronoRSIConfig(
                            method_name=m_name,
                            gate_mode=g_mode,
                            use_fresh_cohorts=use_fc,
                            use_frozen_base_probe=use_fp,
                            use_paired_swap_probe=use_swp,
                            use_orthogonalize=use_orth,
                            match_base_margin=m_zb,
                            use_exact_abs_env=True,
                            warm_cohort_frac=0.25,
                            e_process_type=ep_type,
                            strict_pregate_filter=use_fc,
                            use_residual_profiling=False,
                            feedback_mode="scalar",
                            adaptive_small_sample=adapt,
                            num_rounds=6,
                            candidates_per_round=5,
                            alpha=args.alpha,
                            gamma_mdl=g_mdl,
                            llm_model=args.fdr_model,
                            final_backbones=backbones_lgb,
                            use_gpu=args.use_gpu,
                            n_jobs=args.n_jobs,
                            seed=args.seed,
                            audit_leakage=True,
                            inject_decoys_per_round=3,
                            decoy_type=dtype,
                            log_test_trajectory=False,
                        )
                        ChronoRSIRunner(ctx, cfg, llm_client=llm_fdr).run(out_dir=j_out)
                print(f"[Rank {rank}] Completed Drift Stress on {spec}", flush=True)
            except Exception as exc:
                print(f"[Rank {rank}] DriftV10 ERROR on {spec}: {exc!r}", flush=True)

    # =========================================================================
    # SUITE 11: Safety-Performance Pareto Sweep across alpha in {0.05, 0.10, 0.25, 0.35}
    # Includes Valid-Rand-Bonf right alongside CHRONO-RSI, Online e-LOND, Batch BH-Paired, and LORD++!
    # =========================================================================
    if "pareto_alpha_sweep_v10" in suite_set:
        print(f"[Rank {rank}/{world_size}] === SUITE 11: Safety-Performance Pareto Sweep (v10) ===", flush=True)
        pareto_gates = [
            ("lord_pp",             "lord_pp",    False, False, False, False, False, "self_normalized", True, 0.0),
            ("bh_pvalue_fresh",     "bh_pvalue",  True,  True,  True,  True,  True,  "bounded_betting", True, 0.0),
            ("valid_rand_bonf_v10", "rand_bonf",  True,  True,  True,  True,  True,  "bounded_betting", True, 0.0),
            ("e_lond_v10",          "e_lond",     True,  True,  True,  True,  True,  "bounded_betting", True, args.gamma_mdl),
            ("chrono_rsi_v10",      "cal_ebh",    True,  True,  True,  True,  True,  "bounded_betting", True, args.gamma_mdl),
        ]
        for t_idx, spec in enumerate(decoy_tasks_run):
            if t_idx % world_size != rank:
                continue
            ds_name, task_name = spec.split("/", 1)
            try:
                ctx = get_ctx(spec)
                for a_val in pareto_alphas_run:
                    a_tag = f"a{int(round(a_val * 100)):02d}"
                    for s in (42, 43, 44, 45, 46):
                        j_an = dirs["pareto"] / f"all_null__{a_tag}" / f"{ds_name}__{task_name}__seed{s}"
                        j_an.mkdir(parents=True, exist_ok=True)
                        for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, ep_type, adapt, g_mdl in pareto_gates:
                            if (j_an / f"{m_name}.json").exists():
                                continue
                            cfg = ChronoRSIConfig(
                                method_name=m_name,
                                gate_mode=g_mode,
                                use_fresh_cohorts=use_fc,
                                use_frozen_base_probe=use_fp,
                                use_paired_swap_probe=use_swp,
                                use_orthogonalize=use_orth,
                                match_base_margin=m_zb,
                                use_exact_abs_env=True,
                                warm_cohort_frac=0.25,
                                e_process_type=ep_type,
                                strict_pregate_filter=use_fc,
                                all_null_mode=True,
                                all_null_decoy_type="pure_noise",
                                adaptive_small_sample=adapt,
                                num_rounds=6,
                                candidates_per_round=6,
                                alpha=a_val,
                                gamma_mdl=g_mdl,
                                final_backbones=(),
                                use_gpu=args.use_gpu,
                                n_jobs=args.n_jobs,
                                seed=s,
                                audit_leakage=False,
                                log_test_trajectory=False,
                            )
                            ChronoRSIRunner(ctx, cfg, llm_client=None).run(out_dir=j_an)
                    for s in (42, 43, 44):
                        j_mx = dirs["pareto"] / f"mixed__{a_tag}" / f"{ds_name}__{task_name}__seed{s}"
                        j_mx.mkdir(parents=True, exist_ok=True)
                        for m_name, g_mode, use_fc, use_fp, use_swp, use_orth, m_zb, ep_type, adapt, g_mdl in pareto_gates:
                            if (j_mx / f"{m_name}.json").exists():
                                continue
                            cfg = ChronoRSIConfig(
                                method_name=m_name,
                                gate_mode=g_mode,
                                use_fresh_cohorts=use_fc,
                                use_frozen_base_probe=use_fp,
                                use_paired_swap_probe=use_swp,
                                use_orthogonalize=use_orth,
                                match_base_margin=m_zb,
                                use_exact_abs_env=True,
                                warm_cohort_frac=0.25,
                                e_process_type=ep_type,
                                strict_pregate_filter=use_fc,
                                use_residual_profiling=False,
                                feedback_mode="scalar",
                                adaptive_small_sample=adapt,
                                num_rounds=6,
                                candidates_per_round=5,
                                alpha=a_val,
                                gamma_mdl=g_mdl,
                                llm_model=args.fdr_model,
                                final_backbones=backbones_lgb,
                                use_gpu=args.use_gpu,
                                n_jobs=args.n_jobs,
                                seed=s,
                                audit_leakage=True,
                                inject_decoys_per_round=5,
                                decoy_type="pure_noise",
                                log_test_trajectory=False,
                            )
                            ChronoRSIRunner(ctx, cfg, llm_client=llm_fdr).run(out_dir=j_mx)
                print(f"[Rank {rank}] Completed Pareto sweep (4 alphas x 5 gates) on {spec}", flush=True)
            except Exception as exc:
                print(f"[Rank {rank}] ParetoV10 ERROR on {spec}: {exc!r}", flush=True)

    print(
        f"[Rank {rank}/{world_size}] ALL V10 SUITES ({suites}) COMPLETED in {time.time() - t_global:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
