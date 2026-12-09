#!/usr/bin/env python3
"""Main CHRONO-RSI benchmark runner (works locally and distributed across multi-GPU nodes)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chrono_rsi.data.relbench_loader import load_relbench_task
from chrono_rsi.engine.runner import ChronoRSIConfig, ChronoRSIRunner
from chrono_rsi.llm.client import LLMClient


def resolve_dataset_dir(dataset_name: str, data_root: Optional[str]) -> Path:
    if data_root:
        p = Path(data_root) / dataset_name
        if (p / "manifest.yaml").exists():
            return p
    # Check local data directory
    local_default = Path("./data/relbench") / dataset_name
    if (jindo / "manifest.yaml").exists():
        return jindo
    # Fallback to local HF cache
    for repo in ("datasets--stanford-star--relbench-v1", "datasets--stanford-star--relbench-v2-extra"):
        hits = glob.glob(
            os.path.expanduser(f"~/.cache/huggingface/hub/{repo}/snapshots/*/{dataset_name}")
        )
        for h in hits:
            if (Path(h) / "manifest.yaml").exists():
                return Path(h)
    raise FileNotFoundError(f"Could not locate dataset '{dataset_name}' under {data_root} or local HuggingFace cache.")


def build_method_configs(
    methods: List[str],
    args: argparse.Namespace,
    out_task_dir: Path,
    meta_lib_in: Optional[str],
    meta_lib_out: Optional[str],
) -> List[ChronoRSIConfig]:
    backbones = tuple(args.final_backbones.split(","))
    cfgs: List[ChronoRSIConfig] = []
    for m in methods:
        if m == "raw_entity":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="raw_entity",
                    num_rounds=0,
                    init_with_1hop=False,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                )
            )
        elif m == "simple_1hop":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="simple_1hop",
                    num_rounds=0,
                    init_with_1hop=True,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                )
            )
        elif m == "caafe_greedy":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="caafe_greedy",
                    gate_mode="val_greedy",
                    use_residual_profiling=False,
                    use_meta_library=False,
                    init_with_1hop=args.init_with_1hop,
                    num_rounds=args.num_rounds,
                    candidates_per_round=args.candidates_per_round,
                    alpha=args.alpha,
                    gamma_mdl=0.0,
                    llm_model=args.model,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                    inject_decoys_per_round=args.inject_decoys,
                    decoy_type=args.decoy_type,
                )
            )
        elif m == "wf_greedy":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="wf_greedy",
                    gate_mode="wf_greedy",
                    use_residual_profiling=True,
                    use_meta_library=False,
                    init_with_1hop=args.init_with_1hop,
                    num_rounds=args.num_rounds,
                    candidates_per_round=args.candidates_per_round,
                    alpha=args.alpha,
                    gamma_mdl=0.0,
                    llm_model=args.model,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                    inject_decoys_per_round=args.inject_decoys,
                    decoy_type=args.decoy_type,
                )
            )
        elif m == "chrono_rsi_scalar":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="chrono_rsi_scalar",
                    gate_mode="martingale",
                    use_residual_profiling=False,
                    use_meta_library=False,
                    init_with_1hop=args.init_with_1hop,
                    num_rounds=args.num_rounds,
                    candidates_per_round=args.candidates_per_round,
                    alpha=args.alpha,
                    gamma_mdl=args.gamma_mdl,
                    min_fold_pos_ratio=args.min_fold_pos_ratio,
                    llm_model=args.model,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                    inject_decoys_per_round=args.inject_decoys,
                    decoy_type=args.decoy_type,
                )
            )
        elif m == "chrono_rsi_no_mdl":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="chrono_rsi_no_mdl",
                    gate_mode="no_mdl",
                    use_residual_profiling=True,
                    use_meta_library=False,
                    init_with_1hop=args.init_with_1hop,
                    num_rounds=args.num_rounds,
                    candidates_per_round=args.candidates_per_round,
                    alpha=args.alpha,
                    gamma_mdl=0.0,
                    min_fold_pos_ratio=args.min_fold_pos_ratio,
                    llm_model=args.model,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                    inject_decoys_per_round=args.inject_decoys,
                    decoy_type=args.decoy_type,
                )
            )
        elif m == "chrono_rsi_cold":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="chrono_rsi_cold",
                    gate_mode="martingale",
                    use_residual_profiling=True,
                    use_meta_library=False,
                    save_meta_library_path=meta_lib_out,
                    init_with_1hop=args.init_with_1hop,
                    num_rounds=args.num_rounds,
                    candidates_per_round=args.candidates_per_round,
                    alpha=args.alpha,
                    gamma_mdl=args.gamma_mdl,
                    min_fold_pos_ratio=args.min_fold_pos_ratio,
                    llm_model=args.model,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                    inject_decoys_per_round=args.inject_decoys,
                    decoy_type=args.decoy_type,
                )
            )
        elif m == "chrono_rsi_meta":
            cfgs.append(
                ChronoRSIConfig(
                    method_name="chrono_rsi_meta",
                    gate_mode="martingale",
                    use_residual_profiling=True,
                    use_meta_library=True,
                    meta_library_path=meta_lib_in,
                    save_meta_library_path=meta_lib_out,
                    init_with_1hop=args.init_with_1hop,
                    num_rounds=args.num_rounds,
                    candidates_per_round=args.candidates_per_round,
                    alpha=args.alpha,
                    gamma_mdl=args.gamma_mdl,
                    min_fold_pos_ratio=args.min_fold_pos_ratio,
                    llm_model=args.model,
                    eval_backbone=args.eval_backbone,
                    final_backbones=backbones,
                    use_gpu=args.use_gpu,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                    inject_decoys_per_round=args.inject_decoys,
                    decoy_type=args.decoy_type,
                )
            )
        else:
            raise ValueError(f"Unknown method: {m}")
    return cfgs


def main() -> None:
    parser = argparse.ArgumentParser(description="CHRONO-RSI RelBench Benchmark Runner")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["rel-f1/driver-dnf", "rel-f1/driver-top3", "rel-f1/driver-position"],
        help="List of dataset/task pairs",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["raw_entity", "simple_1hop", "caafe_greedy", "wf_greedy", "chrono_rsi_scalar", "chrono_rsi_cold"],
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out-dir", default="runs_local/mvp_rel_f1")
    parser.add_argument("--cache-dir", default="runs_local/llm_cache")
    parser.add_argument("--meta-lib-in", default=None)
    parser.add_argument("--meta-lib-out", default=None)
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--num-rounds", type=int, default=6)
    parser.add_argument("--candidates-per-round", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--gamma-mdl", type=float, default=0.20)
    parser.add_argument("--min-fold-pos-ratio", type=float, default=0.60)
    parser.add_argument("--init-with-1hop", action="store_true")
    parser.add_argument("--max-dev-rows", type=int, default=40000)
    parser.add_argument("--eval-backbone", default="lightgbm")
    parser.add_argument("--final-backbones", default="lightgbm,catboost,xgboost")
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inject-decoys", type=int, default=0)
    parser.add_argument("--decoy-type", default="val_overfit")
    parser.add_argument("--shard-by-rank", action="store_true", help="Shard (task, method) pairs across distributed RANK/WORLD_SIZE")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    meta_lib_out = args.meta_lib_out or str(out_root / "meta_library.json")

    needs_llm = any(m not in ("raw_entity", "simple_1hop") for m in args.methods)
    llm_client = (
        LLMClient(model=args.model, cache_dir=args.cache_dir)
        if needs_llm
        else None
    )

    summary_rows: List[Dict[str, Any]] = []
    work_items: List[Tuple[str, str]] = []
    for spec in args.tasks:
        ds_name, task_name = spec.split("/", 1)
        work_items.append((ds_name, task_name))

    for t_idx, (ds_name, task_name) in enumerate(work_items):
        if args.shard_by_rank and (t_idx % world_size != rank):
            continue

        ds_dir = resolve_dataset_dir(ds_name, args.data_root)
        print(f"\n================ [Rank {rank}/{world_size}] {ds_name}/{task_name} ================", flush=True)
        ctx = load_relbench_task(
            ds_dir,
            task_name,
            num_folds=5,
            max_dev_rows=args.max_dev_rows,
            duckdb_threads=args.n_jobs,
        )
        task_out = out_root / f"{ds_name}__{task_name}"
        cfgs = build_method_configs(args.methods, args, task_out, args.meta_lib_in, meta_lib_out)

        for cfg in cfgs:
            print(f"\n--- Running {cfg.method_name} on {ds_name}/{task_name} ---", flush=True)
            runner = ChronoRSIRunner(ctx, cfg, llm_client=llm_client)
            res = runner.run(out_dir=task_out)

            lgb_eval = res["final_test_evals"].get(args.eval_backbone, {})
            cb_eval = res["final_test_evals"].get("catboost", {})
            xgb_eval = res["final_test_evals"].get("xgboost", {})
            row = {
                "dataset": ds_name,
                "task": task_name,
                "metric": res["metric_name"],
                "method": cfg.method_name,
                "n_feats": res["num_final_features"],
                "n_acc": res["num_accepted"],
                "val_metric": round(lgb_eval.get("val_metric_mean", float("nan")), 4),
                "test_lgb": round(lgb_eval.get("test_metric_mean", float("nan")), 4),
                "test_lgb_std": round(lgb_eval.get("test_metric_std", float("nan")), 4),
                "test_cb": round(cb_eval.get("test_metric_mean", float("nan")), 4) if "test_metric_mean" in cb_eval else None,
                "test_xgb": round(xgb_eval.get("test_metric_mean", float("nan")), 4) if "test_metric_mean" in xgb_eval else None,
                "val_test_gap": round(lgb_eval.get("val_test_gap", float("nan")), 4),
                "leak_pass": res["leakage_audit_pass_rate"],
                "decoy_fpr": round(res["decoy_stats"]["empirical_decoy_fpr"], 4),
                "decoy_fdr": round(res["decoy_stats"]["empirical_fdr_among_accepted"], 4),
                "elapsed_s": res["elapsed_s"],
            }
            summary_rows.append(row)
            print(
                f"  => SUMMARY {cfg.method_name:18s} | feats={row['n_feats']:2d} (acc={row['n_acc']:2d}) "
                f"| val={row['val_metric']:.4f} | test_lgb={row['test_lgb']:.4f}±{row['test_lgb_std']:.4f} "
                f"| test_cb={row['test_cb']} | test_xgb={row['test_xgb']} | gap={row['val_test_gap']:+.4f} "
                f"| leak_pass={row['leak_pass']:.2f} | time={row['elapsed_s']}s",
                flush=True,
            )

    summary_path = out_root / f"summary_rank_{rank}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)
    print(f"\nSaved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
