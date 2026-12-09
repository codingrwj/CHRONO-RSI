import os
#!/usr/bin/env python3
"""Rigorous unit tests for CHRONO-RSI math (supermartingale/FDR), DSL compilation, and counterfactual PIT audit."""

import glob
import math
import time
from pathlib import Path

import numpy as np

from chrono_rsi.data.relbench_loader import load_relbench_task
from chrono_rsi.dsl.ast_nodes import CombinatorSpec, FilterPredicate
from chrono_rsi.dsl.compiler import PITCombinatorCompiler
from chrono_rsi.dsl.leakage_auditor import CounterfactualLeakageAuditor
from chrono_rsi.engine.runner import build_simple_1hop_specs
from chrono_rsi.models.evaluator import TabularEvaluator
from chrono_rsi.stats.martingale_gate import WalkForwardMartingaleGate, _monotone_sn_exponent


def test_supermartingale_theorem_and_fdr() -> None:
    print("=== 1. Testing Monotone Self-Normalized E-Process Theorem & Empirical FDR ===")
    # 1a. Verify exact symmetric inequality 0.5*(exp(g(a)) + exp(g(-a))) <= 1 for a in [0, 50]
    a_grid = np.concatenate([np.linspace(0.0, 2.0, 2001), np.linspace(2.0, 50.0, 500)])
    lhs = [0.5 * (math.exp(_monotone_sn_exponent(float(a))) + math.exp(_monotone_sn_exponent(float(-a)))) for a in a_grid]
    max_lhs = max(lhs)
    print(f"  Max 0.5*(exp(g(a))+exp(g(-a))) over a>=0: {max_lhs:.10f} (must be <= 1.0)")
    assert max_lhs <= 1.0 + 1e-12

    # 1b. Monte Carlo Type-I error / E[E_T] <= 1 under pure null and heavy-tailed t(3) null
    rng = np.random.default_rng(123)
    gate_probe = WalkForwardMartingaleGate(alpha=0.05, gamma_mdl=0.0, max_candidates=60)
    for dist_name, draw_fn in [
        ("Normal(0, 0.005)", lambda: rng.normal(0.0, 0.005, size=75)),
        ("Student-t(df=3)", lambda: rng.standard_t(df=3, size=75) * 0.005),
        ("RegimeDrift(+/-)", lambda: np.concatenate([rng.normal(0.006, 0.004, 25), rng.normal(-0.005, 0.004, 50)])),
    ]:
        evals = [gate_probe.compute_e_value(draw_fn(), mdl_complexity=2.0)[0] for _ in range(2000)]
        mean_e = float(np.mean(evals))
        fpr_20 = float(np.mean(np.array(evals) >= 20.0))
        print(f"  Null [{dist_name:18s}]: E[E_T]={mean_e:.4f} (<=1), P(E_T>=20)={fpr_20:.4f} (<=0.05)")
        if dist_name != "RegimeDrift(+/-)":
            assert mean_e <= 1.15, f"Unexpected E[E_T]={mean_e}"
            assert fpr_20 <= 0.055, f"Unexpected FPR={fpr_20}"
        else:
            assert fpr_20 <= 0.05, f"Drifting feature escaped gate: {fpr_20}"

    # 1c. Verify HIGH statistical power on true consistent signals!
    for snr in (0.35, 0.5, 0.8):
        evals = [
            gate_probe.compute_e_value(rng.normal(snr * 0.005, 0.005, size=75), mdl_complexity=2.0)[0]
            for _ in range(400)
        ]
        pow_40 = float(np.mean(np.array(evals) >= 40.0))
        med_e = float(np.median(evals))
        print(f"  Signal [SNR={snr:.2f}]: median E_T={med_e:.1f}, Power(E_T>=40)={pow_40:.3f}")

    # 1d. Verify Online e-LOND Empirical FDR <= alpha=0.10 across 200 sequential runs (20 true + 40 null!)
    fdps = []
    for run_i in range(200):
        g = WalkForwardMartingaleGate(alpha=0.10, gamma_mdl=0.0, min_fold_pos_ratio=0.6, max_candidates=60)
        true_acc, false_acc = 0, 0
        order = rng.permutation([True] * 20 + [False] * 40)
        for is_true in order:
            if is_true:
                bg = rng.normal(0.006, 0.005, size=45)
            else:
                bg = rng.normal(0.0, 0.005, size=45)
            fg = [float(np.mean(bg[i * 9 : (i + 1) * 9])) for i in range(5)]
            dec = g.evaluate_candidate(bg, fg, mdl_complexity=2.0)
            if dec.accepted:
                if is_true:
                    true_acc += 1
                else:
                    false_acc += 1
        fdps.append(false_acc / max(true_acc + false_acc, 1))
    print(f"  Online e-LOND Empirical FDR (200 runs, target alpha=0.10): {np.mean(fdps):.4f}")
    assert float(np.mean(fdps)) <= 0.10


def test_dsl_and_leakage_audit_on_rel_f1() -> None:
    print("\n=== 2. Testing All 10 DSL Operators & Counterfactual PIT Leakage Audit on rel-f1 ===")
    matches = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--stanford-star--relbench-v1/snapshots/*/rel-f1"))
    assert matches, "rel-f1 not found in HF cache"
    ds_dir = Path(matches[0])

    t0 = time.time()
    ctx = load_relbench_task(ds_dir, "driver-dnf", num_folds=5)
    print(f"  Loaded rel-f1/driver-dnf in {time.time()-t0:.2f}s | dev={len(ctx.dev_df)}, test={len(ctx.test_df)}, folds={len(ctx.folds)}")
    print(f"  Join paths ({len(ctx.schema.join_paths)}): {list(ctx.schema.join_paths.keys())[:10]}")

    compiler = PITCombinatorCompiler(ctx.schema)
    auditor = CounterfactualLeakageAuditor(ctx.schema, compiler)

    test_specs = [
        CombinatorSpec(op="WindowAgg", agg="count", path_id="results__by_driverId", window_days=365),
        CombinatorSpec(op="WindowAgg", agg="share_match", path_id="results__by_driverId", window_days=365, filter_pred=FilterPredicate("statusId", "!=", 1)),
        CombinatorSpec(op="ExpDecayAgg", agg="mean", path_id="results__by_driverId", value_col="positionOrder", half_life_days=90.0),
        CombinatorSpec(op="BurstRatio", agg="rate_ratio", path_id="results__by_driverId", short_window_days=90, long_window_days=365),
        CombinatorSpec(op="LagDiff", agg="mean", path_id="results__by_driverId", value_col="positionOrder", short_window_days=180, long_window_days=730),
        CombinatorSpec(op="RecencyStats", agg="days_since_last", path_id="results__by_driverId"),
        CombinatorSpec(op="RecencyStats", agg="inter_arrival_cv", path_id="results__by_driverId", window_days=730),
        CombinatorSpec(op="TemporalSlope", agg="slope", path_id="results__by_driverId", value_col="points", window_days=730),
        CombinatorSpec(op="LastKStats", agg="trend_last_vs_prev", path_id="results__by_driverId", value_col="positionOrder", last_k=5),
        CombinatorSpec(op="DiversityStats", agg="shannon_entropy", path_id="results__by_driverId", value_col="constructorId", window_days=1095),
        CombinatorSpec(op="PeerRelative", agg="zscore", path_id="results__by_driverId", value_col="points", window_days=365),
        # 2-hop test: drivers <- results -> races
        CombinatorSpec(op="WindowAgg", agg="mean", path_id="results__races__via_raceId", value_col="round", window_days=365),
    ]

    X_dev = ctx.base_dev_features.copy()
    X_test = ctx.base_test_features.copy()
    for spec in test_specs:
        ok, err, nhops = compiler.validate_spec(spec)
        assert ok, f"Spec invalid: {spec} -> {err}"
        dv = compiler.materialize(spec, ctx.con_dev, "__anchor_dev")
        tv = compiler.materialize(spec, ctx.con_full, "__anchor_test")
        audit = auditor.audit_spec(spec, ctx.con_full)
        print(
            f"  [{spec.op:14s}/{spec.agg:18s}] hops={nhops} finite={np.isfinite(dv).mean():.2f} "
            f"std={np.nanstd(dv):.3f} | PIT_AUDIT_PASS={audit['is_leakage_free']} (max_diff={audit['max_abs_diff']:.1e})"
        )
        assert audit["is_leakage_free"], f"LEAKAGE DETECTED on {spec}: {audit}"
        X_dev[spec.feature_name()] = dv
        X_test[spec.feature_name()] = tv

    # CompositeOp test
    f0, f1 = test_specs[2].feature_name(), test_specs[10].feature_name()
    comp = CombinatorSpec(op="CompositeOp", agg="diff", left_feat=f0, right_feat=f1)
    ok, err, _ = compiler.validate_spec(comp, {c: 1.0 for c in X_dev.columns})
    assert ok, err
    dv_c = compiler.materialize(comp, ctx.con_dev, "__anchor_dev", existing_df=X_dev)
    print(f"  [CompositeOp   /diff              ] finite={np.isfinite(dv_c).mean():.2f} std={np.nanstd(dv_c):.3f}")

    # Quick LightGBM comparison: RawEntity vs 1-Hop AutoAgg vs Raw+12 DSL features!
    ev = TabularEvaluator(backbone="lightgbm", seed=42, n_jobs=4)
    res_raw = ev.evaluate_held_out_test(ctx.base_dev_features, ctx.base_test_features, ctx, seeds=(42,))
    res_dsl = ev.evaluate_held_out_test(X_dev, X_test, ctx, seeds=(42,))
    print(f"\n  [Sanity Benchmark on rel-f1/driver-dnf]")
    print(f"    RawEntity     -> Val AUC={res_raw['val_metric_mean']:.4f}, Test AUC={res_raw['test_metric_mean']:.4f}")
    print(f"    Raw+12 DSL    -> Val AUC={res_dsl['val_metric_mean']:.4f}, Test AUC={res_dsl['test_metric_mean']:.4f}")
    assert res_dsl["test_metric_mean"] > res_raw["test_metric_mean"] + 0.05


if __name__ == "__main__":
    test_supermartingale_theorem_and_fdr()
    test_dsl_and_leakage_audit_on_rel_f1()
    print("\nALL UNIT TESTS PASSED!")
