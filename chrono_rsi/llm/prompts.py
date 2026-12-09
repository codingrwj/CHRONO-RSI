"""Prompts for CHRONO-RSI Mutator (Residual-Slice Guided & Scalar Ablation) and Anti-Unification Abstractor."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from chrono_rsi.data.relbench_loader import SchemaProfile
from chrono_rsi.dsl.ast_nodes import MetaOperatorTemplate, VALID_AGGS


DSL_REFERENCE = """
You MUST propose features ONLY in the Typed Point-in-Time Relational Combinator DSL below.
Every temporal join automatically enforces `fact.timestamp <= anchor.cutoff_ts`, guaranteeing zero future leakage.

Supported operators (`op`) and their valid aggregations (`agg`):
1. `WindowAgg`: agg in ["count", "count_distinct", "sum", "mean", "std", "min", "max", "median", "q90", "share_match"]
   - Fields: `path_id`, `value_col` (optional for count/share_match), `window_days` (int days or null for all history), optional `filter_pred`.
   - Note: `share_match` requires `filter_pred` and computes the fraction of rows in the window satisfying `filter_pred`.
2. `ExpDecayAgg`: agg in ["mean", "sum", "count"] (requires temporal path)
   - Exponentially time-decayed aggregation weighting recent events higher with `half_life_days` (float, e.g. 14, 30, 90, 365).
   - Fields: `path_id`, `value_col` (optional for count), `half_life_days`, optional `window_days`, optional `filter_pred`.
3. `BurstRatio`: agg in ["count", "sum", "mean", "rate_ratio"] (requires temporal path)
   - Ratio of recent activity/value in `short_window_days` to baseline in `long_window_days` (must have `short_window_days < long_window_days`).
   - Captures sudden behavioral acceleration, regime shifts, or activity spikes!
4. `LagDiff`: agg in ["count", "sum", "mean"] (requires temporal path)
   - Difference between recent window [0, short_window_days] and prior window (short_window_days, long_window_days].
   - Captures directional momentum / decline!
5. `RecencyStats`: agg in ["days_since_last", "days_since_first", "active_span_days", "inter_arrival_mean", "inter_arrival_std", "inter_arrival_cv", "event_rate"] (requires temporal path)
   - Fields: `path_id`, optional `window_days`, optional `filter_pred`. `value_col` not needed.
6. `TemporalSlope`: agg = "slope" (requires temporal path and numeric `value_col`)
   - OLS linear trend slope of `value_col` over time in `window_days` (or null for all history).
7. `LastKStats`: agg in ["mean", "std", "min", "max", "trend_last_vs_prev"] (requires temporal path and numeric `value_col`)
   - Statistics over the most recent `last_k` (int 2..20) events strictly <= cutoff_ts. `trend_last_vs_prev` compares last K vs previous K!
8. `DiversityStats`: agg in ["distinct_count", "distinct_ratio", "shannon_entropy", "top1_share"]
   - Requires categorical/id `value_col`. Measures specialization vs exploration in `window_days`.
9. `PeerRelative`: agg in ["zscore", "ratio_to_global", "diff_from_global"]
   - Point-in-time entity average of numeric `value_col` compared against contemporary peers at the exact same `cutoff_ts` (cancels global temporal drift!).
10. `CompositeOp`: agg in ["ratio", "diff", "log_ratio", "product", "sum"]
   - Algebraic combination of two ALREADY ACCEPTED parent features: `left_feat`, `right_feat` (must be exact feature names from the accepted list).

Optional `filter_pred` schema:
  {"column": "<col_in_target_table>", "op": "<one of =, !=, >, >=, <, <=, in, is_not_null, is_null>", "value": <scalar_or_list>}
""".strip()


TEXT_STATS_DOC = """
11. `TextStats`: agg in ["char_len", "word_count", "digit_ratio", "upper_ratio", "non_null_rate"]
   - Extracts vectorized PIT-safe text statistics from free-text columns (`value_col` in `entity_text_cols` with `path_id="entity_self"`, OR `value_col` in a join path's `text_cols` with optional `window_days`).
   - Captures surface lexical statistics (length, word count, numeric/uppercase density).
""".strip()


TEXT_SEMANTIC_DOC = """
11. `TextSemantic`: agg in ["svd0", "svd1", "svd2", "svd3", "svd0_std", "svd1_std", "tfidf_norm"]
   - Extracts strictly Point-in-Time safe latent semantic representations from free-text columns via pre-test TF-IDF + 4-component TruncatedSVD (fitted strictly on historical documents <= dev_max_ts, zero future text leakage!).
   - `svd0`..`svd3`: top-4 orthogonal semantic topic coordinates (averaged across PIT-valid rows for multi-row join paths); `svd0_std`/`svd1_std`: topic dispersion across an entity's historical texts; `tfidf_norm`: vocabulary specificity/information density.
   - Use with `path_id="entity_self"` for `entity_text_cols`, OR a join path's `path_id` for `text_cols` with optional `window_days`!
   - Highly effective for scientific papers (Abstract/Title), fashion catalogs (detail_desc/prod_name), clinical trials (brief_title/criteria/mesh_term), and Q&A posts (Body/Title/Tags)!
""".strip()


def build_mutator_messages(
    schema: SchemaProfile,
    num_candidates: int,
    round_num: int,
    accepted_features: List[Dict[str, Any]],
    rejected_features: List[Dict[str, Any]],
    residual_profile: Optional[str],
    meta_templates: Optional[List[MetaOperatorTemplate]] = None,
    use_residual_profiling: bool = True,
    enable_text_stats: bool = True,
    enable_text_semantic: bool = False,
    feedback_mode: Optional[str] = None,  # "none" | "scalar" | "cart_slices"
) -> List[Dict[str, str]]:
    """Build system + user messages for the CHRONO-RSI Mutator API.

    Supports three cleanly isolated feedback regimes for ablation:
      - `none`        : Open-loop schema-only proposal (only deduplicated past op/agg/path/col tuples;
                        ZERO accepted/rejected e-values, ZERO fold metrics, ZERO error slices).
      - `scalar`      : Recursive scalar feedback (accepted/rejected e-values & per-fold temporal metrics;
                        v10 default!).
      - `cart_slices` : Adds depth-3 CART residual-slice diagnostics on top of scalar feedback.
    """
    eff_fb = feedback_mode if feedback_mode is not None else ("cart_slices" if use_residual_profiling else "scalar")
    dsl_parts = [DSL_REFERENCE]
    if enable_text_stats:
        dsl_parts.append(TEXT_STATS_DOC)
    if enable_text_semantic:
        dsl_parts.append(TEXT_SEMANTIC_DOC)
    dsl_doc = "\n".join(dsl_parts)
    extra_ops = ""
    if enable_text_stats:
        extra_ops += "TextStats, "
    if enable_text_semantic:
        extra_ops += "TextSemantic, "
    system_msg = (
        "You are an expert machine learning researcher and relational database scientist specializing in "
        "leakage-free temporal feature discovery under distribution shift. "
        "Your goal is to propose temporally invariant, high-signal relational features that generalize across "
        "future time regimes (not brittle overfit features). "
        "Prefer concise, interpretable, low-complexity combinators (ExpDecayAgg, PeerRelative, LastKStats, "
        "BurstRatio, RecencyStats, TemporalSlope, WindowAgg, DiversityStats, "
        + extra_ops
        + "CompositeOp) that capture strong temporal relational signals.\n\n"
        + dsl_doc
        + "\n\nRespond ONLY with a valid JSON object of the form:\n"
        '{"candidates": [ { "op": ..., "agg": ..., "path_id": ..., "value_col": ..., '
        '"window_days": ..., "short_window_days": ..., "long_window_days": ..., '
        '"half_life_days": ..., "last_k": ..., "filter_pred": null or {...}, '
        '"left_feat": null, "right_feat": null, "rationale": "concise domain hypothesis" } ] }'
    )

    user_parts = [
        f"=== ROUND {round_num} ===",
        schema.to_prompt_summary(
            include_text_stats=enable_text_stats,
            include_text_semantic=enable_text_semantic,
        ),
    ]

    if eff_fb == "none":
        # Open-loop no-feedback ablation: show ONLY already-tried signatures so LLM avoids exact duplicates,
        # without revealing acceptance status, e-values, fold gains, or error slices!
        tried = [
            {
                "op": f.get("op"),
                "agg": f.get("agg"),
                "path": f.get("path_id"),
                "col": f.get("value_col"),
                "win": f.get("window_days") or f"{f.get('short_window_days')}/{f.get('long_window_days')}",
            }
            for f in (accepted_features + rejected_features)[-24:]
            if f.get("op") != "LLM_ERROR"
        ]
        user_parts.append(
            f"\nPreviously proposed feature signatures ({len(tried)} shown; DO NOT repeat exact duplicates):\n"
            + json.dumps(tried, indent=2)
        )
    else:
        acc_summary = [
            {
                "name": f["feature_name"],
                "op": f["op"],
                "agg": f["agg"],
                "path": f.get("path_id"),
                "col": f.get("value_col"),
                "win": f.get("window_days") or f"{f.get('short_window_days')}/{f.get('long_window_days')}",
                "log_e": round(float(f.get("log_e_value", 0.0)), 2),
                "fold_gain": round(float(f.get("mean_fold_gain", 0.0)), 5),
            }
            for f in accepted_features[-18:]
        ]
        rej_summary = [
            {
                "op": f["op"],
                "agg": f["agg"],
                "path": f.get("path_id"),
                "col": f.get("value_col"),
                "reason": f.get("reason", ""),
            }
            for f in rejected_features[-12:]
        ]
        user_parts.extend([
            f"\nCurrently accepted features ({len(accepted_features)} total; recent shown):\n"
            + json.dumps(acc_summary, indent=2),
            f"\nRecently rejected candidates (DO NOT repeat these or near-duplicates):\n"
            + json.dumps(rej_summary, indent=2),
        ])
        if eff_fb == "cart_slices" and residual_profile:
            user_parts.append(
                "\n=== STRUCTURED RESIDUAL-SLICE & TEMPORAL DRIFT DIAGNOSTICS ===\n"
                + residual_profile
                + "\nTarget your proposed features specifically at separating the high-error slices and stabilizing drifting folds!"
            )
        elif residual_profile:
            user_parts.append("\n=== CURRENT PERFORMANCE SUMMARY ===\n" + residual_profile)

    if meta_templates:
        tpl_lines = [
            f"- [{t.template_id}] {t.op}({t.agg}) | role={t.value_semantic_role} | "
            f"win={t.window_days} hl={t.half_life_days} short/long={t.short_window_days}/{t.long_window_days} "
            f"k={t.last_k} | proven_on={t.origin_datasets} | note={t.description}"
            for t in meta_templates[:10]
        ]
        user_parts.append(
            "\n=== CROSS-DATABASE META-OPERATOR LIBRARY (HIGH-SURVIVAL PATTERNS) ===\n"
            "Consider instantiating or adapting relevant templates to this database's paths/columns:\n"
            + "\n".join(tpl_lines)
        )

    user_parts.append(
        f"\nPropose exactly {num_candidates} diverse, non-duplicate candidate features in JSON. "
        "Ensure every `path_id` and `value_col` (and any `filter_pred.column`) appears VERBATIM in the schema above"
        + (
            "."
            if eff_fb == "none"
            else ", and `left_feat`/`right_feat` (for CompositeOp) appear VERBATIM in the accepted features list."
        )
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def build_abstractor_messages(
    dataset_name: str,
    task_name: str,
    surviving_features: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build messages for Anti-Unification Abstractor API to distill polymorphic MetaOperatorTemplates."""
    system_msg = (
        "You are an expert in program synthesis and relational algebra. "
        "Given concrete temporal relational features that passed strict Martingale walk-forward validation, "
        "perform Anti-Unification: strip dataset-specific table/column names and abstract the top recurring, "
        "domain-general relational patterns into polymorphic `MetaOperatorTemplate` definitions.\n\n"
        "Respond ONLY with JSON:\n"
        '{"templates": [ {"template_id": "short_snake_id", "op": "...", "agg": "...", '
        '"requires_temporal": true/false, "preferred_hops": 1 or 2, '
        '"value_semantic_role": "any_numeric|heavy_tailed_metric|rank_or_score|categorical_status|none", '
        '"window_days": int_or_null, "short_window_days": int_or_null, "long_window_days": int_or_null, '
        '"half_life_days": float_or_null, "last_k": int_or_null, '
        '"use_top_category_filter": true/false, "description": "concise transfer intuition"} ] }'
    )
    compact = [
        {
            "op": f["op"],
            "agg": f["agg"],
            "path_id": f.get("path_id"),
            "value_col": f.get("value_col"),
            "window_days": f.get("window_days"),
            "short_window_days": f.get("short_window_days"),
            "long_window_days": f.get("long_window_days"),
            "half_life_days": f.get("half_life_days"),
            "last_k": f.get("last_k"),
            "has_filter": bool(f.get("filter_pred")),
            "log_e_value": round(float(f.get("log_e_value", 0.0)), 2),
            "rationale": f.get("rationale", ""),
        }
        for f in surviving_features
        if f.get("op") != "CompositeOp"
    ]
    user_msg = (
        f"Source database: {dataset_name} | Task: {task_name}\n"
        f"Surviving Martingale-validated features:\n{json.dumps(compact, indent=2)}\n\n"
        "Distill 3 to 6 generalizable polymorphic templates that would transfer cleanly to completely different "
        "temporal relational databases (e.g. healthcare, e-commerce, social networks, ERP, motorsports)."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
