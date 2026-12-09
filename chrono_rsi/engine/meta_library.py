"""Anti-Unification Meta-Operator Library (M_t) and Zero-Shot Cross-DB Instantiator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chrono_rsi.data.relbench_loader import JoinPath, SchemaProfile
from chrono_rsi.dsl.ast_nodes import CombinatorSpec, FilterPredicate, MetaOperatorTemplate, VALID_AGGS, VALID_OPS


class MetaOperatorLibrary:
    """Stores, distills, and instantiates polymorphic temporal-relational feature templates across DBs."""

    def __init__(self, templates: Optional[List[MetaOperatorTemplate]] = None):
        self.templates: Dict[str, MetaOperatorTemplate] = {}
        for t in (templates or []):
            self.templates[t.template_id] = t

    def add_or_merge(self, tpl: MetaOperatorTemplate) -> None:
        if tpl.op not in VALID_OPS or tpl.agg not in VALID_AGGS.get(tpl.op, ()):
            return
        if tpl.template_id in self.templates:
            old = self.templates[tpl.template_id]
            merged_ds = sorted(set(old.origin_datasets + tpl.origin_datasets))
            old.origin_datasets = merged_ds
            old.survival_count += tpl.survival_count
            old.mean_e_value_log = max(old.mean_e_value_log, tpl.mean_e_value_log)
        else:
            self.templates[tpl.template_id] = tpl

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(
                {"templates": [t.to_dict() for t in self.templates.values()]},
                f,
                indent=2,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, path: str | Path) -> "MetaOperatorLibrary":
        p = Path(path)
        if not p.exists():
            return cls()
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        tpls = [MetaOperatorTemplate.from_dict(d) for d in data.get("templates", [])]
        return cls(tpls)

    def filter_excluding_dataset(self, exclude_dataset: str) -> List[MetaOperatorTemplate]:
        """Strict leave-one-database-out filter for zero-shot cross-DB transfer evaluation."""
        out = [
            t
            for t in self.templates.values()
            if exclude_dataset not in t.origin_datasets
        ]
        out.sort(key=lambda t: (-t.survival_count, -t.mean_e_value_log, t.template_id))
        return out

    def distill_heuristic_from_survivors(
        self,
        dataset_name: str,
        surviving_records: List[Dict[str, Any]],
    ) -> List[MetaOperatorTemplate]:
        """Deterministic Anti-Unification fallback (always works even without extra LLM calls)."""
        new_tpls: List[MetaOperatorTemplate] = []
        for rec in surviving_records:
            op = rec.get("op")
            agg = rec.get("agg")
            if not op or op == "CompositeOp" or op not in VALID_OPS:
                continue
            has_val = bool(rec.get("value_col"))
            if op in ("RecencyStats",):
                role = "none"
            elif op == "TextStats":
                role = "free_text"
            elif op == "DiversityStats":
                role = "categorical_status"
            elif agg in ("count", "rate_ratio"):
                role = "none"
            else:
                role = "any_numeric"
            tid = (
                f"au_{op.lower()}_{agg}_w{rec.get('window_days') or rec.get('half_life_days') or rec.get('short_window_days') or rec.get('last_k') or 'all'}"
            )
            tpl = MetaOperatorTemplate(
                template_id=tid,
                op=op,
                agg=agg,
                requires_temporal=op in ("ExpDecayAgg", "BurstRatio", "LagDiff", "RecencyStats", "TemporalSlope", "LastKStats"),
                preferred_hops=int(rec.get("num_hops", 1)),
                value_semantic_role=role,
                window_days=rec.get("window_days"),
                short_window_days=rec.get("short_window_days"),
                long_window_days=rec.get("long_window_days"),
                half_life_days=rec.get("half_life_days"),
                last_k=rec.get("last_k"),
                use_top_category_filter=bool(rec.get("filter_pred")),
                origin_datasets=[dataset_name],
                mean_e_value_log=float(rec.get("log_e_value", 0.0)),
                survival_count=1,
                description=rec.get("rationale", "")[:160],
            )
            self.add_or_merge(tpl)
            new_tpls.append(tpl)
        return new_tpls

    def instantiate_for_schema(
        self,
        schema: SchemaProfile,
        exclude_dataset: Optional[str] = None,
        max_candidates: int = 12,
    ) -> List[CombinatorSpec]:
        """Bind polymorphic meta-operator templates to a new target database's schema graph."""
        tpls = (
            self.filter_excluding_dataset(exclude_dataset)
            if exclude_dataset
            else sorted(self.templates.values(), key=lambda t: (-t.survival_count, -t.mean_e_value_log))
        )
        if not tpls:
            return []

        # Rank target schema's join paths: active PIT coverage first, then temporal 1-hop richest tables
        active_paths = [p for p in schema.join_paths.values() if p.pit_coverage_frac >= 0.02]
        if not active_paths:
            active_paths = list(schema.join_paths.values())
        paths = sorted(
            active_paths,
            key=lambda p: (
                0 if p.pit_coverage_frac >= 0.10 else 1,
                0 if p.target_time_col else 1,
                p.num_hops,
                -len(p.numeric_cols),
                -p.pit_coverage_frac,
                -p.approx_rows,
            ),
        )
        temporal_paths = [p for p in paths if p.target_time_col]

        specs: List[CombinatorSpec] = []
        seen: set[str] = set()

        for tpl in tpls:
            if len(specs) >= max_candidates:
                break
            if tpl.op == "TextStats":
                # Instantiate on entity_self text columns first, then active 1-hop text columns
                for tcol in schema.entity_text_cols[:2]:
                    if len(specs) >= max_candidates:
                        break
                    spec = CombinatorSpec(
                        op="TextStats",
                        agg=tpl.agg,
                        path_id="entity_self",
                        value_col=tcol,
                        rationale=f"Meta-instantiated TextStats from {tpl.template_id}",
                        source="meta_library",
                        template_id=tpl.template_id,
                    )
                    ck = spec.canonical_key()
                    if ck not in seen:
                        seen.add(ck)
                        specs.append(spec)
                continue
            cand_paths = temporal_paths if tpl.requires_temporal else paths
            # Prefer matching hop count
            cand_paths = sorted(cand_paths, key=lambda p: (abs(p.num_hops - tpl.preferred_hops), -len(p.numeric_cols)))
            for path in cand_paths[:2]:
                if len(specs) >= max_candidates:
                    break
                val_col: Optional[str] = None
                fpred: Optional[FilterPredicate] = None

                if tpl.value_semantic_role == "none" or tpl.op == "RecencyStats" or tpl.agg in ("count", "rate_ratio"):
                    val_col = None
                elif tpl.op == "DiversityStats" or tpl.value_semantic_role == "categorical_status":
                    cat_pool = path.categorical_cols + path.id_cols
                    if not cat_pool:
                        continue
                    val_col = cat_pool[0]
                else:
                    if not path.numeric_cols:
                        continue
                    # Pick up to top 2 distinct numeric columns across instantiations
                    val_col = path.numeric_cols[0]

                if tpl.agg == "share_match" or (tpl.use_top_category_filter and path.categorical_top_values):
                    if path.categorical_top_values:
                        c_name, c_vals = next(iter(path.categorical_top_values.items()))
                        if c_vals:
                            fpred = FilterPredicate(column=c_name, op="=", value=c_vals[0])
                    elif tpl.agg == "share_match":
                        continue

                spec = CombinatorSpec(
                    op=tpl.op,
                    agg=tpl.agg,
                    path_id=path.path_id,
                    value_col=val_col,
                    window_days=tpl.window_days,
                    short_window_days=tpl.short_window_days,
                    long_window_days=tpl.long_window_days,
                    half_life_days=tpl.half_life_days,
                    last_k=tpl.last_k,
                    filter_pred=fpred,
                    rationale=f"Meta-instantiated from {tpl.template_id} (origins={tpl.origin_datasets})",
                    source="meta_library",
                    template_id=tpl.template_id,
                )
                ck = spec.canonical_key()
                if ck not in seen:
                    seen.add(ck)
                    specs.append(spec)
        return specs

    @staticmethod
    def build_fixed_heuristic_library() -> "MetaOperatorLibrary":
        """Static hand-engineered universal temporal-relational template bank (Baseline A for Critique #5).

        Represents domain-general textbook temporal aggregations WITHOUT cross-database anti-unification.
        """
        fixed = [
            MetaOperatorTemplate(
                template_id="heur_win_count_30d", op="WindowAgg", agg="count",
                requires_temporal=True, preferred_hops=1, value_semantic_role="none",
                window_days=30, origin_datasets=["__heuristic__"], survival_count=5,
                description="Handcrafted 30-day event count",
            ),
            MetaOperatorTemplate(
                template_id="heur_recency_days", op="RecencyStats", agg="days_since_last",
                requires_temporal=True, preferred_hops=1, value_semantic_role="none",
                origin_datasets=["__heuristic__"], survival_count=5,
                description="Handcrafted days since last event",
            ),
            MetaOperatorTemplate(
                template_id="heur_win_mean_90d", op="WindowAgg", agg="mean",
                requires_temporal=True, preferred_hops=1, value_semantic_role="any_numeric",
                window_days=90, origin_datasets=["__heuristic__"], survival_count=4,
                description="Handcrafted 90-day numeric mean",
            ),
            MetaOperatorTemplate(
                template_id="heur_expdecay_count_30d", op="ExpDecayAgg", agg="count",
                requires_temporal=True, preferred_hops=1, value_semantic_role="none",
                half_life_days=30.0, origin_datasets=["__heuristic__"], survival_count=4,
                description="Handcrafted 30-day half-life decayed count",
            ),
            MetaOperatorTemplate(
                template_id="heur_burst_14_90", op="BurstRatio", agg="count",
                requires_temporal=True, preferred_hops=1, value_semantic_role="none",
                short_window_days=14, long_window_days=90, origin_datasets=["__heuristic__"], survival_count=3,
                description="Handcrafted 14d vs 90d burst ratio",
            ),
        ]
        return MetaOperatorLibrary(fixed)

    def instantiate_frequency_reuse(
        self,
        schema: SchemaProfile,
        exclude_dataset: Optional[str] = None,
        max_candidates: int = 5,
    ) -> List[CombinatorSpec]:
        """Simple historical high-frequency (op, agg) reuse WITHOUT semantic role or hop anti-unification (Baseline B).

        Ranks raw (op, agg) pairs strictly by source-DB occurrence count and binds blindly with default windows
        to the first available path & column, isolating the value of semantic anti-unification!
        """
        tpls = (
            self.filter_excluding_dataset(exclude_dataset)
            if exclude_dataset
            else list(self.templates.values())
        )
        if not tpls:
            return []
        freq: Dict[Tuple[str, str], int] = {}
        for t in tpls:
            key = (t.op, t.agg)
            freq[key] = freq.get(key, 0) + int(t.survival_count)
        ranked_pairs = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))

        paths = sorted(schema.join_paths.values(), key=lambda p: p.path_id)
        temporal_paths = [p for p in paths if p.target_time_col]
        specs: List[CombinatorSpec] = []
        seen: set[str] = set()

        for (op, agg), cnt in ranked_pairs:
            if len(specs) >= max_candidates:
                break
            if op in ("CompositeOp", "TextStats", "TextSemantic"):
                continue
            needs_t = op in ("ExpDecayAgg", "BurstRatio", "LagDiff", "RecencyStats", "TemporalSlope", "LastKStats")
            cands = temporal_paths if needs_t else paths
            if not cands:
                continue
            p = cands[0]
            val_col: Optional[str] = None
            if op == "RecencyStats" or agg in ("count", "rate_ratio"):
                val_col = None
            elif op == "DiversityStats":
                pool = p.categorical_cols + p.id_cols
                if not pool:
                    continue
                val_col = pool[0]
            else:
                if not p.numeric_cols:
                    continue
                val_col = p.numeric_cols[0]

            spec = CombinatorSpec(
                op=op,
                agg=agg,
                path_id=p.path_id,
                value_col=val_col,
                window_days=90 if op in ("WindowAgg", "TemporalSlope", "DiversityStats", "PeerRelative") else None,
                short_window_days=14 if op in ("BurstRatio", "LagDiff") else None,
                long_window_days=90 if op in ("BurstRatio", "LagDiff") else None,
                half_life_days=30.0 if op == "ExpDecayAgg" else None,
                last_k=5 if op == "LastKStats" else None,
                rationale=f"Naive freq-reuse ({op}/{agg}, freq={cnt})",
                source="freq_reuse",
            )
            ck = spec.canonical_key()
            if ck not in seen:
                seen.add(ck)
                specs.append(spec)
        return specs
