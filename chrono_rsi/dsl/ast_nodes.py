"""Typed Point-in-Time Relational Combinator AST, MDL Complexity, and Polymorphic Templates."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

VALID_OPS = (
    "WindowAgg",
    "ExpDecayAgg",
    "BurstRatio",
    "LagDiff",
    "RecencyStats",
    "TemporalSlope",
    "LastKStats",
    "DiversityStats",
    "PeerRelative",
    "TextStats",
    "TextSemantic",
    "CompositeOp",
)

VALID_AGGS = {
    "WindowAgg": ("count", "count_distinct", "sum", "mean", "std", "min", "max", "median", "q90", "share_match"),
    "ExpDecayAgg": ("mean", "sum", "count"),
    "BurstRatio": ("count", "sum", "mean", "rate_ratio"),
    "LagDiff": ("count", "sum", "mean"),
    "RecencyStats": (
        "days_since_last",
        "days_since_first",
        "active_span_days",
        "inter_arrival_mean",
        "inter_arrival_std",
        "inter_arrival_cv",
        "event_rate",
    ),
    "TemporalSlope": ("slope",),
    "LastKStats": ("mean", "std", "min", "max", "trend_last_vs_prev"),
    "DiversityStats": ("distinct_count", "distinct_ratio", "shannon_entropy", "top1_share"),
    "PeerRelative": ("zscore", "ratio_to_global", "diff_from_global"),
    "TextStats": ("char_len", "word_count", "digit_ratio", "upper_ratio", "non_null_rate"),
    "TextSemantic": ("svd0", "svd1", "svd2", "svd3", "svd0_std", "svd1_std", "tfidf_norm"),
    "CompositeOp": ("ratio", "diff", "log_ratio", "product", "sum"),
}

VALID_FILTER_OPS = ("=", "!=", ">", ">=", "<", "<=", "in", "is_not_null", "is_null")


@dataclass
class FilterPredicate:
    """Typed filter predicate applied to the target table of a JoinPath."""
    column: str
    op: str  # one of VALID_FILTER_OPS
    value: Any = None  # scalar or list (for 'in'), ignored for is_null / is_not_null

    def canonical_dict(self) -> Dict[str, Any]:
        val = self.value
        if isinstance(val, list):
            val = sorted([str(v) for v in val])
        return {"column": self.column, "op": self.op, "value": val}

    def mdl_cost(self) -> float:
        if self.op in ("is_null", "is_not_null"):
            return 0.75
        if self.op == "in" and isinstance(self.value, list):
            return 1.0 + 0.5 * math.log2(len(self.value) + 1.0)
        return 1.25


@dataclass
class CombinatorSpec:
    """Typed Point-in-Time Relational Feature Combinator AST Node."""
    op: str
    agg: str
    path_id: Optional[str] = None
    value_col: Optional[str] = None
    window_days: Optional[int] = None          # Primary lookback window in days (None => all history <= cutoff)
    short_window_days: Optional[int] = None    # For BurstRatio / LagDiff
    long_window_days: Optional[int] = None     # For BurstRatio / LagDiff
    half_life_days: Optional[float] = None     # For ExpDecayAgg
    last_k: Optional[int] = None               # For LastKStats
    filter_pred: Optional[FilterPredicate] = None
    # For CompositeOp referencing two existing feature names
    left_feat: Optional[str] = None
    right_feat: Optional[str] = None
    # Provenance & semantic metadata
    rationale: str = ""
    source: str = "llm"  # llm | meta_library | simple_1hop | decoy
    template_id: Optional[str] = None

    def canonical_key(self) -> str:
        payload = {
            "op": self.op,
            "agg": self.agg,
            "path_id": self.path_id,
            "value_col": self.value_col,
            "window_days": self.window_days,
            "short_window_days": self.short_window_days,
            "long_window_days": self.long_window_days,
            "half_life_days": self.half_life_days,
            "last_k": self.last_k,
            "filter_pred": self.filter_pred.canonical_dict() if self.filter_pred else None,
            "left_feat": self.left_feat,
            "right_feat": self.right_feat,
        }
        return json.dumps(payload, sort_keys=True, ensure_ascii=True)

    def feature_name(self) -> str:
        h = hashlib.md5(self.canonical_key().encode("utf-8")).hexdigest()[:8]
        parts = [self.op[:6].lower(), self.agg[:6].lower()]
        if self.path_id:
            parts.append(self.path_id.split("__")[0][:10])
        if self.value_col:
            parts.append(self.value_col[:10])
        if self.window_days is not None:
            parts.append(f"w{self.window_days}")
        elif self.short_window_days is not None and self.long_window_days is not None:
            parts.append(f"w{self.short_window_days}_{self.long_window_days}")
        elif self.half_life_days is not None:
            parts.append(f"hl{int(self.half_life_days)}")
        elif self.last_k is not None:
            parts.append(f"k{self.last_k}")
        raw = "_".join(parts) + f"_{h}"
        clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)
        return f"f_{clean}"

    def mdl_complexity(self, num_hops: int = 1, parent_mdl: float = 0.0) -> float:
        """Exact Minimum Description Length coding cost (in normalized complexity units)."""
        op_base = {
            "WindowAgg": 1.5,
            "RecencyStats": 1.75,
            "ExpDecayAgg": 2.0,
            "LastKStats": 2.0,
            "DiversityStats": 2.0,
            "TemporalSlope": 2.25,
            "BurstRatio": 2.5,
            "LagDiff": 2.5,
            "PeerRelative": 2.75,
            "TextStats": 1.6,
            "TextSemantic": 2.1,
            "CompositeOp": 1.25 + parent_mdl,
        }.get(self.op, 2.5)
        hop_cost = 0.75 * max(0, num_hops - 1) if self.op != "CompositeOp" else 0.0
        pred_cost = self.filter_pred.mdl_cost() if self.filter_pred else 0.0
        param_cnt = sum(
            x is not None
            for x in (self.window_days, self.short_window_days, self.long_window_days, self.half_life_days, self.last_k)
        )
        param_cost = 0.35 * math.log2(param_cnt + 1.0)
        return round(op_base + hop_cost + pred_cost + param_cost, 4)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["feature_name"] = self.feature_name()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CombinatorSpec":
        fp = d.get("filter_pred")
        filter_obj = None
        if isinstance(fp, dict) and fp.get("column") and fp.get("op"):
            filter_obj = FilterPredicate(
                column=str(fp["column"]),
                op=str(fp["op"]).lower(),
                value=fp.get("value"),
            )
        def _opt_int(v: Any) -> Optional[int]:
            if v is None or v == "" or str(v).lower() in ("none", "null", "all"):
                return None
            return max(1, int(float(v)))
        def _opt_float(v: Any) -> Optional[float]:
            if v is None or v == "" or str(v).lower() in ("none", "null"):
                return None
            return max(0.5, float(v))

        return cls(
            op=str(d["op"]),
            agg=str(d["agg"]).lower(),
            path_id=str(d["path_id"]) if d.get("path_id") else None,
            value_col=str(d["value_col"]) if d.get("value_col") else None,
            window_days=_opt_int(d.get("window_days")),
            short_window_days=_opt_int(d.get("short_window_days")),
            long_window_days=_opt_int(d.get("long_window_days")),
            half_life_days=_opt_float(d.get("half_life_days")),
            last_k=_opt_int(d.get("last_k")),
            filter_pred=filter_obj,
            left_feat=str(d["left_feat"]) if d.get("left_feat") else None,
            right_feat=str(d["right_feat"]) if d.get("right_feat") else None,
            rationale=str(d.get("rationale", ""))[:240],
            source=str(d.get("source", "llm")),
            template_id=str(d["template_id"]) if d.get("template_id") else None,
        )


@dataclass
class MetaOperatorTemplate:
    """Polymorphic cross-database relational feature template produced via Anti-Unification."""
    template_id: str
    op: str
    agg: str
    requires_temporal: bool
    preferred_hops: int  # 1 or 2
    value_semantic_role: str  # any_numeric | heavy_tailed_metric | rank_or_score | categorical_status | none
    window_days: Optional[int] = None
    short_window_days: Optional[int] = None
    long_window_days: Optional[int] = None
    half_life_days: Optional[float] = None
    last_k: Optional[int] = None
    use_top_category_filter: bool = False
    origin_datasets: List[str] = field(default_factory=list)
    mean_e_value_log: float = 0.0
    survival_count: int = 1
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MetaOperatorTemplate":
        return cls(**d)
