"""RelBench v1/v2 loader with DuckDB views, strict PIT schema profiling, and walk-forward folds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import yaml


@dataclass
class JoinHop:
    """One edge in a relational join path starting from the entity table."""
    from_table: str
    from_col: str
    to_table: str
    to_col: str
    to_time_col: Optional[str] = None
    direction: str = "reverse_fk"  # reverse_fk (1:N) or forward_fk (N:1)


@dataclass
class JoinPath:
    """A 1-hop or 2-hop join path from anchor entity_table to a target table."""
    path_id: str
    hops: List[JoinHop]
    target_table: str
    target_time_col: Optional[str]
    numeric_cols: List[str]
    categorical_cols: List[str]
    id_cols: List[str]
    text_cols: List[str] = field(default_factory=list)
    approx_rows: int = 0
    pit_coverage_frac: float = 1.0
    categorical_top_values: Dict[str, List[Any]] = field(default_factory=dict)

    @property
    def num_hops(self) -> int:
        return len(self.hops)


@dataclass
class SchemaProfile:
    """Strictly pre-test schema and semantic profile exposed to the LLM Mutator & Abstractor."""
    dataset_name: str
    task_name: str
    task_type: str  # binary_classification | regression
    task_description: str
    entity_table: str
    entity_col: str
    target_col: str
    time_col: str
    entity_numeric_cols: List[str]
    entity_categorical_cols: List[str]
    entity_time_cols: List[str]
    tables: Dict[str, Dict[str, Any]]
    join_paths: Dict[str, JoinPath]
    val_timestamp: str
    test_timestamp: str
    target_stats: Dict[str, Any]
    entity_text_cols: List[str] = field(default_factory=list)

    def to_prompt_summary(
        self,
        max_paths: int = 14,
        include_text_stats: bool = True,
        include_text_semantic: bool = False,
    ) -> str:
        include_any_text = include_text_stats or include_text_semantic
        text_ops_hint = (
            "TextStats/TextSemantic"
            if (include_text_stats and include_text_semantic)
            else ("TextSemantic" if include_text_semantic else "TextStats")
        )
        lines = [
            f"Database: {self.dataset_name} | Task: {self.task_name} ({self.task_type})",
            f"Description: {self.task_description}",
            f"Anchor entity: {self.entity_table}.{self.entity_col} | Cutoff time col: {self.time_col} | Target: {self.target_col}",
            f"Target stats (pre-test): {self.target_stats}",
            f"Entity static numeric cols: {self.entity_numeric_cols[:15]}",
            f"Entity static categorical cols: {self.entity_categorical_cols[:15]}",
            f"Entity static time cols: {self.entity_time_cols[:8]}",
        ]
        if include_any_text and self.entity_text_cols:
            lines.append(
                f"Entity free-text cols (use with {text_ops_hint} and path_id='entity_self'): {self.entity_text_cols[:12]}"
            )
        lines.append(
            "\nAvailable Point-in-Time Safe Relational Join Paths (all timestamped hops enforce hop.ts <= anchor.cutoff_ts):"
        )
        # Prioritize PIT-active paths (pit_coverage_frac >= 0.02), then 1-hop temporal, then rich columns
        active_paths = [p for p in self.join_paths.values() if p.pit_coverage_frac >= 0.02]
        if not active_paths:
            active_paths = list(self.join_paths.values())
        ordered = sorted(
            active_paths,
            key=lambda p: (
                0 if p.pit_coverage_frac >= 0.10 else 1,
                p.num_hops,
                0 if p.target_time_col else 1,
                -len(p.numeric_cols),
                -p.pit_coverage_frac,
                p.path_id,
            ),
        )
        for p in ordered[:max_paths]:
            hop_desc = " -> ".join(
                f"{h.from_table}.{h.from_col}={h.to_table}.{h.to_col}"
                + (f"[ts:{h.to_time_col}]" if h.to_time_col else "")
                for h in p.hops
            )
            cat_preview = {
                k: v[:6] for k, v in list(p.categorical_top_values.items())[:4]
            }
            txt_line = (
                f"\n      text_cols: {p.text_cols[:10]}"
                if (include_any_text and p.text_cols)
                else ""
            )
            lines.append(
                f"  - path_id='{p.path_id}' ({p.num_hops}-hop, target={p.target_table}, "
                f"time_col={p.target_time_col}, pit_coverage={p.pit_coverage_frac:.0%}, rows~{p.approx_rows:,})\n"
                f"      join: {hop_desc}\n"
                f"      numeric_cols: {p.numeric_cols[:18]}\n"
                f"      categorical_cols: {p.categorical_cols[:10]}"
                + (f" | top_vals: {cat_preview}" if cat_preview else "")
                + txt_line
            )
        return "\n".join(lines)


@dataclass
class WalkForwardFold:
    """One strictly chronological expanding-window walk-forward fold over pre-test data."""
    fold_id: int
    train_idx: np.ndarray  # indices into dev_df (train + val)
    val_idx: np.ndarray    # indices into dev_df (train + val)
    val_start_ts: str
    val_end_ts: str
    block_ids: np.ndarray  # chronological mini-block id per row in val_idx (0 .. B_m-1)


@dataclass
class RelBenchTaskContext:
    """Complete self-contained execution context for a RelBench temporal task."""
    dataset_name: str
    task_name: str
    dataset_dir: Path
    task_type: str  # binary_classification | regression
    metric_name: str  # roc_auc | mae
    higher_is_better: bool
    nmae_std: Optional[float]
    entity_table: str
    entity_col: str
    target_col: str
    time_col: str
    val_timestamp: pd.Timestamp
    test_timestamp: pd.Timestamp
    schema: SchemaProfile
    # Anchor tables with canonical columns: [__row_id, __entity_id, __cutoff_ts, __target, __split]
    # dev_df = train + val (sorted chronologically); test_df = official held-out test split
    dev_df: pd.DataFrame
    train_mask: np.ndarray  # bool mask into dev_df for official train split
    val_mask: np.ndarray    # bool mask into dev_df for official val split
    test_df: pd.DataFrame
    folds: List[WalkForwardFold]
    # DuckDB connections:
    # con_dev: strictly truncated to <= max(dev_df.__cutoff_ts) so evolution NEVER sees test-era DB rows
    # con_full: full DB for final held-out test feature materialization (still strictly PIT <= anchor.__cutoff_ts)
    con_dev: duckdb.DuckDBPyConnection
    con_full: duckdb.DuckDBPyConnection
    base_dev_features: pd.DataFrame
    base_test_features: pd.DataFrame


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _classify_columns(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    pkey: Optional[str],
    fkeys: Dict[str, str],
    time_col: Optional[str],
    max_cat_card: int = 80,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], Dict[str, List[Any]]]:
    """Classify columns into numeric, categorical, id, time, text using strictly pre-test view."""
    desc = con.execute(f"DESCRIBE {_quote_ident(table_name)}").fetchall()
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    id_cols: List[str] = []
    time_cols: List[str] = []
    text_cols: List[str] = []
    top_vals: Dict[str, List[Any]] = {}

    key_set = set(fkeys.keys())
    if pkey:
        key_set.add(pkey)

    for col_name, col_type, *_ in desc:
        ct = str(col_type).upper()
        if col_name == time_col or "TIMESTAMP" in ct or "DATE" in ct:
            time_cols.append(col_name)
            continue
        if col_name in key_set:
            id_cols.append(col_name)
            continue
        if any(tok in ct for tok in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT", "BIGINT", "SMALLINT", "TINYINT")):
            # Check if low-cardinality integer code vs continuous numeric
            try:
                nunique = con.execute(
                    f"SELECT COUNT(DISTINCT {_quote_ident(col_name)}) FROM {_quote_ident(table_name)} "
                    f"USING SAMPLE 50000 ROWS"
                ).fetchone()[0]
            except Exception:
                nunique = 999
            numeric_cols.append(col_name)
            if 1 < nunique <= 25:
                categorical_cols.append(col_name)
                try:
                    rows = con.execute(
                        f"SELECT {_quote_ident(col_name)}, COUNT(*) AS c "
                        f"FROM {_quote_ident(table_name)} "
                        f"WHERE {_quote_ident(col_name)} IS NOT NULL "
                        f"GROUP BY 1 ORDER BY 2 DESC LIMIT 8"
                    ).fetchall()
                    top_vals[col_name] = [r[0] for r in rows]
                except Exception:
                    pass
        elif "BOOL" in ct:
            numeric_cols.append(col_name)
            categorical_cols.append(col_name)
            top_vals[col_name] = [True, False]
        elif any(tok in ct for tok in ("VARCHAR", "CHAR", "STRING", "ENUM")):
            try:
                row_s = con.execute(
                    f"SELECT COUNT(DISTINCT {_quote_ident(col_name)}), "
                    f"AVG(LENGTH(CAST({_quote_ident(col_name)} AS VARCHAR))) "
                    f"FROM {_quote_ident(table_name)} USING SAMPLE 20000 ROWS"
                ).fetchone()
                nunique = int(row_s[0] or 0)
                avg_len = float(row_s[1] or 0.0)
            except Exception:
                nunique, avg_len = 9999, 0.0
            if 1 < nunique <= max_cat_card:
                categorical_cols.append(col_name)
                try:
                    rows = con.execute(
                        f"SELECT {_quote_ident(col_name)}, COUNT(*) AS c "
                        f"FROM {_quote_ident(table_name)} "
                        f"WHERE {_quote_ident(col_name)} IS NOT NULL "
                        f"GROUP BY 1 ORDER BY 2 DESC LIMIT 8"
                    ).fetchall()
                    top_vals[col_name] = [str(r[0])[:40] for r in rows]
                except Exception:
                    pass
                if avg_len >= 14.0:
                    text_cols.append(col_name)
            else:
                id_cols.append(col_name)
                # Free-text columns: non-trivial string length (>= 8 chars) or descriptive text name
                if avg_len >= 8.0 or any(
                    kw in col_name.lower()
                    for kw in ("title", "abstract", "desc", "body", "text", "summary", "comment", "name", "tag", "criteria", "about")
                ):
                    text_cols.append(col_name)

    return numeric_cols, categorical_cols, id_cols, time_cols, text_cols, top_vals


def _discover_join_paths(
    entity_table: str,
    tables_meta: Dict[str, Dict[str, Any]],
    col_info: Dict[str, Dict[str, Any]],
    row_counts: Dict[str, int],
) -> Dict[str, JoinPath]:
    """Enumerate 1-hop and useful 2-hop PIT-safe join paths from entity_table."""
    paths: Dict[str, JoinPath] = {}

    # Helper to find all 1-hop edges from a table `src`
    def out_edges(src: str) -> List[JoinHop]:
        edges: List[JoinHop] = []
        src_meta = tables_meta[src]
        # Forward FKs: src.fk -> dst.pk (N:1)
        for fk_col, dst in (src_meta.get("fkeys") or {}).items():
            if dst not in tables_meta or dst == src:
                continue
            dst_pk = tables_meta[dst].get("pkey")
            if dst_pk:
                edges.append(
                    JoinHop(
                        from_table=src,
                        from_col=fk_col,
                        to_table=dst,
                        to_col=dst_pk,
                        to_time_col=tables_meta[dst].get("time_col"),
                        direction="forward_fk",
                    )
                )
        # Reverse FKs: other.fk -> src.pk (1:N)
        src_pk = src_meta.get("pkey")
        if src_pk:
            for other, ometa in tables_meta.items():
                if other == src:
                    continue
                for fk_col, target in (ometa.get("fkeys") or {}).items():
                    if target == src:
                        edges.append(
                            JoinHop(
                                from_table=src,
                                from_col=src_pk,
                                to_table=other,
                                to_col=fk_col,
                                to_time_col=ometa.get("time_col"),
                                direction="reverse_fk",
                            )
                        )
        return edges

    first_hops = out_edges(entity_table)
    for h1 in first_hops:
        t1 = h1.to_table
        pid1 = f"{t1}__by_{h1.to_col}" if h1.direction == "reverse_fk" else f"{t1}__via_{h1.from_col}"
        c1 = col_info[t1]
        paths[pid1] = JoinPath(
            path_id=pid1,
            hops=[h1],
            target_table=t1,
            target_time_col=h1.to_time_col,
            numeric_cols=c1["numeric"],
            categorical_cols=c1["categorical"],
            id_cols=c1["id"],
            text_cols=c1.get("text", []),
            approx_rows=row_counts.get(t1, 0),
            categorical_top_values=c1["top_vals"],
        )

        # 2-hop paths: only allow forward_fk from a 1-hop fact table (N:1 enrichment, avoids N*M blowup)
        # OR small-table reverse_fk (< 200k rows) to prevent Cartesian blowups on 30M-row friend graphs.
        for h2 in out_edges(t1):
            t2 = h2.to_table
            if t2 == entity_table or t2 == t1:
                continue
            if h2.direction == "reverse_fk" and (
                row_counts.get(t1, 0) > 200_000 or row_counts.get(t2, 0) > 200_000
            ):
                continue
            # Prefer forward_fk enrichment (e.g. drivers <- results -> races/constructors,
            # users <- event_attendees -> events) or small reverse_fk (e.g. drivers <- results -> ...)
            if h2.direction == "forward_fk" or row_counts.get(t2, 0) <= 100_000:
                eff_time = h2.to_time_col or h1.to_time_col
                pid2 = f"{t1}__{t2}__via_{h2.from_col}"
                if pid2 in paths:
                    continue
                c2 = col_info[t2]
                if not c2["numeric"] and not c2["categorical"] and not c2.get("text"):
                    continue
                paths[pid2] = JoinPath(
                    path_id=pid2,
                    hops=[h1, h2],
                    target_table=t2,
                    target_time_col=eff_time,
                    numeric_cols=c2["numeric"],
                    categorical_cols=c2["categorical"],
                    id_cols=c2["id"],
                    text_cols=c2.get("text", []),
                    approx_rows=row_counts.get(t2, 0),
                    categorical_top_values=c2["top_vals"],
                )

    return paths


def _build_walk_forward_folds(
    dev_df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    num_folds: int = 5,
    target_total_blocks: int = 75,
    label_embargo_days: int = 0,
) -> List[WalkForwardFold]:
    """Construct strictly expanding chronological walk-forward folds over dev_df (train + val).

    - Final fold always equals the official val split (trained strictly on official train).
    - Earlier folds carve chronological blocks from the later half of official train,
      each trained strictly on timestamps < fold_start_ts.
    - Each fold's validation rows are partitioned into chronological mini-blocks so the
      Martingale E-Process observes T ~ 25-30 sequential blocks while preserving temporal order.
    """
    ts_all = pd.to_datetime(dev_df["__cutoff_ts"]).astype("datetime64[ns]")
    train_indices = np.where(train_mask)[0]
    val_indices = np.where(val_mask)[0]

    unique_train_ts = np.sort(ts_all.iloc[train_indices].unique())
    folds: List[WalkForwardFold] = []

    # How many pre-val chronological folds can we create from official train?
    n_inner = max(0, min(num_folds - 1, len(unique_train_ts) // 3))
    if n_inner >= 1:
        # Carve n_inner sequential chronological folds from the latter 65% of train
        # so every fold has >=35% strict chronological prefix history, while covariate-support
        # gating cleanly skips pre-era blocks for newer tables (e.g., F1 qualifying >= 1994).
        tr_ts_sorted = ts_all.iloc[train_indices].to_numpy()
        q_edges = np.linspace(0.35, 1.0, n_inner + 1)
        cut_timestamps = [pd.Timestamp(np.quantile(tr_ts_sorted.view("i8"), q)) for q in q_edges]
        # Deduplicate cut boundaries while maintaining strict order
        dedup_cuts = [cut_timestamps[0]]
        for c in cut_timestamps[1:]:
            if c > dedup_cuts[-1]:
                dedup_cuts.append(c)

        for k in range(len(dedup_cuts) - 1):
            t_start = dedup_cuts[k]
            t_end = dedup_cuts[k + 1]
            if label_embargo_days > 0:
                tr_cutoff = t_start - pd.Timedelta(days=int(label_embargo_days))
                tr_idx = train_indices[ts_all.iloc[train_indices].to_numpy() <= tr_cutoff]
            else:
                tr_idx = train_indices[ts_all.iloc[train_indices].to_numpy() < t_start]
            if k == len(dedup_cuts) - 2:
                va_idx = train_indices[
                    (ts_all.iloc[train_indices].to_numpy() >= t_start)
                    & (ts_all.iloc[train_indices].to_numpy() <= t_end)
                ]
            else:
                va_idx = train_indices[
                    (ts_all.iloc[train_indices].to_numpy() >= t_start)
                    & (ts_all.iloc[train_indices].to_numpy() < t_end)
                ]
            if len(tr_idx) >= 50 and len(va_idx) >= 30:
                folds.append(
                    WalkForwardFold(
                        fold_id=len(folds),
                        train_idx=tr_idx,
                        val_idx=va_idx,
                        val_start_ts=str(ts_all.iloc[va_idx].min()),
                        val_end_ts=str(ts_all.iloc[va_idx].max()),
                        block_ids=np.zeros(len(va_idx), dtype=int),
                    )
                )

    # Always append the official val split as the final fold (trained strictly on official train)
    if len(val_indices) > 0 and len(train_indices) > 0:
        if label_embargo_days > 0:
            val_start_official = pd.Timestamp(ts_all.iloc[val_indices].min())
            tr_val_emb = train_indices[
                ts_all.iloc[train_indices].to_numpy() <= (val_start_official - pd.Timedelta(days=int(label_embargo_days)))
            ]
            tr_for_val = tr_val_emb if len(tr_val_emb) >= 50 else train_indices
        else:
            tr_for_val = train_indices
        folds.append(
            WalkForwardFold(
                fold_id=len(folds),
                train_idx=tr_for_val,
                val_idx=val_indices,
                val_start_ts=str(ts_all.iloc[val_indices].min()),
                val_end_ts=str(ts_all.iloc[val_indices].max()),
                block_ids=np.zeros(len(val_indices), dtype=int),
            )
        )

    # Assign chronological mini-blocks within each fold
    blocks_per_fold = max(10, int(round(target_total_blocks / max(len(folds), 1))))
    for fold in folds:
        va_df = dev_df.iloc[fold.val_idx]
        # Sort stably by (__cutoff_ts, __entity_id) to get deterministic chronological ordering
        order = np.lexsort((va_df["__entity_id"].to_numpy(), pd.to_datetime(va_df["__cutoff_ts"]).to_numpy().view("i8")))
        n_va = len(order)
        n_blocks = min(blocks_per_fold, max(6, n_va // 12))
        b_ids_sorted = np.floor(np.arange(n_va) * n_blocks / n_va).astype(int)
        b_ids = np.empty(n_va, dtype=int)
        b_ids[order] = b_ids_sorted
        fold.block_ids = b_ids

    return folds


def _extract_entity_base_features(
    con: duckdb.DuckDBPyConnection,
    anchor_table_name: str,
    entity_table: str,
    entity_pk: Optional[str],
    entity_num_cols: List[str],
    entity_cat_cols: List[str],
    entity_time_cols: List[str],
) -> pd.DataFrame:
    """Extract clean, leak-free static entity attributes + calendar time features from cutoff_ts."""
    select_parts = [
        "a.__row_id",
        "EXTRACT(EPOCH FROM a.__cutoff_ts) / 86400.0 AS __base_cutoff_epoch_days",
        "EXTRACT(MONTH FROM a.__cutoff_ts)::DOUBLE AS __base_cutoff_month",
        "EXTRACT(DOW FROM a.__cutoff_ts)::DOUBLE AS __base_cutoff_dow",
    ]
    join_sql = ""
    if entity_pk:
        join_sql = (
            f"LEFT JOIN {_quote_ident(entity_table)} e "
            f"ON a.__entity_id = e.{_quote_ident(entity_pk)}"
        )
        for col in entity_num_cols[:25]:
            select_parts.append(f"TRY_CAST(e.{_quote_ident(col)} AS DOUBLE) AS {_quote_ident('__base_ent_' + col)}")
        for col in entity_cat_cols[:15]:
            if col in entity_num_cols:
                continue
            select_parts.append(f"CAST(e.{_quote_ident(col)} AS VARCHAR) AS {_quote_ident('__base_ent_cat_' + col)}")
        for col in entity_time_cols[:5]:
            # Strictly safe age/tenure relative to cutoff_ts (masked if > cutoff_ts!)
            select_parts.append(
                f"CASE WHEN e.{_quote_ident(col)} <= a.__cutoff_ts "
                f"THEN EXTRACT(EPOCH FROM (a.__cutoff_ts - e.{_quote_ident(col)})) / 86400.0 "
                f"ELSE NULL END AS {_quote_ident('__base_ent_age_' + col)}"
            )

    sql = f"""
        SELECT {', '.join(select_parts)}
        FROM {anchor_table_name} a
        {join_sql}
        ORDER BY a.__row_id
    """
    df = con.execute(sql).df().drop(columns=["__row_id"])
    return df


def _encode_base_features(
    dev_base: pd.DataFrame, test_base: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Frequency-encode string categorical base columns strictly fitted on dev_base."""
    dev_out = dev_base.copy()
    test_out = test_base.copy()
    for col in list(dev_out.columns):
        if dev_out[col].dtype == object or str(dev_out[col].dtype) == "category":
            vc = dev_out[col].astype(str).value_counts(normalize=True)
            dev_out[col] = dev_out[col].astype(str).map(vc).fillna(0.0).astype(np.float32)
            test_out[col] = test_out[col].astype(str).map(vc).fillna(0.0).astype(np.float32)
        else:
            dev_out[col] = pd.to_numeric(dev_out[col], errors="coerce").astype(np.float32)
            test_out[col] = pd.to_numeric(test_out[col], errors="coerce").astype(np.float32)
    return dev_out, test_out


def load_relbench_task(
    dataset_dir: str | Path,
    task_name: str,
    num_folds: int = 5,
    max_dev_rows: Optional[int] = None,
    duckdb_threads: int = 4,
    duckdb_mem_limit: str = "16GB",
    label_embargo_days: int = 0,
) -> RelBenchTaskContext:
    """Load a local RelBench dataset + task into strictly PIT-separated DuckDB contexts."""
    ds_dir = Path(dataset_dir).resolve()
    with open(ds_dir / "manifest.yaml", "r", encoding="utf-8") as f:
        ds_manifest = yaml.safe_load(f)
    task_dir = ds_dir / "tasks" / task_name
    with open(task_dir / "manifest.yaml", "r", encoding="utf-8") as f:
        task_manifest = yaml.safe_load(f)

    ds_name = ds_manifest["name"]
    task_type = task_manifest["task_type"]
    if task_type not in ("binary_classification", "regression"):
        raise ValueError(f"Unsupported task_type for tabular entity RSI: {task_type}")

    entity_table = task_manifest["entity_table"]
    target_col = task_manifest["target_col"]
    val_ts = pd.Timestamp(ds_manifest["val_timestamp"])
    test_ts = pd.Timestamp(ds_manifest["test_timestamp"])
    tables_meta: Dict[str, Dict[str, Any]] = {
        k: dict(v) for k, v in ds_manifest["tables"].items()
    }

    # Parse remove_columns supporting both "table.col"/"col" strings and RelBench v2 [table, col] pairs
    remove_cols: set[str] = set()
    for item in (task_manifest.get("remove_columns") or []):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            remove_cols.add(f"{item[0]}.{item[1]}")
        else:
            remove_cols.add(str(item))
    # On autocomplete / external tasks, strictly mask target_col on entity_table to prevent label leakage
    remove_cols.add(f"{entity_table}.{target_col}")

    # Load official task split parquets directly (fast & works completely offline on JindoFS!)
    train_raw = pd.read_parquet(task_dir / "train.parquet")
    val_raw = pd.read_parquet(task_dir / "val.parquet")
    test_raw = pd.read_parquet(task_dir / "test.parquet")

    entity_col = (
        task_manifest.get("entity_col")
        or tables_meta[entity_table].get("pkey")
        or ("primary_key" if "primary_key" in train_raw.columns else None)
    )
    time_col = (
        task_manifest.get("time_col")
        or tables_meta[entity_table].get("time_col")
        or next(
            (c for c in train_raw.columns if c not in (entity_col, target_col)),
            None,
        )
    )
    if not entity_col or not time_col:
        raise ValueError(
            f"Cannot resolve entity_col ({entity_col}) or time_col ({time_col}) for {ds_name}/{task_name}"
        )

    if target_col not in test_raw.columns or test_raw[target_col].isna().all():
        raise ValueError(f"Task {ds_name}/{task_name} does not have ground-truth test labels!")

    def _canon(df: pd.DataFrame, split: str) -> pd.DataFrame:
        raw_t = df[target_col]
        if task_type == "binary_classification" and (
            raw_t.dtype == object or str(raw_t.dtype) in ("bool", "boolean", "string", "category")
        ):
            mapped = raw_t.astype(str).str.strip().str.lower().map(
                {"t": 1.0, "true": 1.0, "1": 1.0, "1.0": 1.0, "yes": 1.0, "f": 0.0, "false": 0.0, "0": 0.0, "0.0": 0.0, "no": 0.0}
            )
            tgt_series = pd.to_numeric(mapped, errors="coerce")
        else:
            tgt_series = pd.to_numeric(raw_t, errors="coerce")
        out = pd.DataFrame(
            {
                "__entity_id": df[entity_col],
                "__cutoff_ts": pd.to_datetime(df[time_col]),
                "__target": tgt_series,
                "__split": split,
            }
        )
        return out.dropna(subset=["__target", "__cutoff_ts"]).reset_index(drop=True)

    train_c = _canon(train_raw, "train")
    val_c = _canon(val_raw, "val")
    test_c = _canon(test_raw, "test")

    # Optional stratified/chronological subsampling for ultra-large tasks during rapid dev
    if max_dev_rows is not None and len(train_c) > max_dev_rows:
        # Preserve chronological distribution by deterministic strided/random sample
        rng = np.random.default_rng(42)
        keep = np.sort(rng.choice(len(train_c), size=max_dev_rows, replace=False))
        train_c = train_c.iloc[keep].reset_index(drop=True)

    dev_df = pd.concat([train_c, val_c], ignore_index=True)
    dev_df = dev_df.sort_values(["__cutoff_ts", "__entity_id"]).reset_index(drop=True)
    dev_df.insert(0, "__row_id", np.arange(len(dev_df), dtype=np.int64))

    test_df = test_c.sort_values(["__cutoff_ts", "__entity_id"]).reset_index(drop=True)
    test_df.insert(0, "__row_id", np.arange(len(test_df), dtype=np.int64))

    train_mask = (dev_df["__split"] == "train").to_numpy()
    val_mask = (dev_df["__split"] == "val").to_numpy()
    dev_max_ts = pd.Timestamp(dev_df["__cutoff_ts"].max())

    # Initialize two isolated DuckDB connections: con_dev (strictly <= dev_max_ts) and con_full
    # Use per-PID isolated temp_directory so multi-rank distributed processes NEVER collide on `.tmp`!
    con_dev = duckdb.connect(":memory:")
    con_full = duckdb.connect(":memory:")
    for idx_c, con in enumerate((con_dev, con_full)):
        tmp_dir = Path(f"/tmp/duckdb_kd1_{os.getpid()}_{idx_c}_{abs(hash(task_name)) % 100000}")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"PRAGMA temp_directory='{tmp_dir.as_posix()}'")
        con.execute(f"PRAGMA threads={int(duckdb_threads)}")
        con.execute(f"PRAGMA memory_limit='{duckdb_mem_limit}'")
        try:
            con.execute("SET disabled_optimizers = 'top_n_window_elimination'")
        except Exception:
            pass

    col_info: Dict[str, Dict[str, Any]] = {}
    row_counts: Dict[str, int] = {}

    for tname, tmeta in tables_meta.items():
        pq_path = ds_dir / "db" / f"{tname}.parquet"
        if not pq_path.exists():
            continue
        t_time_col = tmeta.get("time_col")
        # Exclude any task-specified remove_columns (prevents label leakage on autocomplete/derived tasks)
        # Check schema of parquet
        cols_in_pq = [
            r[0]
            for r in con_full.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{pq_path.as_posix()}')"
            ).fetchall()
        ]
        keep_cols = [c for c in cols_in_pq if f"{tname}.{c}" not in remove_cols and c not in remove_cols]
        synth_pk = (
            tname == entity_table
            and entity_col == "primary_key"
            and "primary_key" not in cols_in_pq
        )
        col_sel = ", ".join(_quote_ident(c) for c in keep_cols)
        if synth_pk:
            tmeta["pkey"] = "primary_key"
            base_select = f"(ROW_NUMBER() OVER () - 1)::BIGINT AS \"primary_key\", {col_sel}"
            con_full.execute(
                f"CREATE VIEW {_quote_ident(tname)} AS SELECT {base_select} FROM read_parquet('{pq_path.as_posix()}')"
            )
            if t_time_col and t_time_col in keep_cols:
                con_dev.execute(
                    f"CREATE VIEW {_quote_ident(tname)} AS "
                    f"SELECT * FROM (SELECT {base_select} FROM read_parquet('{pq_path.as_posix()}')) __s "
                    f"WHERE {_quote_ident(t_time_col)} <= TIMESTAMP '{dev_max_ts.isoformat()}'"
                )
            else:
                con_dev.execute(
                    f"CREATE VIEW {_quote_ident(tname)} AS SELECT {base_select} FROM read_parquet('{pq_path.as_posix()}')"
                )
        else:
            con_full.execute(
                f"CREATE VIEW {_quote_ident(tname)} AS SELECT {col_sel} FROM read_parquet('{pq_path.as_posix()}')"
            )
            if t_time_col and t_time_col in keep_cols:
                con_dev.execute(
                    f"CREATE VIEW {_quote_ident(tname)} AS "
                    f"SELECT {col_sel} FROM read_parquet('{pq_path.as_posix()}') "
                    f"WHERE {_quote_ident(t_time_col)} <= TIMESTAMP '{dev_max_ts.isoformat()}'"
                )
            else:
                con_dev.execute(
                    f"CREATE VIEW {_quote_ident(tname)} AS SELECT {col_sel} FROM read_parquet('{pq_path.as_posix()}')"
                )

        row_counts[tname] = int(con_dev.execute(f"SELECT COUNT(*) FROM {_quote_ident(tname)}").fetchone()[0])
        num_c, cat_c, id_c, time_c, txt_c, top_v = _classify_columns(
            con_dev, tname, tmeta.get("pkey"), tmeta.get("fkeys") or {}, t_time_col
        )
        col_info[tname] = {
            "numeric": num_c,
            "categorical": cat_c,
            "id": id_c,
            "time": time_c,
            "text": txt_c,
            "top_vals": top_v,
        }

    # Register anchor tables inside DuckDB
    con_dev.register("__anchor_dev_df", dev_df[["__row_id", "__entity_id", "__cutoff_ts"]])
    con_dev.execute("CREATE TABLE __anchor_dev AS SELECT * FROM __anchor_dev_df")
    con_full.register("__anchor_test_df", test_df[["__row_id", "__entity_id", "__cutoff_ts"]])
    con_full.execute("CREATE TABLE __anchor_test AS SELECT * FROM __anchor_test_df")

    join_paths = _discover_join_paths(entity_table, tables_meta, col_info, row_counts)

    # Measure strictly pre-test PIT coverage fraction for temporal join paths on a 200-row sample of __anchor_dev
    # (filters out post-cutoff outcome tables like reported_event_totals on rel-trial without looking at test;
    #  skips non-temporal tables & massive >5M-row fact tables to keep load time sub-second!)
    con_dev.execute(
        "CREATE TEMP TABLE __probe_anchor AS "
        "SELECT __row_id, __entity_id, __cutoff_ts FROM __anchor_dev USING SAMPLE 200 ROWS"
    )
    probe_n = max(1, int(con_dev.execute("SELECT COUNT(*) FROM __probe_anchor").fetchone()[0]))
    ent_pk = tables_meta[entity_table].get("pkey")
    for p in join_paths.values():
        has_time = any(h.to_time_col is not None for h in p.hops)
        max_hop_rows = max(row_counts.get(h.to_table, 0) for h in p.hops)
        if not has_time or max_hop_rows > 5_000_000:
            p.pit_coverage_frac = 1.0
            continue
        try:
            h0 = p.hops[0]
            pit_conds = []
            joins = []
            if h0.direction == "forward_fk":
                joins.append(f"JOIN {_quote_ident(entity_table)} es ON a.__entity_id = es.{_quote_ident(ent_pk)}")
                joins.append(f"JOIN {_quote_ident(h0.to_table)} t0 ON es.{_quote_ident(h0.from_col)} = t0.{_quote_ident(h0.to_col)}")
            else:
                joins.append(f"JOIN {_quote_ident(h0.to_table)} t0 ON a.__entity_id = t0.{_quote_ident(h0.to_col)}")
            if h0.to_time_col:
                pit_conds.append(f"t0.{_quote_ident(h0.to_time_col)} <= a.__cutoff_ts")
            if p.num_hops == 2:
                h1 = p.hops[1]
                joins.append(f"JOIN {_quote_ident(h1.to_table)} t1 ON t0.{_quote_ident(h1.from_col)} = t1.{_quote_ident(h1.to_col)}")
                if h1.to_time_col:
                    pit_conds.append(f"t1.{_quote_ident(h1.to_time_col)} <= a.__cutoff_ts")
            w_sql = " AND ".join(pit_conds) if pit_conds else "1=1"
            cnt = int(
                con_dev.execute(
                    f"SELECT COUNT(DISTINCT a.__row_id) FROM __probe_anchor a {' '.join(joins)} WHERE {w_sql}"
                ).fetchone()[0]
            )
            p.pit_coverage_frac = round(cnt / probe_n, 4)
        except Exception:
            p.pit_coverage_frac = 0.0
    con_dev.execute("DROP TABLE IF EXISTS __probe_anchor")

    # Target summary stats strictly on train+val
    y_train = dev_df.loc[train_mask, "__target"].to_numpy(dtype=np.float64)
    y_val = dev_df.loc[val_mask, "__target"].to_numpy(dtype=np.float64)
    if task_type == "binary_classification":
        target_stats = {
            "train_pos_rate": round(float(np.mean(y_train)), 4),
            "val_pos_rate": round(float(np.mean(y_val)), 4),
            "train_n": int(len(y_train)),
            "val_n": int(len(y_val)),
        }
        metric_name = "roc_auc"
        higher_is_better = True
        nmae_std = None
    else:
        nmae_std = float(np.std(y_train, ddof=1)) if len(y_train) > 1 else 1.0
        target_stats = {
            "train_mean": round(float(np.mean(y_train)), 4),
            "train_std": round(nmae_std, 4),
            "val_mean": round(float(np.mean(y_val)), 4),
            "train_q50": round(float(np.median(y_train)), 4),
            "train_n": int(len(y_train)),
            "val_n": int(len(y_val)),
        }
        metric_name = "mae"
        higher_is_better = False

    ent_info = col_info.get(entity_table, {"numeric": [], "categorical": [], "time": [], "text": []})
    schema = SchemaProfile(
        dataset_name=ds_name,
        task_name=task_name,
        task_type=task_type,
        task_description=str(task_manifest.get("description", "")).strip(),
        entity_table=entity_table,
        entity_col=entity_col,
        target_col=target_col,
        time_col=time_col,
        entity_numeric_cols=ent_info["numeric"],
        entity_categorical_cols=ent_info["categorical"],
        entity_time_cols=ent_info["time"],
        entity_text_cols=ent_info.get("text", []),
        tables=tables_meta,
        join_paths=join_paths,
        val_timestamp=str(val_ts),
        test_timestamp=str(test_ts),
        target_stats=target_stats,
    )

    folds = _build_walk_forward_folds(
        dev_df, train_mask, val_mask, num_folds=num_folds, label_embargo_days=label_embargo_days
    )

    entity_pk = tables_meta[entity_table].get("pkey")
    raw_dev_base = _extract_entity_base_features(
        con_dev,
        "__anchor_dev",
        entity_table,
        entity_pk,
        ent_info["numeric"],
        ent_info["categorical"],
        ent_info["time"],
    )
    raw_test_base = _extract_entity_base_features(
        con_full,
        "__anchor_test",
        entity_table,
        entity_pk,
        ent_info["numeric"],
        ent_info["categorical"],
        ent_info["time"],
    )
    base_dev_features, base_test_features = _encode_base_features(raw_dev_base, raw_test_base)

    return RelBenchTaskContext(
        dataset_name=ds_name,
        task_name=task_name,
        dataset_dir=ds_dir,
        task_type=task_type,
        metric_name=metric_name,
        higher_is_better=higher_is_better,
        nmae_std=nmae_std,
        entity_table=entity_table,
        entity_col=entity_col,
        target_col=target_col,
        time_col=time_col,
        val_timestamp=val_ts,
        test_timestamp=test_ts,
        schema=schema,
        dev_df=dev_df,
        train_mask=train_mask,
        val_mask=val_mask,
        test_df=test_df,
        folds=folds,
        con_dev=con_dev,
        con_full=con_full,
        base_dev_features=base_dev_features,
        base_test_features=base_test_features,
    )
