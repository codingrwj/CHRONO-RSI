"""Vectorized DuckDB SQL compiler for Typed Point-in-Time Relational Combinators."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from chrono_rsi.data.relbench_loader import JoinPath, SchemaProfile
from .ast_nodes import CombinatorSpec, FilterPredicate, VALID_AGGS, VALID_FILTER_OPS, VALID_OPS


def _q(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float)):
        if math.isnan(val) or math.isinf(val):
            return "NULL"
        return str(val)
    s = str(val).replace("'", "''")
    return f"'{s}'"


class PITCombinatorCompiler:
    """Validates and compiles CombinatorSpec AST nodes into 100% PIT-safe DuckDB SQL."""

    def __init__(self, schema: SchemaProfile):
        self.schema = schema
        self._text_semantic_cache: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
        self._text_semantic_registered: set[Tuple[int, str, str]] = set()

    @staticmethod
    def text_semantic_table_name(table_name: str, col_name: str) -> str:
        safe_t = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in table_name)
        safe_c = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in col_name)
        return f"__txtsem_{safe_t}__{safe_c}"

    @staticmethod
    def text_semantic_ckpt_table_name(table_name: str, col_name: str) -> str:
        safe_t = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in table_name)
        safe_c = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in col_name)
        return f"__txtsem_ckpts_{safe_t}__{safe_c}"

    def resolve_text_semantic_target(self, spec: CombinatorSpec) -> Tuple[str, str]:
        """Return (target_table, value_col) for a validated TextSemantic spec."""
        if spec.path_id in ("entity_self", self.schema.entity_table):
            return self.schema.entity_table, str(spec.value_col)
        path = self.schema.join_paths[str(spec.path_id)]
        return path.target_table, str(spec.value_col)

    def _fit_transform_text_corpus(
        self,
        fit_texts: List[str],
        all_pks: pd.Series,
        all_texts: List[str],
    ) -> pd.DataFrame:
        """Deterministic TF-IDF + 4-D TruncatedSVD fit on `fit_texts` and transform on `all_texts`."""
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        n_rows = len(all_texts)
        svd_mat = np.full((n_rows, 4), np.nan, dtype=np.float32)
        tfidf_norm = np.full(n_rows, np.nan, dtype=np.float32)

        vec, svd = None, None
        if len(fit_texts) >= 10:
            vec = TfidfVectorizer(
                max_features=512,
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
                stop_words="english",
                dtype=np.float32,
            )
            try:
                X_tr = vec.fit_transform(fit_texts)
                n_comp = min(4, X_tr.shape[1] - 1, X_tr.shape[0] - 1)
                if n_comp >= 1:
                    svd = TruncatedSVD(n_components=n_comp, random_state=42)
                    svd.fit(X_tr)
                else:
                    vec = None
            except ValueError:
                vec, svd = None, None

        if vec is not None and svd is not None and n_rows > 0:
            svd_mat[:, :] = 0.0
            tfidf_norm[:] = 0.0
            non_empty = np.array([len(s.strip()) > 0 for s in all_texts], dtype=bool)
            chunk = 100_000
            for start in range(0, n_rows, chunk):
                end = min(n_rows, start + chunk)
                X_ch = vec.transform(all_texts[start:end])
                Z_ch = svd.transform(X_ch).astype(np.float32)
                svd_mat[start:end, : Z_ch.shape[1]] = Z_ch
                norms = np.sqrt(np.asarray(X_ch.power(2).sum(axis=1)).ravel()).astype(np.float32)
                tfidf_norm[start:end] = norms
            svd_mat[~non_empty, :] = np.nan
            tfidf_norm[~non_empty] = np.nan

        return pd.DataFrame(
            {
                "__pk": all_pks.to_numpy(),
                "svd0": svd_mat[:, 0],
                "svd1": svd_mat[:, 1],
                "svd2": svd_mat[:, 2],
                "svd3": svd_mat[:, 3],
                "tfidf_norm": tfidf_norm,
            }
        )

    def compute_preregistered_calendar_checkpoints(self, num_checkpoints: int = 5) -> List[pd.Timestamp]:
        """Strictly pre-registered calendar checkpoints derived ONLY from official task manifest dates.

        Depends ZERO percent on database row counts, event timestamps, or future rows:
            step = max(90 days, test_timestamp - val_timestamp)
            ckpts = [val_ts - (K-2)*step, ..., val_ts - step, val_ts, test_ts]
        Guarantees bit-for-bit invariance under arbitrary future value corruption, future timestamp
        shifts, future row deletions, and synthetic future row insertions!
        """
        val_ts = pd.Timestamp(self.schema.val_timestamp)
        test_ts = pd.Timestamp(self.schema.test_timestamp)
        k_n = max(2, int(num_checkpoints))
        step = max(pd.Timedelta(days=90), test_ts - val_ts)
        ckpts = [val_ts - step * (k_n - 2 - i) for i in range(k_n - 1)]
        if test_ts > ckpts[-1]:
            ckpts.append(test_ts)
        else:
            ckpts.append(ckpts[-1] + step)
        return ckpts

    def ensure_text_semantic_table(
        self,
        table_name: str,
        col_name: str,
        con_dev: duckdb.DuckDBPyConnection,
        con_full: Optional[duckdb.DuckDBPyConnection] = None,
        max_fit_rows: int = 25_000,
        num_checkpoints: int = 5,
    ) -> str:
        """Strictly Per-Anchor PIT Pre-Registered Calendar-Checkpoint TF-IDF + 4-D TruncatedSVD.

        - If `table_name` has a timestamp column `tcol`:
          Uses strictly pre-registered calendar checkpoints c_1 < ... < c_K derived solely from
          official task manifest split dates (ZERO data-dependent quantiles!).
          Checkpoint k fits TF-IDF + SVD deterministically STRICTLY on rows with `tcol <= c_k`
          (ordered by pk, LIMIT max_fit_rows). Anchor (e_i, t_i) ONLY accesses max checkpoint c_k <= t_i,
          guaranteeing bit-for-bit per-anchor PIT invariance under full refit + structural future mutations!
        - If `table_name` is a static dimension table (tcol is None): single static checkpoint 0.
        """
        sem_tbl = self.text_semantic_table_name(table_name, col_name)
        ckpt_tbl = self.text_semantic_ckpt_table_name(table_name, col_name)
        pk = self.schema.tables[table_name].get("pkey")
        tcol = self.schema.tables[table_name].get("time_col")
        if not pk:
            raise ValueError(f"TextSemantic requires primary key on table '{table_name}'")

        key = (table_name, col_name)
        if key not in self._text_semantic_cache:
            if tcol:
                ckpts_raw = self.compute_preregistered_calendar_checkpoints(num_checkpoints=num_checkpoints)
                self._text_semantic_cache[key] = ("temporal", ckpts_raw)
            else:
                self._text_semantic_cache[key] = ("static", [])

        mode, ckpts = self._text_semantic_cache[key]

        def _populate_con(con: duckdb.DuckDBPyConnection, is_temp: bool = False) -> None:
            ck = (id(con), table_name, col_name)
            if (not is_temp) and ck in self._text_semantic_registered:
                return
            q_tbl, q_pk, q_col = _q(table_name), _q(pk), _q(col_name)
            temp_kw = "TEMP " if is_temp else ""

            if mode == "temporal" and ckpts:
                q_ts = _q(tcol)
                raw_df = con.execute(
                    f"SELECT {q_pk} AS __pk, {q_ts} AS __ts, CAST({q_col} AS VARCHAR) AS __txt "
                    f"FROM {q_tbl} ORDER BY {q_pk}"
                ).df()
                ts_series = pd.to_datetime(raw_df["__ts"])
                txts_all = raw_df["__txt"].fillna("").astype(str).tolist()
                parts: List[pd.DataFrame] = []
                ckpt_rows = []
                for k_idx, c_ts in enumerate(ckpts, start=1):
                    ckpt_rows.append({"__ckpt_id": k_idx, "__ckpt_ts": c_ts})
                    # Fit STRICTLY on rows with __ts <= c_ts (deterministic pk order, zero future text!)
                    fit_mask = (ts_series <= c_ts).to_numpy()
                    fit_txts = [
                        txts_all[i]
                        for i in np.where(fit_mask)[0]
                        if len(txts_all[i].strip()) > 0
                    ][:max_fit_rows]
                    # For checkpoints k < K, only need rows <= c_ts (since anchor cutoff >= c_ts only reads <= cutoff,
                    # and for k == K transform all rows so test rows > c_K get projected via frozen pre-test model c_K!)
                    if k_idx < len(ckpts):
                        sub_idx = np.where(ts_series <= ckpts[k_idx])[0]
                    else:
                        sub_idx = np.arange(len(raw_df))
                    sub_df = self._fit_transform_text_corpus(
                        fit_txts,
                        raw_df["__pk"].iloc[sub_idx],
                        [txts_all[i] for i in sub_idx],
                    )
                    sub_df.insert(0, "__ckpt_id", np.int32(k_idx))
                    parts.append(sub_df)

                full_sem = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
                    columns=["__ckpt_id", "__pk", "svd0", "svd1", "svd2", "svd3", "tfidf_norm"]
                )
                ckpt_df = pd.DataFrame(ckpt_rows)
            else:
                raw_df = con.execute(
                    f"SELECT {q_pk} AS __pk, CAST({q_col} AS VARCHAR) AS __txt FROM {q_tbl} ORDER BY {q_pk}"
                ).df()
                txts_all = raw_df["__txt"].fillna("").astype(str).tolist()
                fit_txts = [s for s in txts_all if len(s.strip()) > 0][:max_fit_rows]
                full_sem = self._fit_transform_text_corpus(fit_txts, raw_df["__pk"], txts_all)
                full_sem.insert(0, "__ckpt_id", np.int32(0))
                ckpt_df = pd.DataFrame([{"__ckpt_id": 0, "__ckpt_ts": pd.Timestamp("1900-01-01")}])

            tmp_s = f"__df_s_{sem_tbl}_{int(is_temp)}"
            tmp_c = f"__df_c_{ckpt_tbl}_{int(is_temp)}"
            con.register(tmp_s, full_sem)
            con.register(tmp_c, ckpt_df)
            con.execute(f"CREATE OR REPLACE {temp_kw}TABLE {_q(sem_tbl)} AS SELECT * FROM {_q(tmp_s)}")
            con.execute(f"CREATE OR REPLACE {temp_kw}TABLE {_q(ckpt_tbl)} AS SELECT * FROM {_q(tmp_c)}")
            try:
                con.unregister(tmp_s)
                con.unregister(tmp_c)
            except Exception:
                pass
            if not is_temp:
                self._text_semantic_registered.add(ck)

        _populate_con(con_dev, is_temp=False)
        if con_full is not None and con_full is not con_dev:
            _populate_con(con_full, is_temp=False)
        return sem_tbl

    def rebuild_text_semantic_temp_for_audit(
        self,
        table_name: str,
        col_name: str,
        con_full: duckdb.DuckDBPyConnection,
        max_fit_rows: int = 25_000,
    ) -> Tuple[str, str]:
        """Re-fit TF-IDF + SVD FROM SCRATCH inside CounterfactualLeakageAuditor on the corrupted table!

        Creates TEMP shadow tables `__txtsem_...` and `__txtsem_ckpts_...` on `con_full` using the
        exact same expanding-checkpoint timestamps so counterfactual auditing verifies the ENTIRE
        preprocessing pipeline (vocabulary, IDF weights, SVD projection) for strict per-anchor PIT!
        """
        sem_tbl = self.text_semantic_table_name(table_name, col_name)
        ckpt_tbl = self.text_semantic_ckpt_table_name(table_name, col_name)
        pk = self.schema.tables[table_name].get("pkey")
        tcol = self.schema.tables[table_name].get("time_col")
        # Recompute pre-registered calendar checkpoints FROM SCRATCH (zero reliance on cached quantiles!)
        mode = "temporal" if tcol else "static"
        ckpts = self.compute_preregistered_calendar_checkpoints(num_checkpoints=5) if tcol else []
        q_tbl, q_pk, q_col = _q(table_name), _q(pk), _q(col_name)

        if mode == "temporal" and ckpts and tcol:
            q_ts = _q(tcol)
            # Reads from TEMP shadowed corrupted `table_name`!
            raw_df = con_full.execute(
                f"SELECT {q_pk} AS __pk, {q_ts} AS __ts, CAST({q_col} AS VARCHAR) AS __txt "
                f"FROM {q_tbl} ORDER BY {q_pk}"
            ).df()
            ts_series = pd.to_datetime(raw_df["__ts"])
            txts_all = raw_df["__txt"].fillna("").astype(str).tolist()
            parts: List[pd.DataFrame] = []
            ckpt_rows = []
            for k_idx, c_ts in enumerate(ckpts, start=1):
                ckpt_rows.append({"__ckpt_id": k_idx, "__ckpt_ts": c_ts})
                fit_mask = (ts_series <= c_ts).to_numpy()
                fit_txts = [txts_all[i] for i in np.where(fit_mask)[0] if len(txts_all[i].strip()) > 0][:max_fit_rows]
                sub_idx = np.where(ts_series <= ckpts[k_idx])[0] if k_idx < len(ckpts) else np.arange(len(raw_df))
                sub_df = self._fit_transform_text_corpus(
                    fit_txts, raw_df["__pk"].iloc[sub_idx], [txts_all[i] for i in sub_idx]
                )
                sub_df.insert(0, "__ckpt_id", np.int32(k_idx))
                parts.append(sub_df)
            full_sem = pd.concat(parts, ignore_index=True)
            ckpt_df = pd.DataFrame(ckpt_rows)
        else:
            raw_df = con_full.execute(
                f"SELECT {q_pk} AS __pk, CAST({q_col} AS VARCHAR) AS __txt FROM {q_tbl} ORDER BY {q_pk}"
            ).df()
            txts_all = raw_df["__txt"].fillna("").astype(str).tolist()
            fit_txts = [s for s in txts_all if len(s.strip()) > 0][:max_fit_rows]
            full_sem = self._fit_transform_text_corpus(fit_txts, raw_df["__pk"], txts_all)
            full_sem.insert(0, "__ckpt_id", np.int32(0))
            ckpt_df = pd.DataFrame([{"__ckpt_id": 0, "__ckpt_ts": pd.Timestamp("1900-01-01")}])

        con_full.register("__audit_sem_df", full_sem)
        con_full.register("__audit_ckpt_df", ckpt_df)
        con_full.execute(f"CREATE OR REPLACE TEMP TABLE {_q(sem_tbl)} AS SELECT * FROM __audit_sem_df")
        con_full.execute(f"CREATE OR REPLACE TEMP TABLE {_q(ckpt_tbl)} AS SELECT * FROM __audit_ckpt_df")
        try:
            con_full.unregister("__audit_sem_df")
            con_full.unregister("__audit_ckpt_df")
        except Exception:
            pass
        return _q(sem_tbl), _q(ckpt_tbl)

    def validate_spec(
        self,
        spec: CombinatorSpec,
        existing_features: Optional[Dict[str, float]] = None,
    ) -> Tuple[bool, str, int]:
        """Validate AST against schema types. Returns (is_valid, err_msg, num_hops)."""
        if spec.op not in VALID_OPS:
            return False, f"Invalid op '{spec.op}'", 0
        if spec.agg not in VALID_AGGS[spec.op]:
            return False, f"Invalid agg '{spec.agg}' for op '{spec.op}'", 0

        if spec.op == "CompositeOp":
            avail = existing_features or {}
            if not spec.left_feat or not spec.right_feat:
                return False, "CompositeOp requires left_feat and right_feat", 0
            if spec.left_feat == spec.right_feat:
                return False, "CompositeOp left_feat and right_feat must differ", 0
            if spec.left_feat not in avail or spec.right_feat not in avail:
                return False, "CompositeOp references unknown parent feature", 0
            return True, "", 1

        if spec.op in ("TextStats", "TextSemantic"):
            if spec.path_id in ("entity_self", self.schema.entity_table):
                valid_txt = set(self.schema.entity_text_cols + self.schema.entity_categorical_cols)
                if not spec.value_col or spec.value_col not in valid_txt:
                    return False, f"{spec.op}(entity_self) requires valid text column in {self.schema.entity_table}, got '{spec.value_col}'", 0
                if spec.op == "TextSemantic":
                    if not self.schema.tables[self.schema.entity_table].get("pkey"):
                        return False, f"TextSemantic requires primary key on {self.schema.entity_table}", 0
                    if spec.agg in ("svd0_std", "svd1_std"):
                        return False, f"TextSemantic({spec.agg}) requires a multi-row join path (not entity_self)", 0
                return True, "", 0
            if not spec.path_id or spec.path_id not in self.schema.join_paths:
                return False, f"Unknown path_id '{spec.path_id}' for {spec.op}", 0
            path = self.schema.join_paths[spec.path_id]
            valid_txt = set(path.text_cols + path.categorical_cols)
            if not spec.value_col or spec.value_col not in valid_txt:
                return False, f"{spec.op} requires text column in {path.target_table}, got '{spec.value_col}'", path.num_hops
            if spec.op == "TextSemantic" and not self.schema.tables[path.target_table].get("pkey"):
                return False, f"TextSemantic requires primary key on {path.target_table}", path.num_hops
            return True, "", path.num_hops

        if not spec.path_id or spec.path_id not in self.schema.join_paths:
            return False, f"Unknown path_id '{spec.path_id}'", 0
        path = self.schema.join_paths[spec.path_id]

        # Check temporal requirement for temporal-only operators
        needs_time = spec.op in ("ExpDecayAgg", "BurstRatio", "LagDiff", "RecencyStats", "TemporalSlope", "LastKStats")
        if needs_time and not path.target_time_col:
            return False, f"Op '{spec.op}' requires a temporal join path (target_time_col is None)", path.num_hops

        # Validate value_col based on operator
        if spec.op in ("WindowAgg", "ExpDecayAgg", "BurstRatio", "LagDiff", "PeerRelative"):
            if spec.agg in ("count", "rate_ratio"):
                pass  # value_col optional
            elif spec.agg == "count_distinct":
                valid_cols = set(path.numeric_cols + path.categorical_cols + path.id_cols)
                if not spec.value_col or spec.value_col not in valid_cols:
                    return False, f"count_distinct requires valid column in {path.target_table}", path.num_hops
            elif spec.agg == "share_match":
                if not spec.filter_pred:
                    return False, "WindowAgg(share_match) requires filter_pred", path.num_hops
            else:
                if not spec.value_col or spec.value_col not in path.numeric_cols:
                    return False, f"Op {spec.op}({spec.agg}) requires numeric column in {path.target_table}, got '{spec.value_col}'", path.num_hops
        elif spec.op in ("TemporalSlope", "LastKStats"):
            if not spec.value_col or spec.value_col not in path.numeric_cols:
                return False, f"Op {spec.op} requires numeric column in {path.target_table}, got '{spec.value_col}'", path.num_hops
        elif spec.op == "DiversityStats":
            valid_cat = set(path.categorical_cols + path.id_cols)
            if not spec.value_col or spec.value_col not in valid_cat:
                return False, f"DiversityStats requires categorical/id column in {path.target_table}, got '{spec.value_col}'", path.num_hops

        # Validate windows
        if spec.op in ("BurstRatio", "LagDiff"):
            ws = spec.short_window_days or 14
            wl = spec.long_window_days or 90
            if ws >= wl:
                return False, f"short_window_days ({ws}) must be < long_window_days ({wl})", path.num_hops
        if spec.op == "ExpDecayAgg":
            if (spec.half_life_days or 30.0) <= 0:
                return False, "half_life_days must be > 0", path.num_hops
        if spec.op == "LastKStats":
            k = spec.last_k or 5
            if k < 1 or k > 50:
                return False, f"last_k must be in [1, 50], got {k}", path.num_hops

        # Validate optional filter predicate
        if spec.filter_pred is not None:
            fp = spec.filter_pred
            if fp.op not in VALID_FILTER_OPS:
                return False, f"Invalid filter op '{fp.op}'", path.num_hops
            all_cols = set(path.numeric_cols + path.categorical_cols + path.id_cols)
            if fp.column not in all_cols:
                return False, f"Filter column '{fp.column}' not in {path.target_table}", path.num_hops
            if fp.op in (">", ">=", "<", "<=") and fp.column not in path.numeric_cols:
                return False, f"Numeric filter op '{fp.op}' requires numeric column '{fp.column}'", path.num_hops
            if fp.op == "in" and (not isinstance(fp.value, list) or len(fp.value) == 0):
                return False, "Filter op 'in' requires non-empty list value", path.num_hops

        return True, "", path.num_hops

    def _build_filter_expr(self, fp: Optional[FilterPredicate], alias: str, path: JoinPath) -> Optional[str]:
        if fp is None:
            return None
        col_ref = f"{alias}.{_q(fp.column)}"
        if fp.op == "is_not_null":
            return f"({col_ref} IS NOT NULL)"
        if fp.op == "is_null":
            return f"({col_ref} IS NULL)"
        is_num = fp.column in path.numeric_cols and not isinstance(fp.value, str)
        if fp.op == "in":
            if is_num:
                vals = ", ".join(_sql_literal(v) for v in fp.value)
                return f"(TRY_CAST({col_ref} AS DOUBLE) IN ({vals}))"
            vals = ", ".join(_sql_literal(str(v)) for v in fp.value)
            return f"(CAST({col_ref} AS VARCHAR) IN ({vals}))"
        if fp.op in (">", ">=", "<", "<="):
            try:
                num_val = float(fp.value)
            except Exception:
                return None
            return f"(TRY_CAST({col_ref} AS DOUBLE) {fp.op} {num_val})"
        # = or !=
        if is_num:
            try:
                num_val = float(fp.value)
                return f"(TRY_CAST({col_ref} AS DOUBLE) {fp.op} {num_val})"
            except Exception:
                pass
        return f"(CAST({col_ref} AS VARCHAR) {fp.op} {_sql_literal(str(fp.value))})"

    def _build_pit_joined_cte(
        self,
        anchor_table: str,
        path: JoinPath,
        window_days: Optional[int],
        filter_pred: Optional[FilterPredicate] = None,
        extra_cols: Optional[List[str]] = None,
    ) -> Tuple[str, str, Optional[str]]:
        """Build a 100% PIT-safe joined CTE (`__pit_rows`) scoped to entities present in anchor_table.

        EVERY timestamped hop enforces `hop.time_col <= a.__cutoff_ts`!
        Returns (cte_sql, target_alias, effective_ts_expr).
        """
        h0 = path.hops[0]
        # Pre-filter hop-0 table to relevant entities in anchor_table for massive DuckDB speedup
        if h0.direction == "reverse_fk":
            scoped_h0_where = (
                f"{_q(h0.to_col)} IN (SELECT DISTINCT __entity_id FROM {anchor_table})"
            )
            join0_cond = f"a.__entity_id = t0.{_q(h0.to_col)}"
        else:
            # Forward FK from entity table -> parent dimension table
            ent_pk = self.schema.tables[self.schema.entity_table].get("pkey")
            scoped_h0_where = "1=1"
            join0_cond = (
                f"a.__entity_id = e_src.{_q(ent_pk)} AND e_src.{_q(h0.from_col)} = t0.{_q(h0.to_col)}"
            )

        pit_preds: List[str] = []
        if h0.to_time_col:
            pit_preds.append(f"t0.{_q(h0.to_time_col)} <= a.__cutoff_ts")

        if path.num_hops == 1:
            target_alias = "t0"
            eff_ts = f"t0.{_q(h0.to_time_col)}" if h0.to_time_col else None
            join_clauses = []
            if h0.direction == "forward_fk":
                join_clauses.append(
                    f"JOIN {_q(self.schema.entity_table)} e_src ON a.__entity_id = e_src.{_q(self.schema.tables[self.schema.entity_table]['pkey'])}"
                )
                join_clauses.append(
                    f"JOIN __scoped_t0 t0 ON e_src.{_q(h0.from_col)} = t0.{_q(h0.to_col)}"
                )
            else:
                join_clauses.append(f"JOIN __scoped_t0 t0 ON {join0_cond}")
        else:
            h1 = path.hops[1]
            target_alias = "t1"
            if h1.to_time_col:
                pit_preds.append(f"t1.{_q(h1.to_time_col)} <= a.__cutoff_ts")
                eff_ts = f"t1.{_q(h1.to_time_col)}"
            elif h0.to_time_col:
                eff_ts = f"t0.{_q(h0.to_time_col)}"
            else:
                eff_ts = None

            join_clauses = []
            if h0.direction == "forward_fk":
                ent_pk = self.schema.tables[self.schema.entity_table]["pkey"]
                join_clauses.append(f"JOIN {_q(self.schema.entity_table)} e_src ON a.__entity_id = e_src.{_q(ent_pk)}")
                join_clauses.append(f"JOIN __scoped_t0 t0 ON e_src.{_q(h0.from_col)} = t0.{_q(h0.to_col)}")
            else:
                join_clauses.append(f"JOIN __scoped_t0 t0 ON {join0_cond}")
            join_clauses.append(
                f"JOIN {_q(h1.to_table)} t1 ON t0.{_q(h1.from_col)} = t1.{_q(h1.to_col)}"
            )

        if window_days is not None and eff_ts is not None:
            pit_preds.append(f"{eff_ts} > a.__cutoff_ts - INTERVAL '{int(window_days)} days'")

        if filter_pred is not None:
            fexpr = self._build_filter_expr(filter_pred, target_alias, path)
            if fexpr:
                pit_preds.append(fexpr)

        where_sql = " AND ".join(pit_preds) if pit_preds else "1=1"
        sel_cols = ["a.__row_id", "a.__entity_id", "a.__cutoff_ts"]
        if eff_ts is not None:
            sel_cols.append(f"{eff_ts} AS __ev_ts")
            sel_cols.append(f"EXTRACT(EPOCH FROM (a.__cutoff_ts - {eff_ts})) / 86400.0 AS __age_days")
        for expr in (extra_cols or []):
            sel_cols.append(expr)

        cte_sql = f"""
        WITH __scoped_t0 AS (
            SELECT * FROM {_q(h0.to_table)} WHERE {scoped_h0_where}
        ),
        __pit_rows AS (
            SELECT {', '.join(sel_cols)}
            FROM {anchor_table} a
            {' '.join(join_clauses)}
            WHERE {where_sql}
        )
        """
        return cte_sql, target_alias, eff_ts

    def _tie_break_order_cols(
        self, path: JoinPath, target_alias: str
    ) -> Tuple[List[str], List[str]]:
        """Deterministic secondary ordering columns for window functions (LastKStats, RecencyStats).

        Guarantees that equal-timestamp records sort identically across arbitrary physical
        truncations D_{<= t_c}, row shuffles, and DuckDB thread schedules, making every
        compiled operator a strictly deterministic pure function of the historical prefix.
        """
        extra_select: List[str] = []
        order_aliases: List[str] = []
        tgt_info = self.schema.tables.get(path.target_table, {})
        tgt_pk = tgt_info.get("pkey")
        if tgt_pk:
            extra_select.append(f"{target_alias}.{_q(tgt_pk)} AS __tie_pk")
            order_aliases.append("__tie_pk")
        else:
            cand_cols = sorted(
                set(path.id_cols + path.numeric_cols + path.categorical_cols)
            )[:8]
            if cand_cols:
                parts = [
                    f"COALESCE(CAST({target_alias}.{_q(c)} AS VARCHAR), '')"
                    for c in cand_cols
                ]
                expr = parts[0] if len(parts) == 1 else f"CONCAT_WS('|', {', '.join(parts)})"
                extra_select.append(f"{expr} AS __tie_key")
                order_aliases.append("__tie_key")
        if path.num_hops == 2:
            h0_tbl = path.hops[0].to_table
            h0_pk = self.schema.tables.get(h0_tbl, {}).get("pkey")
            if h0_pk:
                extra_select.append(f"t0.{_q(h0_pk)} AS __tie_h0_pk")
                order_aliases.append("__tie_h0_pk")
        return extra_select, order_aliases

    def compile_sql(self, spec: CombinatorSpec, anchor_table: str = "__anchor_dev") -> str:
        """Compile a validated non-Composite CombinatorSpec into a PIT-safe DuckDB SQL query.

        Query ALWAYS returns exactly (len(anchor_table), 2) ordered by __row_id:
            (__row_id, <feature_name>)
        """
        if spec.op == "CompositeOp":
            raise ValueError("CompositeOp is materialized in-memory from parent features, not SQL.")
        fname = _q(spec.feature_name())

        # ---- 10. TextStats (Vectorized DuckDB PIT-safe free-text statistics on entity_self or 1/2-hop paths) ----
        if spec.op == "TextStats":
            def _text_metric_expr(col_sql: str) -> str:
                s_expr = f"CAST({col_sql} AS VARCHAR)"
                if spec.agg == "char_len":
                    return f"CASE WHEN {col_sql} IS NULL THEN NULL ELSE LENGTH({s_expr})::DOUBLE END"
                if spec.agg == "word_count":
                    return f"CASE WHEN {col_sql} IS NULL OR LENGTH(TRIM({s_expr})) = 0 THEN 0.0 ELSE ARRAY_LENGTH(STRING_SPLIT(TRIM({s_expr}), ' '))::DOUBLE END"
                if spec.agg == "digit_ratio":
                    return f"CASE WHEN {col_sql} IS NULL OR LENGTH({s_expr}) = 0 THEN NULL ELSE LENGTH(REGEXP_REPLACE({s_expr}, '[^0-9]', '', 'g'))::DOUBLE / GREATEST(LENGTH({s_expr})::DOUBLE, 1.0) END"
                if spec.agg == "upper_ratio":
                    return f"CASE WHEN {col_sql} IS NULL OR LENGTH({s_expr}) = 0 THEN NULL ELSE LENGTH(REGEXP_REPLACE({s_expr}, '[^A-Z]', '', 'g'))::DOUBLE / GREATEST(LENGTH({s_expr})::DOUBLE, 1.0) END"
                # non_null_rate
                return f"CASE WHEN {col_sql} IS NOT NULL AND LENGTH(TRIM({s_expr})) > 0 THEN 1.0 ELSE 0.0 END"

            if spec.path_id in ("entity_self", self.schema.entity_table):
                ent_tbl = self.schema.entity_table
                ent_pk = self.schema.tables[ent_tbl].get("pkey")
                ent_tcol = self.schema.tables[ent_tbl].get("time_col")
                pit_ent = f"AND e.{_q(ent_tcol)} <= a.__cutoff_ts" if ent_tcol else ""
                m_expr = _text_metric_expr(f"e.{_q(spec.value_col)}")
                return f"""
                SELECT a.__row_id, ({m_expr})::DOUBLE AS {fname}
                FROM {anchor_table} a
                LEFT JOIN {_q(ent_tbl)} e ON a.__entity_id = e.{_q(ent_pk)} {pit_ent}
                ORDER BY a.__row_id
                """
            path = self.schema.join_paths[spec.path_id]
            target_alias = "t0" if path.num_hops == 1 else "t1"
            m_expr = _text_metric_expr(f"{target_alias}.{_q(spec.value_col)}")
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                extra_cols=[f"({m_expr}) AS __tv"],
            )
            return f"""
            {cte},
            __agg AS (
                SELECT __row_id, AVG(__tv)::DOUBLE AS __feat FROM __pit_rows GROUP BY __row_id
            )
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 11. TextSemantic (Strictly Per-Anchor PIT Expanding-Checkpoint TF-IDF + 4-D SVD) ----
        if spec.op == "TextSemantic":
            sem_col_map = {
                "svd0": ("svd0", "AVG"),
                "svd1": ("svd1", "AVG"),
                "svd2": ("svd2", "AVG"),
                "svd3": ("svd3", "AVG"),
                "svd0_std": ("svd0", "STDDEV_SAMP"),
                "svd1_std": ("svd1", "STDDEV_SAMP"),
                "tfidf_norm": ("tfidf_norm", "AVG"),
            }
            sem_col, agg_fn = sem_col_map[spec.agg]
            if spec.path_id in ("entity_self", self.schema.entity_table):
                ent_tbl = self.schema.entity_table
                ent_pk = self.schema.tables[ent_tbl].get("pkey")
                ent_tcol = self.schema.tables[ent_tbl].get("time_col")
                sem_tbl = _q(self.text_semantic_table_name(ent_tbl, str(spec.value_col)))
                ckpt_tbl = _q(self.text_semantic_ckpt_table_name(ent_tbl, str(spec.value_col)))
                pit_ent = f"AND e.{_q(ent_tcol)} <= a.__cutoff_ts" if ent_tcol else ""
                return f"""
                WITH __a_ckpt AS (
                    SELECT a.__row_id, a.__entity_id, a.__cutoff_ts,
                           (SELECT MAX(c.__ckpt_id) FROM {ckpt_tbl} c WHERE c.__ckpt_ts <= a.__cutoff_ts) AS __ckpt_id
                    FROM {anchor_table} a
                )
                SELECT a.__row_id, ts.{_q(sem_col)}::DOUBLE AS {fname}
                FROM __a_ckpt a
                LEFT JOIN {_q(ent_tbl)} e ON a.__entity_id = e.{_q(ent_pk)} {pit_ent}
                LEFT JOIN {sem_tbl} ts ON e.{_q(ent_pk)} = ts.__pk AND a.__ckpt_id = ts.__ckpt_id
                ORDER BY a.__row_id
                """
            path = self.schema.join_paths[spec.path_id]
            target_alias = "t0" if path.num_hops == 1 else "t1"
            target_pk = self.schema.tables[path.target_table].get("pkey")
            sem_tbl = _q(self.text_semantic_table_name(path.target_table, str(spec.value_col)))
            ckpt_tbl = _q(self.text_semantic_ckpt_table_name(path.target_table, str(spec.value_col)))
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                extra_cols=[f"{target_alias}.{_q(target_pk)} AS __target_pk"],
            )
            return f"""
            {cte},
            __a_ckpt AS (
                SELECT a.__row_id,
                       (SELECT MAX(c.__ckpt_id) FROM {ckpt_tbl} c WHERE c.__ckpt_ts <= a.__cutoff_ts) AS __ckpt_id
                FROM {anchor_table} a
            ),
            __agg AS (
                SELECT p.__row_id, {agg_fn}(ts.{_q(sem_col)})::DOUBLE AS __feat
                FROM __pit_rows p
                JOIN __a_ckpt ac ON p.__row_id = ac.__row_id
                JOIN {sem_tbl} ts ON p.__target_pk = ts.__pk AND ac.__ckpt_id = ts.__ckpt_id
                WHERE ts.{_q(sem_col)} IS NOT NULL
                GROUP BY p.__row_id
            )
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        path = self.schema.join_paths[spec.path_id]
        target_alias = "t0" if path.num_hops == 1 else "t1"
        val_expr = (
            f"TRY_CAST({target_alias}.{_q(spec.value_col)} AS DOUBLE)"
            if spec.value_col and spec.value_col in path.numeric_cols
            else (f"CAST({target_alias}.{_q(spec.value_col)} AS VARCHAR)" if spec.value_col else "1.0")
        )

        # ---- 1. WindowAgg ----
        if spec.op == "WindowAgg":
            if spec.agg == "share_match":
                # Needs both unfiltered total and filtered numerator
                fexpr = self._build_filter_expr(spec.filter_pred, target_alias, path) or "1=1"
                cte, _, _ = self._build_pit_joined_cte(
                    anchor_table, path, spec.window_days, filter_pred=None,
                    extra_cols=[f"CASE WHEN {fexpr} THEN 1.0 ELSE 0.0 END AS __m"],
                )
                agg_sql = "AVG(__m)"
                default_val = "NULL"
            else:
                cte, _, _ = self._build_pit_joined_cte(
                    anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                    extra_cols=[f"{val_expr} AS __v"] if spec.value_col else [],
                )
                agg_map = {
                    "count": "COUNT(*)::DOUBLE",
                    "count_distinct": "COUNT(DISTINCT __v)::DOUBLE",
                    "sum": "SUM(__v)::DOUBLE",
                    "mean": "AVG(__v)::DOUBLE",
                    "std": "STDDEV_SAMP(__v)::DOUBLE",
                    "min": "MIN(__v)::DOUBLE",
                    "max": "MAX(__v)::DOUBLE",
                    "median": "MEDIAN(__v)::DOUBLE",
                    "q90": "QUANTILE_CONT(__v, 0.9)::DOUBLE",
                }
                agg_sql = agg_map[spec.agg]
                default_val = "0.0" if spec.agg in ("count", "count_distinct") else "NULL"
            return f"""
            {cte},
            __agg AS (
                SELECT __row_id, {agg_sql} AS __feat FROM __pit_rows GROUP BY __row_id
            )
            SELECT a.__row_id, COALESCE(g.__feat, {default_val}) AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 2. ExpDecayAgg ----
        if spec.op == "ExpDecayAgg":
            hl = float(spec.half_life_days or 30.0)
            # Optional cap window at 6 * half_life for speed (exp(-6 ln 2) = 0.015) unless window_days specified
            cap_w = spec.window_days if spec.window_days is not None else max(30, int(round(hl * 8)))
            extra = [f"EXP(-0.69314718056 * GREATEST(__age_days, 0.0) / {hl}) AS __w"]
            # Use raw age expr inside __pit_rows? Wait: __age_days is an alias in __pit_rows, so compute __w in __agg!
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, cap_w, filter_pred=spec.filter_pred,
                extra_cols=[f"{val_expr} AS __v"] if spec.value_col else [],
            )
            w_expr = f"EXP(-0.69314718056 * GREATEST(__age_days, 0.0) / {hl})"
            if spec.agg == "count":
                agg_sql = f"SUM({w_expr})::DOUBLE"
                default_val = "0.0"
            elif spec.agg == "sum":
                agg_sql = f"SUM({w_expr} * COALESCE(__v, 0.0))::DOUBLE"
                default_val = "0.0"
            else:  # weighted mean
                agg_sql = f"(SUM(CASE WHEN __v IS NOT NULL THEN {w_expr} * __v ELSE 0.0 END) / NULLIF(SUM(CASE WHEN __v IS NOT NULL THEN {w_expr} ELSE 0.0 END), 0.0))::DOUBLE"
                default_val = "NULL"
            return f"""
            {cte},
            __agg AS (
                SELECT __row_id, {agg_sql} AS __feat FROM __pit_rows GROUP BY __row_id
            )
            SELECT a.__row_id, COALESCE(g.__feat, {default_val}) AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 3. BurstRatio & 4. LagDiff ----
        if spec.op in ("BurstRatio", "LagDiff"):
            ws = int(spec.short_window_days or 14)
            wl = int(spec.long_window_days or 90)
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, wl, filter_pred=spec.filter_pred,
                extra_cols=[f"{val_expr} AS __v"] if spec.value_col else [],
            )
            if spec.op == "BurstRatio":
                if spec.agg == "count":
                    agg_sql = (
                        f"(SUM(CASE WHEN __age_days <= {ws} THEN 1.0 ELSE 0.0 END) + 0.5) / "
                        f"(COUNT(*)::DOUBLE + 1.0)"
                    )
                elif spec.agg == "rate_ratio":
                    scale = float(wl) / float(ws)
                    agg_sql = (
                        f"((SUM(CASE WHEN __age_days <= {ws} THEN 1.0 ELSE 0.0 END) * {scale} + 0.5) / "
                        f"(COUNT(*)::DOUBLE + 1.0))"
                    )
                elif spec.agg == "sum":
                    agg_sql = (
                        f"SUM(CASE WHEN __age_days <= {ws} THEN COALESCE(__v, 0.0) ELSE 0.0 END) / "
                        f"(NULLIF(ABS(SUM(COALESCE(__v, 0.0))), 0.0) + 1e-6)"
                    )
                else:  # mean ratio
                    agg_sql = (
                        f"AVG(CASE WHEN __age_days <= {ws} THEN __v ELSE NULL END) / "
                        f"(NULLIF(ABS(AVG(__v)), 0.0) + 1e-6)"
                    )
                default_val = "NULL"
            else:  # LagDiff: recent [0, ws] minus prior (ws, wl]
                if spec.agg == "count":
                    # Normalize both to daily rates so difference is window-scale-invariant
                    agg_sql = (
                        f"(SUM(CASE WHEN __age_days <= {ws} THEN 1.0 ELSE 0.0 END) / {float(ws)}) - "
                        f"(SUM(CASE WHEN __age_days > {ws} THEN 1.0 ELSE 0.0 END) / {float(wl - ws)})"
                    )
                    default_val = "0.0"
                elif spec.agg == "sum":
                    agg_sql = (
                        f"(SUM(CASE WHEN __age_days <= {ws} THEN COALESCE(__v, 0.0) ELSE 0.0 END) / {float(ws)}) - "
                        f"(SUM(CASE WHEN __age_days > {ws} THEN COALESCE(__v, 0.0) ELSE 0.0 END) / {float(wl - ws)})"
                    )
                    default_val = "0.0"
                else:  # mean diff
                    agg_sql = (
                        f"AVG(CASE WHEN __age_days <= {ws} THEN __v ELSE NULL END) - "
                        f"AVG(CASE WHEN __age_days > {ws} THEN __v ELSE NULL END)"
                    )
                    default_val = "NULL"
            return f"""
            {cte},
            __agg AS (
                SELECT __row_id, ({agg_sql})::DOUBLE AS __feat FROM __pit_rows GROUP BY __row_id
            )
            SELECT a.__row_id, COALESCE(g.__feat, {default_val}) AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 5. RecencyStats ----
        if spec.op == "RecencyStats":
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred, extra_cols=[]
            )
            if spec.agg == "days_since_last":
                agg_body = "SELECT __row_id, MIN(__age_days)::DOUBLE AS __feat FROM __pit_rows GROUP BY __row_id"
            elif spec.agg == "days_since_first":
                agg_body = "SELECT __row_id, MAX(__age_days)::DOUBLE AS __feat FROM __pit_rows GROUP BY __row_id"
            elif spec.agg == "active_span_days":
                agg_body = "SELECT __row_id, (MAX(__age_days) - MIN(__age_days))::DOUBLE AS __feat FROM __pit_rows GROUP BY __row_id"
            elif spec.agg == "event_rate":
                agg_body = "SELECT __row_id, (COUNT(*)::DOUBLE / (MAX(__age_days) - MIN(__age_days) + 1.0))::DOUBLE AS __feat FROM __pit_rows GROUP BY __row_id"
            else:
                # Inter-arrival statistics via LAG window function (strict deterministic tie-breaking)
                tie_sel, tie_ord = self._tie_break_order_cols(path, target_alias)
                cte, _, _ = self._build_pit_joined_cte(
                    anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                    extra_cols=tie_sel if tie_sel else None,
                )
                order_clause = ", ".join(["__ev_ts ASC"] + [f"{c} ASC NULLS LAST" for c in tie_ord])
                stat_expr = {
                    "inter_arrival_mean": "AVG(__gap)",
                    "inter_arrival_std": "STDDEV_SAMP(__gap)",
                    "inter_arrival_cv": "STDDEV_SAMP(__gap) / (NULLIF(AVG(__gap), 0.0) + 1e-6)",
                }[spec.agg]
                return f"""
                {cte},
                __gaps AS (
                    SELECT __row_id,
                           EXTRACT(EPOCH FROM (__ev_ts - LAG(__ev_ts) OVER (PARTITION BY __row_id ORDER BY {order_clause}))) / 86400.0 AS __gap
                    FROM __pit_rows
                ),
                __agg AS (
                    SELECT __row_id, ({stat_expr})::DOUBLE AS __feat
                    FROM __gaps
                    WHERE __gap IS NOT NULL AND __gap >= 0.0
                    GROUP BY __row_id
                )
                SELECT a.__row_id, g.__feat AS {fname}
                FROM {anchor_table} a
                LEFT JOIN __agg g ON a.__row_id = g.__row_id
                ORDER BY a.__row_id
                """
            return f"""
            {cte},
            __agg AS ({agg_body})
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 6. TemporalSlope ----
        if spec.op == "TemporalSlope":
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                extra_cols=[f"{val_expr} AS __v"],
            )
            # Negative age_days increases forward in time, so REGR_SLOPE(__v, -__age_days) is rate per day
            return f"""
            {cte},
            __agg AS (
                SELECT __row_id,
                       CASE WHEN COUNT(__v) >= 3 THEN REGR_SLOPE(__v, -__age_days)::DOUBLE ELSE NULL END AS __feat
                FROM __pit_rows
                WHERE __v IS NOT NULL
                GROUP BY __row_id
            )
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 7. LastKStats ----
        if spec.op == "LastKStats":
            k = int(spec.last_k or 5)
            cap_k = max(k * 2, 4) if spec.agg == "trend_last_vs_prev" else k
            tie_sel, tie_ord = self._tie_break_order_cols(path, target_alias)
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                extra_cols=[f"{val_expr} AS __v"] + tie_sel,
            )
            order_clause = ", ".join(
                ["__ev_ts DESC"] + [f"{c} DESC NULLS LAST" for c in tie_ord] + ["__v DESC NULLS LAST"]
            )
            if spec.agg == "trend_last_vs_prev":
                agg_expr = (
                    f"AVG(CASE WHEN __rn <= {k} THEN __v ELSE NULL END) - "
                    f"AVG(CASE WHEN __rn > {k} AND __rn <= {cap_k} THEN __v ELSE NULL END)"
                )
            else:
                agg_expr = {
                    "mean": "AVG(__v)",
                    "std": "STDDEV_SAMP(__v)",
                    "min": "MIN(__v)",
                    "max": "MAX(__v)",
                }[spec.agg]
            return f"""
            {cte},
            __ranked AS (
                SELECT __row_id, __v,
                       ROW_NUMBER() OVER (PARTITION BY __row_id ORDER BY {order_clause}) AS __rn
                FROM __pit_rows
                WHERE __v IS NOT NULL
            ),
            __agg AS (
                SELECT __row_id, ({agg_expr})::DOUBLE AS __feat
                FROM __ranked
                WHERE __rn <= {cap_k}
                GROUP BY __row_id
            )
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 8. DiversityStats ----
        if spec.op == "DiversityStats":
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                extra_cols=[f"CAST({target_alias}.{_q(spec.value_col)} AS VARCHAR) AS __cat"],
            )
            if spec.agg == "distinct_count":
                agg_body = "SELECT __row_id, COUNT(DISTINCT __cat)::DOUBLE AS __feat FROM __pit_rows WHERE __cat IS NOT NULL GROUP BY __row_id"
                default_val = "0.0"
                return f"""
                {cte},
                __agg AS ({agg_body})
                SELECT a.__row_id, COALESCE(g.__feat, {default_val}) AS {fname}
                FROM {anchor_table} a
                LEFT JOIN __agg g ON a.__row_id = g.__row_id
                ORDER BY a.__row_id
                """
            if spec.agg == "distinct_ratio":
                agg_body = "SELECT __row_id, (COUNT(DISTINCT __cat)::DOUBLE / NULLIF(COUNT(__cat)::DOUBLE, 0.0))::DOUBLE AS __feat FROM __pit_rows WHERE __cat IS NOT NULL GROUP BY __row_id"
                return f"""
                {cte},
                __agg AS ({agg_body})
                SELECT a.__row_id, g.__feat AS {fname}
                FROM {anchor_table} a
                LEFT JOIN __agg g ON a.__row_id = g.__row_id
                ORDER BY a.__row_id
                """
            # shannon_entropy or top1_share
            metric_expr = (
                "-SUM(__p * LN(GREATEST(__p, 1e-12)))"
                if spec.agg == "shannon_entropy"
                else "MAX(__p)"
            )
            return f"""
            {cte},
            __cat_cnt AS (
                SELECT __row_id, __cat, COUNT(*)::DOUBLE AS __c
                FROM __pit_rows
                WHERE __cat IS NOT NULL
                GROUP BY __row_id, __cat
            ),
            __cat_prob AS (
                SELECT __row_id, __c / SUM(__c) OVER (PARTITION BY __row_id) AS __p
                FROM __cat_cnt
            ),
            __agg AS (
                SELECT __row_id, ({metric_expr})::DOUBLE AS __feat
                FROM __cat_prob
                GROUP BY __row_id
            )
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        # ---- 9. PeerRelative (strictly PIT per cutoff_ts) ----
        if spec.op == "PeerRelative":
            cte, _, _ = self._build_pit_joined_cte(
                anchor_table, path, spec.window_days, filter_pred=spec.filter_pred,
                extra_cols=[f"{val_expr} AS __v"],
            )
            rel_expr = {
                "zscore": "(e.__ent_val - p.__peer_mean) / (NULLIF(p.__peer_std, 0.0) + 1e-6)",
                "ratio_to_global": "e.__ent_val / (NULLIF(ABS(p.__peer_mean), 0.0) + 1e-6)",
                "diff_from_global": "e.__ent_val - p.__peer_mean",
            }[spec.agg]
            return f"""
            {cte},
            __ent AS (
                SELECT __row_id, __cutoff_ts, AVG(__v)::DOUBLE AS __ent_val
                FROM __pit_rows
                WHERE __v IS NOT NULL
                GROUP BY __row_id, __cutoff_ts
            ),
            __peers AS (
                SELECT __cutoff_ts,
                       AVG(__ent_val)::DOUBLE AS __peer_mean,
                       STDDEV_SAMP(__ent_val)::DOUBLE AS __peer_std
                FROM __ent
                GROUP BY __cutoff_ts
            ),
            __agg AS (
                SELECT e.__row_id, ({rel_expr})::DOUBLE AS __feat
                FROM __ent e
                JOIN __peers p ON e.__cutoff_ts = p.__cutoff_ts
            )
            SELECT a.__row_id, g.__feat AS {fname}
            FROM {anchor_table} a
            LEFT JOIN __agg g ON a.__row_id = g.__row_id
            ORDER BY a.__row_id
            """

        raise ValueError(f"Unhandled op: {spec.op}")

    def materialize(
        self,
        spec: CombinatorSpec,
        con: duckdb.DuckDBPyConnection,
        anchor_table: str,
        existing_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """Materialize a CombinatorSpec into a float32 1-D numpy array aligned with anchor_table.__row_id."""
        if spec.op == "CompositeOp":
            assert existing_df is not None
            x = existing_df[spec.left_feat].to_numpy(dtype=np.float64)
            y = existing_df[spec.right_feat].to_numpy(dtype=np.float64)
            if spec.agg == "ratio":
                out = x / (np.abs(y) + 1e-6)
            elif spec.agg == "diff":
                out = x - y
            elif spec.agg == "sum":
                out = x + y
            elif spec.agg == "product":
                out = x * y
            elif spec.agg == "log_ratio":
                out = np.log1p(np.maximum(x, 0.0)) - np.log1p(np.maximum(y, 0.0))
            else:
                raise ValueError(f"Unknown CompositeOp agg: {spec.agg}")
            out = np.where(np.isfinite(out), out, np.nan).astype(np.float32)
            return out

        sql = self.compile_sql(spec, anchor_table=anchor_table)
        try:
            res = con.execute(sql).fetchnumpy()
        except Exception:
            try:
                con.execute("SET disabled_optimizers = 'top_n_window_elimination,filter_pushdown'")
                res = con.execute(sql).fetchnumpy()
            finally:
                try:
                    con.execute("SET disabled_optimizers = 'top_n_window_elimination'")
                except Exception:
                    pass
        col_key = spec.feature_name()
        vals = np.asarray(res[col_key], dtype=np.float64)
        vals = np.where(np.isfinite(vals), vals, np.nan).astype(np.float32)
        return vals
