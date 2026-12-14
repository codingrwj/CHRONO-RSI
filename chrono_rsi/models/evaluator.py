"""Walk-forward & held-out multi-backbone tabular evaluator (LightGBM, CatBoost, XGBoost, MLP)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.stats.martingale_gate import (
    aggregate_entity_envelope_gains,
    bounded_paired_loss_diff,
    build_f0_entity_pairs,
    compute_paired_swap_diffs_and_envelopes,
    envelope_normalized_paired_diffs,
    globally_convex_envelope_diffs,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")


@dataclass
class FoldEvalResult:
    fold_id: int
    metric: float
    val_idx: np.ndarray
    block_ids: np.ndarray
    preds: np.ndarray
    best_iteration: int
    raw_margins: Optional[np.ndarray] = None
    fit_idx: Optional[np.ndarray] = None
    es_idx: Optional[np.ndarray] = None
    fit_margins: Optional[np.ndarray] = None
    es_margins: Optional[np.ndarray] = None
    huber_delta: Optional[float] = None
    adapter_preds_va: Optional[np.ndarray] = None  # H_{r-1}-measurable raw 1-D adapter u_j = h_i(f_i(x_j)) on E_r
    prior_env_rms: Optional[float] = None          # Strictly H_{r-1}-measurable envelope RMS estimated on es_idx subset E_{<r}


@dataclass
class WalkForwardResult:
    fold_results: List[FoldEvalResult]
    mean_metric: float
    official_val_metric: float  # metric on final fold (= official val split)
    mean_loss: float
    feature_importances: Dict[str, float] = field(default_factory=dict)

    def compare_against_base(
        self,
        base: "WalkForwardResult",
        ctx: RelBenchTaskContext,
    ) -> Tuple[List[float], List[float], float]:
        """Compute chronological block gains, fold gains, and official val metric gain vs `base`."""
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        block_gains: List[float] = []
        fold_gains: List[float] = []

        for f_base, f_cand in zip(base.fold_results, self.fold_results):
            y_f = y_all[f_cand.val_idx]
            diffs = bounded_paired_loss_diff(
                y_f,
                f_base.preds,
                f_cand.preds,
                task_type=ctx.task_type,
                reg_scale=ctx.nmae_std,
            )
            fold_gains.append(float(np.mean(diffs)))
            n_b = int(f_cand.block_ids.max()) + 1 if len(f_cand.block_ids) > 0 else 0
            for b in range(n_b):
                m = f_cand.block_ids == b
                if np.any(m):
                    block_gains.append(float(np.mean(diffs[m])))

        if ctx.higher_is_better:
            val_gain = float(self.official_val_metric - base.official_val_metric)
        else:
            val_gain = float(base.official_val_metric - self.official_val_metric)
        return block_gains, fold_gains, val_gain

    def compare_against_base_envelope(
        self,
        base: "WalkForwardResult",
        ctx: RelBenchTaskContext,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], float]:
        """Compute entity-level paired loss reductions S_e and exact envelopes W_e >= |S_e|.

        Returns (active_entity_S_e, active_entity_W_e, all_entity_raw_means, fold_gains, official_val_gain).
        """
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        ent_all = ctx.dev_df["__entity_id"].to_numpy()
        ts_all = pd.to_datetime(ctx.dev_df["__cutoff_ts"]).to_numpy(dtype="datetime64[ns]").view("i8")

        d_parts: List[np.ndarray] = []
        m_parts: List[np.ndarray] = []
        e_parts: List[np.ndarray] = []
        t_parts: List[np.ndarray] = []
        fold_gains: List[float] = []

        for f_base, f_cand in zip(base.fold_results, self.fold_results):
            if len(f_cand.val_idx) == 0:
                fold_gains.append(0.0)
                continue
            y_f = y_all[f_cand.val_idx]
            if f_base.raw_margins is not None and f_cand.raw_margins is not None:
                d_f, m_f = globally_convex_envelope_diffs(
                    y_f,
                    f_base.raw_margins,
                    f_cand.raw_margins,
                    task_type=ctx.task_type,
                    huber_delta=f_base.huber_delta,
                )
            else:
                d_f, m_f = envelope_normalized_paired_diffs(
                    y_f, f_base.preds, f_cand.preds, task_type=ctx.task_type, reg_scale=ctx.nmae_std
                )
            fold_gains.append(float(np.mean(d_f)))
            d_parts.append(d_f)
            m_parts.append(m_f)
            e_parts.append(ent_all[f_cand.val_idx])
            t_parts.append(ts_all[f_cand.val_idx])

        if d_parts:
            ent_s, ent_w, raw_means = aggregate_entity_envelope_gains(
                np.concatenate(e_parts),
                np.concatenate(t_parts),
                np.concatenate(d_parts),
                np.concatenate(m_parts),
            )
        else:
            empty = np.empty(0, dtype=np.float64)
            ent_s, ent_w, raw_means = empty, empty, empty

        if ctx.higher_is_better:
            val_gain = float(self.official_val_metric - base.official_val_metric)
        else:
            val_gain = float(base.official_val_metric - self.official_val_metric)
        return ent_s, ent_w, raw_means, fold_gains, val_gain

    def compare_against_base_paired_swap(
        self,
        base: "WalkForwardResult",
        ctx: RelBenchTaskContext,
        pair_seed: int = 42,
        match_base_margin: bool = True,
        use_exact_abs_env: bool = True,
        exact_ts_match: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], float, Optional[float]]:
        """Exact Paired-Swap Frozen-Base Comparison over Prognostic-Matched Disjoint Pairs (Lemma 1 & Theorem 1 v10).

        - Pairs disjoint fresh entities (a_p, b_p) in E_r strictly from sigma(H_{r-1}, X_base) metadata:
          exact walk-forward fold signature + prognostic frozen base margin z_base (when `match_base_margin=True`,
          Hansen 2008; ZERO label Y access, ZERO candidate f_i access!).
        - Evaluates exact anti-symmetric Paired-Swap risk reductions D_p and exact swap-invariant envelopes
          |D_p| (when `use_exact_abs_env=True`, exact U_r-measurable without worst-case slack!) or M_p >= |D_p|.
        - Returns `(pair_D, pair_env, pair_D_all, fold_gains, val_gain, prior_rms_w)`.
        """
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        ent_all = ctx.dev_df["__entity_id"].to_numpy()
        ts_all = pd.to_datetime(ctx.dev_df["__cutoff_ts"]).to_numpy(dtype="datetime64[ns]").view("i8")

        y_parts: List[np.ndarray] = []
        zb_parts: List[np.ndarray] = []
        u_parts: List[np.ndarray] = []
        dlt_parts: List[np.ndarray] = []
        e_parts: List[np.ndarray] = []
        t_parts: List[np.ndarray] = []
        fid_parts: List[np.ndarray] = []
        prior_rms_list: List[float] = []

        for f_base, f_cand in zip(base.fold_results, self.fold_results):
            if len(f_cand.val_idx) == 0 or f_base.raw_margins is None:
                continue
            va_idx = f_cand.val_idx
            u_va = (
                f_cand.adapter_preds_va
                if f_cand.adapter_preds_va is not None
                else (
                    (f_cand.raw_margins - f_base.raw_margins)
                    if f_cand.raw_margins is not None
                    else np.zeros(len(va_idx), dtype=np.float64)
                )
            )
            h_dlt = (
                float(f_base.huber_delta)
                if (f_base.huber_delta is not None and float(f_base.huber_delta) > 0.0)
                else 1.0
            )
            y_parts.append(y_all[va_idx])
            zb_parts.append(np.asarray(f_base.raw_margins, dtype=np.float64))
            u_parts.append(np.asarray(u_va, dtype=np.float64))
            dlt_parts.append(np.full(len(va_idx), h_dlt, dtype=np.float64))
            e_parts.append(ent_all[va_idx])
            t_parts.append(ts_all[va_idx])
            fid_parts.append(np.full(len(va_idx), int(f_cand.fold_id), dtype=np.int32))
            if f_cand.prior_env_rms is not None and float(f_cand.prior_env_rms) > 1e-12:
                prior_rms_list.append(float(f_cand.prior_env_rms))

        n_folds = len(base.fold_results)
        fold_gains = [0.0] * n_folds
        if not y_parts:
            empty = np.empty(0, dtype=np.float64)
            val_gain = (
                float(self.official_val_metric - base.official_val_metric)
                if ctx.higher_is_better
                else float(base.official_val_metric - self.official_val_metric)
            )
            return empty, empty, empty, fold_gains, val_gain, None

        y_cat = np.concatenate(y_parts)
        zb_cat = np.concatenate(zb_parts)
        u_cat = np.concatenate(u_parts)
        dlt_cat = np.concatenate(dlt_parts)
        e_cat = np.concatenate(e_parts)
        t_cat = np.concatenate(t_parts)
        fid_cat = np.concatenate(fid_parts)

        pairs, _ = build_f0_entity_pairs(
            e_cat,
            t_cat,
            fid_cat,
            seed=pair_seed,
            z_base=zb_cat if match_base_margin else None,
            exact_ts_match=exact_ts_match,
        )
        d_pairs, m_pairs, fold_means = compute_paired_swap_diffs_and_envelopes(
            y_cat, zb_cat, u_cat, dlt_cat, pairs, task_type=ctx.task_type, fold_ids=fid_cat
        )

        # Populate EVERY walk-forward fold's exact Paired-Swap mean gain for fold-consistency gating!
        for f_idx, f_base in enumerate(base.fold_results):
            fk = int(f_base.fold_id)
            if fk in fold_means:
                fold_gains[f_idx] = float(fold_means[fk])

        # Exact swap-invariant |D_p| is strictly U_r-measurable (eliminates loose worst-case envelope slack!)
        env_pairs = np.abs(d_pairs) if use_exact_abs_env else m_pairs
        act = env_pairs > 1e-10
        d_act = d_pairs[act] if np.any(act) else np.empty(0, dtype=np.float64)
        e_act = env_pairs[act] if np.any(act) else np.empty(0, dtype=np.float64)
        # When using exact |D_p|, rely on pure causal 4-pair warmup (avoid scale mismatch with worst-case prior_rms)
        prior_rms = (
            None
            if use_exact_abs_env
            else (float(np.sqrt(np.mean(np.square(prior_rms_list)))) if prior_rms_list else None)
        )

        if ctx.higher_is_better:
            val_gain = float(self.official_val_metric - base.official_val_metric)
        else:
            val_gain = float(base.official_val_metric - self.official_val_metric)
        return d_act, e_act, d_pairs, fold_gains, val_gain, prior_rms


def _compute_primary_metric(y_true: np.ndarray, preds: np.ndarray, task_type: str) -> float:
    if len(y_true) == 0:
        return 0.5 if task_type == "binary_classification" else float("nan")
    if task_type == "binary_classification":
        if len(np.unique(y_true)) < 2:
            return 0.5
        return float(roc_auc_score(y_true, preds))
    return float(mean_absolute_error(y_true, preds))


def build_entity_cohort_partition(
    ctx: RelBenchTaskContext,
    num_eval_cohorts: int,
    warm_frac: float = 0.12,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically partition dev_df rows by entity_id into (1 + num_eval_cohorts) disjoint cohorts.

    Strictly F_0-measurable (depends ONLY on __entity_id and seed; ZERO label dependence!):
      - Cohort 0 (warm_frac ~ 12% of unique entities): dedicated warm-start residual-profiling cohort
        (NEVER used for e-value hypothesis testing).
      - Cohorts 1..num_eval_cohorts (remaining ~88% split equally across rounds):
        fresh, pairwise-disjoint entity cohorts E_1, ..., E_R so Round r's e-values are computed
        exclusively on entities whose labels were NEVER seen in H_{r-1} or fold model training!
    Returns int32 array `cohort_id` of shape (len(ctx.dev_df),) with values in {0, 1, ..., num_eval_cohorts}.
    """
    import hashlib

    ents = ctx.dev_df["__entity_id"].to_numpy()
    uniq = np.unique(ents)
    n_c = max(1, int(num_eval_cohorts))
    if len(uniq) < 2 * (n_c + 1):
        # Safety fallback if a tiny synthetic table has fewer entities than cohorts
        rng = np.random.default_rng(seed)
        row_u = rng.random(len(ents))
        out = np.zeros(len(ents), dtype=np.int32)
        non_warm = row_u >= warm_frac
        out[non_warm] = 1 + np.floor((row_u[non_warm] - warm_frac) / max(1.0 - warm_frac, 1e-6) * n_c).astype(np.int32)
        return np.clip(out, 0, n_c)

    # Deterministic entity-level hash in [0, 1)
    ent_to_cohort: Dict[Any, int] = {}
    for e in uniq:
        h = int(hashlib.md5(f"{seed}::{e}".encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)
        if h < warm_frac:
            ent_to_cohort[e] = 0
        else:
            c_idx = 1 + int(min(n_c - 1, ((h - warm_frac) / max(1.0 - warm_frac, 1e-6)) * n_c))
            ent_to_cohort[e] = c_idx
    return np.array([ent_to_cohort[e] for e in ents], dtype=np.int32)


class TabularEvaluator:
    """Fast deterministic multi-backbone evaluator with optional GPU acceleration."""

    def __init__(
        self,
        backbone: str = "lightgbm",  # lightgbm | catboost | xgboost | mlp
        seed: int = 42,
        n_jobs: int = 4,
        use_gpu: bool = False,
        n_estimators: int = 350,
        learning_rate: float = 0.05,
        wf_bag_seeds: int = 1,
    ):
        self.backbone = backbone.lower()
        self.seed = seed
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.wf_bag_seeds = max(1, int(wf_bag_seeds))

    def _fit_predict(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        task_type: str,
        fold_seed: int,
        X_te: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        reg_huber_delta: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], int, Dict[str, float]]:
        is_cls = task_type == "binary_classification"
        importances: Dict[str, float] = {}

        if self.backbone == "lightgbm":
            import lightgbm as lgb

            params = dict(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=fold_seed,
                n_jobs=self.n_jobs,
                verbose=-1,
                deterministic=True,
                force_col_wise=True,
            )
            if is_cls:
                model = lgb.LGBMClassifier(objective="binary", **params)
                eval_metric = "binary_logloss"
            elif reg_huber_delta is not None and float(reg_huber_delta) > 0.0:
                model = lgb.LGBMRegressor(objective="huber", alpha=float(reg_huber_delta), **params)
                eval_metric = "huber"
            else:
                model = lgb.LGBMRegressor(objective="regression_l1", **params)
                eval_metric = "l1"

            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric=eval_metric,
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            best_it = int(getattr(model, "best_iteration_", self.n_estimators) or self.n_estimators)
            if is_cls:
                va_pred = model.predict_proba(X_va)[:, 1]
                te_pred = model.predict_proba(X_te)[:, 1] if X_te is not None else None
            else:
                va_pred = model.predict(X_va)
                te_pred = model.predict(X_te) if X_te is not None else None

            if feature_names:
                imp = model.booster_.feature_importance(importance_type="gain")
                total_imp = float(np.sum(imp)) + 1e-12
                importances = {fn: float(v) / total_imp for fn, v in zip(feature_names, imp)}
            return va_pred, te_pred, best_it, importances

        if self.backbone == "xgboost":
            import xgboost as xgb

            common = dict(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=fold_seed,
                n_jobs=self.n_jobs,
                tree_method="hist",
                device="cuda" if self.use_gpu else "cpu",
                early_stopping_rounds=40,
            )
            if is_cls:
                model = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
            else:
                model = xgb.XGBRegressor(objective="reg:absoluteerror", eval_metric="mae", **common)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            best_it = int(getattr(model, "best_iteration", self.n_estimators) or self.n_estimators)
            if is_cls:
                va_pred = model.predict_proba(X_va)[:, 1]
                te_pred = model.predict_proba(X_te)[:, 1] if X_te is not None else None
            else:
                va_pred = model.predict(X_va)
                te_pred = model.predict(X_te) if X_te is not None else None
            return va_pred, te_pred, best_it, importances

        if self.backbone == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor

            # Use CPU deterministically for ALL CatBoost runs so 0-feature CRSI matches Raw bit-for-bit!
            common = dict(
                iterations=max(self.n_estimators, 500),
                learning_rate=self.learning_rate,
                depth=6,
                random_seed=fold_seed,
                verbose=False,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=self.n_jobs,
                early_stopping_rounds=50,
            )
            if is_cls:
                model = CatBoostClassifier(loss_function="Logloss", **common)
            else:
                model = CatBoostRegressor(loss_function="MAE", **common)
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
            best_it = int(model.get_best_iteration() or self.n_estimators)
            if is_cls:
                va_pred = model.predict_proba(X_va)[:, 1]
                te_pred = model.predict_proba(X_te)[:, 1] if X_te is not None else None
            else:
                va_pred = model.predict(X_va)
                te_pred = model.predict(X_te) if X_te is not None else None
            return va_pred, te_pred, best_it, importances

        if self.backbone == "mlp":
            import torch
            import torch.nn as nn

            device = torch.device("cuda" if (self.use_gpu and torch.cuda.is_available()) else "cpu")
            torch.manual_seed(fold_seed)
            np.random.seed(fold_seed)

            # Fit median imputation + robust standardization strictly on X_tr
            med = np.nanmedian(X_tr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            X_tr_c = np.where(np.isfinite(X_tr), X_tr, med)
            X_va_c = np.where(np.isfinite(X_va), X_va, med)
            mu = X_tr_c.mean(axis=0)
            sd = np.maximum(X_tr_c.std(axis=0), 1e-5)
            X_tr_n = np.clip((X_tr_c - mu) / sd, -10.0, 10.0).astype(np.float32)
            X_va_n = np.clip((X_va_c - mu) / sd, -10.0, 10.0).astype(np.float32)

            d_in = X_tr_n.shape[1]
            net = nn.Sequential(
                nn.Linear(d_in, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1),
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
            loss_fn = nn.BCEWithLogitsLoss() if is_cls else nn.L1Loss()

            xt = torch.from_numpy(X_tr_n).to(device)
            yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
            xv = torch.from_numpy(X_va_n).to(device)
            yv = torch.from_numpy(y_va.astype(np.float32)).to(device)

            best_loss = float("inf")
            best_state = None
            best_ep = 0
            bs = 512
            for ep in range(1, 61):
                net.train()
                perm = torch.randperm(len(xt), device=device)
                for i in range(0, len(xt), bs):
                    idx = perm[i : i + bs]
                    opt.zero_grad()
                    out = net(xt[idx]).squeeze(-1)
                    loss = loss_fn(out, yt[idx])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v_out = net(xv).squeeze(-1)
                    v_loss = float(loss_fn(v_out, yv).item())
                if v_loss < best_loss - 1e-5:
                    best_loss = v_loss
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                elif ep - best_ep >= 10:
                    break
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                v_logits = net(xv).squeeze(-1)
                va_pred = (torch.sigmoid(v_logits) if is_cls else v_logits).cpu().numpy()
                te_pred = None
                if X_te is not None:
                    X_te_c = np.where(np.isfinite(X_te), X_te, med)
                    X_te_n = np.clip((X_te_c - mu) / sd, -10.0, 10.0).astype(np.float32)
                    t_logits = net(torch.from_numpy(X_te_n).to(device)).squeeze(-1)
                    te_pred = (torch.sigmoid(t_logits) if is_cls else t_logits).cpu().numpy()
            return va_pred, te_pred, best_ep, importances

        raise ValueError(f"Unsupported backbone: {self.backbone}")

    def evaluate_walk_forward(
        self,
        X_dev: pd.DataFrame,
        ctx: RelBenchTaskContext,
    ) -> WalkForwardResult:
        """Run strictly expanding chronological walk-forward evaluation on dev_df."""
        X_arr = X_dev.to_numpy(dtype=np.float32, copy=False)
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        fnames = list(X_dev.columns)

        fold_results: List[FoldEvalResult] = []
        agg_imp: Dict[str, float] = {}
        losses: List[float] = []

        for fold in ctx.folds:
            X_tr, y_tr = X_arr[fold.train_idx], y_all[fold.train_idx]
            X_va, y_va = X_arr[fold.val_idx], y_all[fold.val_idx]
            if self.wf_bag_seeds > 1:
                preds_bag = []
                best_its = []
                imp_bag: Dict[str, float] = {}
                for b_i in range(self.wf_bag_seeds):
                    vp_b, _, bi_b, imp_b = self._fit_predict(
                        X_tr,
                        y_tr,
                        X_va,
                        y_va,
                        ctx.task_type,
                        fold_seed=self.seed + fold.fold_id * 17 + b_i * 101,
                        feature_names=fnames if b_i == 0 else None,
                    )
                    preds_bag.append(vp_b)
                    best_its.append(bi_b)
                    if b_i == 0:
                        imp_bag = imp_b
                va_pred = np.mean(preds_bag, axis=0)
                best_it = int(round(float(np.mean(best_its))))
                imp = imp_bag
            else:
                va_pred, _, best_it, imp = self._fit_predict(
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    ctx.task_type,
                    fold_seed=self.seed + fold.fold_id * 17,
                    feature_names=fnames,
                )
            metric = _compute_primary_metric(y_va, va_pred, ctx.task_type)
            # Track bounded loss on fold
            zero_base = np.full_like(va_pred, float(np.mean(y_tr)))
            fold_loss = float(
                np.mean(
                    -bounded_paired_loss_diff(
                        y_va, zero_base, va_pred, ctx.task_type, ctx.nmae_std
                    )
                )
            )
            losses.append(fold_loss)
            fold_results.append(
                FoldEvalResult(
                    fold_id=fold.fold_id,
                    metric=metric,
                    val_idx=fold.val_idx,
                    block_ids=fold.block_ids,
                    preds=va_pred,
                    best_iteration=best_it,
                )
            )
            for k, v in imp.items():
                agg_imp[k] = agg_imp.get(k, 0.0) + v / max(len(ctx.folds), 1)

        return WalkForwardResult(
            fold_results=fold_results,
            mean_metric=float(np.mean([f.metric for f in fold_results])),
            official_val_metric=float(fold_results[-1].metric),
            mean_loss=float(np.mean(losses)),
            feature_importances=agg_imp,
        )

    @staticmethod
    def _to_margin(preds: np.ndarray, is_cls: bool) -> np.ndarray:
        p = np.asarray(preds, dtype=np.float64)
        if not is_cls:
            return p
        pc = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(pc / (1.0 - pc))

    def evaluate_walk_forward_cohort(
        self,
        X_dev: pd.DataFrame,
        ctx: RelBenchTaskContext,
        eval_mask: np.ndarray,
        exclude_from_train_mask: np.ndarray,
        store_frozen_margins: bool = False,
    ) -> WalkForwardResult:
        """Strict Fresh-Cohort Walk-Forward Evaluation (Zero Label Leakage into Training OR Early Stopping!).

        For each chronological fold m:
          - Trains strictly on `fold.train_idx` EXCLUDING every row in `exclude_from_train_mask` (so NO labels
            of fresh cohort E_r or sealed future cohorts E_{>r} are ever touched during model fitting!).
          - Early stopping uses ONLY an internal chronological tail 12% split of that filtered training set.
          - When `store_frozen_margins=True`, caches raw margins on `fit_idx`, `es_idx`, and `va_idx` so
            `evaluate_candidate_frozen_probe` can score every candidate strictly on top of the FROZEN base!
        """
        X_arr = X_dev.to_numpy(dtype=np.float32, copy=False)
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        fnames = list(X_dev.columns)
        is_cls = ctx.task_type == "binary_classification"

        fold_results: List[FoldEvalResult] = []
        agg_imp: Dict[str, float] = {}
        losses: List[float] = []

        for fold in ctx.folds:
            tr_keep = ~exclude_from_train_mask[fold.train_idx]
            tr_idx = fold.train_idx[tr_keep]
            va_keep = eval_mask[fold.val_idx]
            va_idx = fold.val_idx[va_keep]
            va_bids = fold.block_ids[va_keep]

            if len(va_idx) == 0 or len(tr_idx) < 30:
                fold_results.append(
                    FoldEvalResult(
                        fold_id=fold.fold_id,
                        metric=0.5 if is_cls else float("nan"),
                        val_idx=va_idx,
                        block_ids=va_bids,
                        preds=np.empty(0, dtype=np.float64),
                        best_iteration=0,
                    )
                )
                continue

            # Carve internal chronological 12% early-stopping set strictly from filtered tr_idx!
            n_tr = len(tr_idx)
            n_es = max(25, min(int(0.12 * n_tr), n_tr // 3))
            if n_tr - n_es >= 30:
                fit_idx = tr_idx[:-n_es]
                es_idx = tr_idx[-n_es:]
            else:
                fit_idx = tr_idx
                es_idx = tr_idx

            if is_cls and (len(np.unique(y_all[fit_idx])) < 2 or len(np.unique(y_all[es_idx])) < 2):
                fit_idx = tr_idx
                es_idx = tr_idx

            h_delta: Optional[float] = None
            if store_frozen_margins:
                if not is_cls:
                    y_fit_f = y_all[fit_idx]
                    mad_q85 = float(np.percentile(np.abs(y_fit_f - float(np.median(y_fit_f))), 85))
                    h_delta = max(mad_q85, 0.25 * float(np.std(y_fit_f)), 1e-4)
                X_eval_stack = np.vstack([X_arr[fit_idx], X_arr[es_idx], X_arr[va_idx]])
                _, stack_pred, best_it, imp = self._fit_predict(
                    X_arr[fit_idx],
                    y_all[fit_idx],
                    X_arr[es_idx],
                    y_all[es_idx],
                    ctx.task_type,
                    fold_seed=self.seed + fold.fold_id * 17,
                    X_te=X_eval_stack,
                    feature_names=fnames,
                    reg_huber_delta=h_delta,
                )
                assert stack_pred is not None
                nf, ne = len(fit_idx), len(es_idx)
                fit_pred = stack_pred[:nf]
                es_pred = stack_pred[nf : nf + ne]
                va_pred = stack_pred[nf + ne :]
                fit_m = self._to_margin(fit_pred, is_cls)
                es_m = self._to_margin(es_pred, is_cls)
                va_m = self._to_margin(va_pred, is_cls)
            else:
                _, va_pred, best_it, imp = self._fit_predict(
                    X_arr[fit_idx],
                    y_all[fit_idx],
                    X_arr[es_idx],
                    y_all[es_idx],
                    ctx.task_type,
                    fold_seed=self.seed + fold.fold_id * 17,
                    X_te=X_arr[va_idx],
                    feature_names=fnames,
                )
                assert va_pred is not None
                fit_m = es_m = va_m = None

            metric = _compute_primary_metric(y_all[va_idx], va_pred, ctx.task_type)
            zero_base = np.full_like(va_pred, float(np.mean(y_all[fit_idx])))
            fold_loss = float(
                np.mean(
                    -bounded_paired_loss_diff(
                        y_all[va_idx], zero_base, va_pred, ctx.task_type, ctx.nmae_std
                    )
                )
            )
            losses.append(fold_loss)
            fold_results.append(
                FoldEvalResult(
                    fold_id=fold.fold_id,
                    metric=metric,
                    val_idx=va_idx,
                    block_ids=va_bids,
                    preds=va_pred,
                    best_iteration=best_it,
                    raw_margins=va_m,
                    fit_idx=fit_idx if store_frozen_margins else None,
                    es_idx=es_idx if store_frozen_margins else None,
                    fit_margins=fit_m,
                    es_margins=es_m,
                    huber_delta=h_delta,
                )
            )
            for k, v in imp.items():
                agg_imp[k] = agg_imp.get(k, 0.0) + v / max(len(ctx.folds), 1)

        valid_metrics = [f.metric for f in fold_results if np.isfinite(f.metric)]
        mean_m = float(np.mean(valid_metrics)) if valid_metrics else (0.5 if is_cls else float("nan"))
        last_m = float(fold_results[-1].metric) if (fold_results and np.isfinite(fold_results[-1].metric)) else mean_m
        return WalkForwardResult(
            fold_results=fold_results,
            mean_metric=mean_m,
            official_val_metric=last_m,
            mean_loss=float(np.mean(losses)) if losses else 0.0,
            feature_importances=agg_imp,
        )

    def evaluate_candidate_frozen_probe(
        self,
        cand_col_dev: np.ndarray,
        base_wf: WalkForwardResult,
        ctx: RelBenchTaskContext,
        X_base_dev: Optional[np.ndarray] = None,
        use_orthogonalize: bool = True,
    ) -> WalkForwardResult:
        """H_{r-1}-Orthogonalized Frozen-Base 1-D Residual Probe (Lemma 1 + Proposition 1 v10).

        1. When `use_orthogonalize=True` and `X_base_dev` (current F_{r-1} features) is provided, fits a
           lightweight regularized regressor g_hat_i^{(m)}(X_base) ~ f_i STRICTLY on exposed rows
           `(fit_idx, es_idx)` subset E_{<r} (ZERO label Y access, ZERO E_r access!) and forms the
           orthogonalized candidate innovation f_i^perp = f_i - g_hat_i^{(m)}(X_base) on finite entries
           (preserving NaNs natively!). This neutralizes correlated conditional nulls F = phi(X_base) + eta!
        2. Holds the base fold predictors strictly frozen via `init_score = z_b` and fits a lightweight 1-D
           L2-regularized additive residual adapter h_i^{(m)}(f_i^perp) on `(fit_idx, es_idx)` subset E_{<r}.
        3. Outputs raw H_{r-1}-fitted adjustments u_j = h_i^{(m)}(f_i^perp(x_j)) on E_r with ZERO E_r centering!
        """
        import lightgbm as lgb

        f_arr = np.asarray(cand_col_dev, dtype=np.float32)
        Xb_all = np.asarray(X_base_dev, dtype=np.float32) if X_base_dev is not None else None
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        is_cls = ctx.task_type == "binary_classification"

        fold_results: List[FoldEvalResult] = []
        losses: List[float] = []

        for fold, f_base in zip(ctx.folds, base_wf.fold_results):
            if (
                len(f_base.val_idx) == 0
                or f_base.fit_idx is None
                or f_base.es_idx is None
                or f_base.raw_margins is None
                or f_base.fit_margins is None
                or f_base.es_margins is None
            ):
                fold_results.append(f_base)
                continue

            fit_idx = f_base.fit_idx
            es_idx = f_base.es_idx
            va_idx = f_base.val_idx
            f_fit_1d = f_arr[fit_idx].astype(np.float64, copy=True)
            f_es_1d = f_arr[es_idx].astype(np.float64, copy=True)
            f_va_1d = f_arr[va_idx].astype(np.float64, copy=True)

            # Check non-degenerate variance on fit_idx before orthogonalization
            fin_fit_mask = np.isfinite(f_fit_1d)
            if int(fin_fit_mask.sum()) < 20 or float(np.std(f_fit_1d[fin_fit_mask])) < 1e-8:
                fold_results.append(f_base)
                continue

            # Step 1: Strictly H_{r-1}-measurable 2-stage (Linear Ridge + Nonlinear LGBM) orthogonalization:
            #   f_i^perp = f_i - g_ridge(X_base) - g_lgbm(X_base)
            # Uses ONLY X_base and f_i on exposed fit_idx/es_idx (ZERO label Y access, ZERO E_r access!).
            # Stage 1 (Ridge) eliminates exact linear collinearity F = beta^T X_base + eta even on extreme tails;
            # Stage 2 (shallow LGBM) eliminates nonlinear collinearity F = phi(X_base) + eta!
            if use_orthogonalize and Xb_all is not None and Xb_all.ndim == 2 and Xb_all.shape[1] > 0:
                Xb_fit_fin = Xb_all[fit_idx][fin_fit_mask].astype(np.float64)
                y_f_fit = f_fit_1d[fin_fit_mask]
                fin_es_mask = np.isfinite(f_es_1d)
                fin_va_mask = np.isfinite(f_va_1d)

                # Stage 1a: Fit median/mean/std + Ridge strictly on exposed fit_idx
                col_med = np.nanmedian(Xb_fit_fin, axis=0)
                col_med = np.where(np.isfinite(col_med), col_med, 0.0)
                Xf_c = np.where(np.isfinite(Xb_fit_fin), Xb_fit_fin, col_med)
                col_mu = np.mean(Xf_c, axis=0)
                col_sd = np.maximum(np.std(Xf_c, axis=0), 1e-6)
                Xf_z = np.clip((Xf_c - col_mu) / col_sd, -10.0, 10.0)
                A_fit = np.column_stack([np.ones(len(Xf_z), dtype=np.float64), Xf_z])
                d_a = A_fit.shape[1]
                reg_mat = np.eye(d_a, dtype=np.float64)
                reg_mat[0, 0] = 1e-6
                try:
                    w_ridge = np.linalg.solve(A_fit.T @ A_fit + 1.0 * reg_mat, A_fit.T @ y_f_fit)
                except np.linalg.LinAlgError:
                    w_ridge = np.linalg.lstsq(A_fit, y_f_fit, rcond=None)[0]

                def _ridge_pred(X_sub: np.ndarray) -> np.ndarray:
                    Xc = np.where(np.isfinite(X_sub), X_sub.astype(np.float64), col_med)
                    Xz = np.clip((Xc - col_mu) / col_sd, -10.0, 10.0)
                    return w_ridge[0] + Xz @ w_ridge[1:]

                f_fit_1d[fin_fit_mask] = y_f_fit - _ridge_pred(Xb_fit_fin)
                if np.any(fin_es_mask):
                    f_es_1d[fin_es_mask] = f_es_1d[fin_es_mask] - _ridge_pred(Xb_all[es_idx][fin_es_mask])
                if np.any(fin_va_mask):
                    f_va_1d[fin_va_mask] = f_va_1d[fin_va_mask] - _ridge_pred(Xb_all[va_idx][fin_va_mask])

                # Stage 1b: Shallow LGBM on Ridge residual to remove nonlinear phi(X_base)
                if float(np.std(f_fit_1d[fin_fit_mask])) >= 1e-8:
                    min_child_o = max(15, min(40, int(fin_fit_mask.sum()) // 25))
                    orth_params = dict(
                        objective="regression",
                        n_estimators=50,
                        learning_rate=0.08,
                        num_leaves=15,
                        max_depth=4,
                        min_child_samples=min_child_o,
                        reg_alpha=0.5,
                        reg_lambda=5.0,
                        random_state=self.seed + fold.fold_id * 31,
                        n_jobs=self.n_jobs,
                        verbose=-1,
                        deterministic=True,
                        force_col_wise=True,
                    )
                    orth_model = lgb.LGBMRegressor(**orth_params)
                    if int(fin_es_mask.sum()) >= 15:
                        orth_model.fit(
                            Xb_all[fit_idx][fin_fit_mask],
                            f_fit_1d[fin_fit_mask],
                            eval_set=[(Xb_all[es_idx][fin_es_mask], f_es_1d[fin_es_mask])],
                            callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)],
                        )
                    else:
                        orth_model.fit(Xb_all[fit_idx][fin_fit_mask], f_fit_1d[fin_fit_mask])
                    f_fit_1d[fin_fit_mask] = f_fit_1d[fin_fit_mask] - orth_model.predict(Xb_all[fit_idx][fin_fit_mask])
                    if np.any(fin_es_mask):
                        f_es_1d[fin_es_mask] = f_es_1d[fin_es_mask] - orth_model.predict(Xb_all[es_idx][fin_es_mask])
                    if np.any(fin_va_mask):
                        f_va_1d[fin_va_mask] = f_va_1d[fin_va_mask] - orth_model.predict(Xb_all[va_idx][fin_va_mask])

                # If residual innovation is degenerate (candidate was pure function of X_base), zero adjustment!
                if float(np.std(f_fit_1d[fin_fit_mask])) < 1e-8:
                    fold_results.append(f_base)
                    continue

            f_fit = f_fit_1d.astype(np.float32)[:, None]
            f_es = f_es_1d.astype(np.float32)[:, None]
            f_va = f_va_1d.astype(np.float32)[:, None]

            min_child = max(20, min(50, len(fit_idx) // 25))
            probe_params = dict(
                n_estimators=60,
                learning_rate=0.05,
                num_leaves=7,
                max_depth=3,
                min_child_samples=min_child,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=self.seed + fold.fold_id * 17,
                n_jobs=self.n_jobs,
                verbose=-1,
                deterministic=True,
                force_col_wise=True,
            )
            if is_cls:
                model = lgb.LGBMClassifier(objective="binary", **probe_params)
                eval_metric = "binary_logloss"
                h_delta_fold: Optional[float] = None
            else:
                h_delta_fold = (
                    float(f_base.huber_delta)
                    if (f_base.huber_delta is not None and float(f_base.huber_delta) > 0.0)
                    else max(float(np.std(y_all[fit_idx])), 1e-4)
                )
                model = lgb.LGBMRegressor(objective="huber", alpha=h_delta_fold, **probe_params)
                eval_metric = "huber"

            model.fit(
                f_fit,
                y_all[fit_idx],
                init_score=f_base.fit_margins,
                eval_set=[(f_es, y_all[es_idx])],
                eval_init_score=[f_base.es_margins],
                eval_metric=eval_metric,
                callbacks=[lgb.early_stopping(stopping_rounds=12, verbose=False)],
            )
            best_it = int(getattr(model, "best_iteration_", 60) or 60)

            # Predict raw additive adjustment h_i(f_i) strictly using H_{r-1}-fitted model (ZERO E_r peeking or centering!)
            if is_cls:
                h_es = np.asarray(model.predict(f_es, raw_score=True), dtype=np.float64)
                h_va = np.asarray(model.predict(f_va, raw_score=True), dtype=np.float64)
            else:
                h_es = np.asarray(model.predict(f_es), dtype=np.float64)
                h_va = np.asarray(model.predict(f_va), dtype=np.float64)

            # Estimate strictly H_{r-1}-measurable warm envelope scale prior on exposed es_idx (subset of E_{<r})!
            # Scale for paired-swap differences: ~ 2 * sqrt(2) * std(h_es) * lipschitz_scale
            prior_env_rms_fold: Optional[float] = None
            if len(h_es) >= 8:
                std_hes = float(np.std(h_es))
                if std_hes > 1e-10:
                    if is_cls:
                        # Log-loss is 1-Lipschitz; typical derivative magnitude ~ p(1-p) ~ 0.25 -> scale ~ 2 * sqrt(2) * 0.5 * std
                        p_es = 1.0 / (1.0 + np.exp(-np.clip(f_base.es_margins, -20.0, 20.0)))
                        lip_es = float(np.sqrt(np.mean(np.maximum(p_es, 1.0 - p_es) ** 2)))
                        prior_env_rms_fold = max(1e-6, 2.0 * math.sqrt(2.0) * lip_es * std_hes)
                    else:
                        dlt_v = float(h_delta_fold) if h_delta_fold else 1.0
                        prior_env_rms_fold = max(1e-6, 2.0 * math.sqrt(2.0) * dlt_v * std_hes)

            # For diagnostic metric logging (and legacy centered-probe fallback), center ONLY using exposed es_idx mean!
            mu_h_exposed = float(np.mean(h_es)) if len(h_es) > 0 else 0.0
            zc_va = f_base.raw_margins + (h_va - mu_h_exposed)

            if is_cls:
                va_pred = 1.0 / (1.0 + np.exp(-np.clip(zc_va, -30.0, 30.0)))
            else:
                va_pred = zc_va

            metric = _compute_primary_metric(y_all[va_idx], va_pred, ctx.task_type)
            zero_base = np.full_like(va_pred, float(np.mean(y_all[fit_idx])))
            fold_loss = float(
                np.mean(
                    -bounded_paired_loss_diff(
                        y_all[va_idx], zero_base, va_pred, ctx.task_type, ctx.nmae_std
                    )
                )
            )
            losses.append(fold_loss)
            fold_results.append(
                FoldEvalResult(
                    fold_id=fold.fold_id,
                    metric=metric,
                    val_idx=va_idx,
                    block_ids=f_base.block_ids,
                    preds=va_pred,
                    best_iteration=best_it,
                    raw_margins=zc_va,
                    huber_delta=h_delta_fold,
                    adapter_preds_va=h_va,
                    prior_env_rms=prior_env_rms_fold,
                )
            )

        valid_metrics = [f.metric for f in fold_results if np.isfinite(f.metric)]
        mean_m = float(np.mean(valid_metrics)) if valid_metrics else (0.5 if is_cls else float("nan"))
        last_m = float(fold_results[-1].metric) if (fold_results and np.isfinite(fold_results[-1].metric)) else mean_m
        return WalkForwardResult(
            fold_results=fold_results,
            mean_metric=mean_m,
            official_val_metric=last_m,
            mean_loss=float(np.mean(losses)) if losses else 0.0,
            feature_importances=base_wf.feature_importances,
        )

    def evaluate_held_out_test(
        self,
        X_dev: pd.DataFrame,
        X_test: pd.DataFrame,
        ctx: RelBenchTaskContext,
        seeds: Sequence[int] = (42, 43, 44),
    ) -> Dict[str, Any]:
        """Evaluate on official untouched held-out test split (multi-seed, zero leakage)."""
        X_dev_arr = X_dev.to_numpy(dtype=np.float32, copy=False)
        X_test_arr = X_test.to_numpy(dtype=np.float32, copy=False)
        y_dev = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        y_test = ctx.test_df["__target"].to_numpy(dtype=np.float64)

        X_tr, y_tr = X_dev_arr[ctx.train_mask], y_dev[ctx.train_mask]
        X_va, y_va = X_dev_arr[ctx.val_mask], y_dev[ctx.val_mask]

        val_metrics: List[float] = []
        test_metrics: List[float] = []
        test_preds_list: List[np.ndarray] = []

        for s in seeds:
            va_p, te_p, _, _ = self._fit_predict(
                X_tr, y_tr, X_va, y_va, ctx.task_type, fold_seed=int(s), X_te=X_test_arr
            )
            assert te_p is not None
            val_metrics.append(_compute_primary_metric(y_va, va_p, ctx.task_type))
            test_metrics.append(_compute_primary_metric(y_test, te_p, ctx.task_type))
            test_preds_list.append(te_p)

        ens_pred = np.mean(test_preds_list, axis=0)
        ens_test_metric = _compute_primary_metric(y_test, ens_pred, ctx.task_type)

        out: Dict[str, Any] = {
            "backbone": self.backbone,
            "metric_name": ctx.metric_name,
            "higher_is_better": ctx.higher_is_better,
            "val_metric_mean": float(np.mean(val_metrics)),
            "val_metric_std": float(np.std(val_metrics)),
            "test_metric_mean": float(np.mean(test_metrics)),
            "test_metric_std": float(np.std(test_metrics)),
            "test_metric_ensemble": float(ens_test_metric),
            "val_test_gap": float(
                (np.mean(val_metrics) - np.mean(test_metrics))
                if ctx.higher_is_better
                else (np.mean(test_metrics) - np.mean(val_metrics))
            ),
            "per_seed_test": [float(x) for x in test_metrics],
        }
        if ctx.task_type == "regression" and ctx.nmae_std:
            out["test_nmae_mean"] = float(np.mean(test_metrics) / ctx.nmae_std)
            out["test_nmae_ensemble"] = float(ens_test_metric / ctx.nmae_std)
        return out
