"""Structured Residual-Slice & Temporal Drift Profiler for CHRONO-RSI Inner Loop."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from chrono_rsi.data.relbench_loader import RelBenchTaskContext
from chrono_rsi.models.evaluator import WalkForwardResult


class ResidualSliceProfiler:
    """Fits a depth-3 tree on out-of-fold residuals |y - y_hat| to extract interpretable error slices & drift."""

    def __init__(self, max_depth: int = 3, top_k_slices: int = 3, min_samples_leaf: int = 35):
        self.max_depth = max_depth
        self.top_k_slices = top_k_slices
        self.min_samples_leaf = min_samples_leaf

    def _extract_leaf_rule(self, tree, feature_names: List[str], leaf_id: int) -> str:
        children_left = tree.children_left
        children_right = tree.children_right
        feature = tree.feature
        threshold = tree.threshold

        # Trace path from root (0) to leaf_id
        path: List[str] = []

        def dfs(node: int, acc: List[str]) -> bool:
            if node == leaf_id:
                path.extend(acc)
                return True
            if children_left[node] == -1:
                return False
            fname = feature_names[feature[node]]
            thr = threshold[node]
            if dfs(children_left[node], acc + [f"{fname} <= {thr:.3g}"]):
                return True
            if dfs(children_right[node], acc + [f"{fname} > {thr:.3g}"]):
                return True
            return False

        dfs(0, [])
        return " AND ".join(path) if path else "ALL"

    def build_profile(
        self,
        X_dev: pd.DataFrame,
        wf_res: WalkForwardResult,
        ctx: RelBenchTaskContext,
        scalar_only: bool = False,
    ) -> str:
        """Build either structured residual-slice diagnostics or scalar-only summary (for ablation)."""
        fold_lines = []
        fold_metrics = [f.metric for f in wf_res.fold_results]
        for fold, f_res in zip(ctx.folds, wf_res.fold_results):
            fold_lines.append(
                f"  Fold {fold.fold_id} [{fold.val_start_ts[:10]}..{fold.val_end_ts[:10]}] "
                f"(n={len(fold.val_idx)}): {ctx.metric_name}={f_res.metric:.4f}"
            )
        drift_delta = fold_metrics[-1] - fold_metrics[0] if len(fold_metrics) >= 2 else 0.0
        header = (
            f"Walk-Forward Mean {ctx.metric_name}: {wf_res.mean_metric:.4f} | "
            f"Latest Val {ctx.metric_name}: {wf_res.official_val_metric:.4f} | "
            f"Temporal Drift (Latest - Earliest Fold): {drift_delta:+.4f}\n"
            + "\n".join(fold_lines)
        )
        if scalar_only:
            return header

        # Gather all out-of-fold indices, residuals, and fold IDs
        y_all = ctx.dev_df["__target"].to_numpy(dtype=np.float64)
        oof_idx_list: List[np.ndarray] = []
        oof_res_list: List[np.ndarray] = []
        oof_fold_list: List[np.ndarray] = []
        for f_res in wf_res.fold_results:
            if len(f_res.val_idx) == 0:
                continue
            y_f = y_all[f_res.val_idx]
            if ctx.task_type == "binary_classification":
                p = np.clip(f_res.preds, 1e-4, 1.0 - 1e-4)
                # Log-loss residual highlights confident mistakes
                res = -(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p))
            else:
                res = np.abs(y_f - f_res.preds)
            oof_idx_list.append(f_res.val_idx)
            oof_res_list.append(res)
            oof_fold_list.append(np.full(len(f_res.val_idx), f_res.fold_id, dtype=int))

        if not oof_idx_list:
            return header
        oof_idx = np.concatenate(oof_idx_list)
        oof_res = np.concatenate(oof_res_list)
        oof_fold = np.concatenate(oof_fold_list)
        if len(oof_idx) < 40:
            return header
        global_err = float(np.mean(oof_res))

        # Prepare clean numeric feature matrix for depth-3 tree
        X_sub = X_dev.iloc[oof_idx].copy()
        fnames = list(X_sub.columns)
        X_mat = X_sub.to_numpy(dtype=np.float64)
        med = np.nanmedian(X_mat, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_mat = np.where(np.isfinite(X_mat), X_mat, med)

        min_leaf = max(20, min(self.min_samples_leaf, len(oof_idx) // 12))
        dt = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=min_leaf,
            random_state=42,
        )
        dt.fit(X_mat, oof_res)
        leaf_ids = dt.apply(X_mat)

        # Rank leaves by error excess * sqrt(count) to find impactful high-error slices
        slices: List[Tuple[float, int, float, int, float, str]] = []
        max_fold = int(oof_fold.max())
        for lid in np.unique(leaf_ids):
            mask = leaf_ids == lid
            cnt = int(mask.sum())
            mean_e = float(np.mean(oof_res[mask]))
            early_mask = mask & (oof_fold < max_fold)
            late_mask = mask & (oof_fold == max_fold)
            late_err = float(np.mean(oof_res[late_mask])) if late_mask.any() else mean_e
            early_err = float(np.mean(oof_res[early_mask])) if early_mask.any() else mean_e
            drift_e = late_err - early_err
            impact = (mean_e - global_err) * np.sqrt(cnt)
            rule = self._extract_leaf_rule(dt.tree_, fnames, int(lid))
            slices.append((impact, cnt, mean_e, int(lid), drift_e, rule))

        slices.sort(key=lambda x: x[0], reverse=True)

        slice_lines = [f"\nTop-{self.top_k_slices} Highest-Error Entity Slices (Global Mean Error = {global_err:.4f}):"]
        for rank, (_, cnt, mean_e, _, drift_e, rule) in enumerate(slices[: self.top_k_slices], 1):
            ratio = mean_e / max(global_err, 1e-6)
            slice_lines.append(
                f"  Slice #{rank}: [{rule}]\n"
                f"    n={cnt} ({100.0*cnt/len(oof_idx):.1f}%), mean_err={mean_e:.4f} ({ratio:.2f}x global), "
                f"late_vs_early_err_drift={drift_e:+.4f}"
            )

        # Also show top-5 currently most important features so Mutator knows what works
        if wf_res.feature_importances:
            top_imp = sorted(wf_res.feature_importances.items(), key=lambda kv: kv[1], reverse=True)[:6]
            imp_str = ", ".join(f"{k}:{v:.3f}" for k, v in top_imp)
            slice_lines.append(f"\nTop-6 Current Feature Gain Importances: {imp_str}")

        return header + "\n" + "\n".join(slice_lines)
